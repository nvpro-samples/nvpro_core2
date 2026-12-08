/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <filesystem>
#include <tuple>

// Makes stb_image_write take UTF-8 strings instead of the default code page as input on Windows
#define STBIW_WINDOWS_UTF8
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#pragma warning(disable : 4996)  // sprintf warning
#include <stb/stb_image_write.h>
#include <volk.h>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "barriers.hpp"
#include "check_error.hpp"
#include "commands.hpp"
#include "helpers.hpp"


// Convert a tiled image to a linear image through vkCmdBlitImage.
// `srcLayout` must match the image's actual current layout when the command buffer is recorded.
// During the blit operation we will temporarily change the layout to VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
// and then back to the provided layout.
VkResult nvvk::imageToLinear(VkCommandBuffer  cmd,
                             VkDevice         device,
                             VkPhysicalDevice physicalDevice,
                             VkImage          srcImage,
                             VkExtent2D       size,
                             VkImage&         dstImage,
                             VkDeviceMemory&  dstImageMemory,
                             VkFormat         dstFormat,
                             VkImageLayout    srcLayout)
{
  // Find the memory type index for the memory
  auto getMemoryType = [&](uint32_t typeBits, const VkMemoryPropertyFlags& properties) {
    VkPhysicalDeviceMemoryProperties prop;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &prop);
    for(uint32_t i = 0; i < prop.memoryTypeCount; i++)
    {
      if(((typeBits & (1 << i)) > 0) && (prop.memoryTypes[i].propertyFlags & properties) == properties)
        return i;
    }
    return ~0u;  // Unable to find memoryType
  };


  // Create the linear tiled destination image to copy to and to read the memory from
  VkImageCreateInfo imageCreateCI = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  imageCreateCI.imageType         = VK_IMAGE_TYPE_2D;
  imageCreateCI.format            = dstFormat;
  imageCreateCI.extent.width      = size.width;
  imageCreateCI.extent.height     = size.height;
  imageCreateCI.extent.depth      = 1;
  imageCreateCI.arrayLayers       = 1;
  imageCreateCI.mipLevels         = 1;
  imageCreateCI.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
  imageCreateCI.samples           = VK_SAMPLE_COUNT_1_BIT;
  imageCreateCI.tiling            = VK_IMAGE_TILING_LINEAR;
  imageCreateCI.usage             = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  NVVK_FAIL_RETURN(vkCreateImage(device, &imageCreateCI, nullptr, &dstImage));

  // Create memory for the image
  // We want host visible and coherent memory to be able to map it and write to it directly
  VkMemoryRequirements memRequirements;
  vkGetImageMemoryRequirements(device, dstImage, &memRequirements);
  VkMemoryAllocateInfo memAllocInfo = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  memAllocInfo.allocationSize       = memRequirements.size;
  memAllocInfo.memoryTypeIndex =
      getMemoryType(memRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  NVVK_FAIL_RETURN(vkAllocateMemory(device, &memAllocInfo, nullptr, &dstImageMemory));
  NVVK_FAIL_RETURN(vkBindImageMemory(device, dstImage, dstImageMemory, 0));

  nvvk::cmdImageMemoryBarrier(cmd, {srcImage, srcLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
  nvvk::cmdImageMemoryBarrier(cmd, {dstImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});

  // Do the actual blit from the swapchain image to our host visible destination image
  // The Blit allow to convert the image from VK_FORMAT_B8G8R8A8_UNORM to VK_FORMAT_R8G8B8A8_UNORM automatically
  VkOffset3D  blitSize = {int32_t(size.width), int32_t(size.height), 1};
  VkImageBlit imageBlitRegion{};
  imageBlitRegion.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  imageBlitRegion.srcSubresource.layerCount = 1;
  imageBlitRegion.srcOffsets[1]             = blitSize;
  imageBlitRegion.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  imageBlitRegion.dstSubresource.layerCount = 1;
  imageBlitRegion.dstOffsets[1]             = blitSize;
  vkCmdBlitImage(cmd, srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                 &imageBlitRegion, VK_FILTER_NEAREST);

  nvvk::cmdImageMemoryBarrier(cmd, {srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, srcLayout});
  nvvk::cmdImageMemoryBarrier(cmd, {dstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
  return VK_SUCCESS;
}

namespace {

// One-shot readback: waits for all prior device work before changing the source
// layout, so callers need no synchronization of their own.
VkResult imageToLinearBlocking(VkDevice         device,
                               VkPhysicalDevice physicalDevice,
                               VkCommandPool    cmdPool,
                               VkQueue          queue,
                               VkImage          srcImage,
                               VkExtent2D       size,
                               VkFormat         dstFormat,
                               VkImageLayout    srcLayout,
                               VkImage&         dstImage,
                               VkDeviceMemory&  dstImageMemory)
{
  NVVK_FAIL_RETURN(vkDeviceWaitIdle(device));

  VkCommandBuffer cmd{};
  NVVK_FAIL_RETURN(nvvk::beginSingleTimeCommands(cmd, device, cmdPool));
  VkResult result = nvvk::imageToLinear(cmd, device, physicalDevice, srcImage, size, dstImage, dstImageMemory, dstFormat, srcLayout);
  const VkResult submitResult = nvvk::endSingleTimeCommands(cmd, device, cmdPool, queue);
  return result == VK_SUCCESS ? submitResult : result;
}

void destroyLinearImage(VkDevice device, VkImage image, VkDeviceMemory memory)
{
  if(image)
    vkDestroyImage(device, image, nullptr);
  if(memory)
    vkFreeMemory(device, memory, nullptr);
}

// Writes alpha as 1 in a mapped linear RGBA8 or RGBA32F readback. Renderers
// often keep render data (depth guides, masks) in alpha; written as-is, the
// file reads as partly transparent in any viewer that honors PNG alpha.
VkResult forceOpaqueAlphaInLinear(VkDevice device, VkImage linearImage, VkDeviceMemory linearMemory, VkExtent2D size, VkFormat format)
{
  VkImageSubresource  subResource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout subResourceLayout{};
  vkGetImageSubresourceLayout(device, linearImage, &subResource, &subResourceLayout);

  uint8_t* data = nullptr;
  NVVK_FAIL_RETURN(vkMapMemory(device, linearMemory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&data)));

  uint8_t* row = data + subResourceLayout.offset;
  for(uint32_t y = 0; y < size.height; y++)
  {
    if(format == VK_FORMAT_R32G32B32A32_SFLOAT)
    {
      float* texels = reinterpret_cast<float*>(row);
      for(uint32_t x = 0; x < size.width; x++)
        texels[x * 4 + 3] = 1.0f;
    }
    else
    {
      for(uint32_t x = 0; x < size.width; x++)
        row[x * 4 + 3] = 255;
    }
    row += subResourceLayout.rowPitch;
  }

  vkUnmapMemory(device, linearMemory);
  return VK_SUCCESS;
}

}  // namespace

// Save an image to a file
VkResult nvvk::saveImageToFile(VkDevice                     device,
                               VkImage                      dstImage,
                               VkDeviceMemory               dstImageMemory,
                               VkExtent2D                   size,
                               const std::filesystem::path& filename,
                               int                          quality /*= 100*/)
{
  std::string filenameUtf8 = nvutils::utf8FromPath(filename);

  // Check the extension and perform actions accordingly
  int writeResult = 0;
  if(nvutils::extensionMatches(filename, ".hdr"))
  {
    // Float readback: the only format that does not go through readbackImageToRgba8
    VkImageSubresource  subResource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout subResourceLayout;
    vkGetImageSubresourceLayout(device, dstImage, &subResource, &subResourceLayout);

    const char* data = nullptr;
    NVVK_FAIL_RETURN(vkMapMemory(device, dstImageMemory, 0, VK_WHOLE_SIZE, 0, (void**)&data));
    data += subResourceLayout.offset;

    const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, dstImageMemory, 0, VK_WHOLE_SIZE};
    const VkResult            result = vkInvalidateMappedMemoryRanges(device, 1, &range);
    if(result != VK_SUCCESS)
    {
      vkUnmapMemory(device, dstImageMemory);
      return result;
    }

    const size_t       rowBytes = static_cast<size_t>(size.width) * 4 * sizeof(float);
    std::vector<float> pixels(static_cast<size_t>(size.width) * size.height * 4);
    for(uint32_t y = 0; y < size.height; y++)
    {
      memcpy(reinterpret_cast<uint8_t*>(pixels.data()) + y * rowBytes, data, rowBytes);
      data += subResourceLayout.rowPitch;
    }
    vkUnmapMemory(device, dstImageMemory);
    writeResult = stbi_write_hdr(filenameUtf8.c_str(), size.width, size.height, 4, pixels.data());
  }
  else
  {
    const bool isJpg = nvutils::extensionMatches(filename, ".jpg") || nvutils::extensionMatches(filename, ".jpeg");
    const bool isBmp = nvutils::extensionMatches(filename, ".bmp");
    const bool isPng = nvutils::extensionMatches(filename, ".png");
    if(!isJpg && !isBmp && !isPng)
    {
      LOGW("Screenshot: unknown file extension, saving as PNG\n");
      std::filesystem::path path = filename;
      path.replace_extension(".png");
      filenameUtf8 = nvutils::utf8FromPath(path);
    }

    std::vector<uint8_t> pixels8;
    NVVK_FAIL_RETURN(readbackImageToRgba8(device, dstImage, dstImageMemory, size, pixels8));
    if(isJpg)
      writeResult = stbi_write_jpg(filenameUtf8.c_str(), size.width, size.height, 4, pixels8.data(), quality);
    else if(isBmp)
      writeResult = stbi_write_bmp(filenameUtf8.c_str(), size.width, size.height, 4, pixels8.data());
    else
      writeResult = stbi_write_png(filenameUtf8.c_str(), size.width, size.height, 4, pixels8.data(), size.width * 4);
  }

  if(writeResult == 0)
  {
    LOGE("Failed to save image to %s\n", filenameUtf8.c_str());
    return VK_ERROR_UNKNOWN;
  }
  LOGI("Image saved to %s\n", filenameUtf8.c_str());
  return VK_SUCCESS;
}

VkResult nvvk::readbackImageToRgba8(VkDevice device, VkImage dstImage, VkDeviceMemory dstImageMemory, VkExtent2D size, std::vector<uint8_t>& pixels)
{
  const size_t rowBytes = static_cast<size_t>(size.width) * 4;
  pixels.resize(rowBytes * size.height);

  VkImageSubresource  subResource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout subResourceLayout;
  vkGetImageSubresourceLayout(device, dstImage, &subResource, &subResourceLayout);

  const uint8_t* data = nullptr;
  NVVK_FAIL_RETURN(vkMapMemory(device, dstImageMemory, 0, VK_WHOLE_SIZE, 0, (void**)&data));
  data += subResourceLayout.offset;

  // Make the device's writes visible to the host; a no-op on coherent memory
  const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, dstImageMemory, 0, VK_WHOLE_SIZE};
  const VkResult            result = vkInvalidateMappedMemoryRanges(device, 1, &range);
  if(result != VK_SUCCESS)
  {
    vkUnmapMemory(device, dstImageMemory);
    return result;
  }

  // One sequential pass over the mapping. The readback memory can be uncached on the host, so everything
  // after this (PNG filters, WebP transforms, ...) must work from the copy, not from the mapping.
  for(uint32_t y = 0; y < size.height; y++)
  {
    memcpy(pixels.data() + y * rowBytes, data, rowBytes);
    data += subResourceLayout.rowPitch;
  }
  vkUnmapMemory(device, dstImageMemory);
  return VK_SUCCESS;
}

VkResult nvvk::readbackImageToRgba8(VkDevice              device,
                                    VkPhysicalDevice      physicalDevice,
                                    VkCommandPool         cmdPool,
                                    VkQueue               queue,
                                    VkImage               srcImage,
                                    VkExtent2D            size,
                                    std::vector<uint8_t>& pixels,
                                    VkImageLayout         srcLayout)
{
  pixels.clear();
  VkImage        dstImage{};
  VkDeviceMemory dstImageMemory{};
  VkResult       result = imageToLinearBlocking(device, physicalDevice, cmdPool, queue, srcImage, size,
                                                VK_FORMAT_R8G8B8A8_UNORM, srcLayout, dstImage, dstImageMemory);
  if(result == VK_SUCCESS)
    result = readbackImageToRgba8(device, dstImage, dstImageMemory, size, pixels);

  destroyLinearImage(device, dstImage, dstImageMemory);
  return result;
}

VkResult nvvk::encodeImageToPng(VkDevice device, VkImage dstImage, VkDeviceMemory dstImageMemory, VkExtent2D size, std::vector<uint8_t>& pngData)
{
  pngData.clear();
  std::vector<uint8_t> pixels;
  NVVK_FAIL_RETURN(readbackImageToRgba8(device, dstImage, dstImageMemory, size, pixels));

  struct WriteContext
  {
    std::vector<uint8_t>* bytes;
    bool                  failed{false};
  } context{&pngData};

  // stb writes encoded chunks through a C callback. Keep allocation failures
  // inside that boundary so an exception never unwinds through stb internals.
  auto write = [](void* user, void* chunk, int size) {
    WriteContext& writeContext = *static_cast<WriteContext*>(user);
    if(writeContext.failed)
      return;
    try
    {
      const uint8_t* first = static_cast<const uint8_t*>(chunk);
      writeContext.bytes->insert(writeContext.bytes->end(), first, first + size);
    }
    catch(...)
    {
      writeContext.failed = true;
    }
  };

  const int written =
      stbi_write_png_to_func(write, &context, size.width, size.height, 4, pixels.data(), static_cast<int>(size.width * 4));

  if(context.failed)
  {
    pngData.clear();
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  if(written == 0)
  {
    pngData.clear();
    return VK_ERROR_UNKNOWN;
  }
  return VK_SUCCESS;
}

VkResult nvvk::saveImageToFile(VkDevice                     device,
                               VkPhysicalDevice             physicalDevice,
                               VkCommandPool                cmdPool,
                               VkQueue                      queue,
                               VkImage                      srcImage,
                               VkExtent2D                   size,
                               const std::filesystem::path& filename,
                               int                          quality,
                               VkImageLayout                srcLayout,
                               bool                         forceOpaqueAlpha)
{
  const VkFormat dstFormat = nvutils::extensionMatches(filename, ".hdr") ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
  VkImage        dstImage{};
  VkDeviceMemory dstImageMemory{};
  VkResult result = imageToLinearBlocking(device, physicalDevice, cmdPool, queue, srcImage, size, dstFormat, srcLayout,
                                          dstImage, dstImageMemory);
  if(result == VK_SUCCESS && forceOpaqueAlpha)
    result = forceOpaqueAlphaInLinear(device, dstImage, dstImageMemory, size, dstFormat);
  if(result == VK_SUCCESS)
    result = saveImageToFile(device, dstImage, dstImageMemory, size, filename, quality);

  destroyLinearImage(device, dstImage, dstImageMemory);
  return result;
}

VkResult nvvk::encodeImageToPng(VkDevice              device,
                                VkPhysicalDevice      physicalDevice,
                                VkCommandPool         cmdPool,
                                VkQueue               queue,
                                VkImage               srcImage,
                                VkExtent2D            size,
                                std::vector<uint8_t>& pngData,
                                VkImageLayout         srcLayout)
{
  pngData.clear();
  VkImage        dstImage{};
  VkDeviceMemory dstImageMemory{};
  VkResult       result = imageToLinearBlocking(device, physicalDevice, cmdPool, queue, srcImage, size,
                                                VK_FORMAT_R8G8B8A8_UNORM, srcLayout, dstImage, dstImageMemory);
  if(result == VK_SUCCESS)
    result = encodeImageToPng(device, dstImage, dstImageMemory, size, pngData);

  destroyLinearImage(device, dstImage, dstImageMemory);
  return result;
}
