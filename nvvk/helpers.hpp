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

#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include <vulkan/vulkan_core.h>


namespace nvvk {

//-----------------------------------
// Image helpers

// Convert a tiled image to a linear image through vkCmdBlitImage.
// `srcLayout` must match the image's actual current layout when the command buffer is recorded.
// During the blit operation we will temporarily change the layout to VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
// and then back to the provided layout.
// The `dstImage` and `dstImageMemory` must be cleaned up manually afterwards.
VkResult imageToLinear(VkCommandBuffer  cmd,
                       VkDevice         device,
                       VkPhysicalDevice physicalDevice,
                       VkImage          srcImage,
                       VkExtent2D       size,
                       VkImage&         dstImage,
                       VkDeviceMemory&  dstImageMemory,
                       VkFormat         dstFormat,
                       VkImageLayout    srcLayout = VK_IMAGE_LAYOUT_GENERAL);

// Stores image to a file.
// Extensions must be: .png, .jpg, .jpeg, .bmp (rgba8) or .hdr (rgba32f).
// Undetected extension is treated as PNG.
// Also calls VkMapMemory & vkMapMemory on dstImageMemory during the process.
VkResult saveImageToFile(VkDevice                     device,
                         VkImage                      dstImage,
                         VkDeviceMemory               dstImageMemory,
                         VkExtent2D                   size,
                         const std::filesystem::path& filename,
                         int                          quality = 100);

// Saves an arbitrary image through a blocking linear readback. This waits for
// the device to become idle and submits a temporary command buffer on queue.
// `forceOpaqueAlpha` writes alpha as 1 for images whose alpha channel carries
// render data rather than coverage.
VkResult saveImageToFile(VkDevice                     device,
                         VkPhysicalDevice             physicalDevice,
                         VkCommandPool                cmdPool,
                         VkQueue                      queue,
                         VkImage                      srcImage,
                         VkExtent2D                   size,
                         const std::filesystem::path& filename,
                         int                          quality          = 100,
                         VkImageLayout                srcLayout        = VK_IMAGE_LAYOUT_GENERAL,
                         bool                         forceOpaqueAlpha = false);

// Copies an RGBA8 linear image into a tightly packed vector (width * height * 4 bytes). Work from this copy,
// not from the mapped memory, which can be uncached on the host and very slow to read repeatedly.
VkResult readbackImageToRgba8(VkDevice device, VkImage dstImage, VkDeviceMemory dstImageMemory, VkExtent2D size, std::vector<uint8_t>& pixels);

// Same for an arbitrary image, through a blocking linear readback. This waits for the device to become idle
// and submits a temporary command buffer on queue.
VkResult readbackImageToRgba8(VkDevice              device,
                              VkPhysicalDevice      physicalDevice,
                              VkCommandPool         cmdPool,
                              VkQueue               queue,
                              VkImage               srcImage,
                              VkExtent2D            size,
                              std::vector<uint8_t>& pixels,
                              VkImageLayout         srcLayout = VK_IMAGE_LAYOUT_GENERAL);

// Encodes an RGBA8 linear image as PNG bytes in memory.
VkResult encodeImageToPng(VkDevice device, VkImage dstImage, VkDeviceMemory dstImageMemory, VkExtent2D size, std::vector<uint8_t>& pngData);

// Encodes an arbitrary image through a blocking linear readback. This waits
// for the device to become idle and submits a temporary command buffer on queue.
VkResult encodeImageToPng(VkDevice              device,
                          VkPhysicalDevice      physicalDevice,
                          VkCommandPool         cmdPool,
                          VkQueue               queue,
                          VkImage               srcImage,
                          VkExtent2D            size,
                          std::vector<uint8_t>& pngData,
                          VkImageLayout         srcLayout = VK_IMAGE_LAYOUT_GENERAL);

}  // namespace nvvk
