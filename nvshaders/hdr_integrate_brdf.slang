/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */


// This shader computes a glossy BRDF map to be used with the Unreal 4 PBR shading model as
// described in
//
// "Real Shading in Unreal Engine 4" by Brian Karis
// http://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf
//


#include "hdr_io.h.slang"
#include "functions.h.slang"

// clang-format off
[[vk::binding(EnvDomeDraw::eHdrImage, 0)]]  RWTexture2D<float4> gOutColor;
// clang-format on


float3 ggxSample(float2 xi, float3 normal, float alpha)
{
  // compute half-vector in spherical coordinates
  float phi       = 2.0F * M_PI * xi.x;
  float cos_theta = sqrt((1.0F - xi.y) / (1.0F + (alpha * alpha - 1.0F) * xi.y));
  // The ratio above can round to just over 1 at a tiny alpha, and sqrt of the negative would be NaN: a NaN half-vector
  // fails the ndotl > 0 test below, so those samples were silently dropped and E fell from 1 to ~0.4 at roughness < 0.01.
  cos_theta       = min(cos_theta, 1.0F);
  float sin_theta = sqrt(max(1.0F - cos_theta * cos_theta, 0.0F));

  return float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

// Smith masking of GGX for one direction (exact, not Schlick's approximation of it).
float smithG1Ggx(float ndotx, float alpha)
{
  const float a2 = alpha * alpha;
  return 2.0F * ndotx / (ndotx + sqrt(a2 + (1.0F - a2) * ndotx * ndotx));
}

// The height-correlated Smith joint masking-shadowing function, G1 G2 / (G1 + G2 - G1 G2), which the glTF 2.0
// specification (Appendix B) prints for the specular BRDF. The table therefore holds the albedo of that BRDF, so a
// renderer that evaluates it can use the table for energy compensation (multiple scattering) as well.
float geometrySmith(float3 normal, float3 view, float3 light, float roughness)
{
  const float alpha = roughness * roughness;
  const float ndotv = max(dot(normal, view), 0.0F);
  const float ndotl = max(dot(normal, light), 0.0F);
  const float g1    = smithG1Ggx(ndotv, alpha);
  const float g2    = smithG1Ggx(ndotl, alpha);

  return (g1 * g2) / max(g1 + g2 - g1 * g2, 1e-6F);
}

float2 integrateBrdf(float ndotv, float roughness)
{
  float3 view;
  view.x = sqrt(1.0F - ndotv * ndotv);  // sin
  view.y = 0.0;
  view.z = ndotv;

  float A = 0.0F;
  float B = 0.0F;

  const float3 normal = float3(0.0F, 0.0F, 1.0F);

  const uint nsamples = 1024u;
  float      alpha    = roughness * roughness;

  for(uint i = 0u; i < nsamples; ++i)
  {
    float2 xi = hammersley2D(i, nsamples);
    float3 h0 = ggxSample(xi, normal, alpha);
    float3 h  = float3(h0.y, -h0.x, h0.z);

    float3 light = normalize(2.0F * dot(view, h) * h - view);

    float ndotl = max(light.z, 0.0F);
    float ndoth = max(h.z, 0.0F);
    float vdoth = max(dot(view, h), 0.0F);

    if(ndotl > 0.0)
    {
      float G     = geometrySmith(normal, view, light, roughness);
      float G_Vis = (G * vdoth) / (ndoth * ndotv);
      float Fc    = pow(1.0 - vdoth, 5.0F);

      A += (1.0 - Fc) * G_Vis;
      B += Fc * G_Vis;
    }
  }
  A /= float(nsamples);
  B /= float(nsamples);
  return float2(A, B);
}

[shader("compute")]
[numthreads(HDR_WORKGROUP_SIZE, HDR_WORKGROUP_SIZE, 1)]
void main(uint3 threadIdx: SV_DispatchThreadID)
{
  const float2 pixel_center = float2(threadIdx.xy) + float2(0.5F);

  float2 imageSize;
  gOutColor.GetDimensions(imageSize.x, imageSize.y);

  const float2 in_uv      = pixel_center / imageSize;
  float2       brdf       = integrateBrdf(in_uv.x, 1.0F - in_uv.y);
  gOutColor[threadIdx.xy] = float4(brdf, 0.0F, 0.0F);
}
