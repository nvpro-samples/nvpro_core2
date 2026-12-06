/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NVVKHL_BSDF_FUNCTIONS_H
#define NVVKHL_BSDF_FUNCTIONS_H 1

/*-------------------------------------------------------------------------------------------------
> Implements bidirectional scattering distribution functions (BSDFs) for
> physically-based rendering systems.

To use this code, include `bsdf_functions.h`. When a ray hits a surface:
* Create a `PbrMaterial` describing the material at that point
* Call `bsdfEvaluate()` to evaluate the scattering from one direction to
  another, or `bsdfSample()` to choose the next ray in the light path.
  See these functions' documentation for more information on their parameters
  and return values.

See the vk_gltf_renderer and vk_mini_samples/gltf_raytrace samples for examples
where these functions are used in a Monte Carlo path tracer.

The returned BSDF values and weights have the cosine term from the rendering
equation included; e.g. the Lambert lobe returns `max(0.0f, cos(N, k1)) / pi`.

Advanced users can use some of the other functions in this file to evaluate
and sample individual lobes, or subsets of lobes.

This file also provides `bsdfEvaluateSimple()` and `bsdfSampleSimple()`, which
implement a simpler and faster, though less fully-featured BSDF model. The
simple model only has diffuse, specular, and metallic lobes, while the full
model includes diffuse, transmission, specular, metal, sheen, and clearcoat
lobes (plus support for most glTF extensions).

Since GLSL doesn't have a distinction between public and private functions,
only functions that are part of the "public API" will have annotations to
appear in README.md.

This file (and files that it depends on) should be a GLSL/C++ polyglot, and
work so long as GLM has been included:

```cpp
#undef GLM_FORCE_XYZW_ONLY
#define GLM_FORCE_SWIZZLE
#include <glm/glm.hpp>
using namespace glm;

#include <nvshaders/bsdf_functions.h>
```

## Technical Notes

NVVK's BSDFs are based on [the glTF 2.0 specification](https://github.com/KhronosGroup/glTF) and
[the NVIDIA MDL SDK's BSDF implementations](https://github.com/NVIDIA/MDL-SDK/blob/203d5140b1dee89de17b26e828c4333571878629/src/mdl/jit/libbsdf/libbsdf.cpp). 

The value of the BSDF for a pair of directions follows the glTF specification (Appendix B and the KHR_materials_*
extensions): the Fresnel terms of the metal and dielectric lobes are Schlick at `V.H` (the half vector of the
light direction), the clearcoat and sheen layer the base as the extensions write it, and the specular lobes use the
GGX distribution with the height-correlated Smith masking-shadowing function (the form Appendix B prints on the
`main` branch of the specification since January 2026; the published 2.0.1 text prints the separable one).

The sampler picks one lobe at random with a probability equal to the lobe's weight, so a weight that depends on the
light direction (the dielectric Fresnel) is applied after the direction is known: the lobe is scaled by the true
value divided by the probability it was picked with (`dielectricLobeCorrection`). The expected value is the
specification's, whatever the selection probability. `bsdfEvaluateAll()` visits every lobe instead.

This can be checked numerically, on the CPU: the sum of the lobes (`bsdfEvaluateAll()`) equals a direct transcription of
the specification, the sampler's albedo equals the integral of the evaluation, and the pdf is the density the sampler
draws from.

Deliberate choices where the specification leaves room:
* The dielectric's diffuse is coupled to its specular reflection so that no light is created (Kulla and Conty, see
  `dielectricBaseCoupling`), when the host provides the GGX table at the light direction (`NVSHADERS_GGX_ALBEDO_LUT`) and
  calls `pbrSetViewAlbedos`: the specification's fresnel_mix, with its Fresnel at the half vector, reflects up to 1.7
  times the light a white dielectric receives at grazing views (Appendix B.3.6.3 says it "breaks energy conservation";
  B.2.4 requires it of a physically accurate simulation). Without them the diffuse keeps the specification's formula.
* Multiple scattering of the GGX lobes (metal, dielectric specular, clearcoat; Turquin's compensation,
  `multiScatterFactor`) is applied when the caller provides the GGX albedos (`pbrSetViewAlbedos`). The specification
  suggests it ("We suggest to incorporate multiple scattering whenever possible", Appendix B, Microfacet Surfaces; a
  note, so informative), so it is optional: a caller that does not call `pbrSetViewAlbedos` gets exactly the
  single-scattering result that Appendix B's formulas give (informative formulas, the specification's reference form).
* `PbrMaterial.occlusion` is not used: the specification says a path tracer SHOULD ignore the occlusion texture
  (on the `main` branch of the specification since October 2026, not in the published 2.0.1 text).
* A dielectric inside a denser medium (`ior1 > ior2`) uses the exact Fresnel equation, because Schlick has no total
  internal reflection and the specification notes it is poor for nested objects.

Probability distribution functions (PDFs) integrate to 1, except for the share where the sampled direction results in
an absorption event.

Most lobes use GGX normal distribution functions (NDFs) and the height-correlated Smith masking-shadowing function,
except for the diffuse lobes (Lambert) and the sheen lobe (the "Charlie" distribution and visibility of
KHR_materials_sheen; it is sampled with a v-cavity density, see `brdf_sheen_eval`).

-------------------------------------------------------------------------------------------------*/

#include "slang_types.h"  // NVSHADERS_INOUT_TYPE

#include "functions.h.slang"           // cosineSampleHemisphere
#include "pbr_ggx_microfacet.h.slang"  // brdfLambertian, ..
#include "bsdf_types.h.slang"
#include "pbr_material_types.h.slang"


#ifdef __cplusplus
#define ARRAY_TYPE(T, N, name) std::array<T, N> name
#elif defined(GLSL)
#define ARRAY_TYPE(T, N, name) T name[N]
#endif

#ifndef ARRAY_TYPE
#define ARRAY_TYPE(T, N, name) T name[N]
#endif


/*-------------------------------------------------------------------------------------------------
# Function `volumeExtinctionCoefficient`
> Returns the volumetric extinction coefficient `sigma_t = -log(c) / d` of the material, per
> KHR_materials_volume / KHR_materials_scatter.

Per spec: when only `KHR_materials_volume` is active, scattering is assumed to be zero
(`sigma_s = 0`), so `sigma_t = sigma_a`. When `KHR_materials_scatter` is also active, the
same formula `-log(c)/d` continues to give the **total** extinction (`sigma_t = sigma_a +
sigma_s`); the scattering portion is recovered as `sigma_s = sigma_t * rho_ss`. Beer's-law
transmittance over a path of length x is therefore `T(x) = exp(-sigma_t * x)` regardless of
whether scattering is enabled.

Caller intent: use this for the extinction in Beer's law, delta tracking, and any per-channel
attenuation. Do NOT add `pbrMat.scatterCoefficient` on top -- it is already included in this
result.
-------------------------------------------------------------------------------------------------*/
float3 volumeExtinctionCoefficient(PbrMaterial mat)
{
  return volumeExtinctionCoefficient(mat.attenuationColor, mat.attenuationDistance);
}

/*-------------------------------------------------------------------------------------------------
# Function `absorptionCoefficient` (deprecated alias)
> DEPRECATED: kept for backward compatibility. The function name is misleading -- it actually
> returns the **extinction** coefficient `sigma_t`, not the absorption coefficient `sigma_a`.
> They coincide only when scattering is disabled (KHR_materials_volume without
> KHR_materials_scatter). New code should call `volumeExtinctionCoefficient` instead.
-------------------------------------------------------------------------------------------------*/
float3 absorptionCoefficient(PbrMaterial mat)
{
  return volumeExtinctionCoefficient(mat);
}

/*-------------------------------------------------------------------------------------------------
# Function `applyIorToRoughness`
> Scales transmission roughness by IOR, per KHR_materials_transmission.

Maps the incoming roughness so that ior=1.0 produces no microfacet refraction and ior=1.5
produces the default amount. Matches the Khronos reference renderer's `functions.glsl`.
-------------------------------------------------------------------------------------------------*/
float applyIorToRoughness(float roughness, float ior)
{
  return roughness * clamp(ior * 2.0F - 2.0F, 0.0F, 1.0F);
}

/*-------------------------------------------------------------------------------------------------
# Function `applyVolumeAttenuation`
> Beer's law over a transmissive segment, per KHR_materials_volume.

`attenuationDistance == 0.0` means infinite attenuation distance (no absorption). Otherwise the
returned radiance is `attenuationColor ^ (distance/attenuationDistance) * radiance`.
-------------------------------------------------------------------------------------------------*/
float3 applyVolumeAttenuation(float3 radiance, float distance, float3 attenuationColor, float attenuationDistance)
{
  if(attenuationDistance == 0.0F)
    return radiance;
  float3 transmittance = pow(attenuationColor, float3(distance / attenuationDistance));
  return transmittance * radiance;
}

/*-------------------------------------------------------------------------------------------------
# Function `henyeyGreenstein`
> Henyey-Greenstein phase function for volumetric scattering.

Parameters:
- cosTheta: cosine of the angle between incident and scattered directions
- g: anisotropy parameter in (-1, 1). g > 0 = forward scatter, g < 0 = back scatter, g = 0 = isotropic
Returns the phase function value (probability density).
Ref: https://www.pbr-book.org/4ed/Volume_Scattering/Phase_Functions#TheHenyeyndashGreensteinPhaseFunction
-------------------------------------------------------------------------------------------------*/
float henyeyGreenstein(float cosTheta, float g)
{
  float g2    = g * g;
  float denom = 1.0 + g2 - 2.0 * g * cosTheta;
  return M_1_PI * 0.25 * (1.0 - g2) / (denom * sqrt(denom));
}

/*-------------------------------------------------------------------------------------------------
# Function `sampleHenyeyGreenstein`
> Samples a direction from the Henyey-Greenstein phase function distribution.

Parameters:
- xi: two random numbers in [0,1]
- g: anisotropy parameter in (-1, 1)
- wi: normalized incident direction (the direction light/ray is traveling)

Returns the sampled scattered direction.
For forward scattering (g > 0), result tends to align with wi (continue forward).
For back scattering (g < 0), result tends to point opposite to wi (bounce back).
Ref: https://www.pbr-book.org/4ed/Volume_Scattering/Phase_Functions#TheHenyeyndashGreensteinPhaseFunction
-------------------------------------------------------------------------------------------------*/
float3 sampleHenyeyGreenstein(float2 xi, float g, float3 wi)
{
  float cosTheta;
  if(abs(g) < 0.001)
  {
    // Isotropic scattering
    cosTheta = 1.0 - 2.0 * xi.x;
  }
  else
  {
    float t  = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi.x);
    cosTheta = (1.0 + g * g - t * t) / (2.0 * g);
  }

  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  float phi      = 2.0 * M_PI * xi.y;

  // Build orthonormal basis around wi (the direction light is traveling)
  // For forward scattering (g > 0), result will be close to wi
  float3 u, v;
  orthonormalBasis(wi, u, v);

  // Convert spherical to Cartesian in the local frame
  return sinTheta * cos(phi) * u + sinTheta * sin(phi) * v + cosTheta * wi;
}

/*-------------------------------------------------------------------------------------------------
# Function `henyeyGreensteinPdf`
> Returns the PDF for sampling a direction using the Henyey-Greenstein phase function.

This is the same as henyeyGreenstein() since sampleHenyeyGreenstein() does perfect sampling and 
henyeyGreenstein() is already normalized.
-------------------------------------------------------------------------------------------------*/
float henyeyGreensteinPdf(float cosTheta, float g)
{
  float pdf = henyeyGreenstein(cosTheta, g);
  // Near |g| = 1, HG approaches a delta distribution;
  // catch numerical edge cases (0, NaN, inf) to avoid division by zero or NaN.
  if(pdf == 0.0f || isnan(pdf) || isinf(pdf))
    pdf = DIRAC;
  return pdf;
}

/*-------------------------------------------------------------------------------------------------
# `LOBE_*` Defines
> Indices for lobe weights returned by `computeLobeWeights()`.
-------------------------------------------------------------------------------------------------*/
#define LOBE_DIFFUSE_REFLECTION 0
#define LOBE_SPECULAR_TRANSMISSION 1
#define LOBE_SPECULAR_REFLECTION 2
#define LOBE_METAL_REFLECTION 3
#define LOBE_SHEEN_REFLECTION 4
#define LOBE_CLEARCOAT_REFLECTION 5
#define LOBE_DIFFUSE_TRANSMISSION 6
#define LOBE_COUNT 7

// KHR_materials_retroreflection (MRM) excludes transmission, clearcoat, and sheen from the
// mirrored-V blend -- only the base metal/dielectric specular lobes participate.
bool isRetroreflectionLobe(int lobe)
{
  return lobe == LOBE_DIFFUSE_REFLECTION || lobe == LOBE_SPECULAR_REFLECTION || lobe == LOBE_METAL_REFLECTION;
}

// V.H of the reflection half vector H = normalize(k1 + k2). For k2 == -k1 there is no half vector: normalize gives
// NaN, and multiplying the zero BSDF of a pair that the lobe already rejected by it would turn it into NaN. 0 there.
float reflectionVdotH(float3 k1, float3 k2)
{
  const float3 h  = k1 + k2;
  const float  hh = dot(h, h);
  return hh > 1e-12F ? dot(k1, h) / sqrt(hh) : 0.0F;
}

// glTF 2.0 Appendix B: the dielectric is fresnel_mix(ior, base = diffuse, layer = specular), with the
// Schlick Fresnel F = f0 + (1 - f0) (1 - |V.H|)^5, evaluated at the half vector H of the light direction.
// With KHR_materials_specular, f0 = min(f0(ior) * specularColor, 1) * specular and f90 = specular
// (the same terms as the Khronos punctual evaluator in pbr_direct_eval.h.slang).
//
// KHR_materials_iridescence replaces it by mix(F, F_iridescent, iridescence), where F_iridescent is the
// thin film's Fresnel at the viewing angle (the angle to the normal, so it does not depend on the light
// direction, unlike F). thin_film_factor is the full reflectance of film and substrate, not a tint.
float3 dielectricFresnel(PbrMaterial mat, float VdotH, float VdotN)
{
  float3 f;
  if(mat.ior1 > mat.ior2)
  {
    // Inside a denser medium (a ray in glass, KHR_materials_volume): Schlick has no total internal
    // reflection and is only good for an ior ratio in [1.2, 2.2], as the glTF specification itself notes
    // for nested objects. The exact Fresnel equation is used here, so glass keeps its bright edges.
    f = float3(mat.specular * ior_fresnel(mat.ior2 / mat.ior1, clamp(abs(VdotH), 0.0F, 1.0F)));
  }
  else
  {
    f = schlickFresnel(khronosDielectricF0(mat) * mat.specular, float3(mat.specular), clamp(abs(VdotH), 0.0F, 1.0F));
  }
  if(mat.iridescence > 0.0F)
  {
    const float3 fi =
        thin_film_factor(mat.iridescenceThickness, mat.iridescenceIor, mat.ior2, mat.ior1, clamp(abs(VdotN), 0.0F, 1.0F));
    f = lerp(f, fi, mat.iridescence);
  }
  return f;
}

// Probability of picking the dielectric specular lobe. It is only a sampling weight: the Fresnel of
// the light direction that was actually sampled is applied afterwards (dielectricLobeCorrection), so
// this one just has to be close to it. The mirror estimate (H == N) keeps the correction small at
// grazing angles, where the real Fresnel is highest.
float dielectricSelectionWeight(PbrMaterial mat, float VdotN)
{
  const float3 f = dielectricFresnel(mat, VdotN, VdotN);
  return (f.x + f.y + f.z) * (1.0F / 3.0F);
}

// The same factor for a lobe of the dielectric's base: (1 - max F(VdotH)) / (1 - p). The base of
// fresnel_mix is mix(diffuse, transmission BTDF, transmission) (KHR_materials_transmission; the diffuse BTDF of
// KHR_materials_diffuse_transmission is in it too), so every base lobe gets it. `VdotH` is the angle F is evaluated at:
// the half vector of the light for the diffuse reflection (dielectricLobeCorrection), the view angle for the lobes
// that transmit (dielectricTransmissionCorrection).
float dielectricBaseCorrection(PbrMaterial mat, float VdotH, float VdotN)
{
  if(mat.specular <= 0.0F)
    return 1.0F;
  const float  p = dielectricSelectionWeight(mat, VdotN);
  const float3 f = dielectricFresnel(mat, VdotH, VdotN);
  return p < 1.0F - 1e-5F ? (1.0F - max(f.x, max(f.y, f.z))) / (1.0F - p) : 1.0F;
}

// Multiple scattering. The single-scattering GGX of Appendix B loses the light that bounces between the
// microfacets more than once, so a rough specular lobe is too dark. The specification suggests to add it back
// "whenever possible" (Appendix B, Microfacet Surfaces: Heitz et al. 2016, or an approximation such as Kulla and
// Conty 2017 or Turquin 2019), and this is done for every GGX lobe (metal, dielectric specular, clearcoat).
// Turquin's compensation scales the lobe by
//     1 + F0 * (1 / E - 1)
// where E is the directional albedo of the single-scattering BRDF with F = 1 at the view direction, read from the GGX
// table by the caller (`pbrSetViewAlbedos`), and F0 the lobe's reflectance at normal incidence. For F0 = 1 the
// compensated lobe reflects exactly all the light (white furnace). A caller that does not provide E (not positive: a
// table value never is 0) gets the single-scattering result of the specification.
float3 multiScatterFactor(float albedoView, float3 f0)
{
  if(albedoView <= 0.0F)
    return float3(1.0F);
  const float e = clamp(albedoView, 0.05F, 1.0F);
  return float3(1.0F) + f0 * (1.0F / e - 1.0F);
}

// ---- Coupling of the dielectric's diffuse to its specular (Kulla and Conty 2017) ----
// The specification's fresnel_mix weights the diffuse base by 1 - F(V.H) and the specular by F(V.H). That sum is not
// 1 for every pair of directions, and the albedo of the dielectric is 1 + F(V.N) - <F(V.H)> at roughness 0: up to 1.7
// for a white dielectric at a grazing view (the specification says so itself, Appendix B.3.6.3). With E(mu) the
// directional albedo of the specular lobe, Fresnel and multiple scattering included, the diffuse of Kulla and Conty
// (Revisiting Physically Based Shading at Imageworks, SIGGRAPH 2017) is
//     f_diffuse = baseColor / pi * (1 - E(V)) (1 - E(L)) / (1 - E_avg),    E_avg = 2 int E(mu) mu dmu
// symmetric in V and L, so reciprocal, and with the albedo exactly 1 - E(V): specular plus diffuse reflect all the light
// of a white dielectric.
//
// E comes from the GGX table's two channels, S = A + B (the albedo with a Fresnel of 1) and W = B (the part that Schlick's
// (1 - V.H)^5 term carries): E = (f0 (S - W) + f90 W) (1 + f0 (1 / S - 1)), the last factor being `multiScatterFactor`.
// E_avg depends on the roughness alone: degree 6 fits of the averages of S and W replace a table, the multiple scattering
// factor taken at the average S (the one approximation, within 1e-3 in the furnace of the BSDF tests).
// The view's half, (1 - E(V)) / (1 - E_avg), is the same for every light of a hit: `pbrSetViewAlbedos` computes it
// once (`PbrMaterial.diffuseViewHalf`). The light's half, 1 - E(L), is one table read per evaluation, and the table is
// the host's: the host shader defines, before including this file,
//     #define NVSHADERS_GGX_ALBEDO_LUT(mu, perceptualRoughness) ggxLut.SampleLevel(float2(mu, 1.0F - perceptualRoughness), 0.0F).rg
// with `ggxLut` declared before the include. Without the hook, or where the table has no Fresnel for the lobe (a thin
// film, the denser side of an interface), the diffuse keeps the specification's fresnel_mix.

// The average over the view, 2 int mu S(mu) dmu and 2 int mu W(mu) dmu, of the two channels of the GGX table (Smith
// height-correlated GGX): a degree 6 polynomial of the perceptual roughness each, within 2.1e-4.
float ggxAverageS(float r)
{
  return 1.0F + r * (-0.00089F + r * (0.01938F + r * (-0.39023F + r * (-2.90581F + r * (4.24539F + r * -1.55876F)))));
}
float ggxAverageW(float r)
{
  return 0.04745F + r * (0.01333F + r * (-0.10274F + r * (-0.74968F + r * (2.25638F + r * (-2.1912F + r * 0.72941F)))));
}

// E of the dielectric's specular lobe, Fresnel and multiple scattering included, from the table values sw = (S, W) and
// the lobe's f0 (its largest channel: E grows with f0) and f90.
float dielectricSpecularAlbedo(float f0, float f90, float2 sw)
{
  return (f0 * (sw.x - sw.y) + f90 * sw.y) * (1.0F + f0 * (1.0F / max(sw.x, 1e-3F) - 1.0F));
}

// The view's half of the coupling, (1 - E(V)) / (1 - E_avg), for the table's (S, W) at the view
float dielectricDiffuseViewHalf(float f0, float f90, float perceptualRoughness, float2 sw)
{
  const float eAvg = dielectricSpecularAlbedo(f0, f90, float2(ggxAverageS(perceptualRoughness), ggxAverageW(perceptualRoughness)));
  return max(1.0F - dielectricSpecularAlbedo(f0, f90, sw), 0.0F) / max(1.0F - eAvg, 1e-4F);
}

// The GGX table's values at the view, for `pbrSetViewAlbedos`: E = A + B and B of the base specular, and the view's half of
// the diffuse coupling. `ab` is the table's (A, B) at (N.V, perceptual roughness). Takes no texture, so the tests call it too.
void pbrSetGgxViewAlbedo(NVSHADERS_INOUT_TYPE(PbrMaterial) mat, float2 ab)
{
  mat.ggxAlbedoView = ab.x + ab.y;
  mat.ggxBView      = ab.y;
#ifdef NVSHADERS_GGX_ALBEDO_LUT
  // Schlick's Fresnel only: a thin film or the denser side of an interface has another one, the table does not know it
  if(mat.specular > 0.0F && mat.iridescence <= 0.0F && mat.ior1 <= mat.ior2)
  {
    const float3 f0 = khronosDielectricF0(mat) * mat.specular;  // specularColor included
    const float  r  = sqrt(0.5F * (mat.roughness.x + mat.roughness.y));
    mat.diffuseViewHalf = dielectricDiffuseViewHalf(max(f0.x, max(f0.y, f0.z)), mat.specular, r, float2(ab.x + ab.y, ab.y));
  }
#endif
}

// The coupling's weight of the base for the light direction k2, divided by the probability 1 - p of having picked the base:
// (1 - E(V)) / (1 - E_avg) (1 - E(L)) / (1 - p). Negative where the diffuse keeps fresnel_mix.
float dielectricBaseCoupling(PbrMaterial mat, float3 k1, float3 k2)
{
#ifdef NVSHADERS_GGX_ALBEDO_LUT
  if(mat.diffuseViewHalf < 0.0F || mat.specular <= 0.0F)
    return -1.0F;
  const float p = dielectricSelectionWeight(mat, clamp(abs(dot(k1, mat.N)), 0.0F, 1.0F));
  if(p >= 1.0F - 1e-5F)
    return 1.0F;
  const float3 f0 = khronosDielectricF0(mat) * mat.specular;
  const float  r  = sqrt(0.5F * (mat.roughness.x + mat.roughness.y));
  const float2 ab = NVSHADERS_GGX_ALBEDO_LUT(clamp(abs(dot(k2, mat.N)), 0.0F, 1.0F), r);
  const float  eL = dielectricSpecularAlbedo(max(f0.x, max(f0.y, f0.z)), mat.specular, float2(ab.x + ab.y, ab.y));
  return mat.diffuseViewHalf * max(1.0F - eL, 0.0F) / (1.0F - p);
#else
  return -1.0F;
#endif
}

// Factor to apply to a sampled or evaluated dielectric lobe so the BSDF uses the Fresnel of the half
// vector of this (k1, k2) pair, as glTF's fresnel_mix does:
//   specular lobe: F(VdotH) / p        diffuse lobe: (1 - max(F(VdotH))) / (1 - p)
// where p = dielectricSelectionWeight(). Picking a lobe with probability p and scaling it by these
// factors gives the expected value  F * specular + (1 - max(F)) * diffuse  for every light direction.
// KHR_materials_specular weights the base by the largest Fresnel component, not by each channel, so a
// colored specular cannot tint the diffuse with the inverse color.
float3 dielectricLobeCorrection(PbrMaterial mat, float3 k1, float3 k2, bool specularLobe)
{
  if(mat.specular <= 0.0F)
    return float3(1.0F);
  const float VdotN = dot(k1, mat.N);
  const float VdotH = reflectionVdotH(k1, k2);
  if(specularLobe)
  {
    const float p = dielectricSelectionWeight(mat, VdotN);
    // The multiple scattering of the specular lobe, with the F0 of the layer (specularColor and specular included)
    return p > 1e-5F ? dielectricFresnel(mat, VdotH, VdotN) / p
                           * multiScatterFactor(mat.ggxAlbedoView, khronosDielectricF0(mat) * mat.specular) :
                       float3(1.0F);
  }
  // (not inside a denser medium, where the exact Fresnel equation is used, nor with a thin film: Schlick's model only)
  const float coupling = dielectricBaseCoupling(mat, k1, k2);
  if(coupling >= 0.0F)
    return float3(coupling);
  return float3(dielectricBaseCorrection(mat, VdotH, VdotN));
}

// The base lobes that transmit light: the diffuse BTDF of KHR_materials_diffuse_transmission ("the specular reflection
// BSDF and Fresnel weighting are not affected") and the specular BTDF of KHR_materials_transmission. Both are in the
// base of the dielectric's fresnel_mix, so they carry the base weight 1 - max F.
// The specification does not say which angle F takes for a lobe that goes through the surface (the specular layer is
// a reflection, it has no half vector there), and the reflection Fresnel of a light behind the surface approaches 1,
// which would erase the transmission. The glTF Sample Renderer weights both transmission lobes with 1 - F at the view
// angle (pbr.frag, `transmittance`), and so does this. The weight does not depend on the light direction:
// (1 - max F(V.N)) / (1 - p), which is exactly 1 for a white specular color without iridescence, where p is F(V.N).
// The base weight stays the scalar 1 - max F of KHR_materials_specular (the Sample Renderer takes 1 - F per channel);
// the two agree unless the specular color or the iridescence makes F differ between the channels.
float dielectricTransmissionCorrection(PbrMaterial mat, float VdotN)
{
  return dielectricBaseCorrection(mat, VdotN, VdotN);
}

// glTF 2.0 Appendix B conductor_fresnel: the metal BRDF is tinted by Schlick's Fresnel with
// f0 = baseColor, at the half vector.
//
// KHR_materials_iridescence: mix(conductor_fresnel, iridescent_fresnel, iridescence). The thin film is
// evaluated at the viewing angle, over a substrate whose ior comes from f0 (ior = (1 + sqrt(f0)) /
// (1 - sqrt(f0)), per channel), as the extension describes.
float3 metalLobeTint(PbrMaterial mat, float3 k1, float3 k2)
{
  float3 f = schlickFresnel(mat.baseColor, float3(1.0F), clamp(reflectionVdotH(k1, k2), 0.0F, 1.0F));
  if(mat.iridescence > 0.0F)
  {
    const float  cosV  = clamp(abs(dot(k1, mat.N)), 0.0F, 1.0F);
    const float3 sqrtF = sqrt(clamp(mat.baseColor, float3(0.0F), float3(0.9999F)));
    const float3 ior   = (float3(1.0F) + sqrtF) / (float3(1.0F) - sqrtF);
    const float3 fi = float3(thin_film_factor(mat.iridescenceThickness, mat.iridescenceIor, ior.x, mat.ior1, cosV).x,
                             thin_film_factor(mat.iridescenceThickness, mat.iridescenceIor, ior.y, mat.ior1, cosV).y,
                             thin_film_factor(mat.iridescenceThickness, mat.iridescenceIor, ior.z, mat.ior1, cosV).z);
    f               = lerp(f, fi, mat.iridescence);
  }
  return f * multiScatterFactor(mat.ggxAlbedoView, mat.baseColor);
}

// KHR_materials_sheen layers the sheen over the base with the albedo-scaling technique of Conty and Kulla:
//   sheen_material = sheenColor * sheen_brdf + material * (1 - max3(sheenColor) * E(V.N))
// (the extension allows the V.N-only form). E is the directional albedo of the Charlie sheen: the caller
// reads it from the baked LUT (`albedoSheenScalingLUT`) into `mat.sheenAlbedoView`. A caller without the LUT
// leaves it not positive (like the GGX albedos, so a zeroed field is "not provided" too) and gets a fit of that
// LUT, good to a few percent.
float sheenAlbedo(PbrMaterial mat, float VdotN)
{
  if(mat.sheenAlbedoView > 0.0F)
    return mat.sheenAlbedoView;
  const float r = max(mat.sheenRoughness, 0.05F);
  return min(0.9F * exp(-1.7F * clamp(abs(VdotN), 0.0F, 1.0F) / pow(r, 0.8F)), 1.0F);
}

// Probability of picking the sheen lobe. It equals the share of the energy the sheen takes, so the base
// lobes (picked with the rest) already carry the albedo scaling: they need no correction. The sheen lobe
// is divided by this probability instead.
float sheenSelectionWeight(PbrMaterial mat, float VdotN)
{
  const float m = max(mat.sheenColor.x, max(mat.sheenColor.y, mat.sheenColor.z));
  return clamp(m * sheenAlbedo(mat, VdotN), 0.0F, 0.999F);
}

#ifdef __SLANG__
/*-------------------------------------------------------------------------------------------------
# Function `pbrSetViewAlbedos`
> Fills the directional albedos E(V) the BSDF takes from tables (the GGX table and the sheen table), for the
> viewing direction `V` (pointing away from the surface). Nothing in nvshaders calls it: the host shader does, once
> per hit, before `bsdfEvaluate*` / `bsdfSample`.

- `mat.ggxAlbedoView`, `mat.ggxAlbedoCoatView`: E of the GGX BRDF with F = 1, from the split-sum table baked with
  `hdr_integrate_brdf.slang` (A + B), for the multiple scattering of the metal and dielectric specular lobes (base
  roughness, view angle to the shading normal) and of the clearcoat (its roughness, view angle to the clearcoat normal).
  Each is only read when the matching lobe exists.
- `mat.sheenAlbedoView`: E of the Charlie sheen, from the table baked with `hdr_charlie_brdf_lut.slang`
  (see `albedoSheenScalingLUT`), for the albedo scaling of KHR_materials_sheen. Only read when the
  material has a sheen color.

Without this call the fields keep their "not provided" value (not positive): single scattering only, and a
fit of the sheen table.
-------------------------------------------------------------------------------------------------*/
void pbrSetViewAlbedos(NVSHADERS_INOUT_TYPE(PbrMaterial) mat, float3 V, Sampler2D ggxLut, Sampler2D sheenLut)
{
  const float VdotN = clamp(abs(dot(V, mat.N)), 0.0F, 1.0F);
  // E = A + B of the table at (N.V, perceptual roughness); mat.roughness is alpha
  if(mat.metallic > 0.0F || mat.specular > 0.0F)
  {
    const float  perceptualRoughness = sqrt(0.5F * (mat.roughness.x + mat.roughness.y));
    const float2 uv                  = clamp(float2(VdotN, 1.0F - perceptualRoughness), float2(0.0F), float2(1.0F));
    const float2 ab                  = ggxLut.SampleLevel(uv, 0.0F).rg;
    pbrSetGgxViewAlbedo(mat, ab);
  }
  if(mat.clearcoat > 0.0F)
  {
    const float2 uv = clamp(float2(abs(dot(V, mat.Nc)), 1.0F - mat.clearcoatRoughness), float2(0.0F), float2(1.0F));
    const float2 ab = ggxLut.SampleLevel(uv, 0.0F).rg;
    mat.ggxAlbedoCoatView = ab.x + ab.y;
  }
  if(any(mat.sheenColor > float3(0.0F)))
  {
    mat.sheenAlbedoView = albedoSheenScalingLUT(sheenLut, VdotN, mat.sheenRoughness);
  }
}
#endif

/*-------------------------------------------------------------------------------------------------
# Function `computeLobeWeights`
>Calculates the weights of the individual lobes inside the standard PBR material.

Returns an array which can be indexed using the `LOBE_*` defines. This can be
used to perform your own lobe sampling.

`tint` is the base color the base lobes use; it is returned unchanged (the iridescent Fresnel is
applied with the dielectric correction, see dielectricLobeCorrection). Pass a temporary:
```glsl
float3 tint = mat.baseColor;
float[LOBE_COUNT] weights = computeLobeWeights(mat, dot(k1, mat.N), dot(k1, mat.Nc), tint);
```
-------------------------------------------------------------------------------------------------*/
ARRAY_TYPE(float, LOBE_COUNT, )
computeLobeWeights(PbrMaterial mat, float VdotN, float VdotNc, NVSHADERS_INOUT_TYPE(float3) tint)
{
  // KHR_materials_clearcoat: coated = mix(material, clearcoat_brdf, clearcoat * clearcoat_fresnel), with
  // clearcoat_fresnel = 0.04 + (1 - 0.04) * (1 - |V.Nc|)^5. The coat's ior is fixed to 1.5 (f0 = 0.04) and
  // does not depend on the base layer, and the angle is the exact one between the view and the coat
  // normal: no per-direction term, no roughness estimate.
  float frCoat = 0.0F;
  if(mat.clearcoat > 0.0f)
  {
    frCoat = mat.clearcoat * schlickFresnel(0.04F, 1.0F, clamp(abs(VdotNc), 0.0F, 1.0F));
  }

  // This Fresnel value defines the weighting between dielectric specular reflection and
  // the base dielectric BSDFs (diffuse reflection and specular transmission).
  float frDielectric = 0;
  if(mat.specular > 0)
  {
    frDielectric = dielectricSelectionWeight(mat, VdotN);
  }

  float sheen = 0.0f;
  if((mat.sheenColor.r != 0.0F || mat.sheenColor.g != 0.0F || mat.sheenColor.b != 0.0F))
  {
    sheen = sheenSelectionWeight(mat, VdotN);
  }

  /*
  Our model consists of 6 layers. Each layer handles a fraction
  of light that didn't hit any layers above it:

    - Clearcoat       : clearcoat * schlickFresnel(0.04, 1, |V.Nc|)   (the coat's ior is fixed to 1.5)
    - Sheen           : max3(sheenColor) * E(V.N)
    - Metal           : metallic
    - Specular        : specular * F(ior, V.N)   (a selection weight: the Fresnel of each direction is applied
                        afterwards, see dielectricLobeCorrection)
    - Transmission    : transmission }
    - Diffuse         : 1.0          } These two are technically parallel layers
  */

  ARRAY_TYPE(float, LOBE_COUNT, weightLobe);
  weightLobe[LOBE_CLEARCOAT_REFLECTION]  = 0;
  weightLobe[LOBE_SHEEN_REFLECTION]      = 0;
  weightLobe[LOBE_METAL_REFLECTION]      = 0;
  weightLobe[LOBE_SPECULAR_REFLECTION]   = 0;
  weightLobe[LOBE_SPECULAR_TRANSMISSION] = 0;
  weightLobe[LOBE_DIFFUSE_TRANSMISSION]  = 0;
  weightLobe[LOBE_DIFFUSE_REFLECTION]    = 0;

  float weightBase = 1.0F;

  weightLobe[LOBE_CLEARCOAT_REFLECTION] = frCoat;  // BRDF clearcoat reflection (GGX-Smith)
  weightBase *= 1.0f - frCoat;

  weightLobe[LOBE_SHEEN_REFLECTION] = weightBase * sheen;  // BRDF sheen reflection (Charlie)
  weightBase *= 1.0f - sheen;

  weightLobe[LOBE_METAL_REFLECTION] = weightBase * mat.metallic;  // BRDF metal (GGX-Smith)
  weightBase *= 1.0f - mat.metallic;

  weightLobe[LOBE_SPECULAR_REFLECTION] = weightBase * frDielectric;  // BRDF dielectric specular reflection (GGX-Smith)
  weightBase *= 1.0f - frDielectric;

  weightLobe[LOBE_SPECULAR_TRANSMISSION] = weightBase * mat.transmission;  // BTDF dielectric specular transmission (GGX-Smith)

  float remainingWeight                 = weightBase * (1.0f - mat.transmission);
  weightLobe[LOBE_DIFFUSE_TRANSMISSION] = remainingWeight * mat.diffuseTransmissionFactor;
  weightLobe[LOBE_DIFFUSE_REFLECTION]   = remainingWeight * (1.0f - mat.diffuseTransmissionFactor);

  return weightLobe;
}

// Same, for a caller that has only V.N: the clearcoat normal is taken to be the shading normal.
ARRAY_TYPE(float, LOBE_COUNT, ) computeLobeWeights(PbrMaterial mat, float VdotN, NVSHADERS_INOUT_TYPE(float3) tint)
{
  return computeLobeWeights(mat, VdotN, VdotN, tint);
}

/*-------------------------------------------------------------------------------------------------
# Function `findLobe`
> Calculates the weights of the individual lobes inside the standard PBR material
> and randomly selects one.
-------------------------------------------------------------------------------------------------*/
int findLobe(PbrMaterial mat, float VdotN, float VdotNc, float rndVal, NVSHADERS_INOUT_TYPE(float3) tint)
{
  ARRAY_TYPE(float, LOBE_COUNT, weightLobe) = computeLobeWeights(mat, VdotN, VdotNc, tint);

  int   lobe   = LOBE_COUNT;
  float weight = 0.0f;
  // Stops when lobe reaches 0! No need to look at weightLobe[0] since we know
  // light will always scatter on one lobe.
  while(--lobe > 0)
  {
    weight += weightLobe[lobe];
    if(rndVal < weight)
    {
      break;  // Sample and evaluate this lobe!
    }
  }

  return lobe;
}

// Same, for a caller that has only V.N (the clearcoat normal is taken to be the shading normal).
int findLobe(PbrMaterial mat, float VdotN, float rndVal, NVSHADERS_INOUT_TYPE(float3) tint)
{
  return findLobe(mat, VdotN, VdotN, rndVal, tint);
}

// The shading frame of the clearcoat: its normal is `mat.Nc`, and the tangent and bitangent are the base ones
// made orthogonal to it. The GGX code reads the half vector in the (T, B, N) frame, so with a clearcoat normal
// texture (Nc != N) a frame that is not orthonormal around Nc gives a wrong D and G (and a pdf that does not
// integrate to 1). Evaluation and sampling both use this one function.
void useClearcoatFrame(inout PbrMaterial mat)
{
  mat.N         = mat.Nc;
  float3      t = mat.T - mat.N * dot(mat.T, mat.N);
  const float l = length(t);
  if(l < 1e-4F)
  {
    orthonormalBasis(mat.N, mat.T, mat.B);  // the tangent is (nearly) along Nc: any frame will do, the lobe is isotropic
    return;
  }
  mat.T = t / l;
  mat.B = cross(mat.N, mat.T);
}

// Evaluates a diffuse lobe.
void brdf_diffuse_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, float3 tint)
{
  // If the incoming light direction is on the backside, there is nothing to evaluate for a BRDF.
  // Note that the state normals have been flipped to the ray side by the caller.
  // Include edge-on (== 0.0f) as "no light" case.
  const float nk2 = dot(data.k2, mat.N);
  if(nk2 <= 0.0f)  // if (backside)
  {
    return;  // absorb
  }
  data.pdf = nk2 * M_1_PI;

  // For a white Lambert material, the bxdf components match the evaluation pdf. (See MDL_renderer.)
  data.bsdf_diffuse = tint * data.pdf;
}

void brdf_diffuse_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  brdf_diffuse_eval(data, mat, mat.baseColor);
}

// Samples a diffuse lobe.
void brdf_diffuse_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat, float3 tint)
{
  data.k2  = cosineSampleHemisphere(data.xi.x, data.xi.y);
  data.k2  = mat.T * data.k2.x + mat.B * data.k2.y + mat.N * data.k2.z;
  data.k2  = normalize(data.k2);
  data.pdf = dot(data.k2, mat.N) * M_1_PI;

  data.bsdf_over_pdf = tint;  // bsdf * dot(wi, normal) / pdf;
  data.event_type    = BSDF_EVENT_DIFFUSE_REFLECTION;
}

void brdf_diffuse_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat)
{
  brdf_diffuse_sample(data, mat, mat.baseColor);
}

// Evaluates the diffuse-transmission lobe (Lambertian BTDF).
// Per KHR_materials_diffuse_transmission, the BTDF color is `tint` (the caller passes
// `mat.diffuseTransmissionColorFactor`). Independent of the surface's `baseColor` -- baseColor
// only affects the diffuse REFLECTION lobe. Symmetric with `brdf_diffuse_eval`.
void brdf_diffuse_transmission_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, float3 tint)
{
  // If the incoming light direction is on the same side as the surface normal,
  // there is no diffuse transmission to evaluate. Absorb light in this case.
  float nk2 = dot(data.k2, mat.N);
  if(-nk2 <= 0.0f)
  {
    return;  // absorb
  }

  data.pdf = max(0.0f, -nk2 * M_1_PI);

  // For a white Lambert material, the bxdf components match the evaluation pdf. (See MDL_renderer.)
  data.bsdf_diffuse = tint * data.pdf;
}

// Samples the diffuse-transmission lobe.
// Per KHR_materials_diffuse_transmission, the BTDF color is `tint` (the caller passes
// `mat.diffuseTransmissionColorFactor`). Independent of the surface's `baseColor`. Symmetric with
// `brdf_diffuse_sample`.
void brdf_diffuse_transmission_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat, float3 tint)
{
  // Sample a direction on the opposite hemisphere (relative to -mat.N).
  float3 sampledDir = cosineSampleHemisphere(data.xi.x, data.xi.y);
  data.k2           = mat.T * sampledDir.x + mat.B * sampledDir.y - mat.N * sampledDir.z;  // Flip the normal
  data.k2           = normalize(data.k2);

  // Compute the PDF for this direction.
  data.pdf = dot(data.k2, -mat.N) * M_1_PI;

  // Lambertian BTDF / cosine-PDF; cancels to just `tint` (= diffuseTransmissionColorFactor).
  data.bsdf_over_pdf = tint;
  data.event_type    = BSDF_EVENT_DIFFUSE_TRANSMISSION;
}


// Evaluates a reflective lobe with a GGX NDF and a height-correlated Smith
// scattering-masking function.
void brdf_ggx_smith_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  const float nk1 = abs(dot(data.k1, mat.N));
  const float nk2 = dot(data.k2, mat.N);

  // compute_half_vector() for scatter_reflect.
  const float3 h = normalize(data.k1 + data.k2);

  // Invalid for reflection / refraction?
  const float nh  = dot(mat.N, h);
  const float k1h = dot(data.k1, h);
  const float k2h = dot(data.k2, h);

  // A BRDF reflects: a light below the surface (nk2 <= 0) receives nothing from it. With the abs() of the
  // MDL original, a light on the far side of a thin or diffuse-transmissive surface lit the specular lobes.
  // nk1 and nh must not be 0.0f or state.pdf == NaN.
  if(nk1 <= 0.0f || nk2 <= 0.0f || nh <= 0.0f || k1h < 0.0f || k2h < 0.0f)
  {
    data.pdf         = 0.0f;
    data.bsdf_glossy = float3(0.0f);
    return;
  }

  // Compute BSDF and pdf.
  const float3 h0 = float3(dot(mat.T, h), dot(mat.B, h), nh);

  data.pdf = hvd_ggx_eval(1.0f / mat.roughness, h0);
  float G1;

  float G12;
  G12 = ggx_smith_shadow_mask(G1, float3(dot(mat.T, data.k1), dot(mat.B, data.k1), nk1),
                              float3(dot(mat.T, data.k2), dot(mat.B, data.k2), nk2), mat.roughness);

  data.pdf *= 0.25f / (nk1 * nh);

  float3 bsdf = float3(G12 * data.pdf);

  data.pdf *= G1;

  // eval output: (glossy part of the) bsdf * dot(k2, normal). The Fresnel of the lobe is the caller's.
  data.bsdf_glossy = bsdf;
}

// Samples a reflective lobe with a GGX NDF and a height-correlated Smith
// scattering-masking function.
void brdf_ggx_smith_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat)
{
  // When the sampling returns eventType = BSDF_EVENT_ABSORB, the path ends inside the ray generation program.
  // Make sure the returned values are valid numbers when manipulating the PRD.
  data.bsdf_over_pdf = float3(0.0f);
  data.pdf           = 0.0f;

  // Transform to local coordinate system
  const float nk1 = dot(data.k1, mat.N);
  if(nk1 <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }
  const float3 k10 = float3(dot(data.k1, mat.T), dot(data.k1, mat.B), nk1);

  // Sample half-vector, microfacet normal.
  const float3 h0 = hvd_ggx_sample_vndf(k10, mat.roughness, data.xi.xy);
  if(h0.z == 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // Transform to world
  const float3 h  = h0.x * mat.T + h0.y * mat.B + h0.z * mat.N;
  const float  kh = dot(data.k1, h);

  if(kh <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // BRDF: reflect
  data.k2 = (2.0f * kh) * h - data.k1;

  // Check if the resulting direction is on the correct side of the shading normal
  const float nk2 = dot(data.k2, mat.N);

  if(nk2 <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  const float k2h = abs(dot(data.k2, h));

  float G1;

  float G12 = ggx_smith_shadow_mask(G1, k10, float3(dot(data.k2, mat.T), dot(data.k2, mat.B), nk2), mat.roughness);

  if(G12 <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  data.bsdf_over_pdf = float3(G12 / G1);  // joint masking-shadowing over the visible-normal pdf's G1
  data.event_type    = BSDF_EVENT_GLOSSY_REFLECTION;

  // Compute pdf
  data.pdf = hvd_ggx_eval(1.0f / mat.roughness, h0) * G1;
  data.pdf *= 0.25f / (nk1 * h0.z);
}

/*
 * In rare cases (mainly dispersion), we need to get an additional random
 * number. This function takes a random number and applies the hash function
 * from pcg_output_rxs_m_xs_32_32 to it.
 * Its quality hasn't been tested and it's not very principled, but it's better
 * than using a random number that's correlated with material sampling.
*/
float rerandomize(float v)
{
  uint word = asuint(v);
  word      = ((word >> ((word >> 28) + 4)) ^ word) * 277803737U;
  word      = (word >> 22) ^ word;
  return float(word) / asfloat(0x4f800000U);
}

/*-------------------------------------------------------------------------------------------------
# Function `computeDispersedIOR`
> Calculates the IOR at a given wavelength (in nanometers) given the base IOR
> and glTF dispersion factor.

See https://github.com/KhronosGroup/glTF/tree/0251c5c0cce8daec69bd54f29f891e3d0cdb52c8/extensions/2.0/Khronos/KHR_materials_dispersion.
-------------------------------------------------------------------------------------------------*/
float computeDispersedIOR(float base_ior, float dispersion, float wavelength_nm)
{
  // Since the glTF extension stores 20 / V_d
  float abbeNumber = 20.0F / dispersion;
  // Last equation of https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_dispersion
  return max(base_ior + (base_ior - 1.0F) * (523655.0F / (wavelength_nm * wavelength_nm) - 1.5168F) / abbeNumber, 1.0F);
}

/*-------------------------------------------------------------------------------------------------
# Function `wavelengthToRGB`
> Given a wavelength of light, returns an approximation to the linear RGB
> color of a D65 illuminant (sRGB whitepoint) sampled at a wavelength of `x`
> nanometers, using the CIE 2015 2-degree Standard Observer Color Matching Functions.

This is normalized so that
`sum(wavelengthToRGB(i), {i, WAVELENGTH_MIN, WAVELENGTH_MAX}) == float3(1.)`,
which means that the values it returns are usually low. You'll need to multiply
by an appropriate normalization factor if you're randomly sampling it.

The colors here are clamped to only positive sRGB values, in case renderers
have problems with colors with negative sRGB components (i.e. are valid
colors but are out-of-gamut).
-------------------------------------------------------------------------------------------------*/
#define WAVELENGTH_MIN 399.43862850585765F
#define WAVELENGTH_MAX 668.6617899434457F
float3 wavelengthToRGB(float x)
{
  // This uses a piecewise-linear approximation generated using the CIE 2015
  // 2-degree standard observer times the D65 illuminant, minimizing the L2
  // norm, then normalized to have an integral of 1.
  float3 rgb = float3(0.);
  if(399.43862850585765 < x)
  {
    if(x < 435.3450352446586)
      rgb.r = 2.6268757476158464e-05 * x + -0.010492756458829732;
    else if(x < 452.7741480943567)
      rgb.r = -5.383671438883332e-05 * x + 0.024380763013525125;
    else if(x < 550.5919453498173)
      rgb.r = 1.2536207000814165e-07 * x + -5.187018452935683e-05;
    else if(x < 600.8694441891222)
      rgb.r = 0.00032842519537482 * x + -0.18081111406184644;
    else if(x < 668.6617899434457)
      rgb.r = -0.0002438262071743009 * x + 0.16303726812428945;
  }
  if(467.41924217251835 < x)
  {
    if(x < 532.3927928594046)
      rgb.g = 0.00020126149345609334 * x + -0.0940734947497564;
    else if(x < 552.5312202450474)
      rgb.g = -4.3718474429905034e-05 * x + 0.03635207454767751;
    else if(x < 605.5304635656746)
      rgb.g = -0.00023012125757884968 * x + 0.13934543177803685;
  }
  if(400.68666327204835 < x)
  {
    if(x < 447.59688835108466)
      rgb.b = 0.00042519082480799777 * x + -0.1703682928462067;
    else if(x < 501.2110070697423)
      rgb.b = -0.00037202508909921054 * x + 0.18646306956262593;
  }
  return rgb;
}
/*-------------------------------------------------------------------------------------------------
# Function `sampleWavelength`
> A wavelength in nm, uniform in [WAVELENGTH_MIN, WAVELENGTH_MAX], from `xi` in [0,1].

`wavelengthWeight` is the matching Monte Carlo weight: the RGB the wavelength contributes divided by
the sampling density 1 / (WAVELENGTH_MAX - WAVELENGTH_MIN).
-------------------------------------------------------------------------------------------------*/
float sampleWavelength(float xi)
{
  return lerp(WAVELENGTH_MIN, WAVELENGTH_MAX, xi);
}

float3 wavelengthWeight(float wavelength)
{
  return (WAVELENGTH_MAX - WAVELENGTH_MIN) * wavelengthToRGB(wavelength);
}

/*-------------------------------------------------------------------------------------------------
# Function `applyDispersion`
> Disperses both indices of `ior = (current medium, other side)` for the transmission lobe.

The transmissive material has one index at every wavelength, on both of its boundaries; air (1.0) stays 1.0. Dispersing
only one side would refract an entering ray with the base index and a leaving one with the dispersed index.

A path that already carries a wavelength (`mat.wavelength > 0`, chosen by the path tracer when it first
refracted into the transmissive material, which also multiplied its throughput by `wavelengthWeight`) uses it and leaves
`tint` alone. Without one (photon tracers, one-shot callers), a wavelength is sampled from `xi` for this call
and its weight goes into `tint`.
-------------------------------------------------------------------------------------------------*/
void applyDispersion(PbrMaterial mat, float xi, inout float2 ior, inout float3 tint)
{
  if(mat.dispersion <= 0.0F)
    return;

  float wavelength = mat.wavelength;
  if(wavelength <= 0.0F)
  {
    wavelength = sampleWavelength(rerandomize(xi));
    tint *= wavelengthWeight(wavelength);
  }
  ior = float2(computeDispersedIOR(ior.x, mat.dispersion, wavelength), computeDispersedIOR(ior.y, mat.dispersion, wavelength));
}

// Evaluates the transmission lobe.
void btdf_ggx_smith_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, float3 tint)
{
  bool isThinWalled = (mat.thickness == 0.0F);

  float2 ior = float2(mat.ior1, mat.ior2);
  applyDispersion(mat, data.xi.z, ior, tint);

  const float nk1 = abs(dot(data.k1, mat.N));
  float       nk2 = dot(data.k2, mat.N);

  // BRDF or BTDF eval?
  // If the incoming light direction is on the backface.
  // Do NOT include edge-on (== 0.0f) as backside here to take the reflection path.
  const bool backside = (nk2 < 0.0f);
  nk2                 = abs(nk2);

  const float3 h = compute_half_vector(data.k1, data.k2, mat.N, ior, nk2, backside, isThinWalled);

  // Invalid for reflection / refraction?
  const float nh  = dot(mat.N, h);
  const float k1h = dot(data.k1, h);
  // A thin-walled transmission does not refract: h is the half vector of the reflection with the light mirrored to the
  // front, so the light's cosine with it is k1h. The back-side k2 itself can have a negative one for directions the
  // sampler produces.
  const float k2h = (isThinWalled && backside) ? k1h : dot(data.k2, h) * (backside ? -1.0f : 1.0f);

  // nk1 and nh must not be 0.0f or state.pdf == NaN.
  if(nk1 <= 0.0f || nh <= 0.0f || k1h < 0.0f || k2h < 0.0f)
  {
    data.pdf         = 0.0f;  // absorb
    data.bsdf_glossy = float3(0.0f);
    return;
  }

  float fr;

  if(!backside)
  {
    // For scatter_transmit: Only allow TIR with BRDF eval.
    if(!isTIR(ior, k1h))
    {
      data.pdf         = 0.0f;  // absorb
      data.bsdf_glossy = float3(0.0f);
      return;
    }
    else
    {
      fr = 1.0f;
    }
  }
  else
  {
    fr = 0.0f;
  }

  // Compute BSDF and pdf
  const float3 h0 = float3(dot(mat.T, h), dot(mat.B, h), nh);
  data.pdf        = hvd_ggx_eval(1.0f / mat.roughness, h0);

  float G1;
  float G12 = ggx_smith_shadow_mask(G1, float3(dot(mat.T, data.k1), dot(mat.B, data.k1), nk1),
                                    float3(dot(mat.T, data.k2), dot(mat.B, data.k2), nk2), mat.roughness);

  if(!isThinWalled && backside)  // Refraction?
  {
    // Refraction pdf and BTDF. The visible normal h refracts k1 into k2, and the density of k2 carries the Jacobian of
    // that map, |dh/dk2| = ior.y^2 (k2.h) / (ior.x (k1.h) - ior.y (k2.h))^2 (Walter et al. 2007, eq. 17). ior.y is the
    // index of the side k2 is on: without its square the pdf is that much too small when k2 is in the denser medium,
    // and the BTDF with it. The sampler's bsdf_over_pdf is the ratio and does not show it.
    const float tmp = k1h * ior.x - k2h * ior.y;

    data.pdf *= ior.y * ior.y * k1h * k2h / (nk1 * nh * tmp * tmp);
  }
  else
  {
    // Reflection pdf and BRDF (and pseudo-BTDF for thin-walled)
    data.pdf *= 0.25f / (nk1 * nh);
  }

  const float prob = (backside) ? 1.0f - fr : fr;

  const float3 bsdf = float3(prob * G12 * data.pdf);

  data.pdf *= prob * G1;

  // eval output: (glossy part of the) bsdf * dot(k2, normal)
  // The transmission BTDF is in the base of fresnel_mix, weighted with 1 - max F at the view angle
  // (dielectricTransmissionCorrection); a total internal reflection (not backside) is not in the base.
  data.bsdf_glossy = bsdf * tint * (backside ? dielectricTransmissionCorrection(mat, nk1) : 1.0F);
}


// Samples the transmission lobe.
void btdf_ggx_smith_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat, float3 tint)
{
  bool isThinWalled = (mat.thickness == 0.0F);

  // When the sampling returns eventType = BSDF_EVENT_ABSORB, the path ends inside the ray generation program.
  // Make sure the returned values are valid numbers when manipulating the PRD.
  data.bsdf_over_pdf = float3(0.0f);
  data.pdf           = 0.0f;

  float2 ior = float2(mat.ior1, mat.ior2);
  applyDispersion(mat, data.xi.z, ior, tint);

  const float nk1 = abs(dot(data.k1, mat.N));

  const float3 k10 = float3(dot(data.k1, mat.T), dot(data.k1, mat.B), nk1);

  // Sample half-vector, microfacet normal.
  const float3 h0 = hvd_ggx_sample_vndf(k10, mat.roughness, data.xi.xy);

  if(abs(h0.z) == 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // Transform to world
  const float3 h = h0.x * mat.T + h0.y * mat.B + h0.z * mat.N;

  const float kh = dot(data.k1, h);

  if(kh <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // Case scatter_transmit
  bool tir = false;
  if(isThinWalled)  // No refraction!
  {
    // pseudo-BTDF: flip a reflected reflection direction to the back side
    data.k2 = (2.0f * kh) * h - data.k1;
    data.k2 = normalize(data.k2 - 2.0f * mat.N * dot(data.k2, mat.N));
  }
  else
  {
    // BTDF: refract
    data.k2 = refract(data.k1, h, ior.x / ior.y, kh, tir);
  }

  data.bsdf_over_pdf = float3(1.0f);  // Was: (float3(1.0f) - fr) / prob; // PERF Always white with the original setup.
  data.event_type    = (tir) ? BSDF_EVENT_GLOSSY_REFLECTION : BSDF_EVENT_GLOSSY_TRANSMISSION;

  // Check if the resulting direction is on the correct side of the shading normal
  const float nk2 = dot(data.k2, mat.N) * (tir ? 1.0f : -1.0f);

  if(nk2 <= 0.0f || isnan(data.k2.x))
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }


  const float k2h = abs(dot(data.k2, h));

  float G1;
  float G12 = ggx_smith_shadow_mask(G1, k10, float3(dot(data.k2, mat.T), dot(data.k2, mat.B), nk2), mat.roughness);

  if(G12 <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  data.bsdf_over_pdf *= G12 / G1;  // joint masking-shadowing over the visible-normal pdf's G1

  // Compute pdf
  data.pdf = hvd_ggx_eval(1.0f / mat.roughness, h0) * G1;  // * prob;


  if(!isThinWalled && (data.event_type == BSDF_EVENT_GLOSSY_TRANSMISSION))  // if (refraction)
  {
    // tmp is negative when k2 is in the denser medium (entering glass): only its square enters the Jacobian.
    const float tmp = kh * ior.x - k2h * ior.y;
    if(tmp != 0.0f)
    {
      data.pdf *= ior.y * ior.y * kh * k2h / (nk1 * h0.z * tmp * tmp);  // the Jacobian of btdf_ggx_smith_eval
    }
  }
  else
  {
    data.pdf *= 0.25f / (nk1 * h0.z);
  }

  // Transmission is in the base of fresnel_mix (see btdf_ggx_smith_eval); a reflection by total internal reflection is not.
  data.bsdf_over_pdf *= tint * (tir ? 1.0F : dielectricTransmissionCorrection(mat, nk1));
}


// Sheen sampling density. brdf_sheen_sample draws h from D_Charlie(h) * n.h (hvd_sheen_sample), then mirrors its x
// and y with probability kh_f / (kh + kh_f) (`flip`), where kh = k1.h and kh_f = k1.h' of the mirrored h'
// (= 2 n.h n.k1 - kh, if positive). The density of the result per solid angle of h is D n.h * 2 kh / (kh + kh_f), the
// reflection Jacobian is 1 / (4 k1.h), and kh + kh_f = max(kh, 2 n.h n.k1), so
//     pdf(k2) = D_Charlie(h) * n.h / (2 * max(k1.h, 2 n.h n.k1)).
// The code below writes it as D n.h * G1 / (4 n.h n.k1) with the v-cavities G1 = min(1, 2 n.h n.k1 / k1.h), which is
// the same function (check the two cases of the max). Integrating it over the sphere must give the share of the samples
// that are not absorbed.

// Evaluates the sheen lobe.
void brdf_sheen_eval(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  // BRDF or BTDF eval?
  // If the incoming light direction is on the backface.
  // Include edge-on (== 0.0f) as "no light" case.
  const float nk2      = dot(data.k2, mat.N);
  const bool  backside = (nk2 <= 0.0f);
  // Nothing to evaluate for given directions?
  if(backside)  // && scatter_reflect
  {
    return;  // absorb
  }

  const float nk1 = abs(dot(data.k1, mat.N));

  // compute_half_vector() for scatter_reflect.
  const float3 h = normalize(data.k1 + data.k2);

  // Invalid for reflection / refraction?
  const float nh  = dot(mat.N, h);
  const float k1h = dot(data.k1, h);
  const float k2h = dot(data.k2, h);

  // nk1 and nh must not be 0.0f or state.pdf == NaN.
  if(nk1 <= 0.0f || nh <= 0.0f || k1h < 0.0f || k2h < 0.0f)
  {
    return;  // absorb
  }

  const float invRoughness = 1.0f / (mat.sheenRoughness * mat.sheenRoughness);  // Perceptual roughness to alpha G.

  // Compute BSDF and pdf
  const float3 h0 = float3(dot(mat.T, h), dot(mat.B, h), nh);

  data.pdf = hvd_sheen_eval(invRoughness, h0.z);

  float G1;
  float G2;

  // G1 is only needed for the pdf of the sampling (see brdf_sheen_sample); the value is the extension's.
  vcavities_shadow_mask(G1, G2, h0.z, float3(dot(mat.T, data.k1), dot(mat.B, data.k1), nk1), k1h,
                        float3(dot(mat.T, data.k2), dot(mat.B, data.k2), nk2), k2h);
  data.pdf *= 0.25f / (nk1 * nh);
  data.pdf *= G1;

  // KHR_materials_sheen: SheenBRDF = D_Charlie * V_Charlie, times dot(k2, normal) as the other lobes. The
  // lobe is picked with probability p (the share of the sheen), so its value is divided by it.
  const float p = sheenSelectionWeight(mat, nk1);
  if(p <= 1e-5F)
  {
    data.pdf = 0.0F;
    return;
  }
  data.bsdf_glossy = mat.sheenColor * (D_Charlie(mat.sheenRoughness, nh) * V_Sheen(nk2, nk1, mat.sheenRoughness) * nk2 / p);
}


// Samples the sheen lobe.
void brdf_sheen_sample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat)
{
  // When the sampling returns eventType = BSDF_EVENT_ABSORB, the path ends inside the ray generation program.
  // Make sure the returned values are valid numbers when manipulating the PRD.
  data.bsdf_over_pdf = float3(0.0f);
  data.pdf           = 0.0f;

  const float invRoughness = 1.0f / (mat.sheenRoughness * mat.sheenRoughness);  // Perceptual roughness to alpha G.

  const float nk1 = abs(dot(data.k1, mat.N));

  const float3 k10 = float3(dot(data.k1, mat.T), dot(data.k1, mat.B), nk1);

  float        xiFlip = data.xi.z;
  const float3 h0     = flip(hvd_sheen_sample(data.xi.xy, invRoughness), k10, xiFlip);

  if(abs(h0.z) == 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // Transform to world
  const float3 h = h0.x * mat.T + h0.y * mat.B + h0.z * mat.N;

  const float k1h = dot(data.k1, h);

  if(k1h <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  // BRDF: reflect
  data.k2            = (2.0f * k1h) * h - data.k1;
  data.bsdf_over_pdf = float3(1.0f);  // PERF Always white with the original setup.
  data.event_type    = BSDF_EVENT_GLOSSY_REFLECTION;

  // Check if the resulting reflection direction is on the correct side of the shading normal.
  const float nk2 = dot(data.k2, mat.N);

  if(nk2 <= 0.0f)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }

  const float k2h = abs(dot(data.k2, h));

  float G1;
  float G2;

  vcavities_shadow_mask(G1, G2, h0.z, k10, k1h, float3(dot(data.k2, mat.T), dot(data.k2, mat.B), nk2), k2h);

  // Compute pdf.
  data.pdf = hvd_sheen_eval(invRoughness, h0.z) * G1;

  data.pdf *= 0.25f / (nk1 * h0.z);

  // KHR_materials_sheen: value = SheenBRDF * dot(k2, normal) = D_Charlie * V_Charlie * nk2, divided by the
  // pdf of the sampling and by the probability p of picking the lobe.
  const float p = sheenSelectionWeight(mat, nk1);
  if(p <= 1e-5F || data.pdf <= 0.0F)
  {
    data.event_type = BSDF_EVENT_ABSORB;
    return;
  }
  data.bsdf_over_pdf =
      mat.sheenColor * (D_Charlie(mat.sheenRoughness, h0.z) * V_Sheen(nk2, nk1, mat.sheenRoughness) * nk2 / (p * data.pdf));
}


/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluateLobe`
> Evaluates one lobe, for the `data.k1` / `data.k2` pair, without the lobe's selection weight but with
> the per-direction Fresnel factor of the dielectric lobes (see dielectricLobeCorrection). `tint` is
> the base color as computeLobeWeights left it.
-------------------------------------------------------------------------------------------------*/
void bsdfEvaluateLobe(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, int lobe, float3 tint)
{
  data.bsdf_diffuse = float3(0, 0, 0);
  data.bsdf_glossy  = float3(0, 0, 0);
  data.pdf          = 0.0;

  if(lobe == LOBE_DIFFUSE_REFLECTION)
  {
    brdf_diffuse_eval(data, mat, tint);
    data.bsdf_diffuse *= dielectricLobeCorrection(mat, data.k1, data.k2, false);
  }
  else if(lobe == LOBE_DIFFUSE_TRANSMISSION)
  {
    // Per KHR_materials_diffuse_transmission, the BTDF color is `diffuseTransmissionColorFactor`,
    // independent of `baseColor`. Pass it directly (bypassing `tint`, which is the base color of the
    // dielectric base / specular layers).
    brdf_diffuse_transmission_eval(data, mat, mat.diffuseTransmissionColorFactor);
    data.bsdf_diffuse *= float3(dielectricTransmissionCorrection(mat, dot(data.k1, mat.N)));
  }
  else if(lobe == LOBE_SPECULAR_REFLECTION)
  {
    // The colored Fresnel (specularColor and iridescence included) is in the correction.
    brdf_ggx_smith_eval(data, mat);
    data.bsdf_glossy *= dielectricLobeCorrection(mat, data.k1, data.k2, true);
  }
  else if(lobe == LOBE_SPECULAR_TRANSMISSION)
  {
    // `transmissionTint` is float3(1) for plain glTF materials; see PbrMaterial.
    btdf_ggx_smith_eval(data, mat, tint * mat.transmissionTint);
  }
  else if(lobe == LOBE_METAL_REFLECTION)
  {
    brdf_ggx_smith_eval(data, mat);
    data.bsdf_glossy *= metalLobeTint(mat, data.k1, data.k2);
  }
  else if(lobe == LOBE_CLEARCOAT_REFLECTION)
  {
    mat.roughness = float2(mat.clearcoatRoughness * mat.clearcoatRoughness);
    useClearcoatFrame(mat);
    brdf_ggx_smith_eval(data, mat);
    data.bsdf_glossy *= multiScatterFactor(mat.ggxAlbedoCoatView, float3(0.04F));
  }
  else if(lobe == LOBE_SHEEN_REFLECTION)
  {
    brdf_sheen_eval(data, mat);
  }

  // mat.occlusion is deliberately not applied: the occlusion texture only attenuates ambient (indirect) light
  // and "Client implementations that are capable of computing indirect lighting themselves, e.g., via path
  // tracing, SHOULD ignore the occlusion texture" (glTF 2.0, "Occlusion Texture"). It is also not applied by
  // the sampling functions, so evaluation and sampling stay consistent. The rasterizer applies it to its IBL.
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluateCore`
> Single-path BSDF evaluation (forward or retro view direction in `data.k1`).
> Returns the stochastically selected lobe index.
-------------------------------------------------------------------------------------------------*/
int bsdfEvaluateCore(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  float3 tint  = mat.baseColor;
  float  VdotN = dot(data.k1, mat.N);
  int    lobe  = findLobe(mat, VdotN, dot(data.k1, mat.Nc), data.xi.z, tint);
  bsdfEvaluateLobe(data, mat, lobe, tint);
  return lobe;
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluateRetroreflectionBlend`
> Blends the evaluation of a lobe at the retroreflective view into the one at the view in `data`.

KHR_materials_retroreflection (Portsmouth et al. 2026, Minimal Retroreflective Microfacet model): the
retroreflective variant of a BRDF is the same BRDF with the view direction V replaced by reflect(-V, N), and
the material is mix(brdf, brdf_retro, w). Only the metal and the dielectric base are blended, so the same
lobe (the one picked with the forward view) is evaluated again, not a new one picked at the retro view, which
could be a coat, sheen or transmission lobe.
-------------------------------------------------------------------------------------------------*/
void bsdfEvaluateRetroreflectionBlend(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, int lobe, float3 tint, float blend)
{
  BsdfEvaluateData dRetro;
  dRetro.k1 = reflect(-data.k1, mat.N);
  dRetro.k2 = data.k2;
  dRetro.xi = data.xi;
  bsdfEvaluateLobe(dRetro, mat, lobe, tint);

  data.bsdf_diffuse = lerp(data.bsdf_diffuse, dRetro.bsdf_diffuse, blend);
  data.bsdf_glossy  = lerp(data.bsdf_glossy, dRetro.bsdf_glossy, blend);
  data.pdf          = lerp(data.pdf, dRetro.pdf, blend);
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluate`
> Evaluates the full BSDF model for the given material and set of directions.

You must provide `BsdfEvaluateData`'s `k1`, `k2`, and `xi` parameters.
(Evaluation is stochastic because this code randomly samples lobes depending on
`xi`; this is valid to do in a Monte Carlo path tracer.)

The diffuse lobe evaluation and the sum of the specular lobe evaluations
(including the cosine term from the rendering equation) will be returned in
`data.bsdf_diffuse` and `data.bsdf_glossy`. Additionally, the probability that
the sampling code will return this direction will be returned in `data.pdf`.
For a retroreflective material that pdf is the blend of the forward and retroreflective ones; use
`bsdfEvaluateAll` where the exact pdf of each branch matters (multiple importance sampling).
-------------------------------------------------------------------------------------------------*/
void bsdfEvaluate(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  // Evaluate forward directly into the output; no dForward copy.
  const int   lobe  = bsdfEvaluateCore(data, mat);
  const float blend = mat.retroreflection;
  // Portsmouth et al. Sec. 5 / MaterialX: MRM applies to the base specular lobes only; keep
  // regular BTDF, clearcoat, and sheen unaffected. (The lobe value uses the base color as tint.)
  if(blend > 0.0f && isRetroreflectionLobe(lobe))
  {
    bsdfEvaluateRetroreflectionBlend(data, mat, lobe, mat.baseColor, blend);
  }
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluateAll`
> Next-event evaluation that visits every lobe instead of picking one at random, and applies the
> multiple importance sampling weight against a light sampled with density `lightPdf`
> (`DIRAC` for a delta light: weight 1).

`bsdfEvaluate()` picks a lobe with its weight as probability, so a light sample reaches a lobe that
carries only a few percent of the energy (a dielectric's specular at normal incidence) in that few
percent of the cases, and then with a large value: sparkles. Summing the lobes with their weights
has the same expected value, since each lobe is weighted by the probability the sampler would have
picked it with, and its MIS weight uses that lobe's own pdf, the one `bsdfSample()` reports when it
picks it. The BSDF-sampled path of the renderer is therefore unchanged.

The result is already MIS-weighted: add `bsdf_diffuse + bsdf_glossy` times the light's
`radianceOverPdf`, without a further weight. `data.pdf` returns the mixture density.
A retroreflective lobe is two terms, one per branch `bsdfSample()` can take: the forward view with
probability 1 - w and the retro view with probability w. Each is weighted by its own MIS weight, with the pdf
scaled by that branch probability, as the sampling reports it. (Blending the two pdfs into one would make the
weights of the two techniques stop adding up to 1.)
`data.xi` does not pick a lobe; only `xi.z` is read, by the dispersion of the transmission lobe.
-------------------------------------------------------------------------------------------------*/
void bsdfEvaluateAll(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat, float lightPdf)
{
  float3 tint               = mat.baseColor;
  float  VdotN              = dot(data.k1, mat.N);
  ARRAY_TYPE(float, LOBE_COUNT, weight) = computeLobeWeights(mat, VdotN, dot(data.k1, mat.Nc), tint);

  const float3 k1 = data.k1, k2 = data.k2, xi = data.xi;
  const float  blend      = mat.retroreflection;
  float3       sumDiffuse = float3(0), sumGlossy = float3(0);
  float        sumPdf = 0.0F;
  for(int lobe = 0; lobe < LOBE_COUNT; ++lobe)
  {
    if(weight[lobe] <= 0.0F)
      continue;

    // The views this lobe is evaluated at, with the probability the sampling takes each branch
    const bool retro = blend > 0.0F && isRetroreflectionLobe(lobe);
    for(int branch = 0; branch < (retro ? 2 : 1); ++branch)
    {
      const float branchProb = retro ? (branch == 0 ? 1.0F - blend : blend) : 1.0F;
      if(branchProb <= 0.0F)
        continue;
      BsdfEvaluateData d;
      d.k1 = (branch == 0) ? k1 : reflect(-k1, mat.N);
      d.k2 = k2;
      d.xi = xi;
      bsdfEvaluateLobe(d, mat, lobe, tint);
      if(d.pdf <= 0.0F)
        continue;
      const float pdf = branchProb * d.pdf;
      const float w   = weight[lobe] * branchProb * ((lightPdf == DIRAC) ? 1.0F : lightPdf / (lightPdf + pdf));
      sumDiffuse += w * d.bsdf_diffuse;
      sumGlossy += w * d.bsdf_glossy;
      sumPdf += weight[lobe] * pdf;
    }
  }
  data.bsdf_diffuse = sumDiffuse;
  data.bsdf_glossy  = sumGlossy;
  data.pdf          = sumPdf;
}


/*-------------------------------------------------------------------------------------------------
# Function `bsdfSampleLobe`
> Samples a pre-selected BSDF lobe (forward or retro view direction in `data.k1`).
-------------------------------------------------------------------------------------------------*/
void bsdfSampleLobe(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat, int lobe, float3 tint)
{
  data.pdf           = 0;
  data.bsdf_over_pdf = float3(0.0F);
  data.event_type    = BSDF_EVENT_ABSORB;

  if(lobe == LOBE_DIFFUSE_REFLECTION)
  {
    brdf_diffuse_sample(data, mat, tint);
    if(data.event_type != BSDF_EVENT_ABSORB)
      data.bsdf_over_pdf *= dielectricLobeCorrection(mat, data.k1, data.k2, false);
  }
  else if(lobe == LOBE_DIFFUSE_TRANSMISSION)
  {
    // Per KHR_materials_diffuse_transmission, the BTDF color is `diffuseTransmissionColorFactor`,
    // independent of `baseColor`. Pass it directly; see brdf_diffuse_transmission_eval dispatch.
    brdf_diffuse_transmission_sample(data, mat, mat.diffuseTransmissionColorFactor);
    if(data.event_type != BSDF_EVENT_ABSORB)
      data.bsdf_over_pdf *= float3(dielectricTransmissionCorrection(mat, dot(data.k1, mat.N)));
  }
  else if(lobe == LOBE_SPECULAR_REFLECTION)
  {
    brdf_ggx_smith_sample(data, mat);
    if(data.event_type != BSDF_EVENT_ABSORB)
      data.bsdf_over_pdf *= dielectricLobeCorrection(mat, data.k1, data.k2, true);
  }
  else if(lobe == LOBE_SPECULAR_TRANSMISSION)
  {
    // `transmissionTint` is float3(1) for plain glTF materials; see PbrMaterial.
    btdf_ggx_smith_sample(data, mat, tint * mat.transmissionTint);
  }
  else if(lobe == LOBE_METAL_REFLECTION)
  {
    brdf_ggx_smith_sample(data, mat);
    if(data.event_type != BSDF_EVENT_ABSORB)
      data.bsdf_over_pdf *= metalLobeTint(mat, data.k1, data.k2);
  }
  else if(lobe == LOBE_CLEARCOAT_REFLECTION)
  {
    mat.roughness = float2(mat.clearcoatRoughness * mat.clearcoatRoughness);
    useClearcoatFrame(mat);
    brdf_ggx_smith_sample(data, mat);
    if(data.event_type != BSDF_EVENT_ABSORB)
      data.bsdf_over_pdf *= multiScatterFactor(mat.ggxAlbedoCoatView, float3(0.04F));
  }
  else if(lobe == LOBE_SHEEN_REFLECTION)
  {
    // Sheen is using the state.sheenColor and state.sheenInvRoughness values directly.
    // Only brdf_sheen_sample needs a third random sample for the v-cavities flip. Put this as argument.
    brdf_sheen_sample(data, mat);
  }

  // Avoid internal reflection
  if(data.pdf <= 0.00001F || any(isnan(data.bsdf_over_pdf)))
  {
    data.event_type = BSDF_EVENT_ABSORB;
  }
  if((isnan(data.pdf) || isinf(data.pdf)) && data.event_type != BSDF_EVENT_ABSORB)
  {
    // Treat as a perfectly specular bounce; change GLOSSY to IMPULSE
    data.event_type = (data.event_type & (~BSDF_EVENT_GLOSSY)) | BSDF_EVENT_IMPULSE;
    data.pdf        = DIRAC;
  }
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfSampleRetroreflectionPath`
> Selects the forward or retroreflective MRM sampling path and returns its selection probability.
> Requires `blend > 0`.
-------------------------------------------------------------------------------------------------*/
float bsdfSampleRetroreflectionPath(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat, float blend)
{
  // Use xi.z for path selection, then decorrelate it before bsdfSampleCore uses it
  // for lobe selection and dispersion wavelength sampling.
  bool useRetro = data.xi.z < blend;
  data.xi.z     = rerandomize(data.xi.z);

  if(useRetro)
  {
    data.k1 = reflect(-data.k1, mat.N);
  }

  return useRetro ? blend : (1.0f - blend);
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfSample`

> Samples the full BSDF model for the given material and input direction.

You must provide `BsdfSampleData`'s `k1` and `xi` parameters. This function
will set the other parameters of `BsdfSampleData`.

There are two things you should check after calling this function:
* Is `data.event_type` equal to `BSDF_EVENT_ABSORB`? If so, the sampler sampled
  an output direction that would be absorbed by the material (e.g. it chose a
  reflective lobe but sampled a vector below the surface).
  The light path ends here.
* Is `data.pdf` equal to `DIRAC`? If so, this sampled a perfectly specular lobe.
  If you're using Multiple Importance Sampling weights, you should compute them
  as if `data.pdf` was infinity.
  
-------------------------------------------------------------------------------------------------*/
void bsdfSample(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat)
{
  // Select lobe with the forward view direction, then optionally apply MRM only on
  // retroreflection-eligible lobes (see isRetroreflectionLobe: diffuse/specular/metal
  // reflection, not transmission, clearcoat, or sheen).
  float3 tint  = mat.baseColor;
  float  VdotN = dot(data.k1, mat.N);
  int    lobe  = findLobe(mat, VdotN, dot(data.k1, mat.Nc), data.xi.z, tint);

  float       pathProb = 1.0f;
  const float blend    = mat.retroreflection;
  const bool  hasRetro = blend > 0.0f && isRetroreflectionLobe(lobe);
  if(hasRetro)
  {
    data.xi.z = rerandomize(data.xi.z);
    pathProb  = bsdfSampleRetroreflectionPath(data, mat, blend);
  }

  bsdfSampleLobe(data, mat, lobe, tint);

  // If we have retroreflection and we didn't get absorption, the path selection probability multiplies the pdf, which
  // is then the one of this branch as a sampling technique (what bsdfEvaluateAll's MIS weights count). It does not
  // divide bsdf_over_pdf: the material is mix(brdf, brdf_retro, w), so the branch taken carries the weight q (w or
  // 1 - w) and is picked with probability q. They cancel, and f_b / pdf_b is the estimate. Dividing by q as well
  // would estimate the sum of the two branches instead of their blend.
  if(hasRetro && pathProb > 0.0f && data.event_type != BSDF_EVENT_ABSORB && data.pdf != DIRAC)
    data.pdf *= pathProb;
}

/*-------------------------------------------------------------------------------------------------
# Simple BSDF Model
The functions below are used to evaluate and sample the BSDF for a simple PBR material,
without any additional lobes like clearcoat, sheen, etc. and without the need of random numbers.
This is based on the metallic/roughness BRDF in Appendix B of the glTF specification.
-------------------------------------------------------------------------------------------------*/

// Returns the probability that bsdfSampleSimple samples a glossy lobe.
float bsdfSimpleGlossyProbability(float NdotV, float metallic)
{
  return lerp(schlickFresnel(0.04F, 1.0F, NdotV), 1.0F, metallic);
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfEvaluateSimple`
> Evaluates the simple BSDF model using the given material and input and output directions.

You must provide `data.k1` and `data.k2`, but do not need to provide `data.xi`.
-------------------------------------------------------------------------------------------------*/
void bsdfEvaluateSimple(NVSHADERS_INOUT_TYPE(BsdfEvaluateData) data, PbrMaterial mat)
{
  // Specular reflection
  float3 H     = normalize(data.k1 + data.k2);
  float  NdotV = clampedDot(mat.N, data.k1);
  float  NdotL = clampedDot(mat.N, data.k2);
  float  VdotH = clampedDot(data.k1, H);
  float  NdotH = clampedDot(mat.N, H);

  if(NdotV == 0.0f || NdotL == 0.0f || VdotH == 0.0f || NdotH == 0.0f)
  {
    data.bsdf_diffuse = data.bsdf_glossy = float3(0.0f);
    data.pdf                             = 0.0f;
    return;
  }

  // We combine the metallic and specular lobes into a single glossy lobe.
  // The metallic weight is     metallic *    fresnel(f0 = baseColor)
  // The specular weight is (1-metallic) *    fresnel(f0 = c_min_reflectance)
  // The diffuse weight is  (1-metallic) * (1-fresnel(f0 = c_min_reflectance)) * baseColor

  // Fresnel terms
  float  c_min_reflectance = 0.04F;
  float3 f0                = lerp(float3(c_min_reflectance), mat.baseColor, mat.metallic);
  float3 fGlossy           = schlickFresnel(f0, float3(1.0F), VdotH);  // Metallic + specular
  float  fDiffuse          = schlickFresnel(1.0F - c_min_reflectance, 0.0F, VdotH) * (1.0F - mat.metallic);

  // Specular GGX
  float3      localH  = float3(dot(mat.T, H), dot(mat.B, H), NdotH);
  float       d       = hvd_ggx_eval(1.0f / mat.roughness, localH);
  float3      localK1 = float3(dot(mat.T, data.k1), dot(mat.B, data.k1), NdotV);
  float3      localK2 = float3(dot(mat.T, data.k2), dot(mat.B, data.k2), NdotL);
  float       G1 = 0.0f;
  const float G12 = ggx_smith_shadow_mask(G1, localK1, localK2, mat.roughness);

  float diffusePdf  = M_1_PI * NdotL;
  float specularPdf = G1 * d * 0.25f / (NdotV * NdotH);
  data.pdf          = lerp(diffusePdf, specularPdf, bsdfSimpleGlossyProbability(NdotV, mat.metallic));

  data.bsdf_diffuse = mat.baseColor * fDiffuse * diffusePdf;                  // Lambertian
  data.bsdf_glossy  = fGlossy * (G1 > 0.0f ? G12 / G1 : 0.0f) * specularPdf;  // GGX-Smith
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfSampleSimple`
> Evaluates the simple BSDF model using the given material and input and output directions.

You must provide `data.k1` and `data.xi`. For one sample of pure reflection
(e.g. vk_mini_samples/ray_trace), use `data.xi == float2(0,0)`.

After calling this function, you should check if `data.event_type` is
`BSDF_EVENT_ABSORB`. If so, the sampling code sampled a direction below the
surface, and the light path ends here (it should be treated as a reflectance of 0).

This code cannot currently return a PDF of `DIRAC`, but that might change in
the future.
-------------------------------------------------------------------------------------------------*/
void bsdfSampleSimple(NVSHADERS_INOUT_TYPE(BsdfSampleData) data, PbrMaterial mat)
{
  float3 tint        = mat.baseColor;
  data.bsdf_over_pdf = float3(0.0F);

  float nk1 = clampedDot(mat.N, data.k1);
  if(data.xi.z <= bsdfSimpleGlossyProbability(nk1, mat.metallic))
  {
    // Glossy GGX
    data.event_type = BSDF_EVENT_GLOSSY_REFLECTION;
    // Transform to local space
    float3 localK1    = float3(dot(mat.T, data.k1), dot(mat.B, data.k1), nk1);
    float3 halfVector = hvd_ggx_sample_vndf(localK1, mat.roughness, data.xi.xy);
    // Transform from local space
    halfVector = mat.T * halfVector.x + mat.B * halfVector.y + mat.N * halfVector.z;
    data.k2    = reflect(-data.k1, halfVector);
  }
  else
  {
    // Diffuse
    data.event_type = BSDF_EVENT_DIFFUSE_REFLECTION;
    float3 localDir = cosineSampleHemisphere(data.xi.x, data.xi.y);
    data.k2         = mat.T * localDir.x + mat.B * localDir.y + mat.N * localDir.z;
  }

  BsdfEvaluateData evalData;
  evalData.k1 = data.k1;
  evalData.k2 = data.k2;
  bsdfEvaluateSimple(evalData, mat);
  data.pdf          = evalData.pdf;
  float3 bsdf_total = evalData.bsdf_diffuse + evalData.bsdf_glossy;
  if(data.pdf <= 0.00001F || any(isnan(bsdf_total)))
  {
    data.bsdf_over_pdf = float3(0.0f);
    data.event_type    = BSDF_EVENT_ABSORB;
  }
  else
  {
    data.bsdf_over_pdf = bsdf_total / data.pdf;
  }
}

/*-------------------------------------------------------------------------------------------------
# Function `bsdfSimpleAverageReflectance`
> Returns the approximate average reflectance of the Simple BSDF -- that is,
> `average_over_k2(f(k1, k2))` -- if GGX didn't lose energy.

This is useful for things like the variance reduction algorithm in
Tomasz Stachowiak's *Stochastic Screen-Space Reflections*; see also
Ray-Tracing Gems 1, chapter 32, *Accurate Real-Time Specular Reflections
with Radiance Caching*.
-------------------------------------------------------------------------------------------------*/
float3 bsdfSimpleAverageReflectance(float3 k1, PbrMaterial mat)
{
  float  NdotV             = clampedDot(mat.N, k1);
  float  c_min_reflectance = 0.04F;
  float3 f0                = lerp(float3(c_min_reflectance), mat.baseColor, mat.metallic);
  // This is approximate because
  // average_over_k2(fresnel(f0, 1.0f, VdotH)) != fresnel(f0, 1.0f, NdotV).
  float3 bsdf_glossy_average = schlickFresnel(f0, float3(1.0F), NdotV);
  float3 bsdf_diffuse_average = mat.baseColor * schlickFresnel(1.0F - c_min_reflectance, 0.0F, NdotV) * (1.0F - mat.metallic);
  return bsdf_glossy_average + bsdf_diffuse_average;
}


#endif  // NVVKHL_BSDF_FUNCTIONS_H
