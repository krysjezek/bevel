/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/closure/bsdf_transparent.h"
#include "kernel/closure/bsdf_util.h"
#include "kernel/features.h"
#include "kernel/globals.h"
#include "kernel/types.h"

#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  ifndef __KERNEL_FEATURES__
#    ifndef __BEVEL_LT03__
#      define __BEVEL_LT03__
#    endif
#  endif
#endif

#ifndef KERNEL_FEATURE_BEVEL_LT03
#  define KERNEL_FEATURE_BEVEL_LT03 (1ULL << 52ULL)
#endif

/* On GPU (`__KERNEL_BEVEL_VARIANT__` only), inline helpers for zero call overhead.
 * On CPU, keep runtime-gated `bevel_lt03_*` entrypoints out-of-line (`ccl_never_inline`) with
 * out-parameters (preventing MSVC sibling tail-call `jmp`) so stock functions retain verbatim
 * codegen when `KERNEL_FEATURE_BEVEL_LT03` is off and emit an explicit `call` to Bevel code for
 * `bevel_cpu_kernel_identity.py`. */
#ifndef BEVEL_LT03_COLD
#  if defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_CPU_VARIANT__)
#    define BEVEL_LT03_COLD ccl_device_forceinline
#  else
#    define BEVEL_LT03_COLD ccl_attr_maybe_unused static ccl_never_inline
#  endif
#endif

CCL_NAMESPACE_BEGIN

/* BV-LT03: Clean energy-true glass shadows & smooth Fresnel slab transmittance. */

/* Bit 16 of `ShaderDataObjectFlag` (outside `SD_OBJECT_FLAGS`, matching `scene/object.cpp`):
 * set alongside `SD_OBJECT_BEVEL_ARCH_GLASS` when the architectural glazing mesh is an open
 * single-sided sheet rather than a closed 2-sided thin slab. */
#ifndef SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED
#  define SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED (1u << 16)
#endif

/* Maximum microfacet alpha (roughness^2) treated as clear architectural/studio glass
 * for behind-glass Emission pass visibility (`LABEL_BEVEL_CLEAR_TRANSMIT`). */
#define BEVEL_LT03_CLEAR_GLASS_MAX_ALPHA 0.05f

/* Maximum direct-shadow attenuation fraction at roughness = 1.0 (frosted glass).
 * Keeps heavily frosted glazing translucent (65% of smooth slab transmittance) while
 * providing a smooth C^1 Hermite fade with zero cliff at r = 0.0052. */
#define BEVEL_LT03_ROUGHNESS_SHADOW_ATTEN 0.35f

ccl_device_inline bool bevel_lt03_is_clear_glass_alpha(const float alpha_x, const float alpha_y)
{
  return (alpha_x <= BEVEL_LT03_CLEAR_GLASS_MAX_ALPHA) &&
         (alpha_y <= BEVEL_LT03_CLEAR_GLASS_MAX_ALPHA);
}

/* Smooth C^1 cubic Hermite roughness fade factor in [1 - 0.35, 1.0].
 * Equals 1.0 at roughness == 0.0 and decreases strictly monotonically across [0, 1]
 * with zero discontinuity cliff anywhere (eliminating Stock Thin Wall's r = 0.0052 cliff). */
ccl_device_inline float bevel_lt03_roughness_shadow_factor(const float roughness)
{
  const float r = isfinite_safe(roughness) ? clamp(roughness, 0.0f, 1.0f) : 1.0f;
  const float h = r * r * (3.0f - 2.0f * r);
  return 1.0f - BEVEL_LT03_ROUGHNESS_SHADOW_ATTEN * h;
}

/* Exact unpolarized dielectric Fresnel slab transmittance with infinite internal bounces:
 *   T_0(cos_theta, eta) = (1 - R) / (1 + R)
 * modulated smoothly and monotonically by surface roughness.
 *
 * - At ior == 1.0: T_0 == 1.0 at all incidence angles.
 * - At roughness == 0.0: exact analytic 1-pane slab transmittance `(1 - R) / (1 + R)`.
 *   Two consecutive panes produce `T_0^2`.
 * - Strictly monotonically decreasing in roughness for all cos_theta > 0 and ior >= 1.0. */
ccl_device_inline float bevel_lt03_fresnel_slab_transmittance(const float cos_theta,
                                                              const float ior,
                                                              const float roughness)
{
  const float c = isfinite_safe(cos_theta) ? clamp(fabsf(cos_theta), 0.0f, 1.0f) : 0.0f;
  const float eta = isfinite_safe(ior) ? fmaxf(ior, 1.0f) : 1.0f;

  float T_slab;
  if (eta <= 1.0001f) {
    T_slab = 1.0f;
  }
  else {
    const float R = clamp(fresnel_dielectric_cos(c, eta), 0.0f, 1.0f);
    T_slab = safe_divide(1.0f - R, 1.0f + R);
  }

  return clamp(T_slab * bevel_lt03_roughness_shadow_factor(roughness), 0.0f, 1.0f);
}

/* Activation and flat-slab curvature gate shared by solid and thin-wall glass shadows. */
ccl_device_inline bool bevel_lt03_should_handle_shadow(const KernelGlobals kg,
                                                       const ccl_private ShaderData *sd,
                                                       const PathRayVisibility ray_visibility)
{
  if ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_LT03) == 0ULL) {
    return false;
  }

  if ((ray_visibility & PATH_RAY_VISIBILITY_SHADOW) == 0U) {
    return false;
  }

  /* Only apply the flat-slab architectural glass shadow bypass to flat glazing meshes
   * tagged `SD_OBJECT_BEVEL_ARCH_GLASS` by `ObjectManager::device_update_flags`.
   * Curved smooth glass (spheres, lenses, vessels — whether sharp or frosted rough) must NOT
   * receive the flat-slab shadow shortcut, which otherwise over-transmits ~1.5x through rough
   * curved glass and corrupts physical refraction. */
  if ((sd->object_flag & SD_OBJECT_BEVEL_ARCH_GLASS) == 0U) {
    return false;
  }

  return true;
}

/* Called on PATH_RAY_VISIBILITY_SHADOW when `KERNEL_FEATURE_BEVEL_LT03` is active
 * for solid Glass BSDF, Refraction BSDF, and Principled BSDF transmission closures.
 * Returns true if shadow transmittance was handled so the caller skips normal closure setup. */
ccl_device_inline bool bevel_lt03_eval_glass_shadow(KernelGlobals kg,
                                                    ccl_private ShaderData *sd,
                                                    const Spectrum weight,
                                                    const Spectrum tint,
                                                    const float3 N,
                                                    const float ior,
                                                    const float roughness,
                                                    const PathRayVisibility ray_visibility,
                                                    const uint32_t path_flag)
{
  if (!bevel_lt03_should_handle_shadow(kg, sd, ray_visibility)) {
    return false;
  }

  /* For double-sided solid glass slabs, the entering front face applies the full
   * infinite-bounce Fresnel slab transmittance `T_slab * tint`, while the paired
   * exiting back face passes through at `weight` (1.0 slab factor) so 1-pane solid
   * glazing evaluates to exact `T_slab * tint` and 2-pane glazing to `(T_slab * tint)^2`.
   *
   * For open single-sided flat glass sheets (`SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED`),
   * there is no paired exiting face, so backfacing shadow hits must still evaluate
   * `T_slab * tint` (using `fabsf(cos_theta)` inside `bevel_lt03_fresnel_slab_transmittance`)
   * to preserve tint, Fresnel angle dependence, and roughness from either side.
   *
   * Non-shadow rays (including refracted rays inside glass) are rejected above by
   * `PATH_RAY_VISIBILITY_SHADOW`, so refracted paths always exit via microfacet refraction. */
  if ((sd->runtime_flag & SR_BACKFACING) != 0 &&
      (sd->object_flag & SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED) == 0U)
  {
    bsdf_transparent_setup(sd, weight, path_flag);
    return true;
  }

  const float cos_theta = dot(sd->wi, N);
  const float T = bevel_lt03_fresnel_slab_transmittance(cos_theta, ior, roughness);
  const Spectrum clamped_tint = saturate(tint);
  bsdf_transparent_setup(sd, weight * clamped_tint * T, path_flag);
  return true;
}

/* Called from `bsdf_thin_glass_transmission_setup` on PATH_RAY_VISIBILITY_SHADOW when
 * `KERNEL_FEATURE_BEVEL_LT03` is active to eliminate the stock roughness cliff.
 *
 * `bsdf_thin_glass_setup` has already multiplied `weight` by `fresnel.transmittance`
 * (infinite-bounce Fresnel slab transmittance + oblique Beer-Lambert absorption + thin film),
 * so only the smooth monotonic roughness shadow factor is applied here. */
ccl_device_inline bool bevel_lt03_thin_glass_shadow(KernelGlobals kg,
                                                    ccl_private ShaderData *sd,
                                                    const Spectrum weight,
                                                    const float3 /*N*/,
                                                    const float alpha,
                                                    const float /*ior*/,
                                                    const PathRayVisibility ray_visibility,
                                                    const uint32_t path_flag)
{
  if (!bevel_lt03_should_handle_shadow(kg, sd, ray_visibility)) {
    return false;
  }

  const float roughness = safe_sqrtf(saturatef(alpha));
  const float rough_factor = bevel_lt03_roughness_shadow_factor(roughness);
  bsdf_transparent_setup(sd, weight * rough_factor, path_flag);
  return true;
}

/* Out-parameter cold entrypoints for stock kernel hook sites (CPU never-inlined, GPU forceinline).
 */
BEVEL_LT03_COLD void bevel_lt03_eval_glass_shadow_cold(KernelGlobals kg,
                                                       ccl_private ShaderData *sd,
                                                       const Spectrum weight,
                                                       const Spectrum tint,
                                                       const float3 N,
                                                       const float ior,
                                                       const float roughness,
                                                       const PathRayVisibility ray_visibility,
                                                       const uint32_t path_flag,
                                                       ccl_private bool *ccl_restrict r_handled)
{
  *r_handled = bevel_lt03_eval_glass_shadow(
      kg, sd, weight, tint, N, ior, roughness, ray_visibility, path_flag);
}

BEVEL_LT03_COLD void bevel_lt03_thin_glass_shadow_cold(KernelGlobals kg,
                                                       ccl_private ShaderData *sd,
                                                       const Spectrum weight,
                                                       const float3 N,
                                                       const float alpha,
                                                       const float ior,
                                                       const PathRayVisibility ray_visibility,
                                                       const uint32_t path_flag,
                                                       ccl_private bool *ccl_restrict r_handled)
{
  *r_handled = bevel_lt03_thin_glass_shadow(
      kg, sd, weight, N, alpha, ior, ray_visibility, path_flag);
}

CCL_NAMESPACE_END
