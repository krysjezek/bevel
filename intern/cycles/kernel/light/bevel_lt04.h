/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/features.h"
#include "kernel/globals.h"
#include "kernel/light/common.h"
#include "kernel/types.h"

#include "util/math.h"
#include "util/types_spectrum.h"

CCL_NAMESPACE_BEGIN

#ifdef __BEVEL_LT04__

/* BV-LT04: Native Per-Light Contribution Multipliers (Camera / Diffuse / Glossy /
 * Transmission / Volume / Shadow Opacity).
 *   - Slot 0: neutral identity entry (all 1.0f).
 *   - Slot 1 (`BEVEL_LT04_WORLD_SLOT`): World environment entry (neutral if World is default).
 *   - Slots 2..N: non-neutral lights (`KernelLight::pad = slot`, or `0` if neutral). */
#  ifndef BEVEL_LT04_WORLD_SLOT
#    define BEVEL_LT04_WORLD_SLOT 1
#  endif

/* The CPU stores Bevel arrays in `kg->bevel` (`kernel/device/cpu/globals.h`); GPU backends
 * place them at the tail of `kernel_params`. */
#  ifndef bevel_kernel_data_fetch
#    define bevel_kernel_data_fetch(name, index) kernel_data_fetch(name, index)
#  endif

#  if defined(__KERNEL_BEVEL_CPU_VARIANT__)
#    define BEVEL_LT04_COLD ccl_device_forceinline
#  elif !defined(__KERNEL_GPU__)
#    define BEVEL_LT04_COLD ccl_attr_maybe_unused static ccl_never_inline
#  elif defined(__KERNEL_ONEAPI__)
#    define BEVEL_LT04_COLD ccl_device_inline
#  else
#    define BEVEL_LT04_COLD ccl_device_noinline
#  endif

ccl_device_inline KernelBevelLightMult bevel_lt04_identity()
{
  KernelBevelLightMult m;
  m.camera = 1.0f;
  m.diffuse = 1.0f;
  m.glossy = 1.0f;
  m.transmission = 1.0f;
  m.volume = 1.0f;
  m.shadow_opacity = 1.0f;
  m.pad0 = 0.0f;
  m.pad1 = 0.0f;
  return m;
}

ccl_device_inline bool bevel_lt04_is_neutral(const ccl_private KernelBevelLightMult &m)
{
  return (m.camera == 1.0f) && (m.diffuse == 1.0f) && (m.glossy == 1.0f) &&
         (m.transmission == 1.0f) && (m.volume == 1.0f) && (m.shadow_opacity == 1.0f);
}

ccl_device_inline bool bevel_lt04_has_shadow_opacity(const ccl_private KernelBevelLightMult &m)
{
  return m.shadow_opacity < 1.0f;
}

ccl_device_inline KernelBevelLightMult bevel_lt04_fetch(KernelGlobals kg, const int index)
{
  if (((kernel_data.kernel_features &
        (KERNEL_FEATURE_BEVEL_LT04 | KERNEL_FEATURE_BEVEL_LT04_SHADOW)) == 0ULL) ||
      index <= 0)
  {
    return bevel_lt04_identity();
  }
  return bevel_kernel_data_fetch(bevel_light_mults, index);
}

/* Pure per-lobe NEE BsdfEval scaling. Does not alter `ls.pdf` or `bsdf_pdf`,
 * preserving exact MIS weights across NEE and forward BSDF hits. */
ccl_device_inline void bevel_lt04_scale_bsdf_eval_mult(ccl_private BsdfEval *bsdf_eval,
                                                       const ccl_private KernelBevelLightMult &m)
{
  if (m.diffuse == 1.0f && m.glossy == 1.0f && m.transmission == 1.0f) {
    return;
  }
  const Spectrum trans = max(bsdf_eval->sum - bsdf_eval->diffuse - bsdf_eval->glossy,
                             zero_spectrum());
  bsdf_eval->diffuse *= m.diffuse;
  bsdf_eval->glossy *= m.glossy;
  bsdf_eval->sum = bsdf_eval->diffuse + bsdf_eval->glossy + trans * m.transmission;
}

/* Pure forward light / sun / background multiplier matching NEE per-lobe scaling.
 * For bounce == 1 surface hits with light-pass lobe weights available, uses the exact
 * `(w_d * m_d + w_g * m_g + w_t * m_t)` factor so mixed diffuse+glossy Principled BSDFs
 * cancel `(f_d + f_g + f_t)` algebraically with zero MIS bias. */
ccl_device_inline Spectrum bevel_lt04_forward_scale_mult(const ccl_private KernelBevelLightMult &m,
                                                         const PathRayVisibility path_visibility,
                                                         const uint32_t path_flag,
                                                         const int bounce,
                                                         const bool has_lobe_weights,
                                                         const Spectrum w_diff,
                                                         const Spectrum w_gloss)
{
  if (path_visibility & PATH_RAY_VISIBILITY_CAMERA) {
    return make_spectrum(m.camera);
  }
  if (path_visibility & PATH_RAY_VISIBILITY_VOLUME_SCATTER) {
    return make_spectrum(m.volume);
  }
  if (has_lobe_weights && bounce == 1 && (path_flag & PATH_RAY_SURFACE_PASS) != 0U) {
    if (m.diffuse == 1.0f && m.glossy == 1.0f && m.transmission == 1.0f) {
      return one_spectrum();
    }
    const Spectrum wd = saturate(w_diff);
    const Spectrum wg = saturate(w_gloss);
    const Spectrum wt = max(one_spectrum() - wd - wg, zero_spectrum());
    return wd * m.diffuse + wg * m.glossy + wt * m.transmission;
  }
  if (path_visibility & PATH_RAY_VISIBILITY_TRANSMIT) {
    return make_spectrum(m.transmission);
  }
  if (path_visibility & PATH_RAY_VISIBILITY_DIFFUSE) {
    return make_spectrum(m.diffuse);
  }
  if (path_visibility & PATH_RAY_VISIBILITY_GLOSSY) {
    return make_spectrum(m.glossy);
  }
  return one_spectrum();
}

/* Cancellation-safe exact linear shadow opacity resolve:
 * effective_T = (1 - o) * 1 + o * total_transmittance.
 * Guarantees exact linearity across opaque blockers (T = 0) and transparent/glass blockers. */
ccl_device_inline Spectrum bevel_lt04_shadow_effective_transmittance(
    const Spectrum total_transmittance, const float shadow_opacity)
{
  const float o = clamp(shadow_opacity, 0.0f, 1.0f);
  if (o >= 1.0f) {
    return total_transmittance;
  }
  if (o <= 0.0f) {
    return one_spectrum();
  }
  return make_spectrum(1.0f - o) + total_transmittance * o;
}

/* Single-resolve shadow opacity combinator used after raw transmittance has been accumulated
 * into `raw_throughput = unshadowed * T_total` across all shadow intersection batches,
 * baked curve/glass transmittance, surface transmittance, and volume segments:
 *   L_final = unshadowed * (1 - o) + raw_throughput * o
 *           = unshadowed * ((1 - o) + o * T_total). */
ccl_device_inline Spectrum bevel_lt04_resolve_shadow_throughput(const Spectrum unshadowed,
                                                                const Spectrum raw_throughput,
                                                                const float shadow_opacity)
{
  const float o = clamp(shadow_opacity, 0.0f, 1.0f);
  if (o >= 1.0f) {
    return raw_throughput;
  }
  if (o <= 0.0f) {
    return unshadowed;
  }
  return unshadowed * (1.0f - o) + raw_throughput * o;
}

ccl_device_inline int bevel_lt04_light_index_from_sample(KernelGlobals kg,
                                                         const ccl_private LightSample *ls)
{
  if (ls->type == LIGHT_TRIANGLE) {
    return 0;
  }
  if (ls->type == LIGHT_BACKGROUND) {
    return BEVEL_LT04_WORLD_SLOT;
  }
  if (ls->prim == PRIM_NONE) {
    return 0;
  }
  return kernel_data_fetch(lights, ls->prim).pad;
}

ccl_device_inline int bevel_lt04_shadow_light_index(KernelGlobals kg, const ccl_private Ray *ray)
{
  if (ray->self.light_object != OBJECT_NONE && ray->self.light_prim != PRIM_NONE) {
    const int prim_type = kernel_data_fetch(objects, ray->self.light_object).primitive_type;
    if (prim_type == PRIMITIVE_LAMP) {
      return kernel_data_fetch(lights, ray->self.light_prim).pad;
    }
  }
  return 0;
}

ccl_device_inline float bevel_lt04_shadow_opacity(KernelGlobals kg, const ccl_private Ray *ray)
{
  const int index = bevel_lt04_shadow_light_index(kg, ray);
  if (index <= 0) {
    return 1.0f;
  }
  return clamp(bevel_lt04_fetch(kg, index).shadow_opacity, 0.0f, 1.0f);
}

BEVEL_LT04_COLD void bevel_lt04_scale_nee_bsdf_cold(KernelGlobals kg,
                                                    const ccl_private LightSample *ls,
                                                    ccl_private BsdfEval *bsdf_eval)
{
  const int index = bevel_lt04_light_index_from_sample(kg, ls);
  if (index <= 0) {
    return;
  }
  const KernelBevelLightMult mult = bevel_lt04_fetch(kg, index);
  bevel_lt04_scale_bsdf_eval_mult(bsdf_eval, mult);
}

BEVEL_LT04_COLD void bevel_lt04_scale_volume_eval_cold(KernelGlobals kg,
                                                       const ccl_private LightSample *ls,
                                                       ccl_private BsdfEval *phase_eval)
{
  const int index = bevel_lt04_light_index_from_sample(kg, ls);
  if (index <= 0) {
    return;
  }
  const float vol_mult = bevel_lt04_fetch(kg, index).volume;
  if (vol_mult != 1.0f) {
    phase_eval->diffuse *= vol_mult;
    phase_eval->glossy *= vol_mult;
    phase_eval->sum *= vol_mult;
  }
}

#endif /* __BEVEL_LT04__ */

CCL_NAMESPACE_END
