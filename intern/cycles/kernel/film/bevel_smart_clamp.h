/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SMART-CLAMP (Phase 5A, feature bit 40):
 * Specular-Chain Preserving C1 Soft-Knee Firefly Suppressor.
 *
 * Replaces hard sample clamping with a C1-continuous rational soft-knee chromatic
 * compressor that:
 *   1. Leaves contributions with `sum <= 0.75 * limit` bit-identically untouched.
 *   2. Smoothly compresses `sum > 0.75 * limit` with unit slope at the knee and strict
 *      asymptote `< limit`, scaling all spectral channels uniformly to preserve hue.
 *   3. Relaxes the indirect clamp on pure specular chains (`bounce > 0`, `diffuse_bounce == 0`,
 *      no `PATH_RAY_DIFFUSE_ANCESTOR` or `PATH_RAY_VOLUME_PASS`) up to `4 * clamp_indirect`
 *      (capped at `clamp_direct` when finite) so bright HDR mirror/chrome/glass reflections
 *      and refractions are not crushed while diffuse/volume indirect fireflies are smoothly
 *      suppressed.
 *
 * Stock GPU binaries (`!defined(__BEVEL_SMART_CLAMP__)`) do not include this header (0 byte diff).
 * CPU callers invoke the never-inlined `bevel_smart_clamp_light_cold` only behind the runtime
 * `KERNEL_FEATURE_BEVEL_SMART_CLAMP` feature bit, keeping stock `film_clamp_light` untouched. */

#pragma once

#include "kernel/features.h"
#include "kernel/globals.h"
#include "kernel/types.h"

#include "util/math.h"
#include "util/types_spectrum.h"

CCL_NAMESPACE_BEGIN

/* C1-continuous rational soft-knee chromatic clamp matching Cycles' `reduce_add(fabs(*L))` norm.
 *
 * For `sum = reduce_add(fabs(*L))` and `knee = 0.75f * limit`, `span = 0.25f * limit`:
 *   - `sum <= knee`: exact identity (zero modification).
 *   - `sum >  knee`: `mapped = knee + span * (x / (x + span))`, where `x = sum - knee`.
 *     - C0 continuous: `mapped(knee) == knee`.
 *     - C1 continuous: `d(mapped)/d(sum)|_{knee+} == span^2 / span^2 == 1.0`.
 *     - Monotonic with strict `< limit` asymptote as `sum -> +inf`.
 *     - Uniform scalar scaling `mapped / sum` preserves channel ratios (hue). */
ccl_device_inline void bevel_smart_clamp_spectrum(ccl_private Spectrum *L, const float limit)
{
  if (!(limit > 0.0f && limit < FLT_MAX * 0.5f)) {
    return;
  }

  const float sum = reduce_add(fabs(*L));
  const float knee = 0.75f * limit;
  if (sum <= knee) {
    return;
  }

  const float x = sum - knee;
  const float span = limit - knee; /* 0.25f * limit */
  const float ratio = (x < FLT_MAX * 0.5f) ? (x / (x + span)) : 1.0f;
  const float mapped = knee + span * ratio;
  *L *= (mapped / sum);
}

/* Compute effective sample clamp limit, preserving pure-specular chains (`bounce > 0`,
 * `diffuse_bounce == 0`, no diffuse ancestor or volume pass).
 *
 * Note: callers pass `shadow_path.bounce` for direct-light shadow rays and `path.bounce - 1`
 * for background/emission hits, so `bounce <= 0` corresponds to stock Cycles' direct clamp
 * (`(bounce > 0) ? sample_clamp_indirect : sample_clamp_direct`). */
ccl_device_inline float bevel_smart_clamp_effective_limit(const int bounce,
                                                          const int diffuse_bounce,
                                                          const uint32_t path_flag,
                                                          const float clamp_direct,
                                                          const float clamp_indirect)
{
  if (bounce <= 0) {
    return clamp_direct;
  }

  const bool is_pure_specular =
      (bounce > 0) && (diffuse_bounce == 0) &&
      ((path_flag & (PATH_RAY_DIFFUSE_ANCESTOR | PATH_RAY_VOLUME_PASS)) == 0U);

  if (is_pure_specular) {
    if (!(clamp_indirect > 0.0f && clamp_indirect < FLT_MAX * 0.5f)) {
      return clamp_indirect;
    }

    const float relaxed = (clamp_indirect < FLT_MAX * 0.25f) ? (4.0f * clamp_indirect) : FLT_MAX;
    if (clamp_direct > 0.0f && clamp_direct < FLT_MAX * 0.5f) {
      return max(clamp_indirect, min(clamp_direct, relaxed));
    }
    return relaxed;
  }

  return clamp_indirect;
}

#ifdef __BEVEL_SMART_CLAMP__

#  ifndef BEVEL_SMART_CLAMP_COLD
#    if defined(__KERNEL_BEVEL_CPU_VARIANT__)
#      define BEVEL_SMART_CLAMP_COLD ccl_device_forceinline
#    elif !defined(__KERNEL_GPU__)
#      define BEVEL_SMART_CLAMP_COLD ccl_attr_maybe_unused static ccl_never_inline
#    elif defined(__KERNEL_OPTIX__) || defined(__KERNEL_ONEAPI__)
#      define BEVEL_SMART_CLAMP_COLD ccl_device_inline
#    else
#      define BEVEL_SMART_CLAMP_COLD ccl_device_noinline
#    endif
#  endif

/* Cold helper invoked only behind `KERNEL_FEATURE_BEVEL_SMART_CLAMP` so stock `film_clamp_light`
 * remains untouched on CPU and zero-register-pressure on CUDA. */
BEVEL_SMART_CLAMP_COLD void bevel_smart_clamp_light_cold(KernelGlobals kg,
                                                         ccl_private Spectrum *L,
                                                         const int bounce,
                                                         const int diffuse_bounce,
                                                         const uint32_t path_flag)
{
#  ifdef __KERNEL_DEBUG_NAN__
  if (!isfinite_safe(*L)) {
    kernel_assert(!"Cycles sample with non-finite value detected");
  }
#  endif
  /* Match `film_clamp_light` finite-component guarantee. */
  *L = ensure_finite(*L);

#  ifdef __CLAMP_SAMPLE__
  const float limit = bevel_smart_clamp_effective_limit(
      bounce,
      diffuse_bounce,
      path_flag,
      kernel_data.integrator.sample_clamp_direct,
      kernel_data.integrator.sample_clamp_indirect);
  bevel_smart_clamp_spectrum(L, limit);
#  else
  (void)kg;
  (void)bounce;
  (void)diffuse_bounce;
  (void)path_flag;
#  endif
}

#endif /* __BEVEL_SMART_CLAMP__ */

CCL_NAMESPACE_END
