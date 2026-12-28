/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-TURBO-TRANSPORT & BV-FAST-VOLUME-INDIRECT -- Self-contained pure math and policy
 * helpers for:
 *   1. Unbiased throughput-weighted stochastic shadow Russian Roulette (works with Light Tree ON
 *      or OFF without reading `shadow_path.bsdf_eval_average`, 0% mean bias, bounded contribution
 *      eliminating fireflies).
 *   2. Bounce-1+ unbiased aggressive Russian Roulette (respecting explicit `min_bounce > 1` and
 *      `PATH_RAY_TRANSPARENT`, never touching primary `bounce == 0`) + Glass TIR unbiased exit RR
 *      on backfacing trapped internal reflections.
 *   3. Dual-engine fast volume indirect (null-scattering step budget + fast N=1 jittered
 *      Beer-Lambert shadow/equiangular transmittance + unbiased early volume RR, and ray-marching
 *      step-size escalation on shadow and indirect bounces while keeping primary rays 100% sharp).
 *
 * Portable across CUDA, OptiX, HIP, Metal, oneAPI, and CPU: uses only 32-bit integer and float
 * arithmetic, `roundf`, `min`, `max`, `clamp`, `fabs`, `isfinite_safe`; no `double`, recursion,
 * function pointers, atomics, or `std::`. */

#pragma once

#include "kernel/types.h"
#include "util/math.h"

#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  ifndef __KERNEL_FEATURES__
#    ifndef __BEVEL_TURBO_TRANSPORT__
#      define __BEVEL_TURBO_TRANSPORT__
#    endif
#    ifndef __BEVEL_FAST_VOLUME_INDIRECT__
#      define __BEVEL_FAST_VOLUME_INDIRECT__
#    endif
#  endif
#  ifndef KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT
#    define KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT (1ULL << 60ULL)
#  endif
#  ifndef KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT
#    define KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT (1ULL << 61ULL)
#  endif
#endif

/* On GPU (`__KERNEL_BEVEL_VARIANT__` only) and the dedicated Bevel CPU megakernel
 * (`__KERNEL_BEVEL_CPU_VARIANT__`), inline helpers for zero call overhead.
 * On stock CPU, keep runtime-gated `bevel_*` dispatch helpers out-of-line (`ccl_never_inline`) so
 * stock functions retain verbatim codegen when Bevel features are off and emit an explicit `call`
 * to Bevel code for `bevel_cpu_kernel_identity.py`. */
#if defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_CPU_VARIANT__)
#  define bevel_turbo_func ccl_device_forceinline
#else
#  define bevel_turbo_func ccl_attr_maybe_unused static ccl_never_inline
#endif

CCL_NAMESPACE_BEGIN

/* Reserved unused PRNG dimensions within `PRNG_BOUNCE_NUM` (16); highest stock dimension is 12
 * (`PRNG_WAVELENGTH`). */
#define BEVEL_PRNG_GLASS_TIR_TERMINATE 13
#define BEVEL_PRNG_VOLUME_SHADOW_RR 14
#define BEVEL_PRNG_SUBSURFACE_RR 15

/* Tuning constants for Glass TIR exit, Fast Volume Indirect, and SSS Russian Roulette. */
#define BEVEL_GLASS_TIR_MAX_THROUGHPUT 0.08f
#define BEVEL_VOLUME_SHADOW_MAX_STEPS 64
#define BEVEL_VOLUME_INDIRECT_MAX_STEPS 64
#define BEVEL_VOLUME_INDIRECT_DEEP_MAX_STEPS 32
#define BEVEL_VOLUME_SHADOW_RR_THRESHOLD 0.02f
#define BEVEL_SSS_RR_START_BOUNCE 16

/* -------------------------------------------------------------------- */
/* Win 1: Unbiased Throughput-Weighted Stochastic Shadow RR             */
/* -------------------------------------------------------------------- */

/* Effective inverse RR threshold for shadow rays:
 * - Primary bounce (`bounce == 0`): gentler `base_inv_threshold` (e.g. 200.0 => cutoff 0.005).
 * - Indirect bounces (`bounce >= 1`): 4x higher cutoff (`0.25 * base_inv_threshold`, e.g. 50.0 =>
 *   cutoff 0.02), culling weak indirect shadow rays with 0% mean bias and bounded max weight. */
ccl_device_inline float bevel_turbo_shadow_rr_inv_threshold(const uint bounce,
                                                            const float base_inv_threshold)
{
  if (!(base_inv_threshold > 0.0f)) {
    return 0.0f;
  }
  return (bounce == 0) ? base_inv_threshold : (0.25f * base_inv_threshold);
}

/* Compute shadow-ray survival probability `p` in [0, 1] from full expected contribution
 * `contrib = path_throughput * bsdf_and_light_eval`.
 * Returns `1.0f` when RR is disabled or contribution is non-finite / above cutoff.
 * Returns `0.0f` when contribution is zero (safe immediate cull). */
ccl_device_inline float bevel_turbo_shadow_rr_probability(const Spectrum contrib,
                                                          const uint bounce,
                                                          const float base_inv_threshold)
{
  const float inv_thresh = bevel_turbo_shadow_rr_inv_threshold(bounce, base_inv_threshold);
  if (!(inv_thresh > 0.0f)) {
    return 1.0f;
  }

  const float max_contrib = reduce_max(fabs(contrib));
  if (!(max_contrib > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(max_contrib)) {
    return 1.0f;
  }

  const float p = max_contrib * inv_thresh;
  return (p < 1.0f) ? p : 1.0f;
}

/* Pure, host-testable shadow RR decision.
 * Returns `true` if the shadow ray should be terminated (skipped).
 * Returns `false` if the ray survives, writing the exact unbiased multiplier (`1.0f / p`, or
 * `1.0f` when `p >= 1.0f`) to `*r_inv_weight`. */
ccl_device_inline bool bevel_turbo_shadow_rr_decide(const Spectrum contrib,
                                                    const uint bounce,
                                                    const float base_inv_threshold,
                                                    const float rand_terminate,
                                                    ccl_private float *ccl_restrict r_inv_weight)
{
  const float p = bevel_turbo_shadow_rr_probability(contrib, bounce, base_inv_threshold);
  if (p < 1.0f) {
    if (!(p > 0.0f) || rand_terminate >= p) {
      *r_inv_weight = 0.0f;
      return true;
    }
    *r_inv_weight = 1.0f / p;
    return false;
  }

  *r_inv_weight = 1.0f;
  return false;
}

/* -------------------------------------------------------------------- */
/* Win 2: Bounce-1+ Unbiased Aggressive RR & Glass TIR Exit RR          */
/* -------------------------------------------------------------------- */

/* Pure, host-testable Bounce-1+ unbiased Russian Roulette continuation probability.
 * Note: `scene/integrator.cpp` stores `kintegrator->min_bounce = ui_min_bounce + 1`, so default
 * UI `min_bounce == 0` produces `min_bounce == 1`.
 * `sample_clamp_indirect` is the per-channel indirect clamp limit (`FLT_MAX` when unclamped, e.g.
 * `kernel_data.integrator.sample_clamp_indirect / 3.0f` when finite). Under tight finite indirect
 * clamps (`0 < sample_clamp_indirect < 20.0f`), aggressive bounce-1 RR boosts surviving throughput
 * by `1 / p` before clamping, introducing Jensen's inequality darkening
 * (`E[min(X / p, C) * 1_{xi < p}] < E[min(X, C)]`); skipping bounce-1 RR (`1.0f`) and flooring
 * bounce-2 RR at `0.5f` when `sample_clamp_indirect < 6.0f` eliminates this bias.
 * Returns `< 0.0f` to fall back to stock RR when:
 *   - `path_flag & PATH_RAY_TRANSPARENT` (transparent bounces use `transparent_min_bounce`),
 *   - `min_bounce > 1` (user explicitly demanded higher minimum bounces), or
 *   - `bounce < 1` (primary bounce 0 is never touched).
 * Otherwise returns `min(max_throughput, 0.95f)` (or `0.0f` if throughput is zero/non-positive). */
ccl_device_inline float bevel_turbo_rr_probability(const int bounce,
                                                   const int min_bounce,
                                                   const uint32_t path_flag,
                                                   const float max_throughput,
                                                   const float sample_clamp_indirect = FLT_MAX)
{
  if ((path_flag & PATH_RAY_TRANSPARENT) || min_bounce > 1 || bounce < 1) {
    return -1.0f;
  }
  if (!(max_throughput > 0.0f)) {
    return 0.0f;
  }
  if (sample_clamp_indirect > 0.0f && sample_clamp_indirect < 20.0f) {
    if (bounce == 1) {
      return 1.0f;
    }
    if (bounce == 2 && sample_clamp_indirect < 6.0f) {
      return isfinite_safe(max_throughput) ? min(max(max_throughput, 0.5f), 0.95f) : 0.95f;
    }
  }
  if (!isfinite_safe(max_throughput)) {
    return 0.95f;
  }
  return min(max_throughput, 0.95f);
}

/* Pure, host-testable Glass TIR unbiased exit RR probability.
 * Catches trapped internal reflections (`is_backfacing && transmission_bounce >= 1 &&
 * glossy_bounce >= 2 && max_throughput < 0.08f`) and returns `clamp(max_throughput * 4.0f, 0.05f,
 * 0.5f)` (or `0.0f` for zero throughput), keeping 0% mean bias via `1.0f / p` survival scaling.
 * Returns `1.0f` when the trigger condition does not hold. */
ccl_device_inline float bevel_turbo_glass_tir_rr_probability(const bool is_backfacing,
                                                             const int transmission_bounce,
                                                             const int glossy_bounce,
                                                             const float max_throughput)
{
  if (!is_backfacing || transmission_bounce < 1 || glossy_bounce < 2) {
    return 1.0f;
  }
  if (!(max_throughput > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(max_throughput) || max_throughput >= BEVEL_GLASS_TIR_MAX_THROUGHPUT) {
    return 1.0f;
  }
  return clamp(max_throughput * 4.0f, 0.05f, 0.5f);
}

/* -------------------------------------------------------------------- */
/* Win 3: Dual-Engine Fast Volume Indirect Helpers                      */
/* -------------------------------------------------------------------- */

/* Legacy ray-marching step-size multiplier:
 * - Shadow rays: 2.0x.
 * - Indirect volume rays (`bounce >= 1`): `2.0 * min(bounce, 4)` (2x, 4x, 6x, 8x).
 * - Primary volume rays (`bounce == 0`, `!is_shadow`): 1.0x (100% sharp). */
ccl_device_inline float bevel_volume_ray_marching_step_scale(const bool is_shadow,
                                                             const int bounce)
{
  if (is_shadow) {
    return 2.0f;
  }
  if (bounce >= 1) {
    return 2.0f * float(min(bounce, 4));
  }
  return 1.0f;
}

/* Apply ray-marching step escalation while preserving homogeneous `FLT_MAX` sentinel. */
ccl_device_inline float bevel_volume_ray_marching_escalate_step(const float object_step_size,
                                                                const bool is_shadow,
                                                                const int bounce)
{
  if (object_step_size == FLT_MAX || !(object_step_size > 0.0f)) {
    return object_step_size;
  }
  return object_step_size * bevel_volume_ray_marching_step_scale(is_shadow, bounce);
}

/* Number of stratified jittered Beer-Lambert samples (`N = 1`) for fast volume shadow and
 * indirect equiangular transmittance segments (0.5x step density, clamped to `[1, max_steps]`). */
ccl_device_inline int bevel_volume_fast_transmittance_steps(const float sigma_c,
                                                            const float ray_length,
                                                            const int max_steps)
{
  if (max_steps <= 1) {
    return max(max_steps, 0);
  }
  const float expected_steps = 0.5f * max(sigma_c, 0.0f) * max(ray_length, 0.0f);
  if (!isfinite_safe(expected_steps)) {
    return max_steps;
  }
  return clamp(int(roundf(expected_steps)), 1, max_steps);
}

/* Unbiased early Russian Roulette survival probability for heterogeneous volume shadow marches
 * once cumulative transmittance drops below `BEVEL_VOLUME_SHADOW_RR_THRESHOLD` (0.02). */
ccl_device_inline float bevel_volume_shadow_rr_probability(const float max_transmittance)
{
  if (!(max_transmittance > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(max_transmittance) || max_transmittance >= BEVEL_VOLUME_SHADOW_RR_THRESHOLD) {
    return 1.0f;
  }
  return clamp(max_transmittance * (0.5f / BEVEL_VOLUME_SHADOW_RR_THRESHOLD), 0.05f, 0.5f);
}

#ifdef __BEVEL_FAST_VOLUME_INDIRECT__
/* Indirect null-scattering volume step budget:
 * - Bounce 1: 64 steps (`BEVEL_VOLUME_INDIRECT_MAX_STEPS`).
 * - Bounce >= 2: 32 steps (`BEVEL_VOLUME_INDIRECT_DEEP_MAX_STEPS`). */
ccl_device_inline int bevel_volume_indirect_max_steps(const int bounce)
{
  return (bounce <= 1) ? BEVEL_VOLUME_INDIRECT_MAX_STEPS : BEVEL_VOLUME_INDIRECT_DEEP_MAX_STEPS;
}

/* Unbiased early Russian Roulette threshold for indirect null-scattering volume tracking:
 * - Bounce 1: 0.02f.
 * - Bounce >= 2: 0.10f (strictly unbiased via 1 / p scaling). */
ccl_device_inline float bevel_volume_indirect_rr_threshold(const int bounce)
{
  return (bounce <= 1) ? 0.02f : 0.10f;
}

/* Unbiased early Russian Roulette survival probability for indirect null-scattering volume rays. */
ccl_device_inline float bevel_volume_indirect_rr_probability(const float max_throughput,
                                                             const int bounce)
{
  if (!(max_throughput > 0.0f)) {
    return 0.0f;
  }
  const float thresh = bevel_volume_indirect_rr_threshold(bounce);
  if (!isfinite_safe(max_throughput) || max_throughput >= thresh) {
    return 1.0f;
  }
  return clamp(max_throughput / thresh, 0.05f, 0.5f);
}
#endif /* __BEVEL_FAST_VOLUME_INDIRECT__ */

/* -------------------------------------------------------------------- */
/* Win 4 (BV-SSS-RR): Unbiased Random-Walk Subsurface Russian Roulette  */
/* -------------------------------------------------------------------- */

/* Pure, host-testable survival probability for deep random-walk SSS bounces
 * (`bounce >= BEVEL_SSS_RR_START_BOUNCE == 16`).
 * - Returns `1.0f` for `bounce < 16` (shallow scattering walks remain 100% untouched).
 * - Returns `0.0f` for zero or non-positive / NaN throughput (safe immediate termination).
 * - Returns `0.90f` for non-finite positive throughput or non-finite alpha.
 * - Under tight indirect sample clamping (`0 < sample_clamp_indirect < 20.0f`), raises the floor
 *   from `0.15f` to `0.50f` to bound survival boost `1 / p <= 2.0` and prevent Jensen clamping
 *   darkening. */
ccl_device_inline float bevel_turbo_sss_rr_probability(const int bounce,
                                                       const float max_throughput,
                                                       const float max_alpha,
                                                       const float sample_clamp_indirect = FLT_MAX)
{
  if (bounce < BEVEL_SSS_RR_START_BOUNCE) {
    return 1.0f;
  }
  if (!(max_throughput > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(max_throughput) || !isfinite_safe(max_alpha)) {
    return 0.90f;
  }
  const float min_p = (sample_clamp_indirect > 0.0f && sample_clamp_indirect < 20.0f) ? 0.50f :
                                                                                         0.15f;
  return clamp(min(max_throughput, max_alpha), min_p, 0.90f);
}

CCL_NAMESPACE_END
