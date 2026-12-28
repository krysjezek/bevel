/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-PERCEPTUAL-AS -- Perceptual Tone-Mapped + Denoiser-Guide-Aware Adaptive Sampling.
 *
 * Pure portable C++/CUDA/OptiX math and render-buffer convergence helpers, kept free of
 * `KernelGlobals` and `IntegratorState` so every primitive can be unit tested directly on the
 * host while sharing 100% identical logic across CPU, CUDA, and OptiX.
 *
 * Naming invariant: every function and type starts with `bevel_` / `Bevel` so
 * `bevel_cpu_kernel_identity.py` classifies all emitted symbols as Bevel code. */

#pragma once

#include "kernel/types.h"

#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Perceptual error calibration against stock Cycles' linear-intensity error at mid-grey (c=0.18).
 * Keeps raw (non-denoised) mid-grey sample budgets neutral while tightening dark shadow gradients
 * via Weber-Fechner sensitivity and compressing clipped HDR highlights via Reinhard-sRGB. */
#define BEVEL_AS_ERROR_CALIBRATION 4.0f
#define BEVEL_AS_LUMA_WEIGHT 0.70f
#define BEVEL_AS_CHROMA_WEIGHT 0.30f

/* Lifted dark-shadow toe on Reinhard-sRGB OETF (BV-PERCEPTUAL-AS-V2): avoids excessive sample
 * allocation on near-black shadow noise while remaining strictly monotonic with T(0)=0, T(+inf)=1.
 * u0 = 0.008 / 1.008 = 0.007936508 > 0.0031308 (branch-free power segment). */
#define BEVEL_AS_SHADOW_TOE 0.008f
#define BEVEL_AS_SHADOW_TOE_T0 0.085636505f
#define BEVEL_AS_SHADOW_TOE_INV_SPAN 1.09365696f

/* 3x3 trimmed / Huber firefly pooling weights. */
#define BEVEL_AS_HUBER_MULT 2.5f
#define BEVEL_AS_SMOOTH_CENTER_WEIGHT 0.65f
#define BEVEL_AS_EDGE_CENTER_WEIGHT 0.85f

/* Denoiser-guide headroom modulation (active ONLY when DENOISING_PASS_BEVEL_DENOISE_ACTIVE). */
#define BEVEL_AS_DENOISE_HEADROOM_MAX 1.45f
#define BEVEL_AS_EDGE_THRESHOLD_SCALE 1.00f
#define BEVEL_AS_ALBEDO_EDGE_GAIN 4.0f
#define BEVEL_AS_NORMAL_EDGE_GAIN 3.0f
#define BEVEL_AS_NORMAL_SUBPIXEL_MIN_LEN 0.7f
#define BEVEL_AS_SPECULAR_ROUGHNESS_GUARD 0.25f

/* Sky & smooth world-volume guide-edge disambiguation (BV-PERCEPTUAL-AS-V2). */
#define BEVEL_AS_SKY_NORMAL_EPS 1e-3f
#define BEVEL_AS_SKY_LEN_DIFF_MAX 0.05f
#define BEVEL_AS_VOL_LEN_DIFF_MAX 0.15f
#define BEVEL_AS_VOL_NRM_DIFF_MAX 0.02f
#define BEVEL_AS_VOL_VIEW_Z_MAX -0.995f
#define BEVEL_AS_LEN_SILHOUETTE_MIN 0.15f
#define BEVEL_AS_LEN_SILHOUETTE_GAIN 4.0f

/* Depth-of-field adaptive sampling via analytical pixel Circle-of-Confusion (BV-DOF-ADAPTIVE). */
#define BEVEL_AS_DOF_COC_START_PX 1.5f
#define BEVEL_AS_DOF_COC_FULL_PX 8.0f
#define BEVEL_AS_DOF_EDGE_ATTEN 0.5f
#define BEVEL_AS_DOF_THRESHOLD_MAX 1.35f
#define BEVEL_AS_DOF_THRESHOLD_CAP 1.90f

/* Viewport-only radial focus-priority adaptive sampling (BV-VP-FOCUS-AS).
 * Carried in bit 0 of unused `KernelIntegrator::pad1` (zero `KernelData` ABI change;
 * always 0 in F12 final renders and Stock Cycles mode). */
#ifndef BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS
#  define BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS (1 << 0)
#endif
#define BEVEL_AS_VP_FOCUS_R_START 0.35f
#define BEVEL_AS_VP_FOCUS_R_END 0.85f
#define BEVEL_AS_VP_FOCUS_MAX_SCALE 1.85f
#define BEVEL_AS_VP_FOCUS_THRESHOLD_CAP 2.00f

/* --------------------------------------------------------------------
 * Display-referred Reinhard-sRGB perceptual OETF & error metric.
 */

/* Smooth display-referred Reinhard-sRGB transfer with lifted dark-shadow toe mapping
 * non-negative linear radiance into [0, 1]. Negative, zero, and NaN values clamp cleanly to 0.0f;
 * +Inf saturates to 1.0f. */
ccl_device_inline float bevel_as_reinhard_srgb_scalar(const float c)
{
  if (!(c > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(c)) {
    return 1.0f;
  }
  const float ct = c + BEVEL_AS_SHADOW_TOE;
  const float u = ct / (1.0f + ct);
  const float t_raw = 1.055f * powf(u, 1.0f / 2.4f) - 0.055f;
  return saturatef((t_raw - BEVEL_AS_SHADOW_TOE_T0) * BEVEL_AS_SHADOW_TOE_INV_SPAN);
}

ccl_device_inline float3 bevel_as_reinhard_srgb_rgb(const float3 c)
{
  return make_float3(bevel_as_reinhard_srgb_scalar(c.x),
                     bevel_as_reinhard_srgb_scalar(c.y),
                     bevel_as_reinhard_srgb_scalar(c.z));
}

/* Perceptual difference between exposure-normalized linear radiance estimates `linear_all`
 * (combined mean) and `linear_aux` (even-sample auxiliary mean), weighted by working-space
 * luminance (`rgb_to_y`) and chromaticity. Guaranteed finite and in [0, BEVEL_AS_ERROR_CALIBRATION]. */
ccl_device_inline float bevel_as_perceptual_error(const float3 linear_all,
                                                  const float3 linear_aux,
                                                  const float3 rgb_to_y)
{
  const float3 t_all = bevel_as_reinhard_srgb_rgb(linear_all);
  const float3 t_aux = bevel_as_reinhard_srgb_rgb(linear_aux);
  const float3 diff = t_all - t_aux;
  const float3 abs_diff = fabs(diff);
  const float e_luma = fabsf(dot(diff, rgb_to_y));
  const float e_chroma = average(abs_diff);
  const float err = BEVEL_AS_ERROR_CALIBRATION *
                    (BEVEL_AS_LUMA_WEIGHT * e_luma + BEVEL_AS_CHROMA_WEIGHT * e_chroma);
  return isfinite_safe(err) ? max(err, 0.0f) : 0.0f;
}

/* --------------------------------------------------------------------
 * Zero-sort 9-tap trimmed / Huber firefly pooling.
 */

struct BevelASTrimmedPool {
  float sum_e;
  float max1;
  float max2;
  int count;
};

ccl_device_inline BevelASTrimmedPool bevel_as_pool_init()
{
  BevelASTrimmedPool pool;
  pool.sum_e = 0.0f;
  pool.max1 = 0.0f;
  pool.max2 = 0.0f;
  pool.count = 0;
  return pool;
}

ccl_device_inline void bevel_as_pool_add(ccl_private BevelASTrimmedPool *pool, const float e)
{
  if (!(e >= 0.0f) || !isfinite_safe(e)) {
    return;
  }
  pool->sum_e += e;
  if (e >= pool->max1) {
    pool->max2 = pool->max1;
    pool->max1 = e;
  }
  else if (e > pool->max2) {
    pool->max2 = e;
  }
  ++pool->count;
}

/* Trimmed neighborhood mean dropping the two largest taps so up to two isolated fireflies in a
 * 3x3 window cannot inflate neighborhood error. Falls back to `fallback_e` when fewer than 3
 * valid taps were accumulated. */
ccl_device_inline float bevel_as_pool_trimmed_mean(const BevelASTrimmedPool pool,
                                                   const float fallback_e)
{
  if (pool.count < 3) {
    return fallback_e;
  }
  const float trimmed_sum = max(pool.sum_e - pool.max1 - pool.max2, 0.0f);
  return trimmed_sum / (float)(pool.count - 2);
}

/* Blend Huber-capped smooth error and edge-preserving detail error according to `guide_edge`. */
ccl_device_inline float bevel_as_pool_combine(const float e_center,
                                              const float e_trim,
                                              const float threshold,
                                              const float guide_edge)
{
  const float t = max(threshold, 0.0f);
  const float e_center_huber = min(e_center, BEVEL_AS_HUBER_MULT * max(e_trim, t));
  const float e_smooth = BEVEL_AS_SMOOTH_CENTER_WEIGHT * e_center_huber +
                         (1.0f - BEVEL_AS_SMOOTH_CENTER_WEIGHT) * e_trim;
  const float e_edge = BEVEL_AS_EDGE_CENTER_WEIGHT * e_center +
                       (1.0f - BEVEL_AS_EDGE_CENTER_WEIGHT) * e_trim;
  return mix(e_smooth, e_edge, saturatef(guide_edge));
}

/* Flat-region isolated denoised firefly guard (BV-PERCEPTUAL-AS-V3):
 * After 64+ samples on flat/smooth regions (guide_edge < 0.25) where the 3x3 trimmed
 * neighborhood is already well below threshold (e_trim < 0.5 * threshold), an isolated
 * single-pixel glint/firefly (which OIDN effortlessly removes) is capped at 1.8 * max(e_trim, t)
 * so 0.65 * 1.8 * t + 0.35 * 0.5 * t = 1.345 * t < 1.45 * t allows clean convergence.
 * Edges (guide_edge >= 0.25), low sample counts (< 64), and non-denoised renders are untouched. */
ccl_device_inline float bevel_as_denoise_firefly_cap(const float e_center,
                                                     const float e_trim,
                                                     const float threshold,
                                                     const float guide_edge,
                                                     const bool denoise_active,
                                                     const float sample_c)
{
  if (denoise_active && sample_c >= 64.0f && guide_edge < 0.25f) {
    const float t = max(threshold, 0.0f);
    if (e_trim < 0.5f * t) {
      return min(e_center, 1.8f * max(e_trim, t));
    }
  }
  return e_center;
}

/* --------------------------------------------------------------------
 * Denoiser-guide edge detection & conservative headroom modulation.
 */

ccl_device_inline float bevel_as_guide_albedo_diff(const float3 alb_c, const float3 alb_p)
{
  if (!isfinite_safe(alb_c) || !isfinite_safe(alb_p)) {
    return 1.0f;
  }
  return len_squared(alb_p - alb_c);
}

/* Length-aware normal discontinuity: treats sky-vs-sky (`len < 1e-3`) as smooth (0.0f),
 * sky-vs-geometry as a silhouette edge proportional to geometry coverage, and geometry-vs-geometry
 * as angular deviation `1 - dot(n_p, n_c)`. */
ccl_device_inline float bevel_as_guide_normal_diff_len(const float3 nrm_c_unit,
                                                       const float nrm_c_len,
                                                       const float3 nrm_p_unit,
                                                       const float nrm_p_len)
{
  if (!isfinite_safe(nrm_c_unit) || !isfinite_safe(nrm_p_unit) || !isfinite_safe(nrm_c_len) ||
      !isfinite_safe(nrm_p_len))
  {
    return 1.0f;
  }
  const bool c_is_sky = (nrm_c_len < BEVEL_AS_SKY_NORMAL_EPS);
  const bool p_is_sky = (nrm_p_len < BEVEL_AS_SKY_NORMAL_EPS);
  if (c_is_sky && p_is_sky) {
    return 0.0f;
  }
  if (c_is_sky || p_is_sky) {
    return saturatef(max(nrm_c_len, nrm_p_len) * 2.0f);
  }
  return clamp(1.0f - dot(nrm_p_unit, nrm_c_unit), 0.0f, 2.0f);
}

ccl_device_inline float bevel_as_guide_normal_diff(const float3 nrm_c_unit, const float3 nrm_p)
{
  if (!isfinite_safe(nrm_c_unit) || !isfinite_safe(nrm_p)) {
    return 1.0f;
  }
  const float nrm_c_len = len(nrm_c_unit);
  const float nrm_p_len = len(nrm_p);
  const float3 nrm_p_unit = (nrm_p_len >= BEVEL_AS_SKY_NORMAL_EPS) ? (nrm_p / nrm_p_len) :
                                                                     zero_float3();
  return bevel_as_guide_normal_diff_len(nrm_c_unit, nrm_c_len, nrm_p_unit, nrm_p_len);
}

/* Combine maximum neighborhood albedo and normal discontinuities into a [0, 1] edge indicator.
 * Sub-pixel geometry / silhouettes (where sample-averaged normal length shrinks below 0.7) clamp
 * immediately to 1.0 unless the neighborhood is uniform sky (`nrm_c_len < 1e-3 && max_nrm_len_diff
 * < 0.05`) or smooth world-volume scatter (`is_smooth_volume`). `max_nrm_len_diff < 0` is a
 * backwards-compatible sentinel meaning neighbor length variation was not supplied. */
ccl_device_inline float bevel_as_compute_guide_edge(const bool have_albedo,
                                                    const float max_alb_diff,
                                                    const bool have_normal,
                                                    const float nrm_c_len,
                                                    const float max_nrm_diff,
                                                    const float max_nrm_len_diff = -1.0f,
                                                    const bool is_smooth_volume = false)
{
  if (!have_albedo && !have_normal) {
    return 0.0f;
  }
  const bool have_len_diff = isfinite_safe(max_nrm_len_diff) && (max_nrm_len_diff >= 0.0f);
  if (have_normal) {
    if (!isfinite_safe(nrm_c_len) || !(nrm_c_len >= 0.0f)) {
      return 1.0f;
    }
    const bool is_smooth_sky = (nrm_c_len < BEVEL_AS_SKY_NORMAL_EPS) && have_len_diff &&
                               (max_nrm_len_diff < BEVEL_AS_SKY_LEN_DIFF_MAX);
    if (nrm_c_len < BEVEL_AS_NORMAL_SUBPIXEL_MIN_LEN && !is_smooth_sky && !is_smooth_volume) {
      return 1.0f;
    }
  }
  float edge = 0.0f;
  if (have_albedo) {
    const float a_term = isfinite_safe(max_alb_diff) ? (max_alb_diff * BEVEL_AS_ALBEDO_EDGE_GAIN) :
                                                       1.0f;
    edge = max(edge, a_term);
  }
  if (have_normal) {
    const float n_term = isfinite_safe(max_nrm_diff) ? (max_nrm_diff * BEVEL_AS_NORMAL_EDGE_GAIN) :
                                                       1.0f;
    edge = max(edge, n_term);
    if (!isfinite_safe(max_nrm_len_diff)) {
      edge = 1.0f;
    }
    else if (have_len_diff && max_nrm_len_diff >= BEVEL_AS_LEN_SILHOUETTE_MIN) {
      edge = max(edge, max_nrm_len_diff * BEVEL_AS_LEN_SILHOUETTE_GAIN);
    }
  }
  return saturatef(edge);
}

/* Compute effective convergence threshold. Strictly equals `threshold` whenever master denoising
 * is inactive or no guide passes are present. When active, conservatively relaxes threshold on
 * flat smooth-normal low-albedo-gradient regions while tightening on edges and protecting low-
 * roughness specular reflections. */
ccl_device_inline float bevel_as_effective_threshold(const float threshold,
                                                     const bool denoise_active,
                                                     const bool have_any_guide,
                                                     const float guide_edge,
                                                     const bool have_roughness,
                                                     const float roughness_c)
{
  if (!(threshold > 0.0f) || !isfinite_safe(threshold)) {
    return 0.0f;
  }
  if (!denoise_active || !have_any_guide) {
    return threshold;
  }
  float headroom_max = BEVEL_AS_DENOISE_HEADROOM_MAX;
  if (have_roughness) {
    const float rough_factor = isfinite_safe(roughness_c) ?
                                   saturatef(roughness_c / BEVEL_AS_SPECULAR_ROUGHNESS_GUARD) :
                                   0.0f;
    headroom_max = mix(1.0f, headroom_max, rough_factor);
  }
  const float scale = mix(headroom_max, BEVEL_AS_EDGE_THRESHOLD_SCALE, saturatef(guide_edge));
  return threshold * scale;
}

/* --------------------------------------------------------------------
 * Analytical Depth-of-Field Circle-of-Confusion (BV-DOF-ADAPTIVE).
 */

/* Compute per-pixel Circle-of-Confusion scale factor from camera intrinsics.
 * For perspective cameras, normalizes the `rastertocamera` pixel pitch by `fabsf(p0.z)` (which
 * equals `nearclip`) to obtain the exact angular pixel width at `z = 1`. For orthographic cameras,
 * uses the world-space pixel width directly. Returns 0.0f when DOF is inactive or unsupported. */
ccl_device_inline float bevel_as_compute_dof_coc_scale(
    const int cam_type,
    const float aperturesize,
    const float focaldistance,
    const ccl_private ProjectionTransform *rastertocamera)
{
  if ((cam_type != CAMERA_PERSPECTIVE && cam_type != CAMERA_ORTHOGRAPHIC) ||
      !(aperturesize > 0.0f) || !isfinite_safe(aperturesize) || !(focaldistance > 1e-5f) ||
      !isfinite_safe(focaldistance))
  {
    return 0.0f;
  }
  const float3 p0 = transform_perspective(rastertocamera, make_float3(0.0f, 0.0f, 0.0f));
  const float3 px = transform_perspective(rastertocamera, make_float3(1.0f, 0.0f, 0.0f));
  const float3 py = transform_perspective(rastertocamera, make_float3(0.0f, 1.0f, 0.0f));
  float pixel_scale = 0.5f * (len(px - p0) + len(py - p0));
  if (cam_type == CAMERA_PERSPECTIVE) {
    const float p0_z = fabsf(p0.z);
    pixel_scale = (p0_z > 1e-8f) ? (pixel_scale / p0_z) : 0.0f;
  }
  if (!(pixel_scale > 1e-8f) || !isfinite_safe(pixel_scale)) {
    return 0.0f;
  }
  const float coc_scale = (2.0f * aperturesize) / (pixel_scale * focaldistance);
  return isfinite_safe(coc_scale) ? coc_scale : 0.0f;
}

/* Analytical pixel Circle-of-Confusion diameter at camera depth `depth`. */
ccl_device_inline float bevel_as_dof_coc_px(const float depth,
                                            const float focal_dist,
                                            const float coc_scale,
                                            const int is_ortho)
{
  if (!(coc_scale > 0.0f) || !isfinite_safe(coc_scale) || isnan_safe(depth) || !(depth > 0.0f) ||
      !(focal_dist > 0.0f) || !isfinite_safe(focal_dist))
  {
    return 0.0f;
  }
  if (!isfinite_safe(depth) || depth >= FLT_MAX * 0.5f) {
    return is_ortho ? 0.0f : coc_scale;
  }
  if (is_ortho) {
    return coc_scale * fabsf(depth - focal_dist);
  }
  return coc_scale * (fabsf(depth - focal_dist) / depth);
}

/* --------------------------------------------------------------------
 * Viewport-only radial focus-priority threshold scaling (BV-VP-FOCUS-AS).
 */

/* Radial focus-priority threshold scale for interactive viewport rendering (`BV-VP-FOCUS-AS`).
 * Normalizes pixel center into `[-1, 1]` relative to `(full_x, full_y, full_width, full_height)`
 * so the focal center (`r <= 0.35`) stays at exact `1.0f` and smoothly relaxes periphery
 * (`r >= 0.85`) up to `1.85f` via C1 cubic smoothstep. Degenerate dimensions return `1.0f`. */
ccl_device_inline float bevel_as_vp_focus_scale(const int x,
                                                const int y,
                                                const int full_x,
                                                const int full_y,
                                                const int full_width,
                                                const int full_height)
{
  if (full_width <= 0 || full_height <= 0) {
    return 1.0f;
  }
  const float fw = max((float)full_width, 1.0f);
  const float fh = max((float)full_height, 1.0f);
  const float nx = ((float)(x - full_x) + 0.5f) / fw * 2.0f - 1.0f;
  const float ny = ((float)(y - full_y) + 0.5f) / fh * 2.0f - 1.0f;
  const float r = sqrtf(nx * nx + ny * ny);
  if (!isfinite_safe(r)) {
    return 1.0f;
  }
  const float t = saturatef((r - BEVEL_AS_VP_FOCUS_R_START) /
                            (BEVEL_AS_VP_FOCUS_R_END - BEVEL_AS_VP_FOCUS_R_START));
  const float s = t * t * (3.0f - 2.0f * t);
  return mix(1.0f, BEVEL_AS_VP_FOCUS_MAX_SCALE, s);
}

/* --------------------------------------------------------------------
 * Race-free fused 9-tap render-buffer convergence check.
 */

struct BevelAdaptiveBufferDesc {
  int pass_stride;
  int pass_combined;
  int pass_adaptive_aux_buffer;
  int pass_sample_count;
  int pass_denoising_albedo;
  int pass_denoising_normal;
  int pass_denoising_roughness;
  int denoising_pass_options_flag;
  float exposure;
  float3 rgb_to_y;
  int pass_denoising_depth = PASS_UNUSED;
  float dof_focal_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  int dof_is_ortho = 0;
  /* BEVEL: BV-VP-FOCUS-AS begin */
  int vp_focus_as = 0;
  int vp_focus_full_x = 0;
  int vp_focus_full_y = 0;
  int vp_focus_full_width = 0;
  int vp_focus_full_height = 0;
  /* BEVEL: BV-VP-FOCUS-AS end */
};

ccl_device_inline float3 bevel_as_read_float3(const ccl_global float *ccl_restrict ptr)
{
  return make_float3(ptr[0], ptr[1], ptr[2]);
}

/* Fused perceptual + 3x3 trimmed/Huber + denoiser-guide-aware convergence check.
 *
 * Thread-safety invariant: neighbor reads touch ONLY `pass_combined.xyz`,
 * `pass_adaptive_aux_buffer.xyz` (NEVER `.w`!), `pass_sample_count`, and (when
 * `DENOISING_PASS_BEVEL_DENOISE_ACTIVE`) denoising guide passes. Only `(x, y)` itself reads or
 * writes `pass_adaptive_aux_buffer + 3` (`A.w`), so parallel GPU execution and CPU row-parallel
 * `convergence_check` + `filter_x` are strictly data-race-free. */
ccl_device_inline bool bevel_as_convergence_check_buffer(const BevelAdaptiveBufferDesc desc,
                                                         ccl_global float *render_buffer,
                                                         const int x,
                                                         const int y,
                                                         const int sx,
                                                         const int sy,
                                                         const int sw,
                                                         const int sh,
                                                         const float threshold,
                                                         const int reset,
                                                         const int offset,
                                                         const int stride)
{
  const int render_pixel_index = offset + x + y * stride;
  ccl_global float *buffer = render_buffer +
                             (uint64_t)render_pixel_index * (uint64_t)desc.pass_stride;

  const uint aux_w_offset = (uint)desc.pass_adaptive_aux_buffer + 3u;
  if (!reset && buffer[aux_w_offset] != 0.0f) {
    /* Already converged; early out before reading neighbors or doing math. */
    return true;
  }

  const float sample_c = (float)__float_as_uint(buffer[desc.pass_sample_count]);
  if (!(sample_c > 0.0f)) {
    buffer[aux_w_offset] = 0.0f;
    return false;
  }

  const float exposure = (desc.exposure > 0.0f && isfinite_safe(desc.exposure)) ? desc.exposure :
                                                                                  0.0f;
  const float inv_sample_c = 1.0f / sample_c;
  const float scale_c = exposure * inv_sample_c;

  const float3 I_c = bevel_as_read_float3(buffer + desc.pass_combined);
  const float3 A_c = bevel_as_read_float3(buffer + desc.pass_adaptive_aux_buffer);
  const float e_c = bevel_as_perceptual_error(I_c * scale_c, A_c * scale_c, desc.rgb_to_y);

  const bool denoise_active = (desc.denoising_pass_options_flag &
                               DENOISING_PASS_BEVEL_DENOISE_ACTIVE) != 0;
  const bool have_albedo = denoise_active && (desc.pass_denoising_albedo != PASS_UNUSED);
  const bool have_normal = denoise_active && (desc.pass_denoising_normal != PASS_UNUSED);
  const bool have_roughness = denoise_active && (desc.pass_denoising_roughness != PASS_UNUSED);

  float3 alb_c = zero_float3();
  if (have_albedo) {
    alb_c = bevel_as_read_float3(buffer + desc.pass_denoising_albedo) * inv_sample_c;
  }

  float nrm_c_len = 1.0f;
  float3 nrm_c_unit = zero_float3();
  float max_nrm_diff = 0.0f;
  float max_nrm_len_diff = 0.0f;
  if (have_normal) {
    const float3 nrm_c = bevel_as_read_float3(buffer + desc.pass_denoising_normal) * inv_sample_c;
    if (isfinite_safe(nrm_c)) {
      nrm_c_len = len(nrm_c);
      nrm_c_unit = (nrm_c_len >= BEVEL_AS_SKY_NORMAL_EPS) ? (nrm_c / nrm_c_len) : zero_float3();
    }
    else {
      nrm_c_len = 0.0f;
      max_nrm_diff = 1.0f;
      max_nrm_len_diff = 1.0f;
    }
  }

  float roughness_c = 1.0f;
  if (have_roughness) {
    roughness_c = buffer[desc.pass_denoising_roughness] * inv_sample_c;
  }

  const bool have_dof_depth = denoise_active && (desc.pass_denoising_depth != PASS_UNUSED) &&
                              (desc.dof_coc_scale > 0.0f) && isfinite_safe(desc.dof_coc_scale) &&
                              (desc.dof_focal_distance > 0.0f) &&
                              isfinite_safe(desc.dof_focal_distance);
  float min_coc_px = 0.0f;
  if (have_dof_depth) {
    const float raw_depth_c = buffer[desc.pass_denoising_depth];
    const float depth_c = (raw_depth_c >= FLT_MAX * 0.5f || !isfinite_safe(raw_depth_c)) ?
                              raw_depth_c :
                              (raw_depth_c * inv_sample_c);
    min_coc_px = bevel_as_dof_coc_px(
        depth_c, desc.dof_focal_distance, desc.dof_coc_scale, desc.dof_is_ortho);
  }

  BevelASTrimmedPool pool = bevel_as_pool_init();
  bevel_as_pool_add(&pool, e_c);

  float max_alb_diff = 0.0f;

  const int min_x = max(x - 1, sx);
  const int max_x = min(x + 1, sx + sw - 1);
  const int min_y = max(y - 1, sy);
  const int max_y = min(y + 1, sy + sh - 1);

  for (int ny = min_y; ny <= max_y; ++ny) {
    for (int nx = min_x; nx <= max_x; ++nx) {
      if (nx == x && ny == y) {
        continue;
      }

      const int nbr_pixel_index = offset + nx + ny * stride;
      const ccl_global float *nbr_buffer = render_buffer +
                                           (uint64_t)nbr_pixel_index * (uint64_t)desc.pass_stride;

      const float sample_p = (float)__float_as_uint(nbr_buffer[desc.pass_sample_count]);
      if (!(sample_p > 0.0f)) {
        continue;
      }

      const float inv_sample_p = 1.0f / sample_p;
      const float scale_p = exposure * inv_sample_p;

      /* Read ONLY .xyz (never A.w!) to remain strictly race-free against concurrent writers. */
      const float3 I_p = bevel_as_read_float3(nbr_buffer + desc.pass_combined);
      const float3 A_p = bevel_as_read_float3(nbr_buffer + desc.pass_adaptive_aux_buffer);
      const float e_p = bevel_as_perceptual_error(I_p * scale_p, A_p * scale_p, desc.rgb_to_y);
      bevel_as_pool_add(&pool, e_p);

      if (have_albedo) {
        const float3 alb_p = bevel_as_read_float3(nbr_buffer + desc.pass_denoising_albedo) *
                             inv_sample_p;
        max_alb_diff = max(max_alb_diff, bevel_as_guide_albedo_diff(alb_c, alb_p));
      }
      if (have_normal) {
        const float3 nrm_p = bevel_as_read_float3(nbr_buffer + desc.pass_denoising_normal) *
                             inv_sample_p;
        if (!isfinite_safe(nrm_p)) {
          max_nrm_diff = 1.0f;
          max_nrm_len_diff = 1.0f;
        }
        else {
          const float nrm_p_len = len(nrm_p);
          const float3 nrm_p_unit = (nrm_p_len >= BEVEL_AS_SKY_NORMAL_EPS) ? (nrm_p / nrm_p_len) :
                                                                             zero_float3();
          max_nrm_diff = max(
              max_nrm_diff,
              bevel_as_guide_normal_diff_len(nrm_c_unit, nrm_c_len, nrm_p_unit, nrm_p_len));
          max_nrm_len_diff = max(max_nrm_len_diff, fabsf(nrm_p_len - nrm_c_len));
        }
      }
      if (have_dof_depth) {
        const float raw_depth_p = nbr_buffer[desc.pass_denoising_depth];
        const float depth_p = (raw_depth_p >= FLT_MAX * 0.5f || !isfinite_safe(raw_depth_p)) ?
                                  raw_depth_p :
                                  (raw_depth_p * inv_sample_p);
        const float coc_p = bevel_as_dof_coc_px(
            depth_p, desc.dof_focal_distance, desc.dof_coc_scale, desc.dof_is_ortho);
        min_coc_px = min(min_coc_px, coc_p);
      }
    }
  }

  const bool is_smooth_vol = have_normal && (nrm_c_len >= BEVEL_AS_SKY_NORMAL_EPS) &&
                             (nrm_c_len < BEVEL_AS_NORMAL_SUBPIXEL_MIN_LEN) &&
                             (nrm_c_unit.z < BEVEL_AS_VOL_VIEW_Z_MAX) &&
                             (max_nrm_len_diff < BEVEL_AS_VOL_LEN_DIFF_MAX) &&
                             (max_nrm_diff < BEVEL_AS_VOL_NRM_DIFF_MAX);

  float guide_edge = bevel_as_compute_guide_edge(have_albedo,
                                                 max_alb_diff,
                                                 have_normal,
                                                 nrm_c_len,
                                                 max_nrm_diff,
                                                 have_normal ? max_nrm_len_diff : 0.0f,
                                                 is_smooth_vol);
  const float dof_blur = have_dof_depth ?
                             saturatef((min_coc_px - BEVEL_AS_DOF_COC_START_PX) /
                                       (BEVEL_AS_DOF_COC_FULL_PX - BEVEL_AS_DOF_COC_START_PX)) :
                             0.0f;
  if (dof_blur > 0.0f) {
    guide_edge *= (1.0f - BEVEL_AS_DOF_EDGE_ATTEN * dof_blur);
  }
  const float e_trim = bevel_as_pool_trimmed_mean(pool, e_c);
  const float e_center_eff = bevel_as_denoise_firefly_cap(
      e_c, e_trim, threshold, guide_edge, denoise_active, sample_c);
  const float e_pooled = bevel_as_pool_combine(e_center_eff, e_trim, threshold, guide_edge);
  float eff_threshold = bevel_as_effective_threshold(
      threshold, denoise_active, have_albedo || have_normal, guide_edge, have_roughness, roughness_c);
  if (dof_blur > 0.0f && eff_threshold > 0.0f) {
    eff_threshold = min(eff_threshold * mix(1.0f, BEVEL_AS_DOF_THRESHOLD_MAX, dof_blur),
                        threshold * BEVEL_AS_DOF_THRESHOLD_CAP);
  }
  /* BEVEL: BV-VP-FOCUS-AS begin */
  if (desc.vp_focus_as != 0 && eff_threshold > 0.0f) {
    const bool have_full = (desc.vp_focus_full_width > 0 && desc.vp_focus_full_height > 0);
    const int focus_x = have_full ? desc.vp_focus_full_x : sx;
    const int focus_y = have_full ? desc.vp_focus_full_y : sy;
    const int focus_w = have_full ? desc.vp_focus_full_width : sw;
    const int focus_h = have_full ? desc.vp_focus_full_height : sh;
    const float vp_scale = bevel_as_vp_focus_scale(x, y, focus_x, focus_y, focus_w, focus_h);
    eff_threshold = min(eff_threshold * vp_scale, threshold * BEVEL_AS_VP_FOCUS_THRESHOLD_CAP);
  }
  /* BEVEL: BV-VP-FOCUS-AS end */

  const bool did_converge = (e_pooled < eff_threshold);
  buffer[aux_w_offset] = did_converge ? 1.0f : 0.0f;
  return did_converge;
}

CCL_NAMESPACE_END
