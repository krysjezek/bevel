/* SPDX-FileCopyrightText: 2026 Bevel contributors
 * SPDX-FileCopyrightText: 2021 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0 AND MIT */

/* BEVEL: BV-SMART-UPSCALE-GPU -- GPU-resident Smart Upscale kernels and shared host/device math:
 *   - 6-tap separable Anti-Ringed Lanczos-3 RGBA HDR upscaler (`lanczos_x`, `lanczos_y`).
 *   - Normalized RGBA render-buffer extraction (`extract_rgba`) for OptiX 2x and safe in-place
 *     OIDN upscaling.
 *   - HDR-safe Robust Contrast Adaptive Sharpening (`bevel_smart_upscale_rcas_pixel` / `rcas`),
 *     adapted from AMD FidelityFX FSR 1.0 (Copyright (c) 2021 Advanced Micro Devices, Inc.,
 *     MIT License; see `NOTICE` and `release/license/license.md` for full MIT notice text).
 *
 * Included at the end of `kernel/device/gpu/kernel.h` under `#ifdef __KERNEL_BEVEL_VARIANT__`,
 * so stock GPU cubins/PTXs and CPU kernels compile with zero changes. Also includable directly on
 * the host for unit tests verifying numerical equivalence against `bevel_upscale2x_sharpen.cpp`.
 */

#pragma once

#include "util/math.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* --------------------------------------------------------------------
 * Shared host + device helpers (pure `ccl_device_inline`, no `std::`).
 */

ccl_device_inline int bevel_smart_upscale_clampi(const int x, const int lo, const int hi)
{
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

ccl_device_inline float bevel_smart_upscale_clampf(const float x, const float lo, const float hi)
{
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

ccl_device_inline float bevel_smart_upscale_sanitize_nonneg(const float x)
{
  return (isfinite_safe(x) && x > 0.0f) ? x : 0.0f;
}

ccl_device_inline float bevel_smart_upscale_sanitize_unit(const float x)
{
  return isfinite_safe(x) ? bevel_smart_upscale_clampf(x, 0.0f, 1.0f) : 0.0f;
}

ccl_device_inline float bevel_smart_upscale_smoothstep(const float edge0,
                                                       const float edge1,
                                                       const float x)
{
  if (edge1 <= edge0) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = bevel_smart_upscale_clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

ccl_device_inline float bevel_smart_upscale_luma709(const float r, const float g, const float b)
{
  return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

ccl_device_inline float bevel_smart_upscale_linear_to_srgb(const float x)
{
  const float xc = bevel_smart_upscale_clampf(x, 0.0f, 1.0f);
  if (xc <= 0.0031308f) {
    return xc * 12.92f;
  }
  return 1.055f * powf(xc, 1.0f / 2.4f) - 0.055f;
}

ccl_device_inline float bevel_smart_upscale_srgb_to_linear(const float s)
{
  const float sc = bevel_smart_upscale_clampf(s, 0.0f, 1.0f);
  if (sc <= 0.04045f) {
    return sc * (1.0f / 12.92f);
  }
  return powf((sc + 0.055f) * (1.0f / 1.055f), 2.4f);
}

ccl_device_inline float bevel_smart_upscale_hdr_to_perceptual(const float x)
{
  if (!(x > 0.0f)) {
    return 0.0f;
  }
  if (!isfinite_safe(x)) {
    return 1.0f;
  }
  const float y = x / (1.0f + x);
  return bevel_smart_upscale_linear_to_srgb(y);
}

ccl_device_inline float bevel_smart_upscale_perceptual_to_hdr(const float s)
{
  const float y = bevel_smart_upscale_srgb_to_linear(bevel_smart_upscale_clampf(s, 0.0f, 0.995f));
  return y / max(1.0f - y, 1e-6f);
}

/* Transparent film alpha silhouette guard for RCAS:
 * Attenuate RCAS on semi-transparent silhouette edges (`0.001 < alpha < 0.999`) via
 * `smoothstep(0.95, 1.0, alpha)` to suppress premultiplied ringing, while leaving opaque pixels
 * (`alpha >= 0.999`, including opaque-film renders) and fully transparent sky (`alpha <= 0.001`)
 * completely untouched (`1.0`). */
ccl_device_inline float bevel_smart_upscale_alpha_rcas_mask(const float alpha)
{
  if (!isfinite_safe(alpha) || alpha >= 0.999f || alpha <= 0.001f) {
    return 1.0f;
  }
  return bevel_smart_upscale_smoothstep(0.95f, 1.0f, alpha);
}

/* Returns true only on wispy semi-transparent pixels (`1e-4 < alpha_out < 0.999`) where none of
 * the 4 enclosing 2x2 corners has solid coverage (`alpha >= 0.25`) and none is an additive
 * emitter (`alpha <= 0.02` with `RGB > 0.25`), so callers can expand to the surrounding 4x4 ring
 * to find an adjacent solid surface before falling back to wispy 2x2 corners. */
ccl_device_inline bool bevel_smart_upscale_premul_needs_ring(const ccl_private float acc[4],
                                                             const ccl_private float pf[4],
                                                             const ccl_private float pg[4],
                                                             const ccl_private float pj[4],
                                                             const ccl_private float pk[4])
{
  const float a_out = 1.0f - bevel_smart_upscale_sanitize_unit(acc[3]);
  if (a_out >= 0.999f || a_out <= 1e-4f) {
    return false;
  }
  const ccl_private float *p[4] = {pf, pg, pj, pk};
  for (int i = 0; i < 4; ++i) {
    const float ai = 1.0f - bevel_smart_upscale_sanitize_unit(p[i][3]);
    if (ai >= 0.25f) {
      return false;
    }
    if (ai <= 0.02f && (bevel_smart_upscale_sanitize_nonneg(p[i][0]) > 0.25f ||
                        bevel_smart_upscale_sanitize_nonneg(p[i][1]) > 0.25f ||
                        bevel_smart_upscale_sanitize_nonneg(p[i][2]) > 0.25f))
    {
      return false;
    }
  }
  return true;
}

/* Bound upscaled premultiplied RGB on semi-transparent silhouette edges (`0 < alpha < 1`) by
 * `max_solid(straight_RGB) * alpha_out` so OIDN/Lanczos RGB blur past a thin alpha edge (e.g.
 * cloth fray fuzz over transparent background) can never explode `RGB / alpha` into a bright white
 * halo when saved or composited as straight-alpha RGBA, while leaving opaque pixels
 * (`alpha >= 0.999`) and additive emissive pixels (`alpha <= 0.02` with `RGB > 0.25`) untouched.
 */
ccl_device_inline void bevel_smart_upscale_clamp_premul_transparency(
    ccl_private float acc[4],
    const ccl_private float pf[4],
    const ccl_private float pg[4],
    const ccl_private float pj[4],
    const ccl_private float pk[4],
    const bool has_ring_solid = false,
    const ccl_private float *ring_max_straight = nullptr)
{
  const float a_out = 1.0f - bevel_smart_upscale_sanitize_unit(acc[3]);
  if (a_out >= 0.999f) {
    return;
  }
  const float a[4] = {
      1.0f - bevel_smart_upscale_sanitize_unit(pf[3]),
      1.0f - bevel_smart_upscale_sanitize_unit(pg[3]),
      1.0f - bevel_smart_upscale_sanitize_unit(pj[3]),
      1.0f - bevel_smart_upscale_sanitize_unit(pk[3]),
  };
  if (a[0] >= 0.999f && a[1] >= 0.999f && a[2] >= 0.999f && a[3] >= 0.999f) {
    return;
  }
  const ccl_private float *p[4] = {pf, pg, pj, pk};
  /* Preserve true additive emission (glow/fire with alpha ~ 0 and bright RGB). */
  for (int i = 0; i < 4; ++i) {
    if (a[i] <= 0.02f && (bevel_smart_upscale_sanitize_nonneg(p[i][0]) > 0.25f ||
                          bevel_smart_upscale_sanitize_nonneg(p[i][1]) > 0.25f ||
                          bevel_smart_upscale_sanitize_nonneg(p[i][2]) > 0.25f))
    {
      return;
    }
  }
  if (a_out <= 1e-4f) {
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    return;
  }

  /* Prefer well-covered corners (`alpha >= 0.25`) so OIDN-bled low-alpha corners cannot inflate
   * the straight-color upper bound; if all 4 corners are wispy, accept an optional 4x4-ring solid
   * bound before falling back to `alpha > 0.05` on the 2x2 quad. */
  float max_straight[3] = {0.0f, 0.0f, 0.0f};
  bool any_solid = false;
  for (int i = 0; i < 4; ++i) {
    if (a[i] >= 0.25f) {
      any_solid = true;
      const float inv_a = 1.0f / a[i];
      for (int c = 0; c < 3; ++c) {
        const float sc = bevel_smart_upscale_sanitize_nonneg(p[i][c]) * inv_a;
        max_straight[c] = max(max_straight[c], sc);
      }
    }
  }
  if (!any_solid && has_ring_solid && ring_max_straight != nullptr) {
    any_solid = true;
    max_straight[0] = ring_max_straight[0];
    max_straight[1] = ring_max_straight[1];
    max_straight[2] = ring_max_straight[2];
  }
  if (!any_solid) {
    for (int i = 0; i < 4; ++i) {
      if (a[i] > 0.05f) {
        any_solid = true;
        const float inv_a = 1.0f / a[i];
        for (int c = 0; c < 3; ++c) {
          const float sc = bevel_smart_upscale_sanitize_nonneg(p[i][c]) * inv_a;
          max_straight[c] = max(max_straight[c], sc);
        }
      }
    }
  }
  if (!any_solid) {
    for (int i = 0; i < 4; ++i) {
      const float inv_a = 1.0f / max(a[i], 0.05f);
      for (int c = 0; c < 3; ++c) {
        const float sc = bevel_smart_upscale_sanitize_nonneg(p[i][c]) * inv_a;
        max_straight[c] = max(max_straight[c], sc);
      }
    }
  }
  for (int c = 0; c < 3; ++c) {
    acc[c] = min(acc[c], max_straight[c] * a_out);
  }
}

/* HDR-safe AMD FidelityFX FSR 1.0 RCAS for one pixel in invertible Reinhard-sRGB perceptual
 * domain (matches `bevel_upscale2x_apply_rcas_hdr` in `bevel_upscale2x_sharpen.cpp`). */
ccl_device_inline void bevel_smart_upscale_rcas_pixel(const ccl_private float src_rgb[3],
                                                      const ccl_private float b[3],
                                                      const ccl_private float d[3],
                                                      const ccl_private float e[3],
                                                      const ccl_private float f[3],
                                                      const ccl_private float h[3],
                                                      const float base_sharpness,
                                                      const float mask_val,
                                                      const float exposure,
                                                      const bool denoise,
                                                      ccl_private float dst_rgb[3])
{
  const float s0 = src_rgb[0];
  const float s1 = src_rgb[1];
  const float s2 = src_rgb[2];
  const float eff_sharpness = bevel_smart_upscale_clampf(base_sharpness, 0.0f, 1.0f) *
                              bevel_smart_upscale_clampf(mask_val, 0.0f, 1.0f);
  if (eff_sharpness <= 0.0f || !isfinite_safe(s0) || !isfinite_safe(s1) || !isfinite_safe(s2)) {
    dst_rgb[0] = s0;
    dst_rgb[1] = s1;
    dst_rgb[2] = s2;
    return;
  }

  const float eff_exposure = (isfinite_safe(exposure) && exposure > 1e-6f) ? exposure : 1.0f;
  const float inv_exposure = 1.0f / eff_exposure;
  const float xe0 = max(s0, 0.0f) * eff_exposure;
  const float xe1 = max(s1, 0.0f) * eff_exposure;
  const float xe2 = max(s2, 0.0f) * eff_exposure;

  const float max_xe = max(xe0, max(xe1, xe2));
  const float hi_keep = 1.0f - bevel_smart_upscale_smoothstep(4.0f, 8.0f, max_xe);
  if (hi_keep <= 0.0f) {
    dst_rgb[0] = s0;
    dst_rgb[1] = s1;
    dst_rgb[2] = s2;
    return;
  }

  const float kFsrRcasLimit = 0.25f - (1.0f / 16.0f); /* 0.1875f */
  float lobe_rgb[3];
  for (int c = 0; c < 3; ++c) {
    const float mn4 = min(min(b[c], d[c]), min(f[c], h[c]));
    const float mx4 = max(max(b[c], d[c]), max(f[c], h[c]));
    const float hit_min = min(mn4, e[c]) / max(4.0f * mx4, 1e-6f);
    const float hit_max = (1.0f - max(mx4, e[c])) / min(4.0f * mn4 - 4.0f, -1e-6f);
    lobe_rgb[c] = max(-hit_min, hit_max);
  }

  float lobe = max(lobe_rgb[0], max(lobe_rgb[1], lobe_rgb[2]));
  lobe = max(-kFsrRcasLimit, min(lobe, 0.0f)) * eff_sharpness;

  if (denoise) {
    const float bL = 0.5f * b[1] + 0.25f * (b[0] + b[2]);
    const float dL = 0.5f * d[1] + 0.25f * (d[0] + d[2]);
    const float eL = 0.5f * e[1] + 0.25f * (e[0] + e[2]);
    const float fL = 0.5f * f[1] + 0.25f * (f[0] + f[2]);
    const float hL = 0.5f * h[1] + 0.25f * (h[0] + h[2]);
    float nz = 0.25f * (bL + dL + fL + hL) - eL;
    const float rng = max(max(max(bL, dL), max(fL, hL)), eL) -
                      min(min(min(bL, dL), min(fL, hL)), eL);
    nz = bevel_smart_upscale_clampf(fabsf(nz) / max(rng, 1e-6f), 0.0f, 1.0f);
    nz = -0.5f * nz + 1.0f;
    lobe *= nz;
  }

  const float rcp_l = 1.0f / (4.0f * lobe + 1.0f);
  const float xe[3] = {xe0, xe1, xe2};
  for (int c = 0; c < 3; ++c) {
    const float out_s = bevel_smart_upscale_clampf(
        (lobe * (b[c] + d[c] + f[c] + h[c]) + e[c]) * rcp_l, 0.0f, 0.995f);
    const float delta_xe = bevel_smart_upscale_perceptual_to_hdr(out_s) -
                           bevel_smart_upscale_perceptual_to_hdr(e[c]);
    const float out_xe = max(xe[c] + hi_keep * delta_xe, 0.0f);
    dst_rgb[c] = out_xe * inv_exposure;
  }
}

/* Lanczos-3 kernel weight: sinc(x) * sinc(x / 3) for |x| < 3, else 0.
 * Uses a 4th-order Taylor polynomial for |x| < 0.05 so CUDA's fast `__sinf` never amplifies
 * near-zero ULP error by `1 / (pi * x / 3)`. */
ccl_device_inline float bevel_smart_upscale_lanczos3_weight(const float x)
{
  const float ax = fabsf(x);
  if (ax < 1e-6f) {
    return 1.0f;
  }
  if (ax >= 3.0f) {
    return 0.0f;
  }
  const float pi_x = M_PI_F * ax;
  const float pi_x_3 = pi_x * (1.0f / 3.0f);
  if (ax < 0.05f) {
    const float p2 = pi_x * pi_x;
    const float q2 = pi_x_3 * pi_x_3;
    const float s1 = 1.0f - p2 * (1.0f / 6.0f) + (p2 * p2) * (1.0f / 120.0f);
    const float s2 = 1.0f - q2 * (1.0f / 6.0f) + (q2 * q2) * (1.0f / 120.0f);
    return s1 * s2;
  }
  return (sinf(pi_x) / pi_x) * (sinf(pi_x_3) / pi_x_3);
}

/* Compute the enclosing source pixel pair `[i0, i1]` for destination pixel `i`, honoring optional
 * render-border sub-region offsets (`src_full_offset`, `dst_full_offset`) and full-frame extents.
 */
ccl_device_inline void bevel_smart_upscale_lanczos3_enclosing_pair(const int i,
                                                                   const int src_n,
                                                                   const int dst_n,
                                                                   const int src_full_offset,
                                                                   const int src_full_n,
                                                                   const int dst_full_offset,
                                                                   const int dst_full_n,
                                                                   ccl_private int *out_i0,
                                                                   ccl_private int *out_i1)
{
  const int sf_n = (src_full_n > 0) ? src_full_n : src_n;
  const int df_n = (dst_full_n > 0) ? dst_full_n : dst_n;
  const float scale = float(sf_n) / float(df_n);
  const float c = (float(dst_full_offset + i) + 0.5f) * scale - float(src_full_offset) - 0.5f;
  const int base = int(floorf(c));
  *out_i0 = bevel_smart_upscale_clampi(base, 0, src_n - 1);
  *out_i1 = bevel_smart_upscale_clampi(base + 1, 0, src_n - 1);
}

/* Compute normalized 6-tap Lanczos-3 source indices, weights, and enclosing pair `[i0, i1]`. */
ccl_device_inline void bevel_smart_upscale_lanczos3_taps(const int i,
                                                         const int src_n,
                                                         const int dst_n,
                                                         const int src_full_offset,
                                                         const int src_full_n,
                                                         const int dst_full_offset,
                                                         const int dst_full_n,
                                                         ccl_private int idx[6],
                                                         ccl_private float w[6],
                                                         ccl_private int *out_i0,
                                                         ccl_private int *out_i1)
{
  const int sf_n = (src_full_n > 0) ? src_full_n : src_n;
  const int df_n = (dst_full_n > 0) ? dst_full_n : dst_n;
  const float scale = float(sf_n) / float(df_n);
  const float c = (float(dst_full_offset + i) + 0.5f) * scale - float(src_full_offset) - 0.5f;
  const int base = int(floorf(c));

  float wsum = 0.0f;
  for (int k = 0; k < 6; ++k) {
    const int off = k - 2;
    idx[k] = bevel_smart_upscale_clampi(base + off, 0, src_n - 1);
    w[k] = bevel_smart_upscale_lanczos3_weight(c - float(base + off));
    wsum += w[k];
  }

  if (wsum > 1e-12f) {
    const float inv_wsum = 1.0f / wsum;
    for (int k = 0; k < 6; ++k) {
      w[k] *= inv_wsum;
    }
  }
  else {
    for (int k = 0; k < 6; ++k) {
      w[k] = (k == 2) ? 1.0f : 0.0f;
    }
  }

  *out_i0 = bevel_smart_upscale_clampi(base, 0, src_n - 1);
  *out_i1 = bevel_smart_upscale_clampi(base + 1, 0, src_n - 1);
}

/* Compute linear pixel index inside a `RenderBuffers` storage array for buffer-local `(x, y)`. */
ccl_device_inline uint64_t bevel_smart_upscale_pixel_index(const uint64_t base_index,
                                                           const int stride,
                                                           const int x,
                                                           const int y)
{
  return base_index + uint64_t(y) * uint64_t(stride) + uint64_t(x);
}

/* Read one normalized RGBA pixel from a `RenderBuffers` float buffer. */
ccl_device_inline void bevel_smart_upscale_read_rb_rgba(const ccl_global float *render_buffer,
                                                        const uint64_t base_index,
                                                        const int stride,
                                                        const int pass_stride,
                                                        const int pass_combined,
                                                        const int pass_sample_count,
                                                        const float fallback_inv_scale,
                                                        const int x,
                                                        const int y,
                                                        const bool sanitize_rgb,
                                                        ccl_private float out_rgba[4])
{
  const uint64_t pixel_index = bevel_smart_upscale_pixel_index(base_index, stride, x, y);
  const ccl_global float *px_base = render_buffer + pixel_index * uint64_t(pass_stride);
  float inv_scale = fallback_inv_scale;
  if (pass_sample_count >= 0 && pass_sample_count < pass_stride) {
    const uint sc = __float_as_uint(px_base[pass_sample_count]);
    inv_scale = (sc > 0u) ? (1.0f / float(sc)) : 0.0f;
  }
  const ccl_global float *px = px_base + pass_combined;
  if (sanitize_rgb) {
    out_rgba[0] = bevel_smart_upscale_sanitize_nonneg(px[0] * inv_scale);
    out_rgba[1] = bevel_smart_upscale_sanitize_nonneg(px[1] * inv_scale);
    out_rgba[2] = bevel_smart_upscale_sanitize_nonneg(px[2] * inv_scale);
  }
  else {
    out_rgba[0] = px[0] * inv_scale;
    out_rgba[1] = px[1] * inv_scale;
    out_rgba[2] = px[2] * inv_scale;
  }
  out_rgba[3] = bevel_smart_upscale_sanitize_unit(px[3] * inv_scale);
}

/* --------------------------------------------------------------------
 * GPU Kernels (compiled ONLY inside the Bevel GPU kernel variant).
 */

#ifdef __KERNEL_GPU__

/* Kernel 1: Horizontal 6-tap Anti-Ringed Lanczos-3 from low-res `render_buffer` -> `tmp_rgba`. */
ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_smart_upscale_lanczos_x,
                             const ccl_global float *low_render_buffer,
                             ccl_global float *tmp_rgba,
                             const int low_w,
                             const int low_h,
                             const int low_stride,
                             const int low_pass_stride,
                             const uint64_t low_base_index,
                             const int pass_combined_offset,
                             const int pass_sample_count_offset,
                             const float fallback_inv_scale,
                             const int out_w,
                             const int low_full_x,
                             const int low_full_w,
                             const int out_full_x,
                             const int out_full_w,
                             const int anti_ring)
{
  const int work_index = int(ccl_gpu_global_id_x());
  const int total = out_w * low_h;
  if (work_index >= total) {
    return;
  }

  const int y = work_index / out_w;
  const int x = work_index - y * out_w;

  int idx[6];
  float w[6];
  int i0 = 0;
  int i1 = 0;
  bevel_smart_upscale_lanczos3_taps(
      x, low_w, out_w, low_full_x, low_full_w, out_full_x, out_full_w, idx, w, &i0, &i1);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < 6; ++k) {
    float px[4];
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     pass_combined_offset,
                                     pass_sample_count_offset,
                                     fallback_inv_scale,
                                     idx[k],
                                     y,
                                     true,
                                     px);
    const float wk = w[k];
    acc[0] += wk * px[0];
    acc[1] += wk * px[1];
    acc[2] += wk * px[2];
    acc[3] += wk * px[3];
  }

  if (anti_ring != 0) {
    float p0[4];
    float p1[4];
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     pass_combined_offset,
                                     pass_sample_count_offset,
                                     fallback_inv_scale,
                                     i0,
                                     y,
                                     true,
                                     p0);
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     pass_combined_offset,
                                     pass_sample_count_offset,
                                     fallback_inv_scale,
                                     i1,
                                     y,
                                     true,
                                     p1);
    for (int c = 0; c < 4; ++c) {
      acc[c] = bevel_smart_upscale_clampf(acc[c], min(p0[c], p1[c]), max(p0[c], p1[c]));
    }
  }

  ccl_global float *out = tmp_rgba + uint64_t(work_index) * 4;
  out[0] = acc[0];
  out[1] = acc[1];
  out[2] = acc[2];
  out[3] = acc[3];
}
ccl_gpu_kernel_postfix

/* Kernel 2: Vertical 6-tap Anti-Ringed Lanczos-3 from `tmp_rgba` + 2x2 enclosing quad clamp from
 * `low_render_buffer` -> `dst_rgba` and/or directly into `out_render_buffer`.
 * `full_xy = (low_full_x, low_full_y, out_full_x, out_full_y)`,
 * `full_wh = (low_full_w, low_full_h, out_full_w, out_full_h)`. */
ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_smart_upscale_lanczos_y,
                             const ccl_global float *tmp_rgba,
                             const ccl_global float *low_render_buffer,
                             ccl_global float *dst_rgba,
                             ccl_global float *out_render_buffer,
                             const int low_w,
                             const int low_h,
                             const int low_stride,
                             const int low_pass_stride,
                             const uint64_t low_base_index,
                             const int low_pass_combined,
                             const int low_pass_sample_count,
                             const float low_fallback_inv_scale,
                             const int out_w,
                             const int out_h,
                             const int out_stride,
                             const int out_pass_stride,
                             const uint64_t out_base_index,
                             const int out_pass_combined,
                             const float out_sample_scale,
                             const int write_to_render_buffer,
                             const int anti_ring,
                             const int4 full_xy,
                             const int4 full_wh)
{
  const int work_index = int(ccl_gpu_global_id_x());
  const int total = out_w * out_h;
  if (work_index >= total) {
    return;
  }

  const int y = work_index / out_w;
  const int x = work_index - y * out_w;

  int y_idx[6];
  float y_w[6];
  int yi0 = 0;
  int yi1 = 0;
  bevel_smart_upscale_lanczos3_taps(
      y, low_h, out_h, full_xy.y, full_wh.y, full_xy.w, full_wh.w, y_idx, y_w, &yi0, &yi1);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < 6; ++k) {
    const ccl_global float *px = tmp_rgba +
                                 (uint64_t(y_idx[k]) * uint64_t(out_w) + uint64_t(x)) * 4;
    const float wk = y_w[k];
    acc[0] += wk * px[0];
    acc[1] += wk * px[1];
    acc[2] += wk * px[2];
    acc[3] += wk * px[3];
  }

  if (anti_ring != 0) {
    int xi0 = 0;
    int xi1 = 0;
    bevel_smart_upscale_lanczos3_enclosing_pair(
        x, low_w, out_w, full_xy.x, full_wh.x, full_xy.z, full_wh.z, &xi0, &xi1);

    float pf[4];
    float pg[4];
    float pj[4];
    float pk[4];
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     low_pass_combined,
                                     low_pass_sample_count,
                                     low_fallback_inv_scale,
                                     xi0,
                                     yi0,
                                     true,
                                     pf);
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     low_pass_combined,
                                     low_pass_sample_count,
                                     low_fallback_inv_scale,
                                     xi1,
                                     yi0,
                                     true,
                                     pg);
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     low_pass_combined,
                                     low_pass_sample_count,
                                     low_fallback_inv_scale,
                                     xi0,
                                     yi1,
                                     true,
                                     pj);
    bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                     low_base_index,
                                     low_stride,
                                     low_pass_stride,
                                     low_pass_combined,
                                     low_pass_sample_count,
                                     low_fallback_inv_scale,
                                     xi1,
                                     yi1,
                                     true,
                                     pk);

    for (int c = 0; c < 3; ++c) {
      const float mn = min(min(pf[c], pg[c]), min(pj[c], pk[c]));
      const float mx = max(max(pf[c], pg[c]), max(pj[c], pk[c]));
      acc[c] = bevel_smart_upscale_clampf(acc[c], mn, mx);
    }
    const float mn_a = min(min(pf[3], pg[3]), min(pj[3], pk[3]));
    const float mx_a = max(max(pf[3], pg[3]), max(pj[3], pk[3]));
    acc[3] = bevel_smart_upscale_clampf(bevel_smart_upscale_clampf(acc[3], mn_a, mx_a), 0.0f, 1.0f);
    if (anti_ring >= 2) {
      bool has_ring_solid = false;
      float ring_max_straight[3] = {0.0f, 0.0f, 0.0f};
      if (bevel_smart_upscale_premul_needs_ring(acc, pf, pg, pj, pk)) {
        const int rx0 = bevel_smart_upscale_clampi(xi0 - 1, 0, low_w - 1);
        const int rx1 = bevel_smart_upscale_clampi(xi1 + 1, 0, low_w - 1);
        const int ry0 = bevel_smart_upscale_clampi(yi0 - 1, 0, low_h - 1);
        const int ry1 = bevel_smart_upscale_clampi(yi1 + 1, 0, low_h - 1);
        for (int sy = ry0; sy <= ry1; ++sy) {
          for (int sx = rx0; sx <= rx1; ++sx) {
            if ((sx == xi0 || sx == xi1) && (sy == yi0 || sy == yi1)) {
              continue;
            }
            float pr[4];
            bevel_smart_upscale_read_rb_rgba(low_render_buffer,
                                             low_base_index,
                                             low_stride,
                                             low_pass_stride,
                                             low_pass_combined,
                                             low_pass_sample_count,
                                             low_fallback_inv_scale,
                                             sx,
                                             sy,
                                             true,
                                             pr);
            const float ar = 1.0f - bevel_smart_upscale_sanitize_unit(pr[3]);
            if (ar >= 0.25f) {
              has_ring_solid = true;
              const float inv_ar = 1.0f / ar;
              for (int c = 0; c < 3; ++c) {
                ring_max_straight[c] = max(ring_max_straight[c], pr[c] * inv_ar);
              }
            }
          }
        }
      }
      bevel_smart_upscale_clamp_premul_transparency(
          acc, pf, pg, pj, pk, has_ring_solid, ring_max_straight);
    }
  }
  else {
    acc[0] = bevel_smart_upscale_sanitize_nonneg(acc[0]);
    acc[1] = bevel_smart_upscale_sanitize_nonneg(acc[1]);
    acc[2] = bevel_smart_upscale_sanitize_nonneg(acc[2]);
    acc[3] = bevel_smart_upscale_sanitize_unit(acc[3]);
  }

  if (dst_rgba != nullptr) {
    ccl_global float *out_dst = dst_rgba + uint64_t(work_index) * 4;
    out_dst[0] = acc[0];
    out_dst[1] = acc[1];
    out_dst[2] = acc[2];
    out_dst[3] = acc[3];
  }

  if (write_to_render_buffer != 0 && out_render_buffer != nullptr) {
    const uint64_t out_pix = bevel_smart_upscale_pixel_index(out_base_index, out_stride, x, y);
    ccl_global float *out_px = out_render_buffer + out_pix * uint64_t(out_pass_stride) +
                               out_pass_combined;
    out_px[0] = acc[0] * out_sample_scale;
    out_px[1] = acc[1] * out_sample_scale;
    out_px[2] = acc[2] * out_sample_scale;
    out_px[3] = bevel_smart_upscale_sanitize_unit(acc[3]) * out_sample_scale;
  }
}
ccl_gpu_kernel_postfix

/* Kernel 3: Extract normalized RGBA from `render_buffer` into tightly packed `dst_rgba`
 * (`width * height * 4` floats) on GPU without any host transfer. */
ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_smart_upscale_extract_rgba,
                             const ccl_global float *render_buffer,
                             ccl_global float *dst_rgba,
                             const int width,
                             const int height,
                             const int stride,
                             const int pass_stride,
                             const uint64_t base_index,
                             const int pass_combined,
                             const int pass_sample_count,
                             const float fallback_inv_scale)
{
  const int work_index = int(ccl_gpu_global_id_x());
  const int total = width * height;
  if (work_index >= total) {
    return;
  }

  const int y = work_index / width;
  const int x = work_index - y * width;

  float px[4];
  bevel_smart_upscale_read_rb_rgba(render_buffer,
                                   base_index,
                                   stride,
                                   pass_stride,
                                   pass_combined,
                                   pass_sample_count,
                                   fallback_inv_scale,
                                   x,
                                   y,
                                   false,
                                   px);

  ccl_global float *out = dst_rgba + uint64_t(work_index) * 4;
  out[0] = px[0];
  out[1] = px[1];
  out[2] = px[2];
  out[3] = px[3];
}
ccl_gpu_kernel_postfix

/* Kernel 4: Pure HDR-safe AMD FidelityFX FSR 1.0 RCAS (with optional FSR noise-suppression
 * attenuation) over a 5-tap cross in Reinhard-sRGB perceptual domain (matching
 * `bevel_upscale2x_apply_rcas_hdr` with `mask_val = 1.0f`), writing directly into
 * `out_render_buffer`. */
ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_smart_upscale_rcas,
                             const ccl_global float *u2x_rgba,
                             ccl_global float *out_render_buffer,
                             const int width,
                             const int height,
                             const int out_stride,
                             const int out_pass_stride,
                             const uint64_t out_base_index,
                             const int out_pass_combined,
                             const float out_sample_scale,
                             const int write_alpha,
                             const float exposure,
                             const float rcas_sharpness,
                             const int rcas_denoise)
{
  const int work_index = int(ccl_gpu_global_id_x());
  const int total = width * height;
  if (work_index >= total) {
    return;
  }

  const int y = work_index / width;
  const int x = work_index - y * width;

  const int y_top = bevel_smart_upscale_clampi(y - 1, 0, height - 1);
  const int y_bot = bevel_smart_upscale_clampi(y + 1, 0, height - 1);
  const int x_lft = bevel_smart_upscale_clampi(x - 1, 0, width - 1);
  const int x_rgt = bevel_smart_upscale_clampi(x + 1, 0, width - 1);

  const float eff_exposure = (isfinite_safe(exposure) && exposure > 1e-6f) ? exposure : 1.0f;

  const ccl_global float *u_b = u2x_rgba + (uint64_t(y_top) * uint64_t(width) + uint64_t(x)) * 4;
  const ccl_global float *u_d = u2x_rgba + (uint64_t(y) * uint64_t(width) + uint64_t(x_lft)) * 4;
  const ccl_global float *u_e = u2x_rgba + uint64_t(work_index) * 4;
  const ccl_global float *u_f = u2x_rgba + (uint64_t(y) * uint64_t(width) + uint64_t(x_rgt)) * 4;
  const ccl_global float *u_h = u2x_rgba + (uint64_t(y_bot) * uint64_t(width) + uint64_t(x)) * 4;

  const float src_rgb[3] = {u_e[0], u_e[1], u_e[2]};

  const float b[3] = {
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_b[0]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_b[1]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_b[2]) *
                                            eff_exposure),
  };
  const float d[3] = {
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_d[0]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_d[1]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_d[2]) *
                                            eff_exposure),
  };
  const float e[3] = {
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_e[0]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_e[1]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_e[2]) *
                                            eff_exposure),
  };
  const float f[3] = {
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_f[0]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_f[1]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_f[2]) *
                                            eff_exposure),
  };
  const float h[3] = {
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_h[0]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_h[1]) *
                                            eff_exposure),
      bevel_smart_upscale_hdr_to_perceptual(bevel_smart_upscale_sanitize_nonneg(u_h[2]) *
                                            eff_exposure),
  };

  float dst_rgb[3];
  bevel_smart_upscale_rcas_pixel(
      src_rgb, b, d, e, f, h, rcas_sharpness, 1.0f, eff_exposure, rcas_denoise != 0, dst_rgb);

  const uint64_t out_pix = bevel_smart_upscale_pixel_index(out_base_index, out_stride, x, y);
  ccl_global float *out_px = out_render_buffer + out_pix * uint64_t(out_pass_stride) +
                             out_pass_combined;
  out_px[0] = dst_rgb[0] * out_sample_scale;
  out_px[1] = dst_rgb[1] * out_sample_scale;
  out_px[2] = dst_rgb[2] * out_sample_scale;
  if (write_alpha != 0) {
    out_px[3] = bevel_smart_upscale_sanitize_unit(u_e[3]) * out_sample_scale;
  }
}
ccl_gpu_kernel_postfix

#endif /* __KERNEL_GPU__ */

CCL_NAMESPACE_END
