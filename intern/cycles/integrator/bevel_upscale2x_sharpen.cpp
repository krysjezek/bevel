/* SPDX-FileCopyrightText: 2026 Bevel contributors
 * SPDX-FileCopyrightText: 2021 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0 AND MIT */

/* Note: The HDR RCAS sharpening pass adapts the Robust Contrast Adaptive Sharpening (RCAS)
 * algorithm from AMD FidelityFX FSR 1.0 (Copyright (c) 2021 Advanced Micro Devices, Inc.,
 * MIT License; see `NOTICE` and `release/license/license.md` for full MIT notice text). */

/* BEVEL: BV-OPTIX-UPSCALE2X begin */
#include "integrator/bevel_upscale2x_sharpen.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

/* Single shared source of truth for host TBB and GPU CUDA Smart Upscale pure-math helpers
 * (Lanczos-3 taps, Reinhard-sRGB transforms, and HDR RCAS pixel filter). */
#include "kernel/film/bevel_smart_upscale.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

inline float sanitize_exposure(const float exposure)
{
  return (std::isfinite(exposure) && exposure > 1e-6f) ? exposure : 1.0f;
}

inline float alpha_silhouette_rcas_mask(const float alpha)
{
  if (!std::isfinite(alpha) || alpha >= 0.999f || alpha <= 0.001f) {
    return 1.0f;
  }
  return bevel_smart_upscale_smoothstep(0.95f, 1.0f, alpha);
}

/* BEVEL: BV-SMART-UPSCALE begin */
struct Lanczos3Tap {
  int idx[6];
  float w[6];
  int i0;
  int i1;
};

std::vector<Lanczos3Tap> build_lanczos3_taps(const int src_n,
                                             const int dst_n,
                                             const int src_full_offset,
                                             const int src_full_n,
                                             const int dst_full_offset,
                                             const int dst_full_n)
{
  std::vector<Lanczos3Tap> taps(static_cast<size_t>(dst_n));
  for (int i = 0; i < dst_n; ++i) {
    Lanczos3Tap &tap = taps[size_t(i)];
    bevel_smart_upscale_lanczos3_taps(i,
                                      src_n,
                                      dst_n,
                                      src_full_offset,
                                      src_full_n,
                                      dst_full_offset,
                                      dst_full_n,
                                      tap.idx,
                                      tap.w,
                                      &tap.i0,
                                      &tap.i1);
  }
  return taps;
}
/* BEVEL: BV-SMART-UPSCALE end */

}  // namespace

bool bevel_upscale2x_sharpen_disabled_by_env()
{
  const char *val = std::getenv("BEVEL_DISABLE_UPSCALE2X_SHARPEN");
  return val != nullptr && std::strcmp(val, "1") == 0;
}

void bevel_upscale2x_apply_rcas_hdr(const float *src_rgb,
                                    float *dst_rgb,
                                    const int width,
                                    const int height,
                                    const float sharpness,
                                    const float exposure,
                                    const bool denoise,
                                    const float *rcas_mask)
{
  if (src_rgb == nullptr || dst_rgb == nullptr || width <= 0 || height <= 0) {
    return;
  }

  const int64_t num_pixels = int64_t(width) * int64_t(height);
  const float base_sharpness = bevel_smart_upscale_clampf(sharpness, 0.0f, 1.0f);
  if (base_sharpness <= 0.0f) {
    if (dst_rgb != src_rgb) {
      std::memcpy(dst_rgb, src_rgb, size_t(num_pixels) * 3 * sizeof(float));
    }
    return;
  }

  const float eff_exposure = sanitize_exposure(exposure);

  /* Pre-convert to invertible Reinhard-sRGB perceptual domain [0, 1] so the 5-tap cross reads
   * bounded values with zero redundant powf work and supports in-place src_rgb == dst_rgb. */
  std::vector<float> perc(size_t(num_pixels) * 3, 0.0f);
  parallel_for(int64_t(0), num_pixels, [&](const int64_t i) {
    const float *px = src_rgb + i * 3;
    float *out = perc.data() + i * 3;
    out[0] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[0]) * eff_exposure);
    out[1] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[1]) * eff_exposure);
    out[2] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[2]) * eff_exposure);
  });

  parallel_for(0, height, [&](const int y) {
    const int y_top = bevel_smart_upscale_clampi(y - 1, 0, height - 1);
    const int y_bot = bevel_smart_upscale_clampi(y + 1, 0, height - 1);

    for (int x = 0; x < width; ++x) {
      const int64_t idx = int64_t(y) * width + x;
      const float *src_px = src_rgb + idx * 3;
      float *dst_px = dst_rgb + idx * 3;
      const float mask_val = (rcas_mask != nullptr) ? rcas_mask[idx] : 1.0f;

      const int x_lft = bevel_smart_upscale_clampi(x - 1, 0, width - 1);
      const int x_rgt = bevel_smart_upscale_clampi(x + 1, 0, width - 1);

      const float *b = perc.data() + (int64_t(y_top) * width + x) * 3;
      const float *d = perc.data() + (int64_t(y) * width + x_lft) * 3;
      const float *e = perc.data() + idx * 3;
      const float *f = perc.data() + (int64_t(y) * width + x_rgt) * 3;
      const float *h = perc.data() + (int64_t(y_bot) * width + x) * 3;

      bevel_smart_upscale_rcas_pixel(
          src_px, b, d, e, f, h, base_sharpness, mask_val, eff_exposure, denoise, dst_px);
    }
  });
}

void bevel_upscale2x_sharpen_rgb(float *rgb,
                                 const int width,
                                 const int height,
                                 const BevelUpscale2xSharpenParams &params,
                                 const float *alpha)
{
  if (rgb == nullptr || width <= 0 || height <= 0 || params.rcas_sharpness <= 0.0f) {
    return;
  }

  std::vector<float> alpha_rcas_mask;
  if (alpha != nullptr) {
    const int64_t num_pixels = int64_t(width) * int64_t(height);
    alpha_rcas_mask.resize(size_t(num_pixels), 1.0f);
    parallel_for(int64_t(0), num_pixels, [&](const int64_t i) {
      alpha_rcas_mask[size_t(i)] = alpha_silhouette_rcas_mask(alpha[i]);
    });
  }

  bevel_upscale2x_apply_rcas_hdr(rgb,
                                 rgb,
                                 width,
                                 height,
                                 params.rcas_sharpness,
                                 params.exposure,
                                 params.rcas_denoise,
                                 alpha_rcas_mask.empty() ? nullptr : alpha_rcas_mask.data());
}

/* BEVEL: BV-SMART-UPSCALE begin */
BevelUpscale2xSharpenParams bevel_smart_upscale_default_params(const bool is_oidn_host_upscale,
                                                               const float upscale_factor)
{
  BevelUpscale2xSharpenParams params;
  params.exposure = 1.0f;
  params.rcas_denoise = true;
  if (is_oidn_host_upscale && upscale_factor < 1.75f) {
    /* QUALITY (1.5x / 67% OIDN): AMD FidelityFX FSR 1.0 RCAS with noise suppression. */
    params.rcas_sharpness = 0.32f;
  }
  else if (is_oidn_host_upscale) {
    /* PERFORMANCE (2.0x / 50% OIDN): balanced RCAS recovery after 2.0x Lanczos-3 upscale. */
    params.rcas_sharpness = 0.28f;
  }
  else {
    /* OPTIX_2X: keep conservative RCAS on top of OptiX's built-in 2x upscale denoiser. */
    params.rcas_sharpness = 0.16f;
  }
  return params;
}

void bevel_upscale_lanczos3_rgba_hdr(const float *src_rgba,
                                     const int src_w,
                                     const int src_h,
                                     float *dst_rgba,
                                     const int dst_w,
                                     const int dst_h,
                                     const bool anti_ring,
                                     const int src_full_x,
                                     const int src_full_y,
                                     const int src_full_w,
                                     const int src_full_h,
                                     const int dst_full_x,
                                     const int dst_full_y,
                                     const int dst_full_w,
                                     const int dst_full_h,
                                     const bool premul_transparency)
{
  if (src_rgba == nullptr || dst_rgba == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 ||
      dst_h <= 0)
  {
    return;
  }

  /* Guard against aliased or overlapping source/destination buffers. */
  const size_t src_count = size_t(src_w) * size_t(src_h) * 4;
  const size_t dst_count = size_t(dst_w) * size_t(dst_h) * 4;
  const std::uintptr_t src_begin = reinterpret_cast<std::uintptr_t>(src_rgba);
  const std::uintptr_t src_end = src_begin + src_count * sizeof(float);
  const std::uintptr_t dst_begin = reinterpret_cast<std::uintptr_t>(dst_rgba);
  const std::uintptr_t dst_end = dst_begin + dst_count * sizeof(float);
  std::vector<float> src_copy;
  const float *src = src_rgba;
  if (src_begin < dst_end && dst_begin < src_end) {
    src_copy.assign(src_rgba, src_rgba + src_count);
    src = src_copy.data();
  }

  const std::vector<Lanczos3Tap> col_taps = build_lanczos3_taps(
      src_w, dst_w, src_full_x, src_full_w, dst_full_x, dst_full_w);
  const std::vector<Lanczos3Tap> row_taps = build_lanczos3_taps(
      src_h, dst_h, src_full_y, src_full_h, dst_full_y, dst_full_h);

  /* Intermediate buffer after horizontal pass: src_h x dst_w x 4. */
  std::vector<float> tmp(size_t(src_h) * size_t(dst_w) * 4, 0.0f);

  /* Pass 1 (Horizontal, 0..src_h): 6-tap Lanczos-3 + immediate 1D local min/max clamp so
   * extreme (>1000.0) HDR emitters on row y cannot bleed negative sidelobes into other rows. */
  parallel_for(0, src_h, [&](const int y) {
    const float *src_row = src + int64_t(y) * src_w * 4;
    float *tmp_row = tmp.data() + int64_t(y) * dst_w * 4;

    for (int x = 0; x < dst_w; ++x) {
      const Lanczos3Tap &tx = col_taps[size_t(x)];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const float w = tx.w[k];
        const float *px = src_row + int64_t(tx.idx[k]) * 4;
        acc[0] += w * bevel_smart_upscale_sanitize_nonneg(px[0]);
        acc[1] += w * bevel_smart_upscale_sanitize_nonneg(px[1]);
        acc[2] += w * bevel_smart_upscale_sanitize_nonneg(px[2]);
        acc[3] += w * bevel_smart_upscale_sanitize_unit(px[3]);
      }

      if (anti_ring) {
        const float *p0 = src_row + int64_t(tx.i0) * 4;
        const float *p1 = src_row + int64_t(tx.i1) * 4;
        for (int c = 0; c < 3; ++c) {
          const float v0 = bevel_smart_upscale_sanitize_nonneg(p0[c]);
          const float v1 = bevel_smart_upscale_sanitize_nonneg(p1[c]);
          acc[c] = bevel_smart_upscale_clampf(acc[c], std::min(v0, v1), std::max(v0, v1));
        }
        const float a0 = bevel_smart_upscale_sanitize_unit(p0[3]);
        const float a1 = bevel_smart_upscale_sanitize_unit(p1[3]);
        acc[3] = bevel_smart_upscale_clampf(acc[3], std::min(a0, a1), std::max(a0, a1));
      }

      float *out = tmp_row + int64_t(x) * 4;
      out[0] = acc[0];
      out[1] = acc[1];
      out[2] = acc[2];
      out[3] = acc[3];
    }
  });

  /* Pass 2 (Vertical, 0..dst_h): 6-tap Lanczos-3 from tmp into dst_rgba + strict 2x2 enclosing
   * source-quad min/max anti-ringing clamp per channel (and [0, 1] alpha clamp). */
  parallel_for(0, dst_h, [&](const int y) {
    const Lanczos3Tap &ty = row_taps[size_t(y)];
    const float *src_r0 = src + int64_t(ty.i0) * src_w * 4;
    const float *src_r1 = src + int64_t(ty.i1) * src_w * 4;
    float *dst_row = dst_rgba + int64_t(y) * dst_w * 4;

    for (int x = 0; x < dst_w; ++x) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const float w = ty.w[k];
        const float *px = tmp.data() + (int64_t(ty.idx[k]) * dst_w + x) * 4;
        acc[0] += w * px[0];
        acc[1] += w * px[1];
        acc[2] += w * px[2];
        acc[3] += w * px[3];
      }

      if (anti_ring) {
        const Lanczos3Tap &tx = col_taps[size_t(x)];
        const float *f = src_r0 + int64_t(tx.i0) * 4;
        const float *g = src_r0 + int64_t(tx.i1) * 4;
        const float *j = src_r1 + int64_t(tx.i0) * 4;
        const float *k = src_r1 + int64_t(tx.i1) * 4;
        for (int c = 0; c < 3; ++c) {
          const float vf = bevel_smart_upscale_sanitize_nonneg(f[c]);
          const float vg = bevel_smart_upscale_sanitize_nonneg(g[c]);
          const float vj = bevel_smart_upscale_sanitize_nonneg(j[c]);
          const float vk = bevel_smart_upscale_sanitize_nonneg(k[c]);
          const float mn = std::min(std::min(vf, vg), std::min(vj, vk));
          const float mx = std::max(std::max(vf, vg), std::max(vj, vk));
          acc[c] = bevel_smart_upscale_clampf(acc[c], mn, mx);
        }
        const float af = bevel_smart_upscale_sanitize_unit(f[3]);
        const float ag = bevel_smart_upscale_sanitize_unit(g[3]);
        const float aj = bevel_smart_upscale_sanitize_unit(j[3]);
        const float ak = bevel_smart_upscale_sanitize_unit(k[3]);
        const float mn_a = std::min(std::min(af, ag), std::min(aj, ak));
        const float mx_a = std::max(std::max(af, ag), std::max(aj, ak));
        acc[3] = bevel_smart_upscale_clampf(
            bevel_smart_upscale_clampf(acc[3], mn_a, mx_a), 0.0f, 1.0f);
        if (premul_transparency) {
          const float pf[4] = {bevel_smart_upscale_sanitize_nonneg(f[0]),
                               bevel_smart_upscale_sanitize_nonneg(f[1]),
                               bevel_smart_upscale_sanitize_nonneg(f[2]),
                               af};
          const float pg[4] = {bevel_smart_upscale_sanitize_nonneg(g[0]),
                               bevel_smart_upscale_sanitize_nonneg(g[1]),
                               bevel_smart_upscale_sanitize_nonneg(g[2]),
                               ag};
          const float pj[4] = {bevel_smart_upscale_sanitize_nonneg(j[0]),
                               bevel_smart_upscale_sanitize_nonneg(j[1]),
                               bevel_smart_upscale_sanitize_nonneg(j[2]),
                               aj};
          const float pk[4] = {bevel_smart_upscale_sanitize_nonneg(k[0]),
                               bevel_smart_upscale_sanitize_nonneg(k[1]),
                               bevel_smart_upscale_sanitize_nonneg(k[2]),
                               ak};
          bool has_ring_solid = false;
          float ring_max_straight[3] = {0.0f, 0.0f, 0.0f};
          if (bevel_smart_upscale_premul_needs_ring(acc, pf, pg, pj, pk)) {
            const int rx0 = bevel_smart_upscale_clampi(tx.i0 - 1, 0, src_w - 1);
            const int rx1 = bevel_smart_upscale_clampi(tx.i1 + 1, 0, src_w - 1);
            const int ry0 = bevel_smart_upscale_clampi(ty.i0 - 1, 0, src_h - 1);
            const int ry1 = bevel_smart_upscale_clampi(ty.i1 + 1, 0, src_h - 1);
            for (int sy = ry0; sy <= ry1; ++sy) {
              const float *srow = src + int64_t(sy) * src_w * 4;
              for (int sx = rx0; sx <= rx1; ++sx) {
                if ((sx == tx.i0 || sx == tx.i1) && (sy == ty.i0 || sy == ty.i1)) {
                  continue;
                }
                const float *pr = srow + int64_t(sx) * 4;
                const float ar = 1.0f - bevel_smart_upscale_sanitize_unit(pr[3]);
                if (ar >= 0.25f) {
                  has_ring_solid = true;
                  const float inv_ar = 1.0f / ar;
                  for (int c = 0; c < 3; ++c) {
                    const float sc = bevel_smart_upscale_sanitize_nonneg(pr[c]) * inv_ar;
                    ring_max_straight[c] = std::max(ring_max_straight[c], sc);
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

      float *out = dst_row + int64_t(x) * 4;
      out[0] = acc[0];
      out[1] = acc[1];
      out[2] = acc[2];
      out[3] = acc[3];
    }
  });
}
/* BEVEL: BV-SMART-UPSCALE end */

CCL_NAMESPACE_END
/* BEVEL: BV-OPTIX-UPSCALE2X end */
