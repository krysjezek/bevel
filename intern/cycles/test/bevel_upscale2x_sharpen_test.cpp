/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-OPTIX-UPSCALE2X -- Pure host C++ unit tests for HDR-safe AMD FidelityFX FSR 1.0 RCAS
 * sharpening and Anti-Ringed Lanczos-3 RGBA HDR upscaling. */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "integrator/bevel_upscale2x_sharpen.h"
#include "integrator/render_scheduler.h"
#include "kernel/film/bevel_smart_upscale.h"
#include "session/buffers.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Simple separable 3-tap blur used locally to synthesize a soft step edge for RCAS testing. */
void blur_step_edge_rgb(const std::vector<float> &src,
                        std::vector<float> &dst,
                        const int width,
                        const int height)
{
  std::vector<float> tmp(src.size(), 0.0f);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int xl = std::max(x - 1, 0);
      const int xr = std::min(x + 1, width - 1);
      for (int c = 0; c < 3; ++c) {
        tmp[(y * width + x) * 3 + c] = 0.25f * src[(y * width + xl) * 3 + c] +
                                       0.50f * src[(y * width + x) * 3 + c] +
                                       0.25f * src[(y * width + xr) * 3 + c];
      }
    }
  }
  dst.assign(src.size(), 0.0f);
  for (int y = 0; y < height; ++y) {
    const int yt = std::max(y - 1, 0);
    const int yb = std::min(y + 1, height - 1);
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        dst[(y * width + x) * 3 + c] = 0.25f * tmp[(yt * width + x) * 3 + c] +
                                       0.50f * tmp[(y * width + x) * 3 + c] +
                                       0.25f * tmp[(yb * width + x) * 3 + c];
      }
    }
  }
}

}  // namespace

TEST(bevel_upscale2x_sharpen, flat_field_identity)
{
  constexpr int kW = 24;
  constexpr int kH = 24;
  constexpr int kN = kW * kH;
  const float levels[] = {0.0f, 0.18f, 0.65f, 1.5f, 5.0f, 50.0f};

  for (const float v : levels) {
    const std::vector<float> src(kN * 3, v);

    /* HDR-safe RCAS (both denoise=false and denoise=true) must preserve flat fields identically. */
    for (const bool dn : {false, true}) {
      BevelUpscale2xSharpenParams params;
      params.exposure = 1.0f;
      params.rcas_sharpness = 0.35f;
      params.rcas_denoise = dn;

      std::vector<float> out = src;
      bevel_upscale2x_sharpen_rgb(out.data(), kW, kH, params);
      for (size_t i = 0; i < src.size(); ++i) {
        const float tol = std::max(1e-6f, std::fabs(src[i]) * 2e-6f);
        EXPECT_NEAR(out[i], src[i], tol);
      }
    }
  }
}

TEST(bevel_upscale2x_sharpen, hdr_stability_and_highlight_preservation)
{
  constexpr int kW = 32;
  constexpr int kH = 32;
  constexpr int kN = kW * kH;

  std::vector<float> src(kN * 3, 0.25f);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const int idx = y * kW + x;
      /* Sharp SDR edge in left half (x=8). */
      if (x >= 8 && x < 14) {
        src[3 * idx + 0] = 0.75f;
        src[3 * idx + 1] = 0.70f;
        src[3 * idx + 2] = 0.65f;
      }
      /* Bright HDR emitter block (50.0) in right half. */
      if (x >= 20 && x <= 24 && y >= 10 && y <= 14) {
        src[3 * idx + 0] = 50.0f;
        src[3 * idx + 1] = 48.0f;
        src[3 * idx + 2] = 45.0f;
      }
      /* Ultra-bright sun pixel (10000.0). */
      if (x == 28 && y == 28) {
        src[3 * idx + 0] = 10000.0f;
        src[3 * idx + 1] = 9500.0f;
        src[3 * idx + 2] = 9000.0f;
      }
    }
  }

  BevelUpscale2xSharpenParams params;
  params.exposure = 1.0f;
  params.rcas_sharpness = 0.35f;
  params.rcas_denoise = false;

  std::vector<float> dst = src;
  bevel_upscale2x_sharpen_rgb(dst.data(), kW, kH, params);

  for (size_t i = 0; i < dst.size(); ++i) {
    EXPECT_TRUE(std::isfinite(dst[i])) << "Non-finite value at index " << i;
    EXPECT_GE(dst[i], 0.0f) << "Negative value at index " << i;
  }

  /* Emitter pixels (> 8.0) must be preserved verbatim (zero explosion, exact energy). */
  const int emit_idx = 12 * kW + 22;
  EXPECT_NEAR(dst[3 * emit_idx + 0], 50.0f, 1e-5f);
  EXPECT_NEAR(dst[3 * emit_idx + 1], 48.0f, 1e-5f);
  EXPECT_NEAR(dst[3 * emit_idx + 2], 45.0f, 1e-5f);

  const int sun_idx = 28 * kW + 28;
  EXPECT_NEAR(dst[3 * sun_idx + 0], 10000.0f, 1e-3f);
  EXPECT_NEAR(dst[3 * sun_idx + 1], 9500.0f, 1e-3f);
  EXPECT_NEAR(dst[3 * sun_idx + 2], 9000.0f, 1e-3f);

  /* SDR pixel directly adjacent to the 50.0 emitter must stay finite and non-exploded. */
  const int adj_idx = 12 * kW + 19;
  EXPECT_TRUE(std::isfinite(dst[3 * adj_idx + 0]));
  EXPECT_LE(dst[3 * adj_idx + 0], 1.0f);
}

TEST(bevel_upscale2x_sharpen, rcas_sharpens_soft_edge_and_denoise_suppresses_impulse)
{
  constexpr int kW = 32;
  constexpr int kH = 32;
  constexpr int kN = kW * kH;

  /* 1. Soft step edge sharpened via pure RCAS. */
  std::vector<float> step(kN * 3, 0.2f);
  for (int y = 0; y < kH; ++y) {
    for (int x = 16; x < kW; ++x) {
      step[(y * kW + x) * 3 + 0] = 0.7f;
      step[(y * kW + x) * 3 + 1] = 0.7f;
      step[(y * kW + x) * 3 + 2] = 0.7f;
    }
  }
  std::vector<float> soft;
  blur_step_edge_rgb(step, soft, kW, kH);

  const float grad_before = std::fabs(soft[(16 * kW + 16) * 3] - soft[(16 * kW + 15) * 3]);

  std::vector<float> rcas_out = soft;
  BevelUpscale2xSharpenParams params;
  params.exposure = 1.0f;
  params.rcas_sharpness = 0.35f;
  params.rcas_denoise = true;
  bevel_upscale2x_sharpen_rgb(rcas_out.data(), kW, kH, params);

  const float grad_after = std::fabs(rcas_out[(16 * kW + 16) * 3] - rcas_out[(16 * kW + 15) * 3]);
  EXPECT_GT(grad_after, grad_before * 1.05f);

  /* 2. Single-pixel noise impulse: denoise=true must attenuate sharpening vs denoise=false. */
  std::vector<float> spike(kN * 3, 0.40f);
  spike[(16 * kW + 16) * 3 + 0] = 0.55f;
  spike[(16 * kW + 16) * 3 + 1] = 0.55f;
  spike[(16 * kW + 16) * 3 + 2] = 0.55f;

  BevelUpscale2xSharpenParams p_nodn;
  p_nodn.exposure = 1.0f;
  p_nodn.rcas_sharpness = 0.50f;
  p_nodn.rcas_denoise = false;

  BevelUpscale2xSharpenParams p_dn = p_nodn;
  p_dn.rcas_denoise = true;

  std::vector<float> out_nodn = spike;
  std::vector<float> out_dn = spike;
  bevel_upscale2x_sharpen_rgb(out_nodn.data(), kW, kH, p_nodn);
  bevel_upscale2x_sharpen_rgb(out_dn.data(), kW, kH, p_dn);

  const float boost_nodn = out_nodn[(16 * kW + 16) * 3] - 0.55f;
  const float boost_dn = out_dn[(16 * kW + 16) * 3] - 0.55f;
  EXPECT_GT(boost_nodn, boost_dn);
}

TEST(bevel_upscale2x_sharpen, alpha_channel_untouched_in_rgba_roundtrip)
{
  constexpr int kW = 16;
  constexpr int kH = 16;
  constexpr int kN = kW * kH;

  /* Simulate Cycles RGBA buffer (channel 3 = transparency = 1 - alpha). */
  std::vector<float> rgba(kN * 4, 0.0f);
  std::vector<float> orig_alpha(kN, 0.0f);
  std::vector<float> rgb(kN * 3, 0.0f);

  for (int i = 0; i < kN; ++i) {
    const float v = (i % 2 == 0) ? 0.30f : 0.60f;
    const float a = (i % 3 == 0) ? 0.0f : ((i % 3 == 1) ? 0.5f : 1.0f);
    rgba[4 * i + 0] = v;
    rgba[4 * i + 1] = v;
    rgba[4 * i + 2] = v;
    rgba[4 * i + 3] = a;
    orig_alpha[i] = a;
    rgb[3 * i + 0] = v;
    rgb[3 * i + 1] = v;
    rgb[3 * i + 2] = v;
  }

  BevelUpscale2xSharpenParams params;
  bevel_upscale2x_sharpen_rgb(rgb.data(), kW, kH, params);

  for (int i = 0; i < kN; ++i) {
    rgba[4 * i + 0] = rgb[3 * i + 0];
    rgba[4 * i + 1] = rgb[3 * i + 1];
    rgba[4 * i + 2] = rgb[3 * i + 2];
    EXPECT_FLOAT_EQ(rgba[4 * i + 3], orig_alpha[i]);
  }
}

/* BEVEL: BV-SMART-UPSCALE begin */
TEST(bevel_upscale2x_sharpen, lanczos3_flat_field_identity)
{
  struct DimCase {
    int src_w;
    int src_h;
    int dst_w;
    int dst_h;
  };
  const DimCase cases[] = {
      {16, 12, 24, 18}, /* 1.5x (QUALITY) */
      {16, 16, 32, 32}, /* 2.0x (PERFORMANCE) */
  };
  const float levels[] = {0.0f, 0.18f, 0.75f, 5.0f, 50.0f};
  const float alphas[] = {0.0f, 0.35f, 1.0f};

  for (const DimCase &dc : cases) {
    for (const float v : levels) {
      for (const float a : alphas) {
        std::vector<float> src(size_t(dc.src_w) * size_t(dc.src_h) * 4, 0.0f);
        for (int i = 0; i < dc.src_w * dc.src_h; ++i) {
          src[4 * i + 0] = v;
          src[4 * i + 1] = v * 0.8f;
          src[4 * i + 2] = v * 1.2f;
          src[4 * i + 3] = a;
        }

        for (const bool anti_ring : {true, false}) {
          std::vector<float> dst(size_t(dc.dst_w) * size_t(dc.dst_h) * 4, -1.0f);
          bevel_upscale_lanczos3_rgba_hdr(
              src.data(), dc.src_w, dc.src_h, dst.data(), dc.dst_w, dc.dst_h, anti_ring);

          const float tol = 1e-5f * std::max(1.0f, v);
          for (int i = 0; i < dc.dst_w * dc.dst_h; ++i) {
            EXPECT_NEAR(dst[4 * i + 0], v, tol);
            EXPECT_NEAR(dst[4 * i + 1], v * 0.8f, tol);
            EXPECT_NEAR(dst[4 * i + 2], v * 1.2f, tol);
            EXPECT_NEAR(dst[4 * i + 3], a, 1e-5f);
          }
        }
      }
    }
  }
}

TEST(bevel_upscale2x_sharpen, lanczos3_upscale_accuracy_and_alpha)
{
  struct DimCase {
    int src_w;
    int src_h;
    int dst_w;
    int dst_h;
  };
  const DimCase cases[] = {
      {40, 24, 60, 36}, /* 1.5x */
      {32, 32, 64, 64}, /* 2.0x */
  };

  auto eval_signal = [](const double u, const double v, const int w, const int h, float out[4]) {
    const double un = u / double(std::max(w - 1, 1));
    const double vn = v / double(std::max(h - 1, 1));
    const double kPi = 3.14159265358979323846;
    out[0] = float(0.10 + 0.65 * un);
    out[1] = float(0.15 + 0.55 * vn);
    out[2] = float(0.35 + 0.15 * std::cos(2.0 * kPi * un) * std::cos(2.0 * kPi * vn));
    out[3] = float(0.05 + 0.90 * (0.5 * un + 0.5 * vn));
  };

  for (const DimCase &dc : cases) {
    std::vector<float> src(size_t(dc.src_w) * size_t(dc.src_h) * 4, 0.0f);
    for (int y = 0; y < dc.src_h; ++y) {
      for (int x = 0; x < dc.src_w; ++x) {
        eval_signal(double(x), double(y), dc.src_w, dc.src_h, &src[(y * dc.src_w + x) * 4]);
      }
    }

    std::vector<float> dst(size_t(dc.dst_w) * size_t(dc.dst_h) * 4, 0.0f);
    bevel_upscale_lanczos3_rgba_hdr(
        src.data(), dc.src_w, dc.src_h, dst.data(), dc.dst_w, dc.dst_h, /*anti_ring=*/true);

    double max_err_rgb = 0.0;
    double max_err_alpha = 0.0;
    for (int y = 0; y < dc.dst_h; ++y) {
      const double cy = (double(y) + 0.5) * (double(dc.src_h) / double(dc.dst_h)) - 0.5;
      for (int x = 0; x < dc.dst_w; ++x) {
        const double cx = (double(x) + 0.5) * (double(dc.src_w) / double(dc.dst_w)) - 0.5;
        const float *px = &dst[(y * dc.dst_w + x) * 4];
        for (int c = 0; c < 4; ++c) {
          EXPECT_TRUE(std::isfinite(px[c]));
          EXPECT_GE(px[c], 0.0f);
        }
        EXPECT_LE(px[3], 1.0f);

        if (x >= 6 && x < dc.dst_w - 6 && y >= 6 && y < dc.dst_h - 6) {
          float gt[4];
          eval_signal(cx, cy, dc.src_w, dc.src_h, gt);
          for (int c = 0; c < 3; ++c) {
            max_err_rgb = std::max(max_err_rgb, std::fabs(double(px[c]) - double(gt[c])));
          }
          max_err_alpha = std::max(max_err_alpha, std::fabs(double(px[3]) - double(gt[3])));
        }
      }
    }

    EXPECT_LT(max_err_rgb, 0.015) << "Smooth gradient RGB reconstruction error too large";
    EXPECT_LT(max_err_alpha, 0.010) << "Smooth gradient alpha reconstruction error too large";

    /* Verify overlapping/aliased in-place buffer produces identical output. */
    std::vector<float> inplace(size_t(dc.dst_w) * size_t(dc.dst_h) * 4, 0.0f);
    std::copy(src.begin(), src.end(), inplace.begin());
    bevel_upscale_lanczos3_rgba_hdr(inplace.data(),
                                    dc.src_w,
                                    dc.src_h,
                                    inplace.data(),
                                    dc.dst_w,
                                    dc.dst_h,
                                    /*anti_ring=*/true);
    for (size_t i = 0; i < dst.size(); ++i) {
      EXPECT_FLOAT_EQ(inplace[i], dst[i]);
    }
  }
}

TEST(bevel_upscale2x_sharpen, lanczos3_hdr_emitter_anti_ringing)
{
  constexpr int kSrcW = 24;
  constexpr int kSrcH = 24;
  std::vector<float> src(kSrcW * kSrcH * 4, 0.0f);
  for (int i = 0; i < kSrcW * kSrcH; ++i) {
    src[4 * i + 0] = 0.05f;
    src[4 * i + 1] = 0.05f;
    src[4 * i + 2] = 0.05f;
    src[4 * i + 3] = 0.25f;
  }

  /* Extreme 1000.0 HDR emitter block and single-pixel impulse on 0.05 dark floor. */
  for (int y = 10; y <= 12; ++y) {
    for (int x = 10; x <= 12; ++x) {
      float *p = &src[(y * kSrcW + x) * 4];
      p[0] = 1000.0f;
      p[1] = 800.0f;
      p[2] = 600.0f;
      p[3] = 1.0f;
    }
  }
  {
    float *p = &src[(18 * kSrcW + 4) * 4];
    p[0] = 1000.0f;
    p[1] = 1000.0f;
    p[2] = 1000.0f;
    p[3] = 0.9f;
  }

  const int dst_dims[][2] = {{36, 36}, {48, 48}};
  for (const auto &dd : dst_dims) {
    const int dst_w = dd[0];
    const int dst_h = dd[1];
    std::vector<float> dst(size_t(dst_w) * size_t(dst_h) * 4, 0.0f);
    bevel_upscale_lanczos3_rgba_hdr(
        src.data(), kSrcW, kSrcH, dst.data(), dst_w, dst_h, /*anti_ring=*/true);

    for (int y = 0; y < dst_h; ++y) {
      const double cy = (double(y) + 0.5) * (double(kSrcH) / double(dst_h)) - 0.5;
      const int by = int(std::floor(cy));
      const int y0 = std::max(0, std::min(kSrcH - 1, by));
      const int y1 = std::max(0, std::min(kSrcH - 1, by + 1));

      for (int x = 0; x < dst_w; ++x) {
        const double cx = (double(x) + 0.5) * (double(kSrcW) / double(dst_w)) - 0.5;
        const int bx = int(std::floor(cx));
        const int x0 = std::max(0, std::min(kSrcW - 1, bx));
        const int x1 = std::max(0, std::min(kSrcW - 1, bx + 1));

        const float *f = &src[(y0 * kSrcW + x0) * 4];
        const float *g = &src[(y0 * kSrcW + x1) * 4];
        const float *j = &src[(y1 * kSrcW + x0) * 4];
        const float *k = &src[(y1 * kSrcW + x1) * 4];
        const float *out = &dst[(y * dst_w + x) * 4];

        for (int c = 0; c < 4; ++c) {
          ASSERT_TRUE(std::isfinite(out[c]));
          EXPECT_GE(out[c], 0.0f);
          const float mn = std::min(std::min(f[c], g[c]), std::min(j[c], k[c]));
          const float mx = std::max(std::max(f[c], g[c]), std::max(j[c], k[c]));
          EXPECT_GE(out[c], mn - 1e-5f)
              << "Under-ringing below enclosing 2x2 quad at (" << x << "," << y << ") ch " << c;
          EXPECT_LE(out[c], mx + 1e-5f)
              << "Over-ringing above enclosing 2x2 quad at (" << x << "," << y << ") ch " << c;
        }
        EXPECT_LE(out[3], 1.0f);
      }
    }
  }

  /* Verify NaN / Inf / negative / out-of-range alpha inputs are sanitized safely. */
  std::vector<float> bad_src(8 * 8 * 4, 0.25f);
  bad_src[(4 * 8 + 4) * 4 + 0] = std::numeric_limits<float>::quiet_NaN();
  bad_src[(4 * 8 + 4) * 4 + 1] = std::numeric_limits<float>::infinity();
  bad_src[(4 * 8 + 4) * 4 + 2] = -10.0f;
  bad_src[(4 * 8 + 4) * 4 + 3] = 2.5f;
  std::vector<float> bad_dst(12 * 12 * 4, 0.0f);
  bevel_upscale_lanczos3_rgba_hdr(bad_src.data(), 8, 8, bad_dst.data(), 12, 12, /*anti_ring=*/true);
  for (int i = 0; i < 12 * 12; ++i) {
    for (int c = 0; c < 3; ++c) {
      EXPECT_TRUE(std::isfinite(bad_dst[4 * i + c]));
      EXPECT_GE(bad_dst[4 * i + c], 0.0f);
    }
    EXPECT_TRUE(std::isfinite(bad_dst[4 * i + 3]));
    EXPECT_GE(bad_dst[4 * i + 3], 0.0f);
    EXPECT_LE(bad_dst[4 * i + 3], 1.0f);
  }
}

TEST(bevel_upscale2x_sharpen, lanczos3_border_offset_alignment)
{
  struct CropCase {
    int full_src_w;
    int full_src_h;
    int full_dst_w;
    int full_dst_h;
    int src_x;
    int src_y;
    int crop_src_w;
    int crop_src_h;
    int dst_x;
    int dst_y;
    int crop_dst_w;
    int crop_dst_h;
    int interior_margin;
  };

  const CropCase cases[] = {
      /* 1.5x border sub-region */
      {40, 30, 60, 45, 8, 6, 24, 18, 12, 9, 36, 27, 6},
      /* 2.0x border sub-region */
      {32, 24, 64, 48, 6, 4, 20, 16, 12, 8, 40, 32, 8},
  };

  for (const CropCase &cc : cases) {
    std::vector<float> full_src(size_t(cc.full_src_w) * size_t(cc.full_src_h) * 4, 0.0f);
    for (int y = 0; y < cc.full_src_h; ++y) {
      for (int x = 0; x < cc.full_src_w; ++x) {
        float *p = &full_src[(y * cc.full_src_w + x) * 4];
        p[0] = 0.10f + 0.02f * float(x) + 0.15f * std::sin(0.35f * float(y));
        p[1] = 0.20f + 0.015f * float(y) + (((x + y) % 3 == 0) ? 0.35f : 0.0f);
        p[2] = 0.30f + 0.25f * std::cos(0.4f * float(x) - 0.3f * float(y));
        p[3] = std::max(0.0f, std::min(1.0f, 0.10f + 0.80f * float(x) / float(cc.full_src_w)));
      }
    }

    std::vector<float> full_dst(size_t(cc.full_dst_w) * size_t(cc.full_dst_h) * 4, 0.0f);
    bevel_upscale_lanczos3_rgba_hdr(full_src.data(),
                                    cc.full_src_w,
                                    cc.full_src_h,
                                    full_dst.data(),
                                    cc.full_dst_w,
                                    cc.full_dst_h,
                                    /*anti_ring=*/true);

    std::vector<float> crop_src(size_t(cc.crop_src_w) * size_t(cc.crop_src_h) * 4, 0.0f);
    for (int y = 0; y < cc.crop_src_h; ++y) {
      for (int x = 0; x < cc.crop_src_w; ++x) {
        const float *s = &full_src[((cc.src_y + y) * cc.full_src_w + (cc.src_x + x)) * 4];
        float *d = &crop_src[(y * cc.crop_src_w + x) * 4];
        for (int c = 0; c < 4; ++c) {
          d[c] = s[c];
        }
      }
    }

    std::vector<float> crop_dst(size_t(cc.crop_dst_w) * size_t(cc.crop_dst_h) * 4, 0.0f);
    bevel_upscale_lanczos3_rgba_hdr(crop_src.data(),
                                    cc.crop_src_w,
                                    cc.crop_src_h,
                                    crop_dst.data(),
                                    cc.crop_dst_w,
                                    cc.crop_dst_h,
                                    /*anti_ring=*/true,
                                    cc.src_x,
                                    cc.src_y,
                                    cc.full_src_w,
                                    cc.full_src_h,
                                    cc.dst_x,
                                    cc.dst_y,
                                    cc.full_dst_w,
                                    cc.full_dst_h);

    for (int y = cc.interior_margin; y < cc.crop_dst_h - cc.interior_margin; ++y) {
      for (int x = cc.interior_margin; x < cc.crop_dst_w - cc.interior_margin; ++x) {
        const float *cpx = &crop_dst[(y * cc.crop_dst_w + x) * 4];
        const float *fpx = &full_dst[((cc.dst_y + y) * cc.full_dst_w + (cc.dst_x + x)) * 4];
        for (int c = 0; c < 4; ++c) {
          EXPECT_NEAR(cpx[c], fpx[c], 1e-6f)
              << "Border crop mismatch at (" << x << "," << y << ") ch " << c;
        }
      }
    }
  }
}

TEST(bevel_upscale2x_sharpen, optix_upscale2x_odd_border_origin_rejected)
{
  auto make_border = [](const int full_x,
                        const int full_y,
                        const int window_x,
                        const int window_y) {
    BufferParams p;
    p.width = 128;
    p.height = 128;
    p.window_x = window_x;
    p.window_y = window_y;
    p.window_width = 128;
    p.window_height = 128;
    p.full_x = full_x;
    p.full_y = full_y;
    p.full_width = 512;
    p.full_height = 512;
    p.update_offset_stride();
    return p;
  };

  /* Even origins are valid for OptiX 2x upscaling. */
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_border(0, 0, 0, 0)));
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_border(12, 8, 4, 2)));

  /* Odd border origins (`full_x`, `full_y`, `window_x`, `window_y`) must be rejected. */
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_border(13, 8, 0, 0)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_border(12, 9, 0, 0)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_border(12, 8, 1, 0)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_border(12, 8, 0, 3)));
}

TEST(bevel_upscale2x_sharpen, transparent_silhouette_alpha_rcas_mask_helper)
{
  /* Opaque (`alpha >= 0.999`) and fully transparent sky (`alpha <= 0.001`) stay untouched (1.0),
   * while semi-transparent silhouette edges suppress premultiplied RCAS ringing via smoothstep. */
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(1.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(0.9995f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(0.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(0.0005f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(0.50f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_smart_upscale_alpha_rcas_mask(0.95f), 0.0f);
  EXPECT_NEAR(bevel_smart_upscale_alpha_rcas_mask(0.975f), 0.5f, 1e-4f);
}

TEST(bevel_upscale2x_sharpen, premul_transparency_no_bright_halo)
{
  constexpr int kSrcW = 16;
  constexpr int kSrcH = 16;
  constexpr int kDstW = 24;
  constexpr int kDstH = 24;

  /* Low-res Cycles RGBA buffer (channel 3 = transparency = 1 - alpha):
   * - x < 7:  dark cloth surface (straight RGB = 0.20, alpha = 0.85 -> premul = 0.17, transp = 0.15)
   * - x == 7: OIDN-bled thin fuzz edge (alpha = 0.08 -> transp = 0.92, premul = 0.07 -> straight 0.875)
   * - x >= 8: transparent sky (alpha = 0.0 -> transp = 1.0, RGB = 0.0)
   * - (13, 13): isolated additive emissive pixel (alpha = 0.0 -> transp = 1.0, RGB = 1.5). */
  std::vector<float> src(size_t(kSrcW) * size_t(kSrcH) * 4, 0.0f);
  for (int y = 0; y < kSrcH; ++y) {
    for (int x = 0; x < kSrcW; ++x) {
      float *p = &src[(y * kSrcW + x) * 4];
      if (x < 7) {
        p[0] = p[1] = p[2] = 0.20f * 0.85f;
        p[3] = 1.0f - 0.85f;
      }
      else if (x == 7) {
        p[0] = p[1] = p[2] = 0.07f;
        p[3] = 1.0f - 0.08f;
      }
      else {
        p[0] = p[1] = p[2] = 0.0f;
        p[3] = 1.0f;
      }
    }
  }
  {
    float *em = &src[(13 * kSrcW + 13) * 4];
    em[0] = em[1] = em[2] = 1.5f;
    em[3] = 1.0f; /* alpha = 0.0 (pure additive emission) */
  }

  std::vector<float> dst(size_t(kDstW) * size_t(kDstH) * 4, 0.0f);
  bevel_upscale_lanczos3_rgba_hdr(src.data(),
                                  kSrcW,
                                  kSrcH,
                                  dst.data(),
                                  kDstW,
                                  kDstH,
                                  /*anti_ring=*/true,
                                  0,
                                  0,
                                  0,
                                  0,
                                  0,
                                  0,
                                  0,
                                  0,
                                  /*premul_transparency=*/true);

  int semi_checked = 0;
  float max_semi_straight = 0.0f;
  float max_additive_rgb = 0.0f;
  for (int y = 0; y < kDstH; ++y) {
    for (int x = 0; x < kDstW; ++x) {
      const float *p = &dst[(y * kDstW + x) * 4];
      const float alpha = 1.0f - p[3];
      for (int c = 0; c < 4; ++c) {
        ASSERT_TRUE(std::isfinite(p[c]));
        EXPECT_GE(p[c], 0.0f);
      }
      if (alpha > 1e-3f && alpha < 0.999f) {
        ++semi_checked;
        for (int c = 0; c < 3; ++c) {
          const float straight = p[c] / alpha;
          max_semi_straight = std::max(max_semi_straight, straight);
          EXPECT_LE(straight, 0.22f)
              << "Bright premul alpha halo at (" << x << "," << y << ") alpha=" << alpha
              << " premul=" << p[c] << " straight=" << straight;
        }
      }
      if (alpha <= 1e-3f) {
        max_additive_rgb = std::max(max_additive_rgb, p[0]);
      }
    }
  }
  EXPECT_GT(semi_checked, 0);
  EXPECT_LE(max_semi_straight, 0.22f);
  EXPECT_GT(max_additive_rgb, 1.0f) << "Additive emissive pixel (alpha=0, RGB=1.5) was clipped";
}
/* BEVEL: BV-SMART-UPSCALE end */

CCL_NAMESPACE_END
