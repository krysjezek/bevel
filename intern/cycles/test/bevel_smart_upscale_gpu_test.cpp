/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SMART-UPSCALE-GPU -- Pure host C++ unit tests verifying:
 *   1. `bevel_smart_upscale_lanczos3_weight` accuracy across `[0, 3]` including near-zero Taylor
 *      transition.
 *   2. Exact `< 1e-4` numerical parity between the shared host/device Lanczos-3 math in
 *      `kernel/film/bevel_smart_upscale.h` and `bevel_upscale_lanczos3_rgba_hdr` in
 *      `integrator/bevel_upscale2x_sharpen.cpp` (full-frame, HDR emitters, alpha clamping, and
 *      cropped render-border sub-regions).
 *   3. Exact `< 1e-4` numerical parity between `bevel_smart_upscale_rcas_pixel` (GPU Kernel 4)
 *      and host `bevel_upscale2x_sharpen_rgb` (pure AMD FidelityFX FSR 1.0 RCAS).
 *   4. Render-border / window-offset pixel indexing and `Device` base-class fallback defaults
 *      (`BevelSmartUpscaleLanczosParams` & `BevelSmartUpscaleRcasParams`).
 *   5. Phase 5B #2A denoiser-off VRAM reserve cancellation accounting. */

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "device/bevel_smart_upscale_gpu.h"
#include "device/bevel_vram_budget.h"
#include "device/device.h"
#include "integrator/bevel_upscale2x_sharpen.h"
#include "kernel/film/bevel_smart_upscale.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Reference double-precision Lanczos-3 weight matching `bevel_upscale2x_sharpen.cpp`. */
double ref_lanczos3_weight(const double d)
{
  constexpr double kPi = 3.14159265358979323846;
  const double ad = std::fabs(d);
  if (ad < 1e-6) {
    return 1.0;
  }
  if (ad >= 3.0) {
    return 0.0;
  }
  const double pi_d = kPi * ad;
  const double pi_d_3 = pi_d / 3.0;
  return (std::sin(pi_d) / pi_d) * (std::sin(pi_d_3) / pi_d_3);
}

/* Host simulation of GPU kernels 1 & 2 (`bevel_smart_upscale_lanczos_x` & `_y`) calling the exact
 * shared `ccl_device_inline` math from `kernel/film/bevel_smart_upscale.h`. */
void simulate_gpu_lanczos3_rgba(const float *src_rgba,
                                const int low_w,
                                const int low_h,
                                float *dst_rgba,
                                const int out_w,
                                const int out_h,
                                const bool anti_ring,
                                const int low_full_x = 0,
                                const int low_full_y = 0,
                                const int low_full_w = 0,
                                const int low_full_h = 0,
                                const int out_full_x = 0,
                                const int out_full_y = 0,
                                const int out_full_w = 0,
                                const int out_full_h = 0)
{
  std::vector<float> tmp(size_t(low_h) * size_t(out_w) * 4, 0.0f);

  /* Pass 1: Horizontal (`lanczos_x`). */
  for (int y = 0; y < low_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      int idx[6];
      float w[6];
      int i0 = 0;
      int i1 = 0;
      bevel_smart_upscale_lanczos3_taps(
          x, low_w, out_w, low_full_x, low_full_w, out_full_x, out_full_w, idx, w, &i0, &i1);
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        float px[4];
        bevel_smart_upscale_read_rb_rgba(
            src_rgba, 0, low_w, 4, 0, -1, 1.0f, idx[k], y, true, px);
        for (int c = 0; c < 4; ++c) {
          acc[c] += w[k] * px[c];
        }
      }
      if (anti_ring) {
        float p0[4];
        float p1[4];
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, i0, y, true, p0);
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, i1, y, true, p1);
        for (int c = 0; c < 4; ++c) {
          acc[c] = bevel_smart_upscale_clampf(
              acc[c], std::min(p0[c], p1[c]), std::max(p0[c], p1[c]));
        }
      }
      float *out = tmp.data() + (size_t(y) * size_t(out_w) + size_t(x)) * 4;
      for (int c = 0; c < 4; ++c) {
        out[c] = acc[c];
      }
    }
  }

  /* Pass 2: Vertical (`lanczos_y`). */
  for (int y = 0; y < out_h; ++y) {
    int y_idx[6];
    float y_w[6];
    int yi0 = 0;
    int yi1 = 0;
    bevel_smart_upscale_lanczos3_taps(
        y, low_h, out_h, low_full_y, low_full_h, out_full_y, out_full_h, y_idx, y_w, &yi0, &yi1);
    for (int x = 0; x < out_w; ++x) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const float *px = tmp.data() + (size_t(y_idx[k]) * size_t(out_w) + size_t(x)) * 4;
        for (int c = 0; c < 4; ++c) {
          acc[c] += y_w[k] * px[c];
        }
      }
      if (anti_ring) {
        int xi0 = 0;
        int xi1 = 0;
        bevel_smart_upscale_lanczos3_enclosing_pair(
            x, low_w, out_w, low_full_x, low_full_w, out_full_x, out_full_w, &xi0, &xi1);
        float pf[4], pg[4], pj[4], pk[4];
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, xi0, yi0, true, pf);
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, xi1, yi0, true, pg);
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, xi0, yi1, true, pj);
        bevel_smart_upscale_read_rb_rgba(src_rgba, 0, low_w, 4, 0, -1, 1.0f, xi1, yi1, true, pk);
        for (int c = 0; c < 3; ++c) {
          const float mn = std::min(std::min(pf[c], pg[c]), std::min(pj[c], pk[c]));
          const float mx = std::max(std::max(pf[c], pg[c]), std::max(pj[c], pk[c]));
          acc[c] = bevel_smart_upscale_clampf(acc[c], mn, mx);
        }
        const float mn_a = std::min(std::min(pf[3], pg[3]), std::min(pj[3], pk[3]));
        const float mx_a = std::max(std::max(pf[3], pg[3]), std::max(pj[3], pk[3]));
        acc[3] = bevel_smart_upscale_clampf(
            bevel_smart_upscale_clampf(acc[3], mn_a, mx_a), 0.0f, 1.0f);
      }
      else {
        acc[0] = bevel_smart_upscale_sanitize_nonneg(acc[0]);
        acc[1] = bevel_smart_upscale_sanitize_nonneg(acc[1]);
        acc[2] = bevel_smart_upscale_sanitize_nonneg(acc[2]);
        acc[3] = bevel_smart_upscale_sanitize_unit(acc[3]);
      }
      float *out = dst_rgba + (size_t(y) * size_t(out_w) + size_t(x)) * 4;
      for (int c = 0; c < 4; ++c) {
        out[c] = acc[c];
      }
    }
  }
}

/* Host simulation of GPU kernel 4 (`bevel_smart_upscale_rcas`) calling the exact shared
 * `ccl_device_inline` math from `kernel/film/bevel_smart_upscale.h`. */
void simulate_gpu_rcas_rgba(const float *u2x_rgba,
                            const int width,
                            const int height,
                            const BevelUpscale2xSharpenParams &params,
                            float *out_rgba)
{
  const float eff_exposure = (std::isfinite(params.exposure) && params.exposure > 1e-6f) ?
                                 params.exposure :
                                 1.0f;

  auto to_perc = [eff_exposure](const float *px, float dst[3]) {
    dst[0] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[0]) * eff_exposure);
    dst[1] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[1]) * eff_exposure);
    dst[2] = bevel_smart_upscale_hdr_to_perceptual(
        bevel_smart_upscale_sanitize_nonneg(px[2]) * eff_exposure);
  };

  for (int y = 0; y < height; ++y) {
    const int y_top = bevel_smart_upscale_clampi(y - 1, 0, height - 1);
    const int y_bot = bevel_smart_upscale_clampi(y + 1, 0, height - 1);
    for (int x = 0; x < width; ++x) {
      const int x_lft = bevel_smart_upscale_clampi(x - 1, 0, width - 1);
      const int x_rgt = bevel_smart_upscale_clampi(x + 1, 0, width - 1);
      const size_t idx = size_t(y) * size_t(width) + size_t(x);

      const float *u_b = u2x_rgba + (size_t(y_top) * size_t(width) + size_t(x)) * 4;
      const float *u_d = u2x_rgba + (size_t(y) * size_t(width) + size_t(x_lft)) * 4;
      const float *u_e = u2x_rgba + idx * 4;
      const float *u_f = u2x_rgba + (size_t(y) * size_t(width) + size_t(x_rgt)) * 4;
      const float *u_h = u2x_rgba + (size_t(y_bot) * size_t(width) + size_t(x)) * 4;

      const float src_rgb[3] = {u_e[0], u_e[1], u_e[2]};
      float b[3], d[3], e[3], f[3], h[3];
      to_perc(u_b, b);
      to_perc(u_d, d);
      to_perc(u_e, e);
      to_perc(u_f, f);
      to_perc(u_h, h);

      float dst_rgb[3];
      bevel_smart_upscale_rcas_pixel(src_rgb,
                                     b,
                                     d,
                                     e,
                                     f,
                                     h,
                                     params.rcas_sharpness,
                                     1.0f,
                                     eff_exposure,
                                     params.rcas_denoise,
                                     dst_rgb);
      out_rgba[4 * idx + 0] = dst_rgb[0];
      out_rgba[4 * idx + 1] = dst_rgb[1];
      out_rgba[4 * idx + 2] = dst_rgb[2];
      out_rgba[4 * idx + 3] = bevel_smart_upscale_sanitize_unit(u_e[3]);
    }
  }
}

/* Minimal concrete Device subclass to verify base-class fallback defaults. */
class FallbackTestDevice : public Device {
 public:
  FallbackTestDevice(const DeviceInfo &info_, Stats &stats_, Profiler &profiler_)
      : Device(info_, stats_, profiler_, true)
  {
  }
  ~FallbackTestDevice() override = default;
  BVHLayoutMask get_bvh_layout_mask(const uint64_t /*kernel_features*/) const override
  {
    return 0;
  }
  void mem_alloc(device_memory & /*mem*/) override {}
  void mem_copy_to(device_memory & /*mem*/) override {}
  void mem_move_to_host(device_memory & /*mem*/) override {}
  void mem_copy_from(
      device_memory & /*mem*/, size_t /*y*/, size_t /*w*/, size_t /*h*/, size_t /*elem*/) override
  {
  }
  void mem_zero(device_memory & /*mem*/) override {}
  void mem_free(device_memory & /*mem*/) override {}
  void const_copy_to(const char * /*name*/, void * /*host*/, size_t /*size*/) override {}
};

}  // namespace

TEST(bevel_smart_upscale_gpu, lanczos3_weight_matches_double_reference)
{
  /* Sweep dense samples across [-3.5, 3.5] including the Taylor boundary at |x| = 0.05 and
   * exact zeros at |x| = 1, 2, 3. */
  const float special_pts[] = {0.0f,
                               1e-7f,
                               1e-5f,
                               1e-3f,
                               0.049f,
                               0.05f,
                               0.051f,
                               0.25f,
                               0.5f,
                               1.0f,
                               1.5f,
                               2.0f,
                               2.5f,
                               3.0f,
                               3.5f};
  for (const float x : special_pts) {
    const float pos = bevel_smart_upscale_lanczos3_weight(x);
    const float neg = bevel_smart_upscale_lanczos3_weight(-x);
    const double ref = ref_lanczos3_weight(double(x));
    EXPECT_NEAR(pos, float(ref), 1e-5f) << "x=" << x;
    EXPECT_NEAR(neg, pos, 1e-7f) << "symmetry at x=" << x;
  }

  for (int i = 0; i <= 600; ++i) {
    const float x = -3.0f + 6.0f * (float(i) / 600.0f);
    const float got = bevel_smart_upscale_lanczos3_weight(x);
    const double ref = ref_lanczos3_weight(double(x));
    EXPECT_NEAR(got, float(ref), 1e-5f) << "x=" << x;
  }
}

TEST(bevel_smart_upscale_gpu, lanczos3_matches_host_tbb_hdr_edges_and_alpha)
{
  constexpr int kLowW = 32;
  constexpr int kLowH = 24;
  constexpr int kOutW = 64;
  constexpr int kOutH = 48;

  std::vector<float> src(size_t(kLowW) * size_t(kLowH) * 4, 0.0f);
  for (int y = 0; y < kLowH; ++y) {
    for (int x = 0; x < kLowW; ++x) {
      const size_t idx = size_t(y) * size_t(kLowW) + size_t(x);
      /* Sharp HDR emitter step (1500.0 next to 0.05), diagonal gradient, negative/NaN stress. */
      const bool emitter = (x >= 12 && x <= 18 && y >= 8 && y <= 14);
      src[4 * idx + 0] = emitter ? 1500.0f : (0.05f + 0.02f * float(x));
      src[4 * idx + 1] = emitter ? 800.0f : (0.10f + 0.03f * float(y));
      src[4 * idx + 2] = ((x + y) % 5 == 0) ? -2.5f : (0.20f + 0.01f * float(x + y));
      src[4 * idx + 3] = (x < kLowW / 2) ? -0.25f : (1.35f * float(y) / float(kLowH - 1));
    }
  }
  /* Inject NaN / +Inf to verify sanitization parity. */
  src[4 * (3 * kLowW + 5) + 0] = std::numeric_limits<float>::quiet_NaN();
  src[4 * (3 * kLowW + 6) + 1] = std::numeric_limits<float>::infinity();
  src[4 * (3 * kLowW + 7) + 3] = std::numeric_limits<float>::quiet_NaN();

  for (const bool anti_ring : {true, false}) {
    std::vector<float> ref_out(size_t(kOutW) * size_t(kOutH) * 4, 0.0f);
    std::vector<float> gpu_out(size_t(kOutW) * size_t(kOutH) * 4, 0.0f);

    bevel_upscale_lanczos3_rgba_hdr(
        src.data(), kLowW, kLowH, ref_out.data(), kOutW, kOutH, anti_ring);
    simulate_gpu_lanczos3_rgba(src.data(), kLowW, kLowH, gpu_out.data(), kOutW, kOutH, anti_ring);

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
      ASSERT_TRUE(std::isfinite(gpu_out[i])) << "non-finite at i=" << i;
      if (i % 4 < 3) {
        EXPECT_GE(gpu_out[i], 0.0f);
      }
      else {
        EXPECT_GE(gpu_out[i], 0.0f);
        EXPECT_LE(gpu_out[i], 1.0f);
      }
      const float diff = std::fabs(gpu_out[i] - ref_out[i]);
      max_diff = std::max(max_diff, diff);
      /* Scale tolerance for 1500.0 HDR emitters so both relative and absolute accuracy hold. */
      const float tol = std::max(1e-4f, 1e-4f * std::fabs(ref_out[i]));
      EXPECT_LE(diff, tol) << "anti_ring=" << anti_ring << " i=" << i << " ref=" << ref_out[i]
                           << " gpu=" << gpu_out[i];
    }
    EXPECT_LT(max_diff, 0.05f);
  }
}

TEST(bevel_smart_upscale_gpu, rcas_matches_host_tbb_within_1e4)
{
  constexpr int kW = 48;
  constexpr int kH = 48;
  constexpr size_t kN = size_t(kW) * size_t(kH);

  std::vector<float> src_rgb(kN * 3, 0.0f);
  std::vector<float> src_rgba(kN * 4, 0.0f);

  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const size_t idx = size_t(y) * size_t(kW) + size_t(x);
      float r = 0.25f + 0.01f * float(x);
      float g = 0.20f + 0.01f * float(y);
      float b = ((x / 3 + y / 3) % 2 == 0) ? 0.65f : 0.15f;

      if (x >= 20 && x <= 26 && y >= 18 && y <= 24) {
        /* Bright HDR emitter block (> 8.0) verifying highlight preservation parity. */
        r = 40.0f;
        g = 35.0f;
        b = 30.0f;
      }
      else if (x == 10 && y == 10) {
        /* Single-pixel impulse verifying FSR noise attenuation parity. */
        r = 0.90f;
        g = 0.85f;
        b = 0.80f;
      }

      src_rgb[3 * idx + 0] = r;
      src_rgb[3 * idx + 1] = g;
      src_rgb[3 * idx + 2] = b;
      src_rgba[4 * idx + 0] = r;
      src_rgba[4 * idx + 1] = g;
      src_rgba[4 * idx + 2] = b;
      src_rgba[4 * idx + 3] = (idx % 5 == 0) ? 0.0f : 0.75f;
    }
  }

  for (const bool denoise : {false, true}) {
    for (const float sharpness : {0.16f, 0.22f, 0.35f}) {
      BevelUpscale2xSharpenParams params;
      params.exposure = 1.25f;
      params.rcas_sharpness = sharpness;
      params.rcas_denoise = denoise;

      std::vector<float> host_rgb = src_rgb;
      bevel_upscale2x_sharpen_rgb(host_rgb.data(), kW, kH, params);

      std::vector<float> gpu_rgba(kN * 4, 0.0f);
      simulate_gpu_rcas_rgba(src_rgba.data(), kW, kH, params, gpu_rgba.data());

      float max_diff = 0.0f;
      for (size_t i = 0; i < kN; ++i) {
        EXPECT_GE(gpu_rgba[4 * i + 3], 0.0f);
        EXPECT_LE(gpu_rgba[4 * i + 3], 1.0f);
        for (int c = 0; c < 3; ++c) {
          ASSERT_TRUE(std::isfinite(gpu_rgba[4 * i + c]));
          EXPECT_GE(gpu_rgba[4 * i + c], 0.0f);
          const float diff = std::fabs(gpu_rgba[4 * i + c] - host_rgb[3 * i + c]);
          max_diff = std::max(max_diff, diff);
        }
      }
      EXPECT_LT(max_diff, 1e-4f) << "denoise=" << denoise << " sharpness=" << sharpness;
    }
  }
}

TEST(bevel_smart_upscale_gpu, render_border_and_window_offset_alignment)
{
  /* Cropped render border inside a 120x90 full frame at 1.5x (80x60 -> 120x90). */
  constexpr int kLowFullW = 80;
  constexpr int kLowFullH = 60;
  constexpr int kOutFullW = 120;
  constexpr int kOutFullH = 90;
  constexpr int kLowFullX = 20;
  constexpr int kLowFullY = 14;
  constexpr int kLowW = 30;
  constexpr int kLowH = 22;
  constexpr int kOutFullX = 30;
  constexpr int kOutFullY = 21;
  constexpr int kOutW = 45;
  constexpr int kOutH = 33;

  std::vector<float> src(size_t(kLowW) * size_t(kLowH) * 4, 0.0f);
  for (int y = 0; y < kLowH; ++y) {
    for (int x = 0; x < kLowW; ++x) {
      const size_t idx = size_t(y) * size_t(kLowW) + size_t(x);
      src[4 * idx + 0] = 0.1f + 0.03f * float(x) + 0.02f * float(y);
      src[4 * idx + 1] = ((x ^ y) & 1) ? 0.8f : 0.2f;
      src[4 * idx + 2] = 0.5f * float(y) / float(kLowH);
      src[4 * idx + 3] = 0.25f + 0.5f * float(x) / float(kLowW);
    }
  }

  std::vector<float> ref_out(size_t(kOutW) * size_t(kOutH) * 4, 0.0f);
  std::vector<float> gpu_out(size_t(kOutW) * size_t(kOutH) * 4, 0.0f);

  bevel_upscale_lanczos3_rgba_hdr(src.data(),
                                  kLowW,
                                  kLowH,
                                  ref_out.data(),
                                  kOutW,
                                  kOutH,
                                  /*anti_ring=*/true,
                                  kLowFullX,
                                  kLowFullY,
                                  kLowFullW,
                                  kLowFullH,
                                  kOutFullX,
                                  kOutFullY,
                                  kOutFullW,
                                  kOutFullH);

  simulate_gpu_lanczos3_rgba(src.data(),
                             kLowW,
                             kLowH,
                             gpu_out.data(),
                             kOutW,
                             kOutH,
                             /*anti_ring=*/true,
                             kLowFullX,
                             kLowFullY,
                             kLowFullW,
                             kLowFullH,
                             kOutFullX,
                             kOutFullY,
                             kOutFullW,
                             kOutFullH);

  float max_diff = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(gpu_out[i] - ref_out[i]));
  }
  EXPECT_LT(max_diff, 1e-4f);

  /* Verify RenderBuffers pixel indexing with non-zero base_index and stride. */
  constexpr uint64_t kBaseIndex = 128;
  constexpr int kStride = 64;
  EXPECT_EQ(bevel_smart_upscale_pixel_index(kBaseIndex, kStride, 7, 5),
            kBaseIndex + 5u * uint64_t(kStride) + 7u);
}

TEST(bevel_smart_upscale_gpu, device_base_class_fallback_defaults)
{
  DeviceInfo info;
  info.type = DEVICE_CPU;
  Stats stats;
  Profiler profiler;
  FallbackTestDevice dev(info, stats, profiler);

  BevelSmartUpscaleLanczosParams lp;
  BevelSmartUpscaleRcasParams rp;
  EXPECT_FALSE(dev.bevel_smart_upscale_gpu_supported());
  EXPECT_FALSE(dev.bevel_smart_upscale_gpu_lanczos(lp));
  EXPECT_FALSE(dev.bevel_smart_upscale_gpu_rcas(rp));
  EXPECT_FALSE(dev.bevel_device_buffer_copy_dtod(1, 2, 16));
  EXPECT_EQ(dev.bevel_device_scratch_alloc(1024), device_ptr(0));
  dev.bevel_device_scratch_free(0);
}

TEST(bevel_smart_upscale_gpu, phase5b_denoiser_off_cancels_768mib_fallback_reserve)
{
  BevelVramState s;
  s.total = size_t(8) << 30;
  s.free = size_t(3000) << 20;
  s.next_buffers_bytes = size_t(128) << 20;
  s.pool_bytes = size_t(256) << 20;
  s.resident_pool_bytes = s.pool_bytes;
  s.denoiser_scratch = 0;

  /* Before Phase 5B #2A fix: `resident_denoiser_scratch = 0` while `bevel_pipe_frame_reserve`
   * charges `BEVEL_DENOISER_SCRATCH_FALLBACK` (768 MiB), reducing reclaim allowance by 768 MiB. */
  s.resident_denoiser_scratch = 0;
  const size_t allowance_with_phantom_reserve = bevel_pipe_reclaim_allowance(s);
  EXPECT_GT(allowance_with_phantom_reserve, 0u);

  /* After Phase 5B #2A fix (`!denoiser_active` cancels fallback identically to CPU denoiser): */
  s.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(
      /*denoiser_on_device=*/false, s.resident_denoiser_scratch, s.denoiser_scratch);
  EXPECT_EQ(s.resident_denoiser_scratch, BEVEL_DENOISER_SCRATCH_FALLBACK);

  const size_t allowance_denoiser_off = bevel_pipe_reclaim_allowance(s);
  EXPECT_EQ(allowance_denoiser_off - allowance_with_phantom_reserve,
            BEVEL_DENOISER_SCRATCH_FALLBACK);

  /* Also verify low-free-VRAM pressure transition: at 1200 MiB free on an 8 GiB card,
   * phantom reserve wrongly trips pressure while denoiser-off cancellation stays non-pressured. */
  s.free = size_t(1200) << 20;
  s.resident_denoiser_scratch = 0;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  s.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(
      /*denoiser_on_device=*/false, 0, 0);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
}

CCL_NAMESPACE_END
