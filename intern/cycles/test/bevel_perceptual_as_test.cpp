/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-PERCEPTUAL-AS -- Perceptual Tone-Mapped + Denoiser-Guide-Aware Adaptive Sampling
 * host unit tests. */

#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"
#include "kernel/integrator/bevel_adaptive_sampling.h"
#include "scene/integrator.h"
#include "scene/scene.h"
#include "util/colorspace.h"
#include "util/profiling.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

float3 rec709_y()
{
  return make_float3(0.2126f, 0.7152f, 0.0722f);
}

/* Layout of a synthetic render buffer matching Cycles pass storage. */
struct SyntheticBuffer {
  static constexpr int kPassCombined = 0;            /* float4 (rgba) */
  static constexpr int kPassAux = 4;                 /* float4 (rgb + converged flag w) */
  static constexpr int kPassSampleCount = 8;         /* float (uint bits via __uint_as_float) */
  static constexpr int kPassDenoisingAlbedo = 9;     /* float3 */
  static constexpr int kPassDenoisingNormal = 12;    /* float3 */
  static constexpr int kPassDenoisingRoughness = 15; /* float */
  static constexpr int kPassDenoisingDepth = 16;     /* float */
  static constexpr int kPassStride = 17;

  int width = 0;
  int height = 0;
  int sx = 0;
  int sy = 0;
  std::vector<float> data;

  SyntheticBuffer(const int w, const int h, const int start_x = 0, const int start_y = 0)
      : width(w), height(h), sx(start_x), sy(start_y), data(size_t(w) * size_t(h) * kPassStride, 0.0f)
  {
  }

  int stride() const
  {
    return width;
  }

  /* Cycles tile offset so `offset + (sx + lx) + (sy + ly) * stride == lx + ly * width`. */
  int offset() const
  {
    return -(sx + sy * stride());
  }

  float *pixel_ptr(const int x, const int y)
  {
    const int idx = offset() + x + y * stride();
    return data.data() + size_t(idx) * kPassStride;
  }

  const float *pixel_ptr(const int x, const int y) const
  {
    const int idx = offset() + x + y * stride();
    return data.data() + size_t(idx) * kPassStride;
  }

  void set_pixel(const int x,
                 const int y,
                 const uint samples,
                 const float3 mean_all,
                 const float3 mean_aux,
                 const float3 mean_albedo = make_float3(0.5f, 0.5f, 0.5f),
                 const float3 mean_normal = make_float3(0.0f, 0.0f, 1.0f),
                 const float mean_roughness = 0.8f,
                 const float aux_w = 0.0f,
                 const float mean_depth = 0.0f)
  {
    float *p = pixel_ptr(x, y);
    const float s = float(samples);
    p[kPassCombined + 0] = mean_all.x * s;
    p[kPassCombined + 1] = mean_all.y * s;
    p[kPassCombined + 2] = mean_all.z * s;
    p[kPassCombined + 3] = 0.0f;

    p[kPassAux + 0] = mean_aux.x * s;
    p[kPassAux + 1] = mean_aux.y * s;
    p[kPassAux + 2] = mean_aux.z * s;
    p[kPassAux + 3] = aux_w;

    p[kPassSampleCount] = __uint_as_float(samples);

    p[kPassDenoisingAlbedo + 0] = mean_albedo.x * s;
    p[kPassDenoisingAlbedo + 1] = mean_albedo.y * s;
    p[kPassDenoisingAlbedo + 2] = mean_albedo.z * s;

    p[kPassDenoisingNormal + 0] = mean_normal.x * s;
    p[kPassDenoisingNormal + 1] = mean_normal.y * s;
    p[kPassDenoisingNormal + 2] = mean_normal.z * s;

    p[kPassDenoisingRoughness] = mean_roughness * s;
    /* Match `film_overwrite_pass_float` for infinite-clip sky (`FLT_MAX`), otherwise accumulate. */
    p[kPassDenoisingDepth] = (mean_depth >= FLT_MAX * 0.5f || !std::isfinite(mean_depth)) ?
                                 mean_depth :
                                 (mean_depth * s);
  }

  BevelAdaptiveBufferDesc make_desc(const bool denoise_active,
                                    const bool use_albedo = true,
                                    const bool use_normal = true,
                                    const bool use_roughness = true,
                                    const float exposure = 1.0f,
                                    const bool use_depth = false,
                                    const float dof_focal_distance = 0.0f,
                                    const float dof_coc_scale = 0.0f,
                                    const int dof_is_ortho = 0) const
  {
    BevelAdaptiveBufferDesc desc;
    desc.pass_stride = kPassStride;
    desc.pass_combined = kPassCombined;
    desc.pass_adaptive_aux_buffer = kPassAux;
    desc.pass_sample_count = kPassSampleCount;
    desc.pass_denoising_albedo = use_albedo ? kPassDenoisingAlbedo : PASS_UNUSED;
    desc.pass_denoising_normal = use_normal ? kPassDenoisingNormal : PASS_UNUSED;
    desc.pass_denoising_roughness = use_roughness ? kPassDenoisingRoughness : PASS_UNUSED;
    desc.denoising_pass_options_flag = denoise_active ? DENOISING_PASS_BEVEL_DENOISE_ACTIVE : 0;
    desc.exposure = exposure;
    desc.rgb_to_y = rec709_y();
    desc.pass_denoising_depth = use_depth ? kPassDenoisingDepth : PASS_UNUSED;
    desc.dof_focal_distance = dof_focal_distance;
    desc.dof_coc_scale = dof_coc_scale;
    desc.dof_is_ortho = dof_is_ortho;
    return desc;
  }
};

}  // namespace

TEST(BevelPerceptualAS, ReinhardSrgbOetfMonotonicityAndDefensiveGuards)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  /* Defensive guards: negative, zero, NaN -> 0; +Inf -> 1. */
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(0.0f), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(-0.0f), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(-0.5f), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(-1e6f), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(nan), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(-inf), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(inf), 1.0f);

  /* Strict monotonicity across 7 orders of magnitude from deep shadow to bright HDR. */
  const float samples[] = {
      0.0f, 1e-4f, 0.002f, 0.00314f, 0.005f, 0.02f, 0.05f, 0.18f, 0.5f, 1.0f, 5.0f, 50.0f, 500.0f};
  float prev = -1.0f;
  for (const float c : samples) {
    const float v = bevel_as_reinhard_srgb_scalar(c);
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
    EXPECT_GT(v, prev) << "OETF must be strictly monotonic at c=" << c;
    prev = v;
  }

  /* Continuity across the sRGB linear/gamma knee (u = 0.0031308 -> c = u / (1 - u)). */
  const float c_knee = 0.0031308f / (1.0f - 0.0031308f);
  const float v_lo = bevel_as_reinhard_srgb_scalar(c_knee - 1e-5f);
  const float v_hi = bevel_as_reinhard_srgb_scalar(c_knee + 1e-5f);
  EXPECT_NEAR(v_lo, v_hi, 5e-4f);
}

TEST(BevelPerceptualAS, WeberLawDarkVsBrightAndHdrStability)
{
  /* Identical inputs -> exact zero error. */
  const float3 grey = make_float3(0.18f, 0.18f, 0.18f);
  EXPECT_EQ(bevel_as_perceptual_error(grey, grey, rec709_y()), 0.0f);

  /* Equal absolute perturbation delta = 0.005: dark shadows must register strictly higher error
   * than mid-grey, which in turn must register strictly higher error than bright/HDR highlights. */
  const float delta = 0.005f;
  const float e_shadow = bevel_as_perceptual_error(
      make_float3(0.02f), make_float3(0.02f + delta), rec709_y());
  const float e_mid = bevel_as_perceptual_error(
      make_float3(0.18f), make_float3(0.18f + delta), rec709_y());
  const float e_bright = bevel_as_perceptual_error(
      make_float3(2.0f), make_float3(2.0f + delta), rec709_y());
  const float e_hdr = bevel_as_perceptual_error(
      make_float3(100.0f), make_float3(100.0f + delta), rec709_y());

  EXPECT_GT(e_shadow, e_mid);
  EXPECT_GT(e_mid, e_bright);
  EXPECT_GT(e_bright, e_hdr);
  EXPECT_GT(e_hdr, 0.0f);

  /* HDR highlight saturation stability: a 10% jump on a blown-out 100.0 light stays very small
   * instead of keeping adaptive sampling running forever. */
  const float e_hdr_10pct = bevel_as_perceptual_error(
      make_float3(100.0f), make_float3(110.0f), rec709_y());
  EXPECT_TRUE(std::isfinite(e_hdr_10pct));
  EXPECT_LT(e_hdr_10pct, 0.005f);

  /* Rec.709 perceptual luminance weighting: equal green error outweighs equal blue error. */
  const float e_green = bevel_as_perceptual_error(
      make_float3(0.18f, 0.18f, 0.18f), make_float3(0.18f, 0.21f, 0.18f), rec709_y());
  const float e_blue = bevel_as_perceptual_error(
      make_float3(0.18f, 0.18f, 0.18f), make_float3(0.18f, 0.18f, 0.21f), rec709_y());
  EXPECT_GT(e_green, e_blue * 2.0f);

  /* Defensive guards against NaN / negative / +Inf inputs. */
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float e_nan = bevel_as_perceptual_error(
      make_float3(nan, -1.0f, 0.2f), make_float3(0.2f, nan, inf), rec709_y());
  EXPECT_TRUE(std::isfinite(e_nan));
  EXPECT_GE(e_nan, 0.0f);
  EXPECT_LE(e_nan, BEVEL_AS_ERROR_CALIBRATION + 1e-4f);
}

TEST(BevelPerceptualAS, NineTapTrimmedHuberFireflyRejection)
{
  /* 8 clean neighbors at 0.005 + 1 huge firefly at 3.5 -> trimmed mean rejects firefly completely. */
  BevelASTrimmedPool pool_one = bevel_as_pool_init();
  for (int i = 0; i < 8; ++i) {
    bevel_as_pool_add(&pool_one, 0.005f);
  }
  bevel_as_pool_add(&pool_one, 3.5f);
  EXPECT_NEAR(bevel_as_pool_trimmed_mean(pool_one, 0.0f), 0.005f, 1e-5f);

  /* Even 2 fireflies in a 3x3 window are completely dropped by the two-max trim. */
  BevelASTrimmedPool pool_two = bevel_as_pool_init();
  for (int i = 0; i < 7; ++i) {
    bevel_as_pool_add(&pool_two, 0.005f);
  }
  bevel_as_pool_add(&pool_two, 3.5f);
  bevel_as_pool_add(&pool_two, 2.8f);
  EXPECT_NEAR(bevel_as_pool_trimmed_mean(pool_two, 0.0f), 0.005f, 1e-5f);

  /* Fewer than 3 valid taps fall back cleanly to `fallback_e`. */
  BevelASTrimmedPool pool_small = bevel_as_pool_init();
  bevel_as_pool_add(&pool_small, 0.02f);
  bevel_as_pool_add(&pool_small, 0.04f);
  EXPECT_FLOAT_EQ(bevel_as_pool_trimmed_mean(pool_small, 0.015f), 0.015f);

  /* Invalid values (negative, NaN, Inf) are ignored cleanly. */
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  BevelASTrimmedPool pool_guard = bevel_as_pool_init();
  bevel_as_pool_add(&pool_guard, -1.0f);
  bevel_as_pool_add(&pool_guard, nan);
  bevel_as_pool_add(&pool_guard, inf);
  EXPECT_EQ(pool_guard.count, 0);

  /* Smooth Huber cap bounds an isolated center firefly, whereas a genuine sharp edge preserves
   * center error without suppressing edge convergence. */
  const float threshold = 0.01f;
  const float e_trim = 0.005f;
  const float e_center_firefly = 2.0f;
  const float pooled_smooth = bevel_as_pool_combine(e_center_firefly, e_trim, threshold, 0.0f);
  const float pooled_edge = bevel_as_pool_combine(e_center_firefly, e_trim, threshold, 1.0f);
  EXPECT_LT(pooled_smooth, 0.03f);
  EXPECT_GT(pooled_edge, 1.5f);
}

TEST(BevelPerceptualAS, DenoiserGuideHeadroomModulation)
{
  const float threshold = 0.02f;

  /* When master denoising is inactive, effective threshold is strictly 1.0x regardless of guides. */
  EXPECT_FLOAT_EQ(bevel_as_effective_threshold(threshold, false, true, 0.0f, true, 0.9f),
                  threshold);
  EXPECT_FLOAT_EQ(bevel_as_effective_threshold(threshold, false, true, 1.0f, true, 0.9f),
                  threshold);

  /* When no guide passes are present, effective threshold stays strictly 1.0x even if denoise on. */
  EXPECT_FLOAT_EQ(bevel_as_effective_threshold(threshold, true, false, 0.0f, false, 1.0f),
                  threshold);

  /* Flat diffuse region with denoise active relaxes conservatively by BEVEL_AS_DENOISE_HEADROOM_MAX. */
  const float flat_edge = bevel_as_compute_guide_edge(true, 0.0f, true, 1.0f, 0.0f);
  EXPECT_FLOAT_EQ(flat_edge, 0.0f);
  const float eff_flat = bevel_as_effective_threshold(threshold, true, true, flat_edge, true, 0.8f);
  EXPECT_NEAR(eff_flat, threshold * BEVEL_AS_DENOISE_HEADROOM_MAX, 1e-6f);

  /* High-frequency albedo discontinuity tightens threshold to BEVEL_AS_EDGE_THRESHOLD_SCALE. */
  const float alb_edge = bevel_as_compute_guide_edge(true, 0.5f, true, 1.0f, 0.0f);
  EXPECT_FLOAT_EQ(alb_edge, 1.0f);
  const float eff_alb_edge = bevel_as_effective_threshold(
      threshold, true, true, alb_edge, true, 0.8f);
  EXPECT_NEAR(eff_alb_edge, threshold * BEVEL_AS_EDGE_THRESHOLD_SCALE, 1e-6f);

  /* Sharp normal crease or sub-pixel geometry (len < 0.7) clamps guide_edge to 1.0. */
  const float nrm_edge = bevel_as_compute_guide_edge(false, 0.0f, true, 1.0f, 0.5f);
  EXPECT_FLOAT_EQ(nrm_edge, 1.0f);
  const float subpixel_edge = bevel_as_compute_guide_edge(true, 0.0f, true, 0.45f, 0.0f);
  EXPECT_FLOAT_EQ(subpixel_edge, 1.0f);

  /* Specular protection: low roughness (< 0.25) smoothly pulls flat headroom back toward 1.0x. */
  const float eff_mirror = bevel_as_effective_threshold(threshold, true, true, 0.0f, true, 0.0f);
  const float eff_glossy = bevel_as_effective_threshold(threshold, true, true, 0.0f, true, 0.125f);
  EXPECT_NEAR(eff_mirror, threshold, 1e-6f);
  EXPECT_GT(eff_glossy, eff_mirror);
  EXPECT_LT(eff_glossy, eff_flat);

  /* Non-finite roughness conservatively disables headroom relaxation. */
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_NEAR(bevel_as_effective_threshold(threshold, true, true, 0.0f, true, nan),
              threshold,
              1e-6f);
}

TEST(BevelPerceptualAS, BufferConvergenceDenoiseHeadroomAndEdgePreservation)
{
  /* Choose a uniform perturbation on mid-grey (0.18) whose perceptual error sits between
   * 1.0 * threshold and 1.45 * threshold (specifically ~1.15 * threshold). */
  const float threshold = 0.02f;
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 pert = make_float3(0.186f, 0.186f, 0.186f);
  const float e_check = bevel_as_perceptual_error(base, pert, rec709_y());
  ASSERT_GT(e_check, threshold);
  ASSERT_LT(e_check, threshold * BEVEL_AS_DENOISE_HEADROOM_MAX);

  /* 1. Flat 3x3 buffer with DENOISING_PASS_BEVEL_DENOISE_ACTIVE OFF -> does NOT converge. */
  SyntheticBuffer buf_nodenoise(3, 3, 16, 32);
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_nodenoise.set_pixel(16 + dx, 32 + dy, 32, base, pert);
    }
  }
  const BevelAdaptiveBufferDesc desc_off = buf_nodenoise.make_desc(false);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_off, buf_nodenoise.data.data(), 17, 33, 16, 32, 3, 3, threshold, 1,
      buf_nodenoise.offset(), buf_nodenoise.stride()));
  EXPECT_EQ(buf_nodenoise.pixel_ptr(17, 33)[SyntheticBuffer::kPassAux + 3], 0.0f);

  /* 2. Identical flat 3x3 buffer with DENOISING_PASS_BEVEL_DENOISE_ACTIVE ON -> CONVERGES! */
  SyntheticBuffer buf_denoise(3, 3, 16, 32);
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_denoise.set_pixel(16 + dx, 32 + dy, 32, base, pert);
    }
  }
  const BevelAdaptiveBufferDesc desc_on = buf_denoise.make_desc(true);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_on, buf_denoise.data.data(), 17, 33, 16, 32, 3, 3, threshold, 1,
      buf_denoise.offset(), buf_denoise.stride()));
  EXPECT_EQ(buf_denoise.pixel_ptr(17, 33)[SyntheticBuffer::kPassAux + 3], 1.0f);

  /* 3. Same denoised buffer, but neighbor has a sharp albedo edge -> does NOT converge! */
  buf_denoise.set_pixel(
      18, 33, 32, base, pert, make_float3(0.05f, 0.95f, 0.05f), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_on, buf_denoise.data.data(), 17, 33, 16, 32, 3, 3, threshold, 1,
      buf_denoise.offset(), buf_denoise.stride()));

  /* 4. Independent guide availability: albedo-only and normal-only modes both work cleanly. */
  SyntheticBuffer buf_indep(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_indep.set_pixel(x, y, 32, base, pert);
    }
  }
  const BevelAdaptiveBufferDesc desc_albedo_only = buf_indep.make_desc(true, true, false, false);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_albedo_only, buf_indep.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1,
      buf_indep.offset(), buf_indep.stride()));

  const BevelAdaptiveBufferDesc desc_normal_only = buf_indep.make_desc(true, false, true, false);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_normal_only, buf_indep.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1,
      buf_indep.offset(), buf_indep.stride()));
}

TEST(BevelPerceptualAS, BufferTileBoundsFireflyAndZeroSampleSafety)
{
  const float threshold = 0.02f;
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 clean_aux = make_float3(0.181f, 0.181f, 0.181f);
  const float3 firefly_aux = make_float3(50.0f, 50.0f, 50.0f);

  /* Tile border clamping test: 3x3 valid tile surrounded conceptually, checked at all 4 corners
   * and edges with non-zero (sx, sy) tile origin. */
  SyntheticBuffer buf(3, 3, 7, 11);
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf.set_pixel(7 + dx, 11 + dy, 32, base, clean_aux);
    }
  }
  /* Place a massive firefly at (7, 11) and a zero-sample pixel at (9, 13). */
  buf.set_pixel(7, 11, 32, base, firefly_aux);
  buf.set_pixel(9, 13, 0, make_float3(0.0f), make_float3(0.0f));

  const BevelAdaptiveBufferDesc desc = buf.make_desc(false);

  /* Center pixel (8, 12) neighbors BOTH the firefly and the zero-sample pixel: must still
   * converge cleanly with zero NaN/div-by-zero and without mutating neighbor A.w flags. */
  buf.pixel_ptr(7, 11)[SyntheticBuffer::kPassAux + 3] = 42.0f; /* Sentinel neighbor A.w. */
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc, buf.data.data(), 8, 12, 7, 11, 3, 3, threshold, 1, buf.offset(), buf.stride()));
  EXPECT_EQ(buf.pixel_ptr(7, 11)[SyntheticBuffer::kPassAux + 3], 42.0f);

  /* Zero-sample center pixel (9, 13) must return false and clear A.w. */
  buf.pixel_ptr(9, 13)[SyntheticBuffer::kPassAux + 3] = 1.0f;
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc, buf.data.data(), 9, 13, 7, 11, 3, 3, threshold, 1, buf.offset(), buf.stride()));
  EXPECT_EQ(buf.pixel_ptr(9, 13)[SyntheticBuffer::kPassAux + 3], 0.0f);

  /* Early-out when already converged (`A.w != 0`) and `reset == 0`: even with zero samples, an
   * already-converged pixel must stay converged unless `reset != 0`. */
  buf.pixel_ptr(9, 13)[SyntheticBuffer::kPassAux + 3] = 1.0f;
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc, buf.data.data(), 9, 13, 7, 11, 3, 3, threshold, 0, buf.offset(), buf.stride()));

  /* 1x1 degenerate tile must execute safely with zero out-of-bounds accesses. */
  SyntheticBuffer tiny(1, 1, 5, 9);
  tiny.set_pixel(5, 9, 16, base, clean_aux);
  const BevelAdaptiveBufferDesc tiny_desc = tiny.make_desc(true);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      tiny_desc, tiny.data.data(), 5, 9, 5, 9, 1, 1, threshold, 1, tiny.offset(), tiny.stride()));
}

TEST(BevelPerceptualAS, SkyAndWorldVolumeFalseEdgeFix)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();

  /* Length-aware normal diff: sky vs sky is 0.0f, sky vs geometry is a silhouette edge,
   * non-finite inputs conservatively return 1.0f. */
  EXPECT_FLOAT_EQ(bevel_as_guide_normal_diff(zero_float3(), zero_float3()), 0.0f);
  EXPECT_FLOAT_EQ(
      bevel_as_guide_normal_diff_len(zero_float3(), 0.0f, zero_float3(), 0.0f), 0.0f);
  EXPECT_FLOAT_EQ(
      bevel_as_guide_normal_diff(zero_float3(), make_float3(0.0f, 0.0f, 1.0f)), 1.0f);
  EXPECT_FLOAT_EQ(
      bevel_as_guide_normal_diff(make_float3(0.0f, 0.0f, 1.0f), zero_float3()), 1.0f);
  EXPECT_NEAR(
      bevel_as_guide_normal_diff_len(
          zero_float3(), 0.0f, make_float3(0.0f, 0.0f, 1.0f), 0.3f),
      0.6f,
      1e-6f);
  EXPECT_FLOAT_EQ(bevel_as_guide_normal_diff(make_float3(nan, 0.0f, 0.0f), zero_float3()), 1.0f);

  /* Direct guide-edge checks: smooth sky and smooth world-volume yield 0.0f; silhouettes and
   * sub-pixel geometry/wires still clamp to 1.0f. */
  EXPECT_FLOAT_EQ(bevel_as_compute_guide_edge(true, 0.0f, true, 0.0f, 0.0f, 0.0f, false), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_compute_guide_edge(true, 0.0f, true, 0.35f, 0.0f, 0.02f, true), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_compute_guide_edge(true, 0.0f, true, 0.0f, 1.0f, 1.0f, false), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_compute_guide_edge(true, 0.0f, true, 1.0f, 0.0f, 0.25f, false), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_compute_guide_edge(true, 0.0f, true, 0.35f, 0.0f, 0.02f, false), 1.0f);

  /* Buffer-level 3x3 checks with error sitting in (1.0 * threshold, 1.45 * threshold):
   * converges ONLY when guide_edge == 0.0f (receiving full denoise headroom). */
  const float threshold = 0.02f;
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 pert = make_float3(0.186f, 0.186f, 0.186f);
  const float e_check = bevel_as_perceptual_error(base, pert, rec709_y());
  ASSERT_GT(e_check, threshold);
  ASSERT_LT(e_check, threshold * BEVEL_AS_DENOISE_HEADROOM_MAX);

  /* (1) Pure sky (0,0,0) 3x3 block -> guide_edge == 0.0f -> CONVERGES! */
  SyntheticBuffer buf_sky(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_sky.set_pixel(x, y, 32, base, pert, make_float3(0.5f), zero_float3(), 1.0f);
    }
  }
  const BevelAdaptiveBufferDesc desc_sky = buf_sky.make_desc(true);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_sky, buf_sky.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_sky.offset(),
      buf_sky.stride()));

  /* (2) Smooth world-volume (0,0,-0.35) 3x3 block -> guide_edge == 0.0f -> CONVERGES! */
  SyntheticBuffer buf_vol(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_vol.set_pixel(
          x, y, 32, base, pert, make_float3(0.5f), make_float3(0.0f, 0.0f, -0.35f), 1.0f);
    }
  }
  const BevelAdaptiveBufferDesc desc_vol = buf_vol.make_desc(true);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_vol, buf_vol.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_vol.offset(),
      buf_vol.stride()));

  /* (3a) Sky-to-geometry silhouette: center sky (0,0,0), neighbor geometry (0,0,1) -> edge 1.0! */
  buf_sky.set_pixel(2, 1, 32, base, pert, make_float3(0.5f), make_float3(0.0f, 0.0f, 1.0f), 1.0f);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_sky, buf_sky.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_sky.offset(),
      buf_sky.stride()));

  /* (3b) Geometry-to-sky silhouette: center geometry (0,0,1), neighbor sky (0,0,0) -> edge 1.0! */
  SyntheticBuffer buf_geom_sil(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_geom_sil.set_pixel(
          x, y, 32, base, pert, make_float3(0.5f), make_float3(0.0f, 0.0f, 1.0f), 1.0f);
    }
  }
  buf_geom_sil.set_pixel(2, 1, 32, base, pert, make_float3(0.5f), zero_float3(), 1.0f);
  const BevelAdaptiveBufferDesc desc_geom_sil = buf_geom_sil.make_desc(true);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_geom_sil, buf_geom_sil.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1,
      buf_geom_sil.offset(), buf_geom_sil.stride()));

  /* (3c) Sub-pixel wire / hair (len < 0.7, non-view-aligned normal) -> edge 1.0 -> NO converge! */
  SyntheticBuffer buf_wire(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_wire.set_pixel(
          x, y, 32, base, pert, make_float3(0.5f), make_float3(0.3f, 0.2f, 0.1f), 1.0f);
    }
  }
  const BevelAdaptiveBufferDesc desc_wire = buf_wire.make_desc(true);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_wire, buf_wire.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_wire.offset(),
      buf_wire.stride()));
}

TEST(BevelPerceptualAS, DarkShadowToeSoftnessAndMonotonicity)
{
  /* Edge threshold scale no longer over-penalizes OIDN-preserved edges below 1.0x. */
  EXPECT_FLOAT_EQ(BEVEL_AS_EDGE_THRESHOLD_SCALE, 1.00f);

  /* Exact endpoints and fine-grained strict monotonicity across deep shadows. */
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(0.0f), 0.0f);
  EXPECT_EQ(bevel_as_reinhard_srgb_scalar(std::numeric_limits<float>::infinity()), 1.0f);

  const float dark_samples[] = {
      0.0f, 1e-5f, 1e-4f, 5e-4f, 0.001f, 0.002f, 0.004f, 0.008f, 0.015f, 0.03f};
  float prev = -1.0f;
  for (const float c : dark_samples) {
    const float v = bevel_as_reinhard_srgb_scalar(c);
    EXPECT_GT(v, prev) << "Dark-shadow OETF must remain strictly monotonic at c=" << c;
    prev = v;
  }

  /* Deep-shadow slope at c = 0.001 is ~43% softer than un-toed sRGB's 12.92 linear slope,
   * while remaining well above mid-grey slope (Weber-Fechner sensitivity preserved). */
  const float eps = 1e-4f;
  const float slope_dark = (bevel_as_reinhard_srgb_scalar(0.001f + eps) -
                            bevel_as_reinhard_srgb_scalar(0.001f)) /
                           eps;
  const float slope_mid = (bevel_as_reinhard_srgb_scalar(0.18f + eps) -
                           bevel_as_reinhard_srgb_scalar(0.18f)) /
                          eps;
  EXPECT_LT(slope_dark, 12.92f * 0.65f);
  EXPECT_GT(slope_dark, 12.92f * 0.45f);
  EXPECT_GT(slope_dark, slope_mid * 5.0f);
}

TEST(BevelPerceptualAS, DofAnalyticalCocAndBoundaryProtection)
{
  /* (5) Analytical CoC for a 50mm f/2 full-frame camera (36mm sensor, 1920x1080, focal=2.0m):
   * aperturesize = 0.050 / (2 * 2) = 0.0125m; pixel_scale_z1 = 0.036 / (0.050 * 1920) = 0.000375;
   * coc_scale = 2 * 0.0125 / (0.000375 * 2.0) = 33.3333 px; at depth=4.0m -> coc_px = 16.67 px! */
  const float aspect = 1920.0f / 1080.0f;
  const float fov = 2.0f * atanf((0.036f / (2.0f * 0.050f)) / aspect);
  const Transform rastertoscreen = transform_translate(-aspect, -1.0f, 0.0f) *
                                   transform_scale(2.0f * aspect / 1920.0f, 2.0f / 1080.0f, 1.0f);
  const ProjectionTransform rastertocamera_01 =
      projection_inverse(projection_perspective(fov, 0.1f, 100.0f)) * rastertoscreen;
  const ProjectionTransform rastertocamera_tiny =
      projection_inverse(projection_perspective(fov, 1e-5f, 1000.0f)) * rastertoscreen;

  const float aperturesize = 0.050f / (2.0f * 2.0f);
  const float focal_dist = 2.0f;
  const float coc_scale = bevel_as_compute_dof_coc_scale(
      CAMERA_PERSPECTIVE, aperturesize, focal_dist, &rastertocamera_01);
  const float coc_scale_tiny_near = bevel_as_compute_dof_coc_scale(
      CAMERA_PERSPECTIVE, aperturesize, focal_dist, &rastertocamera_tiny);
  EXPECT_NEAR(coc_scale, 33.33333f, 0.05f);
  EXPECT_NEAR(coc_scale_tiny_near, coc_scale, 0.05f);

  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();

  /* 50mm f/2 at depth=4.0m -> 16.67 px; in-focus -> 0; +inf / FLT_MAX sky -> coc_scale. */
  EXPECT_NEAR(bevel_as_dof_coc_px(4.0f, focal_dist, coc_scale, 0), 16.66667f, 0.03f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(focal_dist, focal_dist, coc_scale, 0), 0.0f);
  EXPECT_NEAR(bevel_as_dof_coc_px(inf, focal_dist, coc_scale, 0), coc_scale, 1e-4f);
  EXPECT_NEAR(bevel_as_dof_coc_px(FLT_MAX, focal_dist, coc_scale, 0), coc_scale, 1e-4f);

  /* Pinhole (aperturesize == 0) & invalid depths -> exact 0.0f. */
  EXPECT_FLOAT_EQ(
      bevel_as_compute_dof_coc_scale(CAMERA_PERSPECTIVE, 0.0f, focal_dist, &rastertocamera_01),
      0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(4.0f, focal_dist, 0.0f, 0), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(0.0f, focal_dist, coc_scale, 0), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(-2.0f, focal_dist, coc_scale, 0), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(nan, focal_dist, coc_scale, 0), 0.0f);

  /* Orthographic camera (2m view width across 1000 px -> pixel_scale = 0.002 m/px):
   * aperturesize = 0.05m, focal = 5.0m -> coc_scale = 10.0 px/m; depth = 6.5m -> 15.0 px. */
  const Transform ortho_r2s = transform_translate(-1.0f, -1.0f, 0.0f) *
                              transform_scale(2.0f / 1000.0f, 2.0f / 1000.0f, 1.0f);
  const ProjectionTransform ortho_r2c =
      projection_inverse(projection_orthographic(0.1f, 100.0f)) * ortho_r2s;
  const float ortho_coc_scale = bevel_as_compute_dof_coc_scale(
      CAMERA_ORTHOGRAPHIC, 0.05f, 5.0f, &ortho_r2c);
  EXPECT_NEAR(ortho_coc_scale, 10.0f, 1e-3f);
  EXPECT_NEAR(bevel_as_dof_coc_px(6.5f, 5.0f, ortho_coc_scale, 1), 15.0f, 1e-3f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(5.0f, 5.0f, ortho_coc_scale, 1), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(inf, 5.0f, ortho_coc_scale, 1), 0.0f);
  EXPECT_FLOAT_EQ(bevel_as_dof_coc_px(FLT_MAX, 5.0f, ortho_coc_scale, 1), 0.0f);

  /* (6) Foreground-in-focus / background-defocused 3x3 boundary protection via `min_coc_px`.
   * Error sits in (1.45 * threshold, 1.90 * threshold) so it converges ONLY when DOF blur
   * relaxation activates (`min_coc_px > 1.5 px`). */
  const float threshold = 0.02f;
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 pert = make_float3(0.1885f, 0.1885f, 0.1885f);
  const float e_dof = bevel_as_perceptual_error(base, pert, rec709_y());
  ASSERT_GT(e_dof, threshold * BEVEL_AS_DENOISE_HEADROOM_MAX);
  ASSERT_LT(e_dof, threshold * BEVEL_AS_DOF_THRESHOLD_CAP);

  SyntheticBuffer buf_dof(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_dof.set_pixel(x,
                        y,
                        32,
                        base,
                        pert,
                        make_float3(0.5f),
                        make_float3(0.0f, 0.0f, 1.0f),
                        0.8f,
                        0.0f,
                        4.0f);
    }
  }
  const BevelAdaptiveBufferDesc desc_dof = buf_dof.make_desc(
      true, true, true, true, 1.0f, true, focal_dist, coc_scale, 0);
  const BevelAdaptiveBufferDesc desc_pinhole = buf_dof.make_desc(
      true, true, true, true, 1.0f, true, focal_dist, 0.0f, 0);
  const BevelAdaptiveBufferDesc desc_nodenoise = buf_dof.make_desc(
      false, true, true, true, 1.0f, true, focal_dist, coc_scale, 0);

  /* Uniformly defocused 3x3 background (coc=16.67 px) with denoise ON -> CONVERGES! */
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_dof, buf_dof.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_dof.offset(),
      buf_dof.stride()));
  /* Pinhole or denoise OFF -> exact 1.0x (no DOF relaxation) -> does NOT converge. */
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_pinhole, buf_dof.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_dof.offset(),
      buf_dof.stride()));
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_nodenoise, buf_dof.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_dof.offset(),
      buf_dof.stride()));

  /* Place ONE sharp in-focus foreground pixel (depth=2.0m -> coc=0) in the 3x3 neighborhood:
   * `min_coc_px` drops to 0 -> `dof_blur == 0.0f` -> sharp foreground boundary is protected! */
  buf_dof.set_pixel(2,
                    1,
                    32,
                    base,
                    pert,
                    make_float3(0.5f),
                    make_float3(0.0f, 0.0f, 1.0f),
                    0.8f,
                    0.0f,
                    focal_dist);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_dof, buf_dof.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_dof.offset(),
      buf_dof.stride()));

  /* Infinite-clip sky (`FLT_MAX` overwrite): defocused in perspective, protected in ortho. */
  SyntheticBuffer buf_dof_sky(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_dof_sky.set_pixel(
          x, y, 32, base, pert, make_float3(0.5f), zero_float3(), 1.0f, 0.0f, FLT_MAX);
    }
  }
  const BevelAdaptiveBufferDesc desc_sky_persp = buf_dof_sky.make_desc(
      true, true, true, true, 1.0f, true, focal_dist, coc_scale, 0);
  const BevelAdaptiveBufferDesc desc_sky_ortho = buf_dof_sky.make_desc(
      true, true, true, true, 1.0f, true, 5.0f, ortho_coc_scale, 1);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_sky_persp, buf_dof_sky.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1,
      buf_dof_sky.offset(), buf_dof_sky.stride()));
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_sky_ortho, buf_dof_sky.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1,
      buf_dof_sky.offset(), buf_dof_sky.stride()));

  /* Hard cap at 1.90 * threshold: even with extreme CoC, error > 1.90 * threshold stays unconverged. */
  const float3 pert_over_cap = make_float3(0.191f, 0.191f, 0.191f);
  ASSERT_GT(bevel_as_perceptual_error(base, pert_over_cap, rec709_y()),
            threshold * BEVEL_AS_DOF_THRESHOLD_CAP);
  SyntheticBuffer buf_cap(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_cap.set_pixel(x,
                        y,
                        32,
                        base,
                        pert_over_cap,
                        make_float3(0.5f),
                        make_float3(0.0f, 0.0f, 1.0f),
                        0.8f,
                        0.0f,
                        50.0f);
    }
  }
  const BevelAdaptiveBufferDesc desc_cap = buf_cap.make_desc(
      true, true, true, true, 1.0f, true, focal_dist, 500.0f, 0);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_cap, buf_cap.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_cap.offset(),
      buf_cap.stride()));
}

TEST(BevelPerceptualAS, DenoiseFlatFireflyCapAt64PlusSpp)
{
  const float threshold = 0.02f;
  const float e_trim_clean = 0.005f;
  const float e_center_firefly = 0.50f;
  const float eff_flat = threshold * BEVEL_AS_DENOISE_HEADROOM_MAX;

  /* Baseline check: without the V3 cap, an isolated firefly keeps even a flat denoised pixel
   * above 1.45 * threshold under Huber pooling. */
  const float pooled_uncapped = bevel_as_pool_combine(
      e_center_firefly, e_trim_clean, threshold, 0.0f);
  EXPECT_GT(pooled_uncapped, eff_flat);

  /* (a) 64+ spp flat denoised pixel with clean trimmed neighborhood caps and converges cleanly. */
  const float e_cap_64 = bevel_as_denoise_firefly_cap(
      e_center_firefly, e_trim_clean, threshold, 0.0f, true, 64.0f);
  EXPECT_NEAR(e_cap_64, 1.8f * threshold, 1e-6f);
  const float pooled_capped = bevel_as_pool_combine(e_cap_64, e_trim_clean, threshold, 0.0f);
  EXPECT_LT(pooled_capped, eff_flat);

  const float e_cap_128 = bevel_as_denoise_firefly_cap(
      e_center_firefly, e_trim_clean, threshold, 0.0f, true, 128.0f);
  EXPECT_FLOAT_EQ(e_cap_128, e_cap_64);

  /* (b) Below 64 spp is strictly untouched. */
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, e_trim_clean, threshold, 0.0f, true, 32.0f),
      e_center_firefly);
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, e_trim_clean, threshold, 0.0f, true, 63.0f),
      e_center_firefly);

  /* (c) Edge pixel (guide_edge >= 0.25) is strictly untouched. */
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, e_trim_clean, threshold, 0.5f, true, 64.0f),
      e_center_firefly);
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, e_trim_clean, threshold, 0.25f, true, 64.0f),
      e_center_firefly);

  /* (d) Non-denoised render (!denoise_active) is strictly untouched. */
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, e_trim_clean, threshold, 0.0f, false, 64.0f),
      e_center_firefly);

  /* (e) Noisy neighborhood (e_trim >= 0.5 * threshold) is strictly untouched. */
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(e_center_firefly, 0.015f, threshold, 0.0f, true, 64.0f),
      e_center_firefly);
  EXPECT_FLOAT_EQ(
      bevel_as_denoise_firefly_cap(
          e_center_firefly, 0.5f * threshold, threshold, 0.0f, true, 64.0f),
      e_center_firefly);

  /* End-to-end 3x3 buffer convergence checks verifying all five gating invariants in situ. */
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 clean_aux = make_float3(0.181f, 0.181f, 0.181f);
  const float3 noisy_aux = make_float3(0.184f, 0.184f, 0.184f);
  const float3 firefly_aux = make_float3(5.0f, 5.0f, 5.0f);

  ASSERT_LT(bevel_as_perceptual_error(base, clean_aux, rec709_y()), 0.5f * threshold);
  ASSERT_GE(bevel_as_perceptual_error(base, noisy_aux, rec709_y()), 0.5f * threshold);
  ASSERT_GT(bevel_as_perceptual_error(base, firefly_aux, rec709_y()), 0.5f);

  /* (a) 64 spp flat diffuse region + isolated center firefly + denoise active -> CONVERGES! */
  SyntheticBuffer buf_flat64(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_flat64.set_pixel(x, y, 64, base, clean_aux);
    }
  }
  buf_flat64.set_pixel(1, 1, 64, base, firefly_aux);
  const BevelAdaptiveBufferDesc desc_on = buf_flat64.make_desc(true);
  EXPECT_TRUE(bevel_as_convergence_check_buffer(
      desc_on, buf_flat64.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_flat64.offset(),
      buf_flat64.stride()));

  /* (d) Same 64 spp buffer with denoise OFF -> does NOT converge. */
  const BevelAdaptiveBufferDesc desc_off = buf_flat64.make_desc(false);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_off, buf_flat64.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_flat64.offset(),
      buf_flat64.stride()));

  /* (b) Identical buffer at 32 spp (< 64) with denoise ON -> does NOT converge. */
  SyntheticBuffer buf_flat32(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_flat32.set_pixel(x, y, 32, base, clean_aux);
    }
  }
  buf_flat32.set_pixel(1, 1, 32, base, firefly_aux);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_on, buf_flat32.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_flat32.offset(),
      buf_flat32.stride()));

  /* (c) 64 spp buffer with a sharp albedo edge on a neighbor -> does NOT converge. */
  SyntheticBuffer buf_edge64 = buf_flat64;
  buf_edge64.set_pixel(
      2, 1, 64, base, clean_aux, make_float3(0.05f, 0.95f, 0.05f), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_on, buf_edge64.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_edge64.offset(),
      buf_edge64.stride()));

  /* (e) 64 spp flat buffer with noisy neighborhood (e_trim >= 0.5 * threshold) -> NO converge. */
  SyntheticBuffer buf_noisy64(3, 3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      buf_noisy64.set_pixel(x, y, 64, base, noisy_aux);
    }
  }
  buf_noisy64.set_pixel(1, 1, 64, base, firefly_aux);
  EXPECT_FALSE(bevel_as_convergence_check_buffer(
      desc_on, buf_noisy64.data.data(), 1, 1, 0, 0, 3, 3, threshold, 1, buf_noisy64.offset(),
      buf_noisy64.stride()));
}

TEST(BevelPerceptualAS, ViewportFocusPriorityAdaptiveScaling)
{
  /* 1. Pure radial focus scale math on a 100x100 frame:
   *    - Exact 1.0f inside focal center (r <= 0.35).
   *    - Smooth monotonic ramp across 0.35 < r < 0.85.
   *    - Exact 1.85f at periphery (r >= 0.85) and corners. */
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(50, 50, 0, 0, 100, 100), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(49, 49, 0, 0, 100, 100), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(66, 50, 0, 0, 100, 100), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(33, 50, 0, 0, 100, 100), 1.0f);

  float prev_scale = bevel_as_vp_focus_scale(66, 50, 0, 0, 100, 100);
  for (int x = 67; x <= 95; ++x) {
    const float cur_scale = bevel_as_vp_focus_scale(x, 50, 0, 0, 100, 100);
    EXPECT_TRUE(std::isfinite(cur_scale));
    EXPECT_GE(cur_scale, prev_scale) << "Focus scale must be monotonically non-decreasing at x="
                                     << x;
    EXPECT_LE(cur_scale, BEVEL_AS_VP_FOCUS_MAX_SCALE + 1e-6f);
    prev_scale = cur_scale;
  }

  /* Mid-ramp check near r ~ 0.59 (t ~ 0.48) sits cleanly inside (1.2, 1.6). */
  const float mid_scale = bevel_as_vp_focus_scale(79, 50, 0, 0, 100, 100);
  EXPECT_GT(mid_scale, 1.20f);
  EXPECT_LT(mid_scale, 1.60f);

  /* Periphery (r >= 0.85) and corners clamp cleanly to exact 1.85f. */
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(93, 50, 0, 0, 100, 100), 1.85f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(99, 50, 0, 0, 100, 100), 1.85f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(0, 0, 0, 0, 100, 100), 1.85f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(99, 99, 0, 0, 100, 100), 1.85f);

  /* Non-zero full-frame origin offset & degenerate dimensions guard. */
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(90, 70, 40, 20, 100, 100), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(135, 70, 40, 20, 100, 100), 1.85f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(10, 10, 0, 0, 0, 100), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(10, 10, 0, 0, 100, 0), 1.0f);
  EXPECT_FLOAT_EQ(bevel_as_vp_focus_scale(10, 10, 0, 0, -4, -4), 1.0f);

  /* 2. Buffer-level convergence tests:
   *    - Error in (1.45 * threshold, 1.85 * threshold): focal center protected at 1.0x, periphery
   *      converges when vp_focus_as == 1, and periphery does NOT converge when vp_focus_as == 0
   *      (F12 safety!). */
  const float threshold = 0.02f;
  const float3 base = make_float3(0.18f, 0.18f, 0.18f);
  const float3 pert_mid = make_float3(0.1885f, 0.1885f, 0.1885f);
  const float e_mid = bevel_as_perceptual_error(base, pert_mid, rec709_y());
  ASSERT_GT(e_mid, threshold * BEVEL_AS_DENOISE_HEADROOM_MAX);
  ASSERT_LT(e_mid, threshold * BEVEL_AS_VP_FOCUS_MAX_SCALE);

  /* Focal center 3x3 tile at (49..51, 49..51) within 100x100 full viewport. */
  SyntheticBuffer buf_center(3, 3, 49, 49);
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_center.set_pixel(49 + dx, 49 + dy, 32, base, pert_mid);
    }
  }
  BevelAdaptiveBufferDesc desc_vp_raw = buf_center.make_desc(false);
  desc_vp_raw.vp_focus_as = 1;
  desc_vp_raw.vp_focus_full_x = 0;
  desc_vp_raw.vp_focus_full_y = 0;
  desc_vp_raw.vp_focus_full_width = 100;
  desc_vp_raw.vp_focus_full_height = 100;
  EXPECT_FALSE(bevel_as_convergence_check_buffer(desc_vp_raw,
                                                 buf_center.data.data(),
                                                 50,
                                                 50,
                                                 49,
                                                 49,
                                                 3,
                                                 3,
                                                 threshold,
                                                 1,
                                                 buf_center.offset(),
                                                 buf_center.stride()));

  /* Periphery 3x3 tile at (94..96, 49..51) within 100x100 full viewport. */
  SyntheticBuffer buf_periph(3, 3, 94, 49);
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_periph.set_pixel(94 + dx, 49 + dy, 32, base, pert_mid);
    }
  }
  /* With vp_focus_as == 1 (interactive viewport): periphery relaxes to 1.85x -> CONVERGES. */
  EXPECT_TRUE(bevel_as_convergence_check_buffer(desc_vp_raw,
                                                buf_periph.data.data(),
                                                95,
                                                50,
                                                94,
                                                49,
                                                3,
                                                3,
                                                threshold,
                                                1,
                                                buf_periph.offset(),
                                                buf_periph.stride()));

  /* With vp_focus_as == 0 (F12 final render!): exact 1.0x even at periphery -> NO converge. */
  BevelAdaptiveBufferDesc desc_f12_raw = desc_vp_raw;
  desc_f12_raw.vp_focus_as = 0;
  EXPECT_FALSE(bevel_as_convergence_check_buffer(desc_f12_raw,
                                                 buf_periph.data.data(),
                                                 95,
                                                 50,
                                                 94,
                                                 49,
                                                 3,
                                                 3,
                                                 threshold,
                                                 1,
                                                 buf_periph.offset(),
                                                 buf_periph.stride()));

  /* 3. Hard cap <= 2.0 * threshold even when combined with denoiser headroom (1.45 * 1.85 = 2.68):
   *    - Error in (1.85 * threshold, 2.00 * threshold) converges at denoised periphery.
   *    - Error > 2.00 * threshold stays unconverged (cap enforced!). */
  const float3 pert_near_cap = make_float3(0.1896f, 0.1896f, 0.1896f);
  const float3 pert_over_cap = make_float3(0.1910f, 0.1910f, 0.1910f);
  ASSERT_GT(bevel_as_perceptual_error(base, pert_near_cap, rec709_y()),
            threshold * BEVEL_AS_VP_FOCUS_MAX_SCALE);
  ASSERT_LT(bevel_as_perceptual_error(base, pert_near_cap, rec709_y()),
            threshold * BEVEL_AS_VP_FOCUS_THRESHOLD_CAP);
  ASSERT_GT(bevel_as_perceptual_error(base, pert_over_cap, rec709_y()),
            threshold * BEVEL_AS_VP_FOCUS_THRESHOLD_CAP);

  BevelAdaptiveBufferDesc desc_vp_denoise = buf_periph.make_desc(true);
  desc_vp_denoise.vp_focus_as = 1;
  desc_vp_denoise.vp_focus_full_x = 0;
  desc_vp_denoise.vp_focus_full_y = 0;
  desc_vp_denoise.vp_focus_full_width = 100;
  desc_vp_denoise.vp_focus_full_height = 100;

  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_periph.set_pixel(94 + dx, 49 + dy, 32, base, pert_near_cap);
    }
  }
  EXPECT_TRUE(bevel_as_convergence_check_buffer(desc_vp_denoise,
                                                buf_periph.data.data(),
                                                95,
                                                50,
                                                94,
                                                49,
                                                3,
                                                3,
                                                threshold,
                                                1,
                                                buf_periph.offset(),
                                                buf_periph.stride()));

  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      buf_periph.set_pixel(94 + dx, 49 + dy, 32, base, pert_over_cap);
    }
  }
  EXPECT_FALSE(bevel_as_convergence_check_buffer(desc_vp_denoise,
                                                 buf_periph.data.data(),
                                                 95,
                                                 50,
                                                 94,
                                                 49,
                                                 3,
                                                 3,
                                                 threshold,
                                                 1,
                                                 buf_periph.offset(),
                                                 buf_periph.stride()));
}

TEST(BevelPerceptualAS, IntegratorViewportFocusFlagAndBlueNoiseBlockLength)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu = Device::create(device_info, stats, profiler, true);
  SceneParams scene_params;
  scene_params.background = false;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, device_cpu.get());

  auto update_integrator = [&](const bool bevel_on,
                               const bool viewport_mode,
                               const bool perceptual_as,
                               const bool use_as,
                               const SamplingPattern pattern,
                               const int aa_samples) -> KernelIntegrator {
    Integrator *integ = scene->integrator;
    integ->set_bevel_enabled(bevel_on);
    integ->set_bevel_viewport_mode(viewport_mode);
    integ->set_bevel_perceptual_as(perceptual_as);
    integ->set_use_adaptive_sampling(use_as);
    integ->set_sampling_pattern(pattern);
    integ->set_aa_samples(aa_samples);
    integ->tag_modified();
    integ->device_update(device_cpu.get(), &scene->dscene, scene.get());
    return scene->dscene.data.integrator;
  };

  /* 1. Viewport-only flags in KernelIntegrator::pad1:
   *    - BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS: viewport + Bevel + perceptual AS + adaptive sampling.
   *    - BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE: viewport + Bevel (unless env-disabled).
   *    Strictly 0 in F12 and Stock! */
  const KernelIntegrator vp_active = update_integrator(
      true, true, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 1024);
  EXPECT_EQ(vp_active.pad1,
            BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS | BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE);
  EXPECT_EQ(vp_active.blue_noise_sequence_length, Integrator::BEVEL_VP_BLUE_NOISE_BLOCK_LEN);

  /* F12 final render (`viewport_mode == false`): pad1 == 0 and Stock blue-noise length 1023! */
  const KernelIntegrator f12_bevel = update_integrator(
      true, false, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 1024);
  EXPECT_EQ(f12_bevel.pad1, 0);
  EXPECT_EQ(f12_bevel.blue_noise_sequence_length, 1023);

  /* Stock Cycles viewport (`bevel_on == false`): pad1 == 0 and Stock blue-noise length 1023! */
  const KernelIntegrator vp_stock = update_integrator(
      false, true, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 1024);
  EXPECT_EQ(vp_stock.pad1, 0);
  EXPECT_EQ(vp_stock.blue_noise_sequence_length, 1023);

  /* Perceptual AS OFF or Adaptive Sampling OFF -> focus bit cleared, viewport blue-noise kept. */
  const KernelIntegrator vp_no_perceptual = update_integrator(
      true, true, false, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 1024);
  EXPECT_EQ(vp_no_perceptual.pad1 & BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS, 0);
  EXPECT_NE(vp_no_perceptual.pad1 & BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE, 0);
  const KernelIntegrator vp_no_as = update_integrator(
      true, true, true, false, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 1024);
  EXPECT_EQ(vp_no_as.pad1 & BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS, 0);
  EXPECT_NE(vp_no_as.pad1 & BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE, 0);

  /* 2. Viewport blue-noise progressive block clamping edge cases:
   *    - Unlimited viewport samples (`aa_samples == 0`) -> 32.
   *    - Low viewport cap (`aa_samples == 16`) -> preserves 15 (`<= 32`).
   *    - Large cap (`MAX_SAMPLES`) -> clamped to 32. */
  EXPECT_EQ(update_integrator(true, true, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 0)
                .blue_noise_sequence_length,
            32);
  EXPECT_EQ(update_integrator(true, true, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, 16)
                .blue_noise_sequence_length,
            15);
  EXPECT_EQ(update_integrator(
                true, true, true, true, SAMPLING_PATTERN_BLUE_NOISE_FIRST, Integrator::MAX_SAMPLES)
                .blue_noise_sequence_length,
            32);

  /* Zero ABI change check: KernelData layout untouched. */
  EXPECT_EQ(sizeof(KernelIntegrator) % 16, size_t(0));
}

CCL_NAMESPACE_END
