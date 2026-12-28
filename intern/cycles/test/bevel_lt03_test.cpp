/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/globals.h"

#include "kernel/closure/bevel_glass_shadow.h"
#include "kernel/closure/bsdf.h"
#include "kernel/features.h"
#include "kernel/types.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "test/bevel_test_util.h"
#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Exact double-precision unpolarized dielectric Fresnel reflectance via Snell's law. */
double analytic_fresnel_unpolarized(const double cos_theta_i, const double ior)
{
  if (ior <= 1.0 + 1e-9) {
    return 0.0;
  }
  const double c = std::clamp(std::abs(cos_theta_i), 0.0, 1.0);
  const double sin_i_sq = std::max(0.0, 1.0 - c * c);
  const double sin_t_sq = sin_i_sq / (ior * ior);
  if (sin_t_sq >= 1.0) {
    return 1.0;
  }
  const double cos_t = std::sqrt(1.0 - sin_t_sq);
  const double r_s = (c - ior * cos_t) / (c + ior * cos_t);
  const double r_p = (ior * c - cos_t) / (ior * c + cos_t);
  return 0.5 * (r_s * r_s + r_p * r_p);
}

/* Exact double-precision 1-pane infinite-bounce dielectric slab transmittance (1 - R) / (1 + R). */
double analytic_slab_transmittance_1pane(const double cos_theta_i, const double ior)
{
  const double R = analytic_fresnel_unpolarized(cos_theta_i, ior);
  return (1.0 - R) / (1.0 + R);
}

/* Minimal CPU ThreadKernelGlobalsCPU fixture for BV-LT03 unit tests. */
struct LT03KernelFixture {
  KernelGlobalsCPU base_kg;
  Profiler profiler;
  unique_ptr<ThreadKernelGlobalsCPU> tkg;

  explicit LT03KernelFixture(const bool lt03_enabled = true,
                             const uint64_t extra_features = 0ULL)
  {
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_TRACING |
                                   (lt03_enabled ? KERNEL_FEATURE_BEVEL_LT03 : 0ULL) |
                                   extra_features;
    base_kg.data.background.transparent_roughness_squared_threshold = -1.0f;
    tkg = make_unique<ThreadKernelGlobalsCPU>(base_kg, nullptr, profiler, 0);
  }

  KernelGlobals kg() const
  {
    return tkg.get();
  }
};

/* Initialize a ShaderData matching `integrate_transparent_surface_shadow` (max_closures == 0). */
ShaderData make_shadow_sd(const float3 wi,
                          const float3 N,
                          const bool backfacing,
                          const uint object_flag = SD_OBJECT_BEVEL_ARCH_GLASS)
{
  ShaderData sd;
  std::memset(&sd, 0, sizeof(sd));
  sd.wi = normalize(wi);
  sd.N = normalize(N);
  sd.Ng = sd.N;
  sd.runtime_flag = backfacing ? SR_BACKFACING : 0;
  sd.object_flag = object_flag;
  sd.num_closure = 0;
  sd.num_closure_left = 0;
  sd.closure_transparent_extinction = zero_spectrum();
  return sd;
}

/* Simulate a shadow ray traversing `num_panes` parallel 2-sided solid glass slabs
 * (each pane = 1 front face hit + 1 back face hit) and return accumulated throughput. */
Spectrum trace_solid_panes_shadow(KernelGlobals kg,
                                  const int num_panes,
                                  const float cos_theta,
                                  const float ior,
                                  const float roughness,
                                  const Spectrum tint,
                                  const Spectrum weight = one_spectrum(),
                                  const uint object_flag = SD_OBJECT_BEVEL_ARCH_GLASS)
{
  const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 wi = make_float3(sin_theta, 0.0f, cos_theta);

  Spectrum throughput = one_spectrum();
  for (int pane = 0; pane < num_panes; ++pane) {
    /* Front face (entering slab). */
    ShaderData sd_front = make_shadow_sd(wi, N, false, object_flag);
    const bool handled_front = bevel_lt03_eval_glass_shadow(kg,
                                                            &sd_front,
                                                            weight,
                                                            tint,
                                                            N,
                                                            ior,
                                                            roughness,
                                                            PATH_RAY_VISIBILITY_SHADOW,
                                                            PATH_RAY_FLAG_NONE);
    EXPECT_TRUE(handled_front);
    const Spectrum t_front = (sd_front.runtime_flag & SR_TRANSPARENT) ?
                                 sd_front.closure_transparent_extinction :
                                 zero_spectrum();
    throughput *= t_front;

    /* Back face (exiting slab). */
    ShaderData sd_back = make_shadow_sd(wi, N, true, object_flag);
    const bool handled_back = bevel_lt03_eval_glass_shadow(kg,
                                                           &sd_back,
                                                           weight,
                                                           tint,
                                                           N,
                                                           ior,
                                                           roughness,
                                                           PATH_RAY_VISIBILITY_SHADOW,
                                                           PATH_RAY_FLAG_NONE);
    EXPECT_TRUE(handled_back);
    const Spectrum t_back = (sd_back.runtime_flag & SR_TRANSPARENT) ?
                                sd_back.closure_transparent_extinction :
                                zero_spectrum();
    throughput *= t_back;
  }

  return throughput;
}

}  // namespace

/* --------------------------------------------------------------------
 * 1. Analytic 1-pane & 2-pane Fresnel slab transmittance (5 decimals).
 */

TEST(BevelLT03, AnalyticFresnelSlabTransmittanceOneAndTwoPanes)
{
  const double angles_deg[] = {0.0, 30.0, 60.0, 75.0};
  const float iors[] = {1.0f, 1.33f, 1.5f, 2.0f};

  constexpr double kPi = 3.14159265358979323846;

  LT03KernelFixture fixture(true);

  for (const float ior : iors) {
    for (const double deg : angles_deg) {
      const double rad = deg * (kPi / 180.0);
      const double cos_d = std::cos(rad);
      const float cos_f = static_cast<float>(cos_d);

      const double expected_1pane = analytic_slab_transmittance_1pane(cos_d, ior);
      const double expected_2pane = expected_1pane * expected_1pane;

      const float actual_1pane = bevel_lt03_fresnel_slab_transmittance(cos_f, ior, 0.0f);
      EXPECT_NEAR(actual_1pane, static_cast<float>(expected_1pane), 1e-5f)
          << "1-pane helper mismatch at ior=" << ior << " angle=" << deg << " deg";

      const Spectrum sim_1pane = trace_solid_panes_shadow(
          fixture.kg(), 1, cos_f, ior, 0.0f, one_spectrum());
      EXPECT_NEAR(sim_1pane.x, static_cast<float>(expected_1pane), 1e-5f)
          << "1-pane simulated slab mismatch at ior=" << ior << " angle=" << deg;
      EXPECT_NEAR(sim_1pane.y, static_cast<float>(expected_1pane), 1e-5f);
      EXPECT_NEAR(sim_1pane.z, static_cast<float>(expected_1pane), 1e-5f);

      const Spectrum sim_2pane = trace_solid_panes_shadow(
          fixture.kg(), 2, cos_f, ior, 0.0f, one_spectrum());
      EXPECT_NEAR(sim_2pane.x, static_cast<float>(expected_2pane), 1e-5f)
          << "2-pane simulated slab mismatch at ior=" << ior << " angle=" << deg;
      EXPECT_NEAR(sim_2pane.y, static_cast<float>(expected_2pane), 1e-5f);
      EXPECT_NEAR(sim_2pane.z, static_cast<float>(expected_2pane), 1e-5f);
    }
  }

  /* Verify canonical architectural glass value at normal incidence (ior = 1.5):
   * R = 0.04 -> T_1pane = 0.96 / 1.04 = 12/13 ~= 0.9230769, T_2pane = 144/169 ~= 0.8520710. */
  const float t1 = bevel_lt03_fresnel_slab_transmittance(1.0f, 1.5f, 0.0f);
  EXPECT_NEAR(t1, 12.0f / 13.0f, 1e-6f);
  EXPECT_NEAR(t1 * t1, 144.0f / 169.0f, 1e-6f);

  /* Grazing angle (90 deg): ior = 1.0 has no interface (T = 1.0); dielectric ior > 1 has T = 0. */
  EXPECT_NEAR(bevel_lt03_fresnel_slab_transmittance(0.0f, 1.0f, 0.0f), 1.0f, 1e-6f);
  EXPECT_NEAR(bevel_lt03_fresnel_slab_transmittance(0.0f, 1.5f, 0.0f), 0.0f, 1e-6f);
}

/* --------------------------------------------------------------------
 * 2. Monotonic Hermite roughness sweep — zero cliff at r = 0.0052.
 */

TEST(BevelLT03, RoughnessSweepStrictlyMonotonicZeroCliff)
{
  const float roughnesses[] = {
      0.0f, 0.001f, 0.005f, 0.0052f, 0.006f, 0.01f, 0.05f, 0.1f, 0.2f, 0.5f, 1.0f};
  const int count = static_cast<int>(sizeof(roughnesses) / sizeof(roughnesses[0]));

  /* Pure roughness shadow factor checks. */
  EXPECT_FLOAT_EQ(bevel_lt03_roughness_shadow_factor(0.0f), 1.0f);
  EXPECT_NEAR(bevel_lt03_roughness_shadow_factor(1.0f),
              1.0f - BEVEL_LT03_ROUGHNESS_SHADOW_ATTEN,
              1e-6f);

  for (int i = 1; i < count; ++i) {
    const float prev = bevel_lt03_roughness_shadow_factor(roughnesses[i - 1]);
    const float curr = bevel_lt03_roughness_shadow_factor(roughnesses[i]);
    EXPECT_LT(curr, prev) << "Roughness factor must strictly decrease from r="
                          << roughnesses[i - 1] << " to r=" << roughnesses[i];
  }

  /* Verify zero cliff across Stock Thin Wall's r = 0.0052 discontinuity. */
  const float t_0050 = bevel_lt03_fresnel_slab_transmittance(1.0f, 1.5f, 0.005f);
  const float t_0052 = bevel_lt03_fresnel_slab_transmittance(1.0f, 1.5f, 0.0052f);
  const float t_0060 = bevel_lt03_fresnel_slab_transmittance(1.0f, 1.5f, 0.006f);
  EXPECT_LT(std::abs(t_0052 - t_0050), 1e-4f);
  EXPECT_LT(std::abs(t_0060 - t_0052), 1e-4f);
  EXPECT_GT(t_0052, 0.92f);

  /* Sweep across multiple angles and IORs. */
  const float cos_angles[] = {1.0f, 0.8660254f, 0.5f, 0.25881905f};
  const float iors[] = {1.33f, 1.5f, 2.0f};
  for (const float ior : iors) {
    for (const float cos_theta : cos_angles) {
      float prev = bevel_lt03_fresnel_slab_transmittance(cos_theta, ior, roughnesses[0]);
      for (int i = 1; i < count; ++i) {
        const float curr = bevel_lt03_fresnel_slab_transmittance(cos_theta, ior, roughnesses[i]);
        EXPECT_LT(curr, prev) << "Non-monotonic at ior=" << ior << " cos=" << cos_theta
                              << " r=" << roughnesses[i];
        prev = curr;
      }
      /* Frosted glass stays translucent (never drops to 0 at non-grazing angles). */
      EXPECT_GT(prev, 0.5f * bevel_lt03_fresnel_slab_transmittance(cos_theta, ior, 0.0f));
    }
  }

  /* Thin-wall glass shadow hook (`bevel_lt03_thin_glass_shadow`) shares the exact same
   * monotonic smooth curve across r = 0.0052 (alpha = r^2). */
  LT03KernelFixture fixture(true);
  const Spectrum pre_fresnel_weight = make_spectrum(12.0f / 13.0f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  float prev_thin = 2.0f;
  for (int i = 0; i < count; ++i) {
    const float r = roughnesses[i];
    ShaderData sd = make_shadow_sd(N, N, false);
    const bool handled = bevel_lt03_thin_glass_shadow(
        fixture.kg(), &sd, pre_fresnel_weight, N, r * r, 1.5f, PATH_RAY_VISIBILITY_SHADOW, 0U);
    ASSERT_TRUE(handled);
    ASSERT_NE(sd.runtime_flag & SR_TRANSPARENT, 0);
    const float curr_thin = sd.closure_transparent_extinction.x;
    if (i == 0) {
      EXPECT_NEAR(curr_thin, 12.0f / 13.0f, 1e-6f);
    }
    else {
      EXPECT_LT(curr_thin, prev_thin) << "Thin glass shadow non-monotonic at r=" << r;
    }
    prev_thin = curr_thin;
  }
}

/* --------------------------------------------------------------------
 * 3. Beer-Lambert / glass tint multiplication, clamping, and back-face pass-through.
 */

TEST(BevelLT03, TintMultiplicationAndClamping)
{
  LT03KernelFixture fixture(true);
  const float t0 = bevel_lt03_fresnel_slab_transmittance(1.0f, 1.5f, 0.0f);

  /* Green architectural glazing tint: 1-pane = T_0 * tint, 2-pane = (T_0 * tint)^2. */
  const Spectrum green_tint = make_float3(0.15f, 0.85f, 0.25f);
  const Spectrum out_1pane = trace_solid_panes_shadow(
      fixture.kg(), 1, 1.0f, 1.5f, 0.0f, green_tint);
  EXPECT_NEAR(out_1pane.x, t0 * green_tint.x, 1e-5f);
  EXPECT_NEAR(out_1pane.y, t0 * green_tint.y, 1e-5f);
  EXPECT_NEAR(out_1pane.z, t0 * green_tint.z, 1e-5f);

  const Spectrum out_2pane = trace_solid_panes_shadow(
      fixture.kg(), 2, 1.0f, 1.5f, 0.0f, green_tint);
  EXPECT_NEAR(out_2pane.x, sqr(t0 * green_tint.x), 1e-5f);
  EXPECT_NEAR(out_2pane.y, sqr(t0 * green_tint.y), 1e-5f);
  EXPECT_NEAR(out_2pane.z, sqr(t0 * green_tint.z), 1e-5f);

  /* Out-of-range tint components are clamped to [0, 1]. */
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  ShaderData sd_clamped = make_shadow_sd(N, N, false);
  ASSERT_TRUE(bevel_lt03_eval_glass_shadow(fixture.kg(),
                                           &sd_clamped,
                                           one_spectrum(),
                                           make_float3(1.8f, -0.3f, 0.5f),
                                           N,
                                           1.5f,
                                           0.0f,
                                           PATH_RAY_VISIBILITY_SHADOW,
                                           PATH_RAY_FLAG_NONE));
  EXPECT_NEAR(sd_clamped.closure_transparent_extinction.x, t0 * 1.0f, 1e-5f);
  EXPECT_NEAR(sd_clamped.closure_transparent_extinction.y, 0.0f, 1e-6f);
  EXPECT_NEAR(sd_clamped.closure_transparent_extinction.z, t0 * 0.5f, 1e-5f);

  /* Pure black tint yields opaque shadow (SR_TRANSPARENT stays unset). */
  ShaderData sd_black = make_shadow_sd(N, N, false);
  ASSERT_TRUE(bevel_lt03_eval_glass_shadow(fixture.kg(),
                                           &sd_black,
                                           one_spectrum(),
                                           zero_spectrum(),
                                           N,
                                           1.5f,
                                           0.0f,
                                           PATH_RAY_VISIBILITY_SHADOW,
                                           PATH_RAY_FLAG_NONE));
  EXPECT_EQ(sd_black.runtime_flag & SR_TRANSPARENT, 0);
  EXPECT_TRUE(is_zero(sd_black.closure_transparent_extinction));
}

/* --------------------------------------------------------------------
 * 4. Feature-bit gating, non-shadow rejection, and curved-glass rejection.
 */

TEST(BevelLT03, ActivationGatingAndCurvedGlassRejection)
{
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);

  /* Stock mode (`KERNEL_FEATURE_BEVEL_LT03` unset) must never trigger. */
  {
    LT03KernelFixture stock_fix(false);
    ShaderData sd = make_shadow_sd(N, N, false);
    EXPECT_FALSE(bevel_lt03_eval_glass_shadow(stock_fix.kg(),
                                              &sd,
                                              one_spectrum(),
                                              one_spectrum(),
                                              N,
                                              1.5f,
                                              0.0f,
                                              PATH_RAY_VISIBILITY_SHADOW,
                                              PATH_RAY_FLAG_NONE));
    EXPECT_FALSE(bevel_lt03_thin_glass_shadow(stock_fix.kg(),
                                              &sd,
                                              one_spectrum(),
                                              N,
                                              0.0f,
                                              1.5f,
                                              PATH_RAY_VISIBILITY_SHADOW,
                                              PATH_RAY_FLAG_NONE));
    EXPECT_EQ(sd.runtime_flag & SR_TRANSPARENT, 0);
  }

  /* Non-shadow rays (camera, refracted transmission, diffuse, glossy) must NEVER trigger
   * on either front or back faces so refracted rays always exit via microfacet refraction. */
  {
    LT03KernelFixture fix(true);
    const PathRayVisibility non_shadow_vis[] = {
        PATH_RAY_VISIBILITY_CAMERA,
        PATH_RAY_VISIBILITY_TRANSMIT,
        PATH_RAY_VISIBILITY_DIFFUSE,
        PATH_RAY_VISIBILITY_GLOSSY,
    };
    for (const PathRayVisibility vis : non_shadow_vis) {
      for (const bool backfacing : {false, true}) {
        ShaderData sd = make_shadow_sd(N, N, backfacing);
        EXPECT_FALSE(bevel_lt03_eval_glass_shadow(fix.kg(),
                                                  &sd,
                                                  one_spectrum(),
                                                  one_spectrum(),
                                                  N,
                                                  1.5f,
                                                  0.0f,
                                                  vis,
                                                  PATH_RAY_TRANSPARENT));
        EXPECT_EQ(sd.runtime_flag & SR_TRANSPARENT, 0);
      }
    }
  }

  /* Flat-slab curvature gate:
   * - Curved glass objects (without `SD_OBJECT_BEVEL_ARCH_GLASS`, whether `0` or
   *   `SD_OBJECT_CAUSTICS_CASTER`) stay on physical refraction and NEVER receive the
   *   flat-slab shadow shortcut (prevents ~1.5x over-transmission through curved rough glass).
   * - Flat architectural glass panes tagged `SD_OBJECT_BEVEL_ARCH_GLASS` ARE handled. */
  {
    LT03KernelFixture fix(true);

    ShaderData sd_curved = make_shadow_sd(N, N, false, 0U);
    EXPECT_FALSE(bevel_lt03_eval_glass_shadow(fix.kg(),
                                              &sd_curved,
                                              one_spectrum(),
                                              one_spectrum(),
                                              N,
                                              1.5f,
                                              0.25f,
                                              PATH_RAY_VISIBILITY_SHADOW,
                                              PATH_RAY_FLAG_NONE));
    EXPECT_FALSE(bevel_lt03_thin_glass_shadow(fix.kg(),
                                              &sd_curved,
                                              one_spectrum(),
                                              N,
                                              0.0625f,
                                              1.5f,
                                              PATH_RAY_VISIBILITY_SHADOW,
                                              PATH_RAY_FLAG_NONE));

    ShaderData sd_caster_only = make_shadow_sd(N, N, false, SD_OBJECT_CAUSTICS_CASTER);
    EXPECT_FALSE(bevel_lt03_eval_glass_shadow(fix.kg(),
                                              &sd_caster_only,
                                              one_spectrum(),
                                              one_spectrum(),
                                              N,
                                              1.5f,
                                              0.0f,
                                              PATH_RAY_VISIBILITY_SHADOW,
                                              PATH_RAY_FLAG_NONE));

    ShaderData sd_arch = make_shadow_sd(N, N, false, SD_OBJECT_BEVEL_ARCH_GLASS);
    bool handled_cold = false;
    bevel_lt03_eval_glass_shadow_cold(fix.kg(),
                                      &sd_arch,
                                      one_spectrum(),
                                      one_spectrum(),
                                      N,
                                      1.5f,
                                      0.0f,
                                      PATH_RAY_VISIBILITY_SHADOW,
                                      PATH_RAY_FLAG_NONE,
                                      &handled_cold);
    EXPECT_TRUE(handled_cold);
    EXPECT_NE(sd_arch.runtime_flag & SR_TRANSPARENT, 0);

    ShaderData sd_thin_arch = make_shadow_sd(N, N, false, SD_OBJECT_BEVEL_ARCH_GLASS);
    bool thin_handled_cold = false;
    bevel_lt03_thin_glass_shadow_cold(fix.kg(),
                                      &sd_thin_arch,
                                      make_spectrum(12.0f / 13.0f),
                                      N,
                                      0.0f,
                                      1.5f,
                                      PATH_RAY_VISIBILITY_SHADOW,
                                      PATH_RAY_FLAG_NONE,
                                      &thin_handled_cold);
    EXPECT_TRUE(thin_handled_cold);
    EXPECT_NEAR(sd_thin_arch.closure_transparent_extinction.x, 12.0f / 13.0f, 1e-6f);
  }
}

/* --------------------------------------------------------------------
 * 5. Clear-glass transmission labeling for behind-glass Emission pass.
 */

TEST(BevelLT03, ClearGlassTransmissionLabeling)
{
  LT03KernelFixture on_fix(true);
  LT03KernelFixture stock_fix(false);

  MicrofacetBsdf glass;
  std::memset(&glass, 0, sizeof(glass));
  glass.type = CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID;
  glass.N = make_float3(0.0f, 0.0f, 1.0f);
  glass.ior = 1.5f;
  glass.alpha_x = 0.0f;
  glass.alpha_y = 0.0f;

  const ShaderClosure *sc = reinterpret_cast<const ShaderClosure *>(&glass);
  const float3 wo_transmit = make_float3(0.0f, 0.0f, -1.0f);
  const float3 wo_reflect = make_float3(0.0f, 0.0f, 1.0f);

  /* Clear glass transmission sets LABEL_BEVEL_CLEAR_TRANSMIT when enabled. */
  const int lbl_tx = bsdf_label(on_fix.kg(), sc, wo_transmit);
  EXPECT_NE(lbl_tx & LABEL_TRANSMIT, 0);
  EXPECT_NE(lbl_tx & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  /* Reflection off the same clear glass must NOT set LABEL_BEVEL_CLEAR_TRANSMIT. */
  const int lbl_refl = bsdf_label(on_fix.kg(), sc, wo_reflect);
  EXPECT_NE(lbl_refl & LABEL_REFLECT, 0);
  EXPECT_EQ(lbl_refl & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  /* Stock mode must NOT set LABEL_BEVEL_CLEAR_TRANSMIT. */
  const int lbl_stock = bsdf_label(stock_fix.kg(), sc, wo_transmit);
  EXPECT_EQ(lbl_stock & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  /* Frosted glass (alpha > 0.05) must NOT set LABEL_BEVEL_CLEAR_TRANSMIT. */
  glass.alpha_x = 0.25f;
  glass.alpha_y = 0.25f;
  const int lbl_frosted = bsdf_label(on_fix.kg(), sc, wo_transmit);
  EXPECT_NE(lbl_frosted & LABEL_TRANSMIT, 0);
  EXPECT_EQ(lbl_frosted & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  /* Clear thin-glass transmission and refraction closures also tag properly. */
  glass.type = CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID;
  glass.alpha_x = 0.0025f;
  glass.alpha_y = 0.0025f;
  EXPECT_NE(bsdf_label(on_fix.kg(), sc, wo_transmit) & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  glass.type = CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID;
  EXPECT_NE(bsdf_label(on_fix.kg(), sc, wo_transmit) & LABEL_BEVEL_CLEAR_TRANSMIT, 0);

  /* Non-glass closures (diffuse, opaque glossy, translucent) never tag. */
  ShaderClosure non_glass;
  std::memset(&non_glass, 0, sizeof(non_glass));
  non_glass.N = make_float3(0.0f, 0.0f, 1.0f);

  non_glass.type = CLOSURE_BSDF_DIFFUSE_ID;
  EXPECT_FALSE(bevel_lt03_is_clear_glass_transmission(on_fix.kg(), &non_glass));

  non_glass.type = CLOSURE_BSDF_TRANSLUCENT_ID;
  EXPECT_EQ(bsdf_label(on_fix.kg(), &non_glass, wo_transmit) & LABEL_BEVEL_CLEAR_TRANSMIT, 0);
}

/* --------------------------------------------------------------------
 * 6. NaN and out-of-range input robustness.
 */

TEST(BevelLT03, FiniteAndBoundedOnExtremeInputs)
{
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();

  const float cases[][3] = {
      {nan_val, 1.5f, 0.0f},
      {1.0f, nan_val, 0.0f},
      {1.0f, 1.5f, nan_val},
      {1.0f, -2.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {-0.5f, 1.5f, -1.0f},
      {2.0f, 1.5f, 5.0f},
      {inf_val, 1.5f, 0.1f},
  };

  for (const auto &c : cases) {
    const float t = bevel_lt03_fresnel_slab_transmittance(c[0], c[1], c[2]);
    EXPECT_TRUE(std::isfinite(t));
    EXPECT_GE(t, 0.0f);
    EXPECT_LE(t, 1.0f);
  }
}

/* --------------------------------------------------------------------
 * 7. P0-C3: Single-sided backfacing flat glass quad & flat vs curved/solid classification.
 */

TEST(BevelLT03, SingleSidedBackfacingGlassPreservesTintFresnelRoughness)
{
  LT03KernelFixture fix(true);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 wi = normalize(make_float3(0.6f, 0.0f, -0.8f));
  const Spectrum tint = make_float3(0.8f, 0.6f, 0.4f);
  const float ior = 1.5f;
  const float roughness = 0.25f;

  const float expected_T = bevel_lt03_fresnel_slab_transmittance(dot(wi, N), ior, roughness);

  /* Closed 2-sided slab backfacing exit passes through at 1.0 (front face applied T_slab * tint). */
  ShaderData sd_slab_back = make_shadow_sd(wi, N, /*backfacing=*/true, SD_OBJECT_BEVEL_ARCH_GLASS);
  ASSERT_TRUE(bevel_lt03_eval_glass_shadow(fix.kg(),
                                           &sd_slab_back,
                                           one_spectrum(),
                                           tint,
                                           N,
                                           ior,
                                           roughness,
                                           PATH_RAY_VISIBILITY_SHADOW,
                                           PATH_RAY_FLAG_NONE));
  EXPECT_NEAR(sd_slab_back.closure_transparent_extinction.x, 1.0f, 1e-6f);
  EXPECT_NEAR(sd_slab_back.closure_transparent_extinction.y, 1.0f, 1e-6f);
  EXPECT_NEAR(sd_slab_back.closure_transparent_extinction.z, 1.0f, 1e-6f);

  /* Open 1-sided flat glass sheet backfacing hit must still apply full `T_slab * tint`. */
  ShaderData sd_sheet_back = make_shadow_sd(
      wi,
      N,
      /*backfacing=*/true,
      SD_OBJECT_BEVEL_ARCH_GLASS | SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED);
  ASSERT_TRUE(bevel_lt03_eval_glass_shadow(fix.kg(),
                                           &sd_sheet_back,
                                           one_spectrum(),
                                           tint,
                                           N,
                                           ior,
                                           roughness,
                                           PATH_RAY_VISIBILITY_SHADOW,
                                           PATH_RAY_FLAG_NONE));
  EXPECT_NEAR(sd_sheet_back.closure_transparent_extinction.x, expected_T * 0.8f, 1e-5f);
  EXPECT_NEAR(sd_sheet_back.closure_transparent_extinction.y, expected_T * 0.6f, 1e-5f);
  EXPECT_NEAR(sd_sheet_back.closure_transparent_extinction.z, expected_T * 0.4f, 1e-5f);
}

TEST(BevelLT03, FlatArchGlassClassificationRejectsFlatShadedSolidsAndCurvedMeshes)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo dev_info;
  unique_ptr<Device> device_cpu = Device::create(dev_info, stats, profiler, true);
  SceneParams scene_params;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, device_cpu.get());
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_bevel_lt03_glass_shadows(true);

  /* Create an arch-glass shader. */
  Shader *glass_sh = scene->create_node<Shader>();
  glass_sh->set_use_transparent_shadow(true);
  auto g = make_unique<ShaderGraph>();
  GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
  g->connect(glass->output("BSDF"), g->output()->input("Surface"));
  glass_sh->set_graph(std::move(g));
  glass_sh->bevel_is_arch_glass = true;
  glass_sh->tag_update(scene.get());

  auto make_mesh = [&](const std::vector<float3> &pts,
                       const std::vector<int> &idx,
                       const bool smooth) -> Mesh * {
    Mesh *m = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(glass_sh);
    m->set_used_shaders(used);
    const int ntris = int(idx.size() / 3);
    m->resize_mesh(int(pts.size()), ntris);
    Attribute *attr_P = m->attributes.add(ATTR_STD_POSITION);
    packed_float3 *P = attr_P->data_for_write<packed_float3>();
    for (size_t i = 0; i < pts.size(); ++i) {
      P[i] = packed_float3(pts[i]);
    }
    int *tris = m->get_triangles().data();
    int *sh_idx = m->get_shader().data();
    bool *sm = m->get_smooth().data();
    for (int t = 0; t < ntris; ++t) {
      tris[t * 3 + 0] = idx[t * 3 + 0];
      tris[t * 3 + 1] = idx[t * 3 + 1];
      tris[t * 3 + 2] = idx[t * 3 + 2];
      sh_idx[t] = 0;
      sm[t] = smooth;
    }
    return m;
  };

  auto make_box_mesh = [&](const float sx, const float sy, const float sz, const bool smooth) {
    const float hx = 0.5f * sx, hy = 0.5f * sy, hz = 0.5f * sz;
    const std::vector<float3> pts = {
        make_float3(-hx, -hy, -hz),
        make_float3(hx, -hy, -hz),
        make_float3(hx, hy, -hz),
        make_float3(-hx, hy, -hz),
        make_float3(-hx, -hy, hz),
        make_float3(hx, -hy, hz),
        make_float3(hx, hy, hz),
        make_float3(-hx, hy, hz),
    };
    const std::vector<int> idx = {
        4, 5, 6, 4, 6, 7, /* +Z */
        0, 2, 1, 0, 3, 2, /* -Z */
        1, 2, 6, 1, 6, 5, /* +X */
        0, 4, 7, 0, 7, 3, /* -X */
        3, 7, 6, 3, 6, 2, /* +Y */
        0, 1, 5, 0, 5, 4, /* -Y */
    };
    return make_mesh(pts, idx, smooth);
  };

  /* 1. Single-sided flat quad (even with smooth=true) -> ARCH_GLASS | SINGLE_SIDED. */
  Mesh *quad_mesh = make_mesh(
      {make_float3(-1.0f, -1.0f, 0.0f),
       make_float3(1.0f, -1.0f, 0.0f),
       make_float3(1.0f, 1.0f, 0.0f),
       make_float3(-1.0f, 1.0f, 0.0f)},
      {0, 1, 2, 0, 2, 3},
      true);
  Object *obj_quad = scene->create_node<Object>();
  obj_quad->set_geometry(quad_mesh);

  /* 2. Thin 2-sided glass slab (2m x 2m x 0.02m) -> ARCH_GLASS (not SINGLE_SIDED). */
  Object *obj_slab = scene->create_node<Object>();
  obj_slab->set_geometry(make_box_mesh(2.0f, 2.0f, 0.02f, false));

  /* 3. Flat-shaded thick 1x1x1 solid glass cube -> MUST BE REJECTED. */
  Object *obj_cube = scene->create_node<Object>();
  obj_cube->set_geometry(make_box_mesh(1.0f, 1.0f, 1.0f, false));

  /* 4. Flat-shaded octahedron / crystal (8 oblique faces, smooth=false) -> MUST BE REJECTED. */
  Mesh *crystal_mesh = make_mesh(
      {make_float3(0.0f, 0.0f, 1.0f),
       make_float3(1.0f, 0.0f, 0.0f),
       make_float3(0.0f, 1.0f, 0.0f),
       make_float3(-1.0f, 0.0f, 0.0f),
       make_float3(0.0f, -1.0f, 0.0f),
       make_float3(0.0f, 0.0f, -1.0f)},
      {0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 5, 2, 1, 5, 3, 2, 5, 4, 3, 5, 1, 4},
      false);
  Object *obj_crystal = scene->create_node<Object>();
  obj_crystal->set_geometry(crystal_mesh);

  for (size_t i = 0; i < scene->objects.size(); ++i) {
    scene->objects[i]->index = int(i);
  }
  scene->dscene.object_flag.alloc(scene->objects.size());
  std::memset(scene->dscene.object_flag.data(), 0, scene->objects.size() * sizeof(uint));

  Progress progress;
  scene->object_manager->need_flags_update = true;
  scene->object_manager->device_update_flags(
      device_cpu.get(), &scene->dscene, scene.get(), progress, true);

  const uint *flags = scene->dscene.object_flag.data();
  EXPECT_NE(flags[obj_quad->index] & SD_OBJECT_BEVEL_ARCH_GLASS, 0u);
  EXPECT_NE(flags[obj_quad->index] & SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED, 0u);

  EXPECT_NE(flags[obj_slab->index] & SD_OBJECT_BEVEL_ARCH_GLASS, 0u);
  EXPECT_EQ(flags[obj_slab->index] & SD_OBJECT_BEVEL_ARCH_GLASS_SINGLE_SIDED, 0u);

  EXPECT_EQ(flags[obj_cube->index] & SD_OBJECT_BEVEL_ARCH_GLASS, 0u);
  EXPECT_EQ(flags[obj_crystal->index] & SD_OBJECT_BEVEL_ARCH_GLASS, 0u);
}

CCL_NAMESPACE_END
