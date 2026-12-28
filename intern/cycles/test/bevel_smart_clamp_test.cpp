/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

#include "kernel/globals.h"

#include "kernel/features.h"
#include "kernel/film/bevel_smart_clamp.h"
#include "kernel/types.h"
#include "util/math.h"
#include "util/profiling.h"

CCL_NAMESPACE_BEGIN

namespace {

float eval_mapped_sum(const float sum, const float limit)
{
  /* Encode `sum` across three positive channels so `reduce_add(fabs(L)) == sum`. */
  Spectrum L = make_float3(sum * 0.5f, sum * 0.3f, sum * 0.2f);
  bevel_smart_clamp_spectrum(&L, limit);
  return reduce_add(fabs(L));
}

struct SmartClampKernelFixture {
  KernelGlobalsCPU base_kg;
  Profiler profiler;
  unique_ptr<ThreadKernelGlobalsCPU> tkg;

  SmartClampKernelFixture(const float sample_clamp_direct, const float sample_clamp_indirect)
  {
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_SMART_CLAMP;
    base_kg.data.integrator.sample_clamp_direct = sample_clamp_direct;
    base_kg.data.integrator.sample_clamp_indirect = sample_clamp_indirect;
    tkg = make_unique<ThreadKernelGlobalsCPU>(base_kg, nullptr, profiler, 0);
  }

  KernelGlobals kg() const
  {
    return tkg.get();
  }
};

}  // namespace

TEST(BevelSmartClamp, FeatureBitAndVariantMask)
{
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_SMART_CLAMP, 1ULL << 40ULL);
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_SMART_CLAMP, 0ULL);
#ifndef __BEVEL_SMART_CLAMP__
  FAIL() << "__BEVEL_SMART_CLAMP__ must be defined on CPU builds";
#endif
}

TEST(BevelSmartClamp, ExactIdentityAtAndBelowKnee)
{
  const float limits[] = {1.0f, 6.0f, 30.0f};
  const float fractions[] = {0.0f, 0.1f, 0.5f, 0.749f, 0.75f};

  for (const float limit : limits) {
    for (const float frac : fractions) {
      const float target_sum = frac * limit;
      const Spectrum orig = make_float3(target_sum * 0.6f, target_sum * 0.25f, target_sum * 0.15f);
      Spectrum clamped = orig;
      bevel_smart_clamp_spectrum(&clamped, limit);

      /* Bit-exact identity for `sum <= 0.75 * limit`. */
      EXPECT_EQ(std::memcmp(&orig, &clamped, sizeof(Spectrum)), 0)
          << "limit=" << limit << " frac=" << frac;
    }
  }
}

TEST(BevelSmartClamp, C0AndC1ContinuityAtKnee)
{
  const float limits[] = {2.0f, 6.0f, 30.0f};
  for (const float limit : limits) {
    const float knee = 0.75f * limit;
    const float span = 0.25f * limit;
    const float h = 1e-4f * limit;

    const float f_at = eval_mapped_sum(knee, limit);
    const float f_left = eval_mapped_sum(knee - h, limit);
    const float f_right = eval_mapped_sum(knee + h, limit);

    /* C0 continuity at `knee`. */
    EXPECT_NEAR(f_at, knee, 1e-5f * limit);
    EXPECT_NEAR(f_left, knee - h, 1e-5f * limit);
    EXPECT_NEAR(f_right, knee + h, 1e-4f * limit);

    /* C1 continuity: left and right numerical derivatives both equal 1.0 at `knee`.
     * Tolerance accounts for float32 ULP quantization of `knee +/- h` plus `O(h/span)` curvature. */
    const float d_left = (f_at - f_left) / h;
    const float d_right = (f_right - f_at) / h;
    EXPECT_NEAR(d_left, 1.0f, 3e-3f) << "limit=" << limit;
    EXPECT_NEAR(d_right, 1.0f, 3e-3f) << "limit=" << limit;
    EXPECT_NEAR(d_left, d_right, 3e-3f) << "limit=" << limit;

    /* Check smooth analytic derivative above knee: f'(s) = span^2 / (s - knee + span)^2. */
    const float s_mid = 1.5f * limit;
    const float x_mid = s_mid - knee;
    const float expected_slope = (span * span) / ((x_mid + span) * (x_mid + span));
    const float h_mid = 1e-3f * limit;
    const float num_slope = (eval_mapped_sum(s_mid + h_mid, limit) -
                             eval_mapped_sum(s_mid - h_mid, limit)) /
                            (2.0f * h_mid);
    EXPECT_NEAR(num_slope, expected_slope, 2e-3f) << "limit=" << limit;
  }
}

TEST(BevelSmartClamp, StrictUpperBoundAndMonotonicity)
{
  const float limit = 6.0f;
  const float samples[] = {
      0.0f, 0.5f, 3.0f, 4.5f, 4.6f, 5.5f, 6.0f, 8.0f, 15.0f, 50.0f, 200.0f, 1e4f, 1e6f};

  float prev = -1.0f;
  for (const float s : samples) {
    const float mapped = eval_mapped_sum(s, limit);
    EXPECT_GT(mapped, prev) << "Not strictly increasing at sum=" << s;
    EXPECT_LT(mapped, limit) << "Expected strict < limit at sum=" << s;
    prev = mapped;
  }

  /* Extreme firefly `1e6` is tightly suppressed just below `limit`. */
  const float mapped_firefly = eval_mapped_sum(1e6f, limit);
  EXPECT_LT(mapped_firefly, limit);
  EXPECT_GT(mapped_firefly, 0.999f * limit);

  /* Overflow-safe even near FLT_MAX. */
  Spectrum huge = make_float3(1e38f, 0.0f, 0.0f);
  bevel_smart_clamp_spectrum(&huge, limit);
  EXPECT_TRUE(isfinite_safe(huge));
  EXPECT_LE(reduce_add(fabs(huge)), limit * (1.0f + 1e-5f));
}

TEST(BevelSmartClamp, HuePreservation)
{
  const float limit = 6.0f;
  const Spectrum inputs[] = {
      make_float3(10.0f, 2.0f, 0.5f),
      make_float3(0.2f, 50.0f, 12.5f),
      make_float3(1000.0f, 250.0f, 50.0f),
      make_float3(4.0f, 3.0f, 2.0f),
  };

  for (const Spectrum orig : inputs) {
    Spectrum clamped = orig;
    bevel_smart_clamp_spectrum(&clamped, limit);

    const float orig_rg = orig.x / orig.y;
    const float orig_rb = orig.x / orig.z;
    const float orig_gb = orig.y / orig.z;

    const float clamped_rg = clamped.x / clamped.y;
    const float clamped_rb = clamped.x / clamped.z;
    const float clamped_gb = clamped.y / clamped.z;

    EXPECT_NEAR(clamped_rg, orig_rg, 1e-5f * orig_rg);
    EXPECT_NEAR(clamped_rb, orig_rb, 1e-5f * orig_rb);
    EXPECT_NEAR(clamped_gb, orig_gb, 1e-5f * orig_gb);
    EXPECT_LT(reduce_add(fabs(clamped)), limit);
  }
}

TEST(BevelSmartClamp, SpecularChainEffectiveLimit)
{
  const float clamp_indirect = 6.0f;

  /* Direct hits (`bounce == 0` or `bounce == -1` from primary emission/background) use direct. */
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(0, 0, 0U, 15.0f, clamp_indirect), 15.0f);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(-1, 0, 0U, FLT_MAX, clamp_indirect), FLT_MAX);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(0, 1, PATH_RAY_DIFFUSE_ANCESTOR, 12.0f, clamp_indirect),
      12.0f);

  /* Pure specular chain (`bounce = 1..3`, `diffuse_bounce == 0`, no diffuse/volume flags). */
  for (int bounce = 1; bounce <= 3; ++bounce) {
    /* Direct clamp disabled (`FLT_MAX`): relaxed to `4 * clamp_indirect`. */
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(bounce, 0, 0U, FLT_MAX, clamp_indirect),
        4.0f * clamp_indirect);
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(
            bounce, 0, PATH_RAY_REFLECT | PATH_RAY_SINGULAR | PATH_RAY_SURFACE_PASS, 0.0f, clamp_indirect),
        4.0f * clamp_indirect);

    /* Finite direct clamp tighter than `4 * indirect`: capped at `clamp_direct`. */
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(bounce, 0, 0U, 15.0f, clamp_indirect), 15.0f);

    /* Finite direct clamp looser than `4 * indirect`: capped at `4 * clamp_indirect`. */
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(bounce, 0, 0U, 60.0f, clamp_indirect),
        4.0f * clamp_indirect);

    /* Unusual case `clamp_direct < clamp_indirect`: never tighter than `clamp_indirect`. */
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(bounce, 0, 0U, 3.0f, clamp_indirect), clamp_indirect);

    /* Disabled indirect clamp stays disabled (`FLT_MAX`). */
    EXPECT_FLOAT_EQ(
        bevel_smart_clamp_effective_limit(bounce, 0, 0U, FLT_MAX, FLT_MAX), FLT_MAX);
  }

  /* Non-pure-specular chains always use `clamp_indirect`. */
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(1, 1, 0U, FLT_MAX, clamp_indirect), clamp_indirect);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(2, 2, PATH_RAY_SURFACE_PASS, FLT_MAX, clamp_indirect),
      clamp_indirect);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(1, 0, PATH_RAY_DIFFUSE_ANCESTOR, FLT_MAX, clamp_indirect),
      clamp_indirect);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(2, 0, PATH_RAY_VOLUME_PASS, FLT_MAX, clamp_indirect),
      clamp_indirect);
  EXPECT_FLOAT_EQ(
      bevel_smart_clamp_effective_limit(
          3, 1, PATH_RAY_DIFFUSE_ANCESTOR | PATH_RAY_VOLUME_PASS, 60.0f, clamp_indirect),
      clamp_indirect);
}

TEST(BevelSmartClamp, DisabledClampIsExactNoOp)
{
  const Spectrum orig = make_float3(1.25e6f, 3.5e5f, 9.75e4f);
  const float disabled_limits[] = {
      FLT_MAX, 0.0f, -5.0f, std::numeric_limits<float>::quiet_NaN()};

  for (const float lim : disabled_limits) {
    Spectrum L = orig;
    bevel_smart_clamp_spectrum(&L, lim);
    EXPECT_EQ(std::memcmp(&orig, &L, sizeof(Spectrum)), 0);
  }
}

TEST(BevelSmartClamp, ColdHelperRespectsKernelGlobalsAndSanitizesNonFinite)
{
  /* Indirect limit = 6.0 (UI 2.0 * 3), direct disabled (FLT_MAX). */
  SmartClampKernelFixture fix(FLT_MAX, 6.0f);

  /* Pure specular chain (bounce=1, diffuse_bounce=0, surface pass): relaxed limit = 24.0,
   * knee = 18.0 -> sum = 15.0 passes untouched! */
  const Spectrum spec_in = make_float3(9.0f, 4.0f, 2.0f);
  Spectrum spec_out = spec_in;
  bevel_smart_clamp_light_cold(fix.kg(), &spec_out, 1, 0, PATH_RAY_SURFACE_PASS);
  EXPECT_EQ(std::memcmp(&spec_in, &spec_out, sizeof(Spectrum)), 0);

  /* Same input on a diffuse indirect bounce (diffuse_bounce=1, PATH_RAY_DIFFUSE_ANCESTOR):
   * limit = 6.0 -> smoothly compressed below 6.0 while preserving hue. */
  Spectrum diff_out = spec_in;
  bevel_smart_clamp_light_cold(fix.kg(), &diff_out, 1, 1, PATH_RAY_DIFFUSE_ANCESTOR);
  EXPECT_LT(reduce_add(fabs(diff_out)), 6.0f);
  EXPECT_GT(reduce_add(fabs(diff_out)), 4.5f);
  EXPECT_NEAR(diff_out.x / diff_out.y, spec_in.x / spec_in.y, 1e-5f);

  /* Primary direct hit (`bounce = -1`): clamp_direct == FLT_MAX -> untouched. */
  const Spectrum direct_in = make_float3(1e5f, 2e4f, 3e3f);
  Spectrum direct_out = direct_in;
  bevel_smart_clamp_light_cold(fix.kg(), &direct_out, -1, 0, 0U);
  EXPECT_EQ(std::memcmp(&direct_in, &direct_out, sizeof(Spectrum)), 0);

  /* Non-finite components are sanitized via `ensure_finite`. */
  Spectrum nan_in = make_float3(std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  1.0f);
  bevel_smart_clamp_light_cold(fix.kg(), &nan_in, 1, 1, PATH_RAY_DIFFUSE_ANCESTOR);
  EXPECT_TRUE(isfinite_safe(nan_in));
  EXPECT_FLOAT_EQ(nan_in.x, 0.0f);
  EXPECT_FLOAT_EQ(nan_in.y, 0.0f);
  EXPECT_FLOAT_EQ(nan_in.z, 1.0f);
}

CCL_NAMESPACE_END
