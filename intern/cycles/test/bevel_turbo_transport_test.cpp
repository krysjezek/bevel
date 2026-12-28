/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-TURBO-TRANSPORT & BV-FAST-VOLUME-INDIRECT -- Mathematical & policy invariants:
 * 1. Unbiased Monte Carlo expectation of throughput-weighted stochastic shadow RR across varying
 *    throughput, bounce depth, and cutoffs (100,000 samples -> < 0.5% mean error) and strict
 *    firefly bound (`max_component(contrib * inv_weight) <= cutoff`).
 * 2. Bounce-1+ unbiased Russian Roulette gating (bounce 0 untouched, bounce 1+ active when
 *    `min_bounce <= 1`, user `min_bounce > 1` respected, `PATH_RAY_TRANSPARENT` untouched).
 * 3. Glass TIR exit RR trigger conditions (`SR_BACKFACING && transmission >= 1 && glossy >= 2 &&
 *    max_throughput < 0.08`) and unbiasedness.
 * 4. Dual-engine volume indirect helpers: ray-marching step-size escalation (primary 1.0x,
 *    shadow 2.0x, indirect 2x/4x/6x/8x, homogeneous `FLT_MAX` preserved), fast N=1 transmittance
 *    step counts, and unbiased early volume shadow / indirect RR probabilities. */

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "util/math.h"
#include "util/types.h"

#include "kernel/device/cpu/compat.h"
#include "kernel/integrator/bevel_turbo_transport.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Deterministic 64-bit SplitMix64 PRNG returning uniform floats in [0, 1). */
struct TestRng {
  uint64_t state;

  explicit TestRng(const uint64_t seed) : state(seed) {}

  uint32_t next_u32()
  {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uint32_t((z ^ (z >> 31)) & 0xFFFFFFFFULL);
  }

  float next_float()
  {
    /* 24-bit mantissa in [0, 1). */
    return float(next_u32() >> 8) * (1.0f / 16777216.0f);
  }
};

}  // namespace

/* --- 1. Unbiased Throughput-Weighted Shadow RR --------------------------------------------- */

TEST(BevelTurboTransport, FeatureBitInvariants)
{
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT, 1ULL << 60ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT, 1ULL << 61ULL);
}

TEST(BevelTurboTransport, ShadowRRUnbiasedMonteCarloAndZeroFireflyBound)
{
  /* 100,000 stratified Monte Carlo trials across varying throughputs, bounces, and cutoffs.
   * Stratified Latin-style sampling in [0, 1) eliminates random walk jitter while exercising the
   * exact `bevel_turbo_shadow_rr_decide` estimator across the full [0, 1) interval. */
  constexpr int kSamples = 100000;

  struct Case {
    Spectrum contrib;
    uint bounce;
    float base_inv_thresh;
  };

  const Case cases[] = {
      /* Primary bounce (cutoff = 0.005, inv_thresh = 200): contrib below cutoff (p = 0.5). */
      {make_float3(0.0025f, 0.0010f, 0.0005f), 0u, 200.0f},
      /* Primary bounce, very weak contrib (p = 0.04). */
      {make_float3(0.0002f, 0.0001f, 0.00005f), 0u, 200.0f},
      /* Indirect bounce 1 (cutoff = 0.02, inv_thresh = 50): contrib = 0.005 -> p = 0.25. */
      {make_float3(0.005f, 0.003f, 0.001f), 1u, 200.0f},
      /* Indirect bounce 3, very weak contrib (cutoff = 0.02, p = 0.05). */
      {make_float3(0.0004f, 0.0010f, 0.0002f), 3u, 200.0f},
      /* Indirect bounce 2, colored grazing hit (cutoff = 0.04 with base_inv_thresh = 100). */
      {make_float3(0.002f, 0.008f, 0.004f), 2u, 100.0f},
      /* Above cutoff: never culled, exact weight = 1.0. */
      {make_float3(0.25f, 0.10f, 0.05f), 1u, 200.0f},
  };

  TestRng rng(0xB3F20001ULL);

  for (const Case &tc : cases) {
    const float eff_inv_thresh = bevel_turbo_shadow_rr_inv_threshold(tc.bounce,
                                                                     tc.base_inv_thresh);
    const float cutoff = 1.0f / eff_inv_thresh;
    const float expected_p = bevel_turbo_shadow_rr_probability(
        tc.contrib, tc.bounce, tc.base_inv_thresh);

    double sum_r = 0.0;
    double sum_g = 0.0;
    double sum_b = 0.0;
    int survived = 0;
    float max_surviving_component = 0.0f;

    for (int i = 0; i < kSamples; i++) {
      /* Stratified jittered sample in [i/N, (i+1)/N) for unbiased MC verification. */
      const float xi = (float(i) + rng.next_float()) / float(kSamples);
      float inv_weight = 0.0f;
      const bool terminated = bevel_turbo_shadow_rr_decide(
          tc.contrib, tc.bounce, tc.base_inv_thresh, xi, &inv_weight);

      if (!terminated) {
        survived++;
        const Spectrum weighted = tc.contrib * inv_weight;
        sum_r += double(weighted.x);
        sum_g += double(weighted.y);
        sum_b += double(weighted.z);

        const float max_c = reduce_max(fabs(weighted));
        max_surviving_component = max(max_surviving_component, max_c);

        if (expected_p < 1.0f) {
          /* Firefly-free invariant: surviving weighted contribution equals cutoff (never spikes).
           */
          EXPECT_NEAR(max_c, cutoff, cutoff * 1e-4f);
          EXPECT_NEAR(inv_weight, 1.0f / expected_p, (1.0f / expected_p) * 1e-4f);
        }
        else {
          EXPECT_FLOAT_EQ(inv_weight, 1.0f);
        }
      }
      else {
        EXPECT_FLOAT_EQ(inv_weight, 0.0f);
      }
    }

    const double mean_r = sum_r / double(kSamples);
    const double mean_g = sum_g / double(kSamples);
    const double mean_b = sum_b / double(kSamples);

    EXPECT_NEAR(mean_r, double(tc.contrib.x), double(tc.contrib.x) * 0.005);
    EXPECT_NEAR(mean_g, double(tc.contrib.y), double(tc.contrib.y) * 0.005);
    EXPECT_NEAR(mean_b, double(tc.contrib.z), double(tc.contrib.z) * 0.005);

    const double empirical_p = double(survived) / double(kSamples);
    EXPECT_NEAR(empirical_p, double(expected_p), 0.005);

    if (expected_p < 1.0f) {
      EXPECT_LE(max_surviving_component, cutoff * (1.0f + 1e-4f));
    }
  }
}

TEST(BevelTurboTransport, ShadowRREdgeCases)
{
  /* Disabled when base_inv_threshold <= 0: always survives with weight 1.0. */
  float inv_w = 0.0f;
  EXPECT_FALSE(bevel_turbo_shadow_rr_decide(
      make_float3(1e-6f, 1e-6f, 1e-6f), 1u, 0.0f, 0.99f, &inv_w));
  EXPECT_FLOAT_EQ(inv_w, 1.0f);

  /* Zero contribution: immediately terminated without divide-by-zero. */
  EXPECT_TRUE(bevel_turbo_shadow_rr_decide(zero_spectrum(), 0u, 200.0f, 0.0f, &inv_w));
  EXPECT_FLOAT_EQ(inv_w, 0.0f);

  /* Polarity check: bounce 0 has 4x higher inv_thresh (4x lower cutoff) than bounce >= 1. */
  EXPECT_FLOAT_EQ(bevel_turbo_shadow_rr_inv_threshold(0u, 200.0f), 200.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_shadow_rr_inv_threshold(1u, 200.0f), 50.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_shadow_rr_inv_threshold(5u, 200.0f), 50.0f);

  const Spectrum probe = make_float3(0.0025f, 0.0f, 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_shadow_rr_probability(probe, 0u, 200.0f), 0.5f);
  EXPECT_FLOAT_EQ(bevel_turbo_shadow_rr_probability(probe, 1u, 200.0f), 0.125f);
}

/* --- 2. Bounce-1+ Unbiased RR Gating ------------------------------------------------------- */

TEST(BevelTurboTransport, Bounce1RRThresholdLogic)
{
  /* Bounce 0 must NEVER be touched (returns < 0 to defer to stock, which returns 1.0). */
  EXPECT_LT(bevel_turbo_rr_probability(0, 1, 0u, 0.05f), 0.0f);
  EXPECT_LT(bevel_turbo_rr_probability(0, 0, 0u, 0.0f), 0.0f);

  /* Default UI min_bounce=0 -> kernel min_bounce=1: bounce 1+ active with p = min(tp, 0.95). */
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.05f), 0.05f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.50f), 0.50f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.99f), 0.95f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 2.50f), 0.95f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(3, 1, 0u, 0.20f), 0.20f);

  /* Explicit user min_bounce >= 1 -> kernel min_bounce > 1: respected (defers to stock). */
  EXPECT_LT(bevel_turbo_rr_probability(1, 2, 0u, 0.05f), 0.0f);
  EXPECT_LT(bevel_turbo_rr_probability(2, 3, 0u, 0.05f), 0.0f);

  /* PATH_RAY_TRANSPARENT must remain untouched (defers to stock transparent_min_bounce). */
  EXPECT_LT(bevel_turbo_rr_probability(1, 1, PATH_RAY_TRANSPARENT, 0.05f), 0.0f);
  EXPECT_LT(bevel_turbo_rr_probability(4, 1, PATH_RAY_TRANSPARENT, 0.01f), 0.0f);
}

TEST(BevelTurboTransport, Bounce1RRJensenClampGuard)
{
  /* Unclamped (FLT_MAX) and loose clamps (>= 20.0f) continue to run full Bounce-1+ RR. */
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.30f, FLT_MAX), 0.30f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(2, 1, 0u, 0.20f, FLT_MAX), 0.20f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.30f, 25.0f), 0.30f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.30f, 0.0f), 0.30f);

  /* Moderate tight clamp (e.g. splash / default 10.0f < 20.0f): skip bounce-1 RR, keep bounce-2+. */
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.30f, 10.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(2, 1, 0u, 0.20f, 10.0f), 0.20f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(3, 1, 0u, 0.20f, 10.0f), 0.20f);

  /* Tight clamp (e.g. classroom 3.0f < 6.0f): skip bounce-1 RR, floor bounce-2 at 0.5f, full 3+. */
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.35f, 3.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(1, 1, 0u, 0.0f, 3.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(2, 1, 0u, 0.20f, 3.0f), 0.50f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(2, 1, 0u, 0.70f, 3.0f), 0.70f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(2, 1, 0u, 0.99f, 3.0f), 0.95f);
  EXPECT_FLOAT_EQ(bevel_turbo_rr_probability(3, 1, 0u, 0.20f, 3.0f), 0.20f);

  /* Monte Carlo verification of Jensen-clamped mean preservation (< 0.5% error) under clamp=3.0f:
   * - Bounce 1: bright indirect skylight X = tp * L = 0.35 * 7.0 = 2.45 (< clamp 3.0). Without
   *   the guard (p = 0.35), boosted survival X / p = 7.0 clamps to 3.0 -> mean 1.05 (-57% bias!).
   *   With the guard (p = 1.0), clamped mean matches exact stock mean 2.45 within < 0.5%.
   * - Bounce 2: X = 0.30 * 2.4 = 0.72 (< clamp 3.0); gentler floor p = 0.5 -> boosted 1.44 < 3.0
   *   preserves exact clamped mean within < 0.5%. */
  constexpr int kSamples = 100000;
  constexpr float kClamp = 3.0f;
  TestRng rng(0xB3F20003ULL);

  const float b1_tp = 0.35f;
  const float b1_contrib = b1_tp * 7.0f;
  const float b1_p = bevel_turbo_rr_probability(1, 1, 0u, b1_tp, kClamp);
  ASSERT_FLOAT_EQ(b1_p, 1.0f);
  double b1_sum = 0.0;
  for (int i = 0; i < kSamples; i++) {
    const float xi = (float(i) + rng.next_float()) / float(kSamples);
    if (xi < b1_p) {
      b1_sum += double(min(b1_contrib / b1_p, kClamp));
    }
  }
  const double b1_ref = double(min(b1_contrib, kClamp));
  EXPECT_NEAR(b1_sum / double(kSamples), b1_ref, b1_ref * 0.005);

  const float b2_tp = 0.30f;
  const float b2_contrib = b2_tp * 2.4f;
  const float b2_p = bevel_turbo_rr_probability(2, 1, 0u, b2_tp, kClamp);
  ASSERT_FLOAT_EQ(b2_p, 0.50f);
  double b2_sum = 0.0;
  for (int i = 0; i < kSamples; i++) {
    const float xi = (float(i) + rng.next_float()) / float(kSamples);
    if (xi < b2_p) {
      b2_sum += double(min(b2_contrib / b2_p, kClamp));
    }
  }
  const double b2_ref = double(min(b2_contrib, kClamp));
  EXPECT_NEAR(b2_sum / double(kSamples), b2_ref, b2_ref * 0.005);
}

/* --- 3. Glass TIR Exit RR ------------------------------------------------------------------ */

TEST(BevelTurboTransport, GlassTIRTriggerConditionsAndUnbiasedness)
{
  /* Front-facing: untouched. */
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(false, 2, 3, 0.02f), 1.0f);

  /* Insufficient transmission or glossy bounces: untouched. */
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 0, 3, 0.02f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 0, 0.02f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 1, 0.02f), 1.0f);

  /* Throughput >= 0.08: untouched. */
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 2, 0.08f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 2, 4, 0.25f), 1.0f);

  /* Triggered when backfacing && transmission >= 1 && glossy >= 2 && max_tp < 0.08. */
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 2, 0.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 2, 0.005f), 0.05f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 1, 2, 0.04f), 0.16f);
  EXPECT_FLOAT_EQ(bevel_turbo_glass_tir_rr_probability(true, 2, 5, 0.075f), 0.30f);

  /* Verify 0% mean bias over 100,000 stratified trials. */
  constexpr int kSamples = 100000;
  const float tp = 0.03f;
  const float p = bevel_turbo_glass_tir_rr_probability(true, 1, 2, tp);
  ASSERT_FLOAT_EQ(p, 0.12f);

  TestRng rng(0xB3F20002ULL);
  double accum = 0.0;
  for (int i = 0; i < kSamples; i++) {
    const float xi = (float(i) + rng.next_float()) / float(kSamples);
    if (xi < p) {
      accum += double(tp / p);
    }
  }
  EXPECT_NEAR(accum / double(kSamples), double(tp), double(tp) * 0.005);
}

/* --- 4. Dual-Engine Fast Volume Indirect --------------------------------------------------- */

TEST(BevelTurboTransport, VolumeIndirectStepEscalation)
{
  /* Primary volume rays (bounce == 0, !shadow): 1.0x (100% sharp). */
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 0), 1.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(0.1f, false, 0), 0.1f);

  /* Shadow rays: 2.0x regardless of bounce. */
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(true, 0), 2.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(true, 3), 2.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(0.1f, true, 0), 0.2f);

  /* Indirect volume rays (bounce >= 1): 2.0 * min(bounce, 4) -> 2x, 4x, 6x, 8x, capped at 8x. */
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 1), 2.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 2), 4.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 3), 6.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 4), 8.0f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_step_scale(false, 7), 8.0f);

  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(0.05f, false, 1), 0.10f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(0.05f, false, 2), 0.20f);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(0.05f, false, 4), 0.40f);

  /* Homogeneous FLT_MAX sentinel must be preserved untouched. */
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(FLT_MAX, true, 0), FLT_MAX);
  EXPECT_FLOAT_EQ(bevel_volume_ray_marching_escalate_step(FLT_MAX, false, 3), FLT_MAX);
}

TEST(BevelTurboTransport, VolumeNullScatteringFastHelpers)
{
  /* Fast N=1 transmittance step count: 0.5x optical depth, clamped to [1, max_steps]. */
  EXPECT_EQ(bevel_volume_fast_transmittance_steps(0.0f, 10.0f, 64), 1);
  EXPECT_EQ(bevel_volume_fast_transmittance_steps(2.0f, 5.0f, 64), 5);
  EXPECT_EQ(bevel_volume_fast_transmittance_steps(100.0f, 10.0f, 64), 64);
  EXPECT_EQ(bevel_volume_fast_transmittance_steps(10.0f, 10.0f, 1), 1);

  /* Shadow early RR threshold (< 0.02). */
  EXPECT_FLOAT_EQ(bevel_volume_shadow_rr_probability(0.05f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_volume_shadow_rr_probability(0.02f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_volume_shadow_rr_probability(0.01f), 0.25f);
  EXPECT_FLOAT_EQ(bevel_volume_shadow_rr_probability(0.001f), 0.05f);
  EXPECT_FLOAT_EQ(bevel_volume_shadow_rr_probability(0.0f), 0.0f);

  /* Indirect volume step budget (64 at bounce 1, 32 at bounce >= 2). */
  EXPECT_EQ(bevel_volume_indirect_max_steps(0), 64);
  EXPECT_EQ(bevel_volume_indirect_max_steps(1), 64);
  EXPECT_EQ(bevel_volume_indirect_max_steps(2), 32);
  EXPECT_EQ(bevel_volume_indirect_max_steps(5), 32);

  /* Indirect volume early RR thresholds (0.02 at bounce 1, 0.10 at bounce >= 2). */
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_threshold(1), 0.02f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_threshold(2), 0.10f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_threshold(4), 0.10f);

  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.03f, 1), 1.0f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.01f, 1), 0.5f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.10f, 2), 1.0f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.05f, 2), 0.5f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.03f, 2), 0.3f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.01f, 2), 0.1f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.001f, 2), 0.05f);
  EXPECT_FLOAT_EQ(bevel_volume_indirect_rr_probability(0.0f, 2), 0.0f);

  /* 100,000-sample stratified Monte Carlo unbiasedness check for bounce 1 & bounce >= 2 vol RR:
   * E[1_{xi < p} * tp / p] == tp (< 0.5% error). */
  constexpr int kSamples = 100000;
  struct VolRrCase {
    int bounce;
    float tp;
  };
  const VolRrCase vol_cases[] = {
      {1, 0.006f},
      {1, 0.015f},
      {2, 0.012f},
      {2, 0.040f},
      {3, 0.080f},
  };
  TestRng rng(0xB3F10A4CULL);
  for (const VolRrCase &tc : vol_cases) {
    const float p = bevel_volume_indirect_rr_probability(tc.tp, tc.bounce);
    ASSERT_GT(p, 0.0f);
    ASSERT_LE(p, 0.5f);
    double accum = 0.0;
    for (int i = 0; i < kSamples; i++) {
      const float xi = (float(i) + rng.next_float()) / float(kSamples);
      if (xi < p) {
        accum += double(tc.tp / p);
      }
    }
    EXPECT_NEAR(accum / double(kSamples), double(tc.tp), double(tc.tp) * 0.005);
  }
}

/* --- 5. BV-SSS-RR: Unbiased Random-Walk Subsurface Russian Roulette ------------------------ */

TEST(BevelTurboTransport, SssRRThresholdsAndClampGuard)
{
  EXPECT_EQ(BEVEL_SSS_RR_START_BOUNCE, 16);
  EXPECT_EQ(BEVEL_PRNG_SUBSURFACE_RR, 15);
  EXPECT_LT(BEVEL_PRNG_SUBSURFACE_RR, PRNG_BOUNCE_NUM);

  /* Shallow bounces (< 16) must NEVER trigger SSS RR regardless of throughput/alpha/clamp. */
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(0, 0.01f, 0.20f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(8, 0.01f, 0.20f, 3.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(15, 0.01f, 0.20f), 1.0f);

  /* Deep bounces (>= 16), unclamped or loose clamp (>= 20): clamp(min(tp, alpha), 0.15, 0.90). */
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.05f, 0.80f), 0.15f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.80f, 0.05f), 0.15f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.40f, 0.85f), 0.40f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(20, 0.85f, 0.60f), 0.60f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(32, 0.98f, 0.99f), 0.90f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.25f, 0.80f, 20.0f), 0.25f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.25f, 0.80f, 0.0f), 0.25f);

  /* Tight indirect clamp (< 20.0f): floor raises from 0.15 to 0.50, ceiling remains 0.90. */
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.05f, 0.80f, 10.0f), 0.50f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.35f, 0.40f, 3.0f), 0.50f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.70f, 0.80f, 10.0f), 0.70f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.95f, 0.99f, 10.0f), 0.90f);
}

TEST(BevelTurboTransport, SssRRSafetyAndUnbiasedMonteCarlo)
{
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  /* Zero, negative, and NaN throughput safely terminate (return 0.0f). */
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.0f, 0.80f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, -0.5f, 0.80f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, qnan, 0.80f), 0.0f);

  /* Non-finite positive throughput or non-finite alpha safely clamp to 0.90f. */
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, inf, 0.80f), 0.90f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.50f, qnan), 0.90f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.50f, inf), 0.90f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.50f, -inf), 0.90f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.50f, -0.20f), 0.15f);
  EXPECT_FLOAT_EQ(bevel_turbo_sss_rr_probability(16, 0.50f, -0.20f, 10.0f), 0.50f);

  /* 100,000-sample Monte Carlo unbiasedness verification: E[1_{xi < p} / p] == 1.0 (|err| < 0.01).
   */
  constexpr int kSamples = 100000;
  struct SssCase {
    int bounce;
    float max_tp;
    float max_alpha;
    float clamp_indirect;
  };
  const SssCase cases[] = {
      {16, 0.10f, 0.80f, FLT_MAX},
      {20, 0.45f, 0.90f, FLT_MAX},
      {24, 0.95f, 0.98f, FLT_MAX},
      {18, 0.20f, 0.60f, 10.0f},
  };

  TestRng rng(0xB3F8A004ULL);
  for (const SssCase &tc : cases) {
    const float p = bevel_turbo_sss_rr_probability(
        tc.bounce, tc.max_tp, tc.max_alpha, tc.clamp_indirect);
    ASSERT_GT(p, 0.0f);
    ASSERT_LE(p, 0.90f);

    double sum = 0.0;
    for (int i = 0; i < kSamples; i++) {
      const float xi = rng.next_float();
      if (xi < p) {
        sum += double(1.0f / p);
      }
    }
    const double mean = sum / double(kSamples);
    EXPECT_NEAR(mean, 1.0, 0.01);
  }
}

CCL_NAMESPACE_END
