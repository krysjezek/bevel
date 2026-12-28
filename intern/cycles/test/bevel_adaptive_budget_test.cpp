/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B1-1 -- budget-aware automatic adaptive-sampling minimum. */

#include <gtest/gtest.h>

#include "scene/integrator.h"
#include "test/bevel_test_util.h"

CCL_NAMESPACE_BEGIN

namespace {

struct BudgetCase {
  bool flag = false;
  float threshold = 0.01f;
  int samples = 64;
  int min_samples = 0;
  bool use_subset = false;
  int subset_offset = 0;
  int subset_length = 0;
  bool use_denoise = false;
  bool bevel_perceptual_as = false;
};

AdaptiveSampling bevel_budget_eval(const BudgetCase &c, const bool bevel_enabled = true)
{
  Integrator integrator;
  integrator.set_use_denoise(c.use_denoise);
  integrator.set_use_adaptive_sampling(true);
  integrator.set_adaptive_threshold(c.threshold);
  integrator.set_adaptive_min_samples(c.min_samples);
  integrator.set_aa_samples(c.samples);
  integrator.set_use_sample_subset(c.use_subset);
  integrator.set_sample_subset_offset(c.subset_offset);
  integrator.set_sample_subset_length(c.subset_length);
  integrator.set_bevel_enabled(bevel_enabled);
  integrator.set_bevel_adaptive_budget(c.flag);
  integrator.set_bevel_perceptual_as(c.bevel_perceptual_as);
  return integrator.get_adaptive_sampling();
}

void expect_same(const AdaptiveSampling &a, const AdaptiveSampling &b)
{
  EXPECT_EQ(a.use, b.use);
  EXPECT_EQ(a.adaptive_step, b.adaptive_step);
  EXPECT_EQ(a.min_samples, b.min_samples);
  /* Bitwise identical: the threshold computation must not be touched. */
  EXPECT_EQ(a.threshold, b.threshold);
}

}  // namespace

TEST(bevel_adaptive_budget, socket_default_is_off)
{
  EXPECT_FALSE(bevel_socket_default<bool>(Integrator::get_node_type(), "bevel_adaptive_budget"));
  const Integrator integrator;
  EXPECT_FALSE(integrator.get_bevel_adaptive_budget());
}

TEST(bevel_adaptive_budget, flag_off_is_stock)
{
  BudgetCase c;
  c.flag = false;
  c.threshold = 0.01f;
  c.samples = 64;
  const AdaptiveSampling as = bevel_budget_eval(c);
  EXPECT_TRUE(as.use);
  EXPECT_EQ(as.min_samples, 64);
  EXPECT_EQ(as.adaptive_step, 16);
}

TEST(bevel_adaptive_budget, flag_on_in_window_lowers_minimum)
{
  BudgetCase c;
  c.flag = true;
  c.threshold = 0.01f;

  c.samples = 64;
  AdaptiveSampling as = bevel_budget_eval(c);
  EXPECT_EQ(as.min_samples, 16);
  EXPECT_EQ(as.adaptive_step, 16);

  c.samples = 128;
  as = bevel_budget_eval(c);
  EXPECT_EQ(as.min_samples, 16);
  EXPECT_EQ(as.adaptive_step, 16);
}

TEST(bevel_adaptive_budget, flag_on_outside_window_is_stock)
{
  for (const int samples : {32, 63, 129, 1024}) {
    BudgetCase on;
    on.flag = true;
    on.samples = samples;
    BudgetCase off = on;
    off.flag = false;
    const AdaptiveSampling as = bevel_budget_eval(on);
    EXPECT_EQ(as.min_samples, 64) << "samples " << samples;
    EXPECT_EQ(as.adaptive_step, 16) << "samples " << samples;
    expect_same(as, bevel_budget_eval(off));
  }
}

TEST(bevel_adaptive_budget, never_raises_minimum)
{
  /* Threshold 2.0 -> stock automatic minimum ceil(16 / 2^0.3) = 13 < 16: keep 13. */
  BudgetCase c;
  c.flag = true;
  c.threshold = 2.0f;
  c.samples = 64;
  BudgetCase off = c;
  off.flag = false;
  EXPECT_EQ(bevel_budget_eval(off).min_samples, 13);
  EXPECT_EQ(bevel_budget_eval(c).min_samples, 13);

  /* Threshold 0.5 -> stock automatic minimum 20, lowered to 16. */
  c.threshold = 0.5f;
  off.threshold = 0.5f;
  EXPECT_EQ(bevel_budget_eval(off).min_samples, 20);
  EXPECT_EQ(bevel_budget_eval(c).min_samples, 16);
}

TEST(bevel_adaptive_budget, user_min_samples_wins)
{
  BudgetCase c;
  c.flag = true;
  c.samples = 64;
  c.min_samples = 20;
  EXPECT_EQ(bevel_budget_eval(c).min_samples, 20);
}

TEST(bevel_adaptive_budget, subset_length_is_the_budget)
{
  BudgetCase c;
  c.flag = true;
  c.samples = 1024;
  c.use_subset = true;
  c.subset_offset = 0;
  c.subset_length = 64;
  const AdaptiveSampling as = bevel_budget_eval(c);
  EXPECT_EQ(as.min_samples, 16);
  EXPECT_EQ(as.adaptive_step, 16);

  /* Threshold handling stays stock. */
  BudgetCase off = c;
  off.flag = false;
  EXPECT_EQ(as.threshold, bevel_budget_eval(off).threshold);

  /* Subset of 32 out of 1024 is outside the window: stock. */
  c.subset_length = 32;
  off.subset_length = 32;
  expect_same(bevel_budget_eval(c), bevel_budget_eval(off));
}

TEST(bevel_adaptive_budget, only_threshold_unchanged_and_stock_mode_gates)
{
  BudgetCase c;
  c.flag = true;
  c.samples = 96;
  BudgetCase off = c;
  off.flag = false;
  EXPECT_EQ(bevel_budget_eval(c).threshold, bevel_budget_eval(off).threshold);

  /* Bevel disabled (Stock Cycles mode) must ignore the flag even if set. */
  expect_same(bevel_budget_eval(c, false), bevel_budget_eval(off, false));
  EXPECT_EQ(bevel_budget_eval(c, false).min_samples, bevel_budget_eval(off, true).min_samples);
}

TEST(bevel_adaptive_budget, denoised_perceptual_as_v3_lowers_min_samples_to_32spp)
{
  /* BV-PERCEPTUAL-AS-V3: for denoised perceptual AS with 128 < budget <= 512, automatic
   * min_samples lowers to 30 so first_filter_sample = (30 + 1) | 15 = 31 (exact 32 spp). */
  for (const int budget : {129, 256, 512}) {
    BudgetCase c;
    c.flag = true;
    c.threshold = 0.01f;
    c.samples = budget;
    c.use_denoise = true;
    c.bevel_perceptual_as = true;

    const AdaptiveSampling as = bevel_budget_eval(c);
    EXPECT_TRUE(as.use) << "budget " << budget;
    EXPECT_EQ(as.min_samples, 30) << "budget " << budget;
    EXPECT_EQ(as.adaptive_step, 16) << "budget " << budget;
    EXPECT_EQ((as.min_samples + 1) | (as.adaptive_step - 1), 31) << "budget " << budget;
    EXPECT_EQ(as.align_samples(0, budget), 32) << "budget " << budget;
    EXPECT_FALSE(as.need_filter(30)) << "budget " << budget;
    EXPECT_TRUE(as.need_filter(31)) << "budget " << budget;

    /* Threshold stays bitwise identical to Stock Cycles. */
    EXPECT_EQ(as.threshold, bevel_budget_eval(c, false).threshold) << "budget " << budget;
  }

  /* Existing [64, 128] window still yields min_samples == 16. */
  for (const int budget : {64, 128}) {
    BudgetCase c;
    c.flag = true;
    c.threshold = 0.01f;
    c.samples = budget;
    c.use_denoise = true;
    c.bevel_perceptual_as = true;
    EXPECT_EQ(bevel_budget_eval(c).min_samples, 16) << "budget " << budget;
  }

  /* Budgets > 512 (and < 64) stay at Stock min_samples. */
  for (const int budget : {32, 63, 513, 1024}) {
    BudgetCase c;
    c.flag = true;
    c.threshold = 0.01f;
    c.samples = budget;
    c.use_denoise = true;
    c.bevel_perceptual_as = true;
    const AdaptiveSampling as = bevel_budget_eval(c);
    const AdaptiveSampling stock = bevel_budget_eval(c, false);
    EXPECT_EQ(as.min_samples, 64) << "budget " << budget;
    expect_same(as, stock);
  }

  /* Never raises stock automatic minimum when stock minimum is already below 30. */
  {
    BudgetCase c;
    c.flag = true;
    c.threshold = 0.5f; /* Stock automatic minimum = ceil(16 / 0.5^0.3) = 20 < 30. */
    c.samples = 256;
    c.use_denoise = true;
    c.bevel_perceptual_as = true;
    EXPECT_EQ(bevel_budget_eval(c, false).min_samples, 20);
    EXPECT_EQ(bevel_budget_eval(c).min_samples, 20);
  }

  /* Sample subset length acts as the budget for the 128 < budget <= 512 window. */
  {
    BudgetCase c;
    c.flag = true;
    c.threshold = 0.01f;
    c.samples = 1024;
    c.use_subset = true;
    c.subset_offset = 0;
    c.subset_length = 256;
    c.use_denoise = true;
    c.bevel_perceptual_as = true;
    const AdaptiveSampling as = bevel_budget_eval(c);
    EXPECT_EQ(as.min_samples, 30);
    EXPECT_EQ(as.align_samples(0, 256), 32);

    c.subset_length = 513;
    expect_same(bevel_budget_eval(c), bevel_budget_eval(c, false));
  }
}

TEST(bevel_adaptive_budget, denoised_perceptual_as_v3_gating)
{
  BudgetCase base;
  base.flag = true;
  base.threshold = 0.01f;
  base.samples = 256;
  base.use_denoise = true;
  base.bevel_perceptual_as = true;
  ASSERT_EQ(bevel_budget_eval(base).min_samples, 30);

  const AdaptiveSampling stock = bevel_budget_eval(base, false);
  ASSERT_EQ(stock.min_samples, 64);

  /* Gated on use_denoise == true. */
  {
    BudgetCase c = base;
    c.use_denoise = false;
    expect_same(bevel_budget_eval(c), stock);
  }

  /* Gated on bevel_perceptual_as == true. */
  {
    BudgetCase c = base;
    c.bevel_perceptual_as = false;
    expect_same(bevel_budget_eval(c), stock);
  }

  /* Gated on bevel_adaptive_budget == true. */
  {
    BudgetCase c = base;
    c.flag = false;
    expect_same(bevel_budget_eval(c), stock);
  }

  /* Gated on bevel_enabled == true (Stock Cycles mode untouched). */
  {
    expect_same(bevel_budget_eval(base, false), stock);
  }

  /* Explicit user adaptive_min_samples > 0 always wins. */
  {
    BudgetCase c = base;
    c.min_samples = 48;
    EXPECT_EQ(bevel_budget_eval(c).min_samples, 48);

    c.min_samples = 16;
    EXPECT_EQ(bevel_budget_eval(c).min_samples, 16);
  }
}

/* BEVEL: P15-A begin */
TEST(bevel_adaptive_budget, p15a_integrator_upscale_adaptive_sampling)
{
  auto eval_upscale = [](const bool bevel_enabled,
                         const bool use_denoise,
                         const DenoiserType denoiser_type,
                         const float upscale_factor,
                         const bool use_as = true,
                         const bool adaptive_budget = true,
                         const bool perceptual_as = true,
                         const int samples = 256) {
    Integrator integrator;
    integrator.set_bevel_enabled(bevel_enabled);
    integrator.set_use_denoise(use_denoise);
    integrator.set_denoiser_type(denoiser_type);
    integrator.set_denoiser_upscale_factor(upscale_factor);
    integrator.set_use_adaptive_sampling(use_as);
    integrator.set_adaptive_threshold(0.01f);
    integrator.set_adaptive_min_samples(0);
    integrator.set_aa_samples(samples);
    integrator.set_bevel_adaptive_budget(adaptive_budget);
    integrator.set_bevel_perceptual_as(perceptual_as);
    return integrator.get_adaptive_sampling();
  };

  /* Stock mode (!bevel_enabled): any upscale_factor != 1.0f or DLSS disables AS. */
  EXPECT_FALSE(eval_upscale(false, true, DENOISER_OPENIMAGEDENOISE, 1.5f).use);
  EXPECT_FALSE(eval_upscale(false, true, DENOISER_OPENIMAGEDENOISE, 2.0f).use);
  EXPECT_FALSE(eval_upscale(false, true, DENOISER_OPTIX, 2.0f).use);
  EXPECT_FALSE(eval_upscale(false, true, DENOISER_DLSS, 1.0f).use);
  EXPECT_TRUE(eval_upscale(false, true, DENOISER_OPENIMAGEDENOISE, 1.0f).use);
  EXPECT_TRUE(eval_upscale(false, true, DENOISER_OPTIX, 1.0f).use);

  /* Bevel mode: OIDN Smart Upscale (1.5x / 2.0x) and OptiX 2x keep AS enabled and compose with
   * Bevel denoised perceptual AS budget rules. */
  {
    const AdaptiveSampling base_1x = eval_upscale(true, true, DENOISER_OPENIMAGEDENOISE, 1.0f);
    const AdaptiveSampling oidn_15x = eval_upscale(true, true, DENOISER_OPENIMAGEDENOISE, 1.5f);
    const AdaptiveSampling oidn_20x = eval_upscale(true, true, DENOISER_OPENIMAGEDENOISE, 2.0f);
    const AdaptiveSampling optix_20x = eval_upscale(true, true, DENOISER_OPTIX, 2.0f);

    EXPECT_TRUE(oidn_15x.use);
    EXPECT_TRUE(oidn_20x.use);
    EXPECT_TRUE(optix_20x.use);

    EXPECT_EQ(oidn_15x.min_samples, 30);
    EXPECT_EQ(oidn_20x.min_samples, 30);
    EXPECT_EQ(optix_20x.min_samples, 30);

    /* Base threshold returned by Integrator stays identical (RenderScheduler applies the
     * resolution-aware 1/sqrt(effective_upscale_factor) guard after dimension/tile validation). */
    expect_same(oidn_15x, base_1x);
    expect_same(oidn_20x, base_1x);
    expect_same(optix_20x, base_1x);
  }

  /* Bevel mode: 1-spp temporal viewport upscalers (DLSS, MetalFX) and unsupported upscalers still
   * disable AS. */
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_DLSS, 1.0f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_DLSS, 2.0f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_METALFX, 1.0f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_METALFX, 1.5f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_METALFX, 2.0f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_NONE, 1.5f).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_NONE, 2.0f).use);

  /* User disabling adaptive sampling is always respected even with Smart Upscale active. */
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_OPENIMAGEDENOISE, 1.5f, /*use_as=*/false).use);
  EXPECT_FALSE(eval_upscale(true, true, DENOISER_OPTIX, 2.0f, /*use_as=*/false).use);
}
/* BEVEL: P15-A end */

CCL_NAMESPACE_END
