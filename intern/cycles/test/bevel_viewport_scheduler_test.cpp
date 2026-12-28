/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-VP-1 -- Interactive viewport quick wins in RenderScheduler and Integrator. */

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "integrator/adaptive_sampling.h"
#include "integrator/denoiser.h"
#include "integrator/render_scheduler.h"

#include "scene/integrator.h"

#include "session/buffers.h"
#include "session/session.h"
#include "session/tile.h"

#include "util/time.h"

CCL_NAMESPACE_BEGIN

namespace {

BufferParams make_viewport_buffer_params(const int width = 1920, const int height = 1080)
{
  BufferParams params;
  params.width = width;
  params.height = height;
  params.window_width = width;
  params.window_height = height;
  params.full_width = width;
  params.full_height = height;
  return params;
}

class InspectableRenderScheduler : public RenderScheduler {
 public:
  using RenderScheduler::RenderScheduler;

  double nav_update_interval() const
  {
    return guess_viewport_navigation_update_interval_in_seconds();
  }

  int start_resolution_divider() const
  {
    return start_resolution_divider_;
  }
};

struct ViewportFixture {
  TileManager tile_manager;
  SessionParams session_params;
  BufferParams buffer_params;

  explicit ViewportFixture(const bool use_resolution_divider = false,
                           const int width = 1920,
                           const int height = 1080,
                           const int pixel_size = 1)
      : buffer_params(make_viewport_buffer_params(width, height))
  {
    session_params.background = false;
    session_params.headless = false;
    session_params.use_resolution_divider = use_resolution_divider;
    session_params.pixel_size = pixel_size;
    tile_manager.reset_scheduling(buffer_params,
                                  make_int2(buffer_params.width, buffer_params.height));
    tile_manager.next();
  }
};

/* Helper: run one navigation + full-res Sample-0 cycle reporting a given full-res frame time,
 * then reset() to trigger update_start_resolution_divider() and return the resulting nav divider.
 */
int measure_and_reset_divider(InspectableRenderScheduler &scheduler,
                              const BufferParams &buffer_params,
                              const double full_res_path_trace_time,
                              const double full_res_denoise_time = 0.0)
{
  RenderWork w = scheduler.get_render_work();
  if (w.resolution_divider > 1.0f) {
    /* Navigation work -> advance to full-res Sample 0. */
    scheduler.report_path_trace_time(
        w, full_res_path_trace_time / (w.resolution_divider * w.resolution_divider), false);
    w = scheduler.get_render_work();
  }
  EXPECT_EQ(w.resolution_divider, 1.0f);
  scheduler.report_work_begin(w);
  scheduler.report_path_trace_time(
      w, full_res_path_trace_time * w.path_trace.num_samples, false);
  if (full_res_denoise_time > 0.0) {
    scheduler.report_denoise_time(w, full_res_denoise_time);
  }
  scheduler.reset(buffer_params);
  return scheduler.start_resolution_divider();
}

}  // namespace

TEST(bevel_viewport_scheduler, stock_default_is_disabled_and_matches_upstream)
{
  ViewportFixture fx(/*use_resolution_divider=*/false);
  InspectableRenderScheduler scheduler(fx.tile_manager, fx.session_params);
  EXPECT_FALSE(scheduler.is_bevel_mode());

  /* Stock GPU OIDN stays throttled to 12 FPS (1/12 s). */
  DenoiseParams denoise;
  denoise.use = true;
  denoise.type = DENOISER_OPENIMAGEDENOISE;
  denoise.use_gpu = true;
  denoise.start_sample = 1;
  scheduler.set_denoiser_params(denoise);
  EXPECT_DOUBLE_EQ(scheduler.nav_update_interval(), 1.0 / 12.0);

  /* Stock OptiX also stays at 12 FPS. */
  denoise.type = DENOISER_OPTIX;
  scheduler.set_denoiser_params(denoise);
  EXPECT_DOUBLE_EQ(scheduler.nav_update_interval(), 1.0 / 12.0);

  /* Stock viewport ignores occupancy compensation even at 5% active paths. */
  denoise.use = false;
  scheduler.set_denoiser_params(denoise);
  scheduler.set_sample_params(128, false, 0, 128);
  scheduler.reset(fx.buffer_params);

  const RenderWork w0 = scheduler.get_render_work();
  EXPECT_EQ(w0.path_trace.num_samples, 1);
  scheduler.report_work_begin(w0);
  /* 25 ms/sample -> update interval 0.1s -> 4 samples per update. */
  scheduler.report_path_trace_time(w0, 0.025, false);
  scheduler.report_path_trace_occupancy(w0, 0.05f);

  const RenderWork w1 = scheduler.get_render_work();
  /* Without occupancy compensation: 0.1s / 0.025s = 4 samples. */
  EXPECT_EQ(w1.path_trace.num_samples, 4);
}

TEST(bevel_viewport_scheduler, bevel_unlocks_viewport_occupancy_compensation_with_time_cap)
{
  /* Fast samples + low occupancy under adaptive sampling -> Bevel boosts batch size above Stock.
   */
  {
    ViewportFixture fx_stock(/*use_resolution_divider=*/false);
    ViewportFixture fx_bevel(/*use_resolution_divider=*/false);
    RenderScheduler stock(fx_stock.tile_manager, fx_stock.session_params);
    RenderScheduler bevel(fx_bevel.tile_manager, fx_bevel.session_params);
    bevel.set_bevel_mode(true);

    AdaptiveSampling adaptive;
    adaptive.use = true;
    adaptive.min_samples = 14;
    adaptive.adaptive_step = 16;
    adaptive.threshold = 0.05f;

    stock.set_adaptive_sampling(adaptive);
    bevel.set_adaptive_sampling(adaptive);
    stock.set_sample_params(128, false, 0, 128);
    bevel.set_sample_params(128, false, 0, 128);
    stock.reset(fx_stock.buffer_params);
    bevel.reset(fx_bevel.buffer_params);

    /* Sample 0 (cold start = 1 sample in both). */
    const RenderWork s0 = stock.get_render_work();
    const RenderWork b0 = bevel.get_render_work();
    EXPECT_EQ(s0.path_trace.num_samples, 1);
    EXPECT_EQ(b0.path_trace.num_samples, 1);

    /* 25 ms/sample -> Stock schedules 4 samples (0.1 / 0.025 = 4).
     * Occupancy dropped to 10% (ratio = 7.0 -> wants 7 samples; predicted time 7*0.025/7 = 25 ms
     * <= 125 ms cap -> Bevel boosts above Stock 4!). */
    stock.report_work_begin(s0);
    bevel.report_work_begin(b0);
    stock.report_path_trace_time(s0, 0.025, false);
    bevel.report_path_trace_time(b0, 0.025, false);
    stock.report_path_trace_occupancy(s0, 0.10f);
    bevel.report_path_trace_occupancy(b0, 0.10f);

    const RenderWork s1 = stock.get_render_work();
    const RenderWork b1 = bevel.get_render_work();
    EXPECT_EQ(s1.path_trace.num_samples, 4);
    EXPECT_GT(b1.path_trace.num_samples, s1.path_trace.num_samples);
    /* Must still respect adaptive sampling alignment (never overshoot sample 15 filter point). */
    EXPECT_LE(b1.path_trace.start_sample + b1.path_trace.num_samples, 16);
  }

  /* Heavy samples + low occupancy even after >8 s of render time (when display update interval
   * reaches >= 1.0 s) -> the 125 ms viewport frame-time cap bounds the boost so UI responsiveness
   * never stutters. */
  {
    ViewportFixture fx(/*use_resolution_divider=*/false);
    RenderScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    bevel.set_sample_params(256, false, 0, 256);
    bevel.reset(fx.buffer_params);

    /* Accumulate >8 s wall time so guess_display_update_interval_in_seconds() reaches >= 1.0 s. */
    const RenderWork w0 = bevel.get_render_work();
    bevel.report_work_begin(w0);
    bevel.report_path_trace_time(w0, 9.0, false);
    const RenderWork w1 = bevel.get_render_work();
    /* Previous batch: 1 sample took 0.50 s at 10% occupancy (ratio 7.0 -> raw target 7 samples;
     * without the 125 ms cap, the 1.0 s display interval would allow all 7 samples, whereas the
     * 125 ms cap scales it down to lround(7 * 0.125 / 0.50) = 2). */
    bevel.report_path_trace_time(w1, 0.50, false);
    bevel.report_path_trace_occupancy(w1, 0.10f);

    const RenderWork w2 = bevel.get_render_work();
    EXPECT_LE(w2.path_trace.num_samples, 2);
  }

  /* Interactive denoiser (DLSS) must not trigger occupancy batching. */
  {
    ViewportFixture fx(/*use_resolution_divider=*/false);
    RenderScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    DenoiseParams dlss;
    dlss.use = true;
    dlss.type = DENOISER_DLSS;
    dlss.use_gpu = true;
    bevel.set_denoiser_params(dlss);
    bevel.set_sample_params(128, false, 0, 128);
    bevel.reset(fx.buffer_params);

    const RenderWork w0 = bevel.get_render_work();
    bevel.report_work_begin(w0);
    bevel.report_path_trace_time(w0, 0.05, false);
    bevel.report_path_trace_occupancy(w0, 0.05f);

    const RenderWork w1 = bevel.get_render_work();
    EXPECT_EQ(w1.path_trace.num_samples, 2);
  }
}

TEST(bevel_viewport_scheduler, gpu_denoiser_nav_target_raised_above_12fps)
{
  ViewportFixture fx(/*use_resolution_divider=*/true);
  InspectableRenderScheduler stock(fx.tile_manager, fx.session_params);
  InspectableRenderScheduler bevel(fx.tile_manager, fx.session_params);
  bevel.set_bevel_mode(true);

  /* GPU OIDN: Stock = 12 FPS, Bevel = 24 FPS. */
  DenoiseParams gpu_oidn;
  gpu_oidn.use = true;
  gpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
  gpu_oidn.use_gpu = true;
  gpu_oidn.start_sample = 1;
  stock.set_denoiser_params(gpu_oidn);
  bevel.set_denoiser_params(gpu_oidn);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);
  EXPECT_LT(bevel.nav_update_interval(), stock.nav_update_interval());

  /* Hardware OptiX denoiser: Stock = 12 FPS, Bevel = 24 FPS even if use_gpu flag is false. */
  DenoiseParams optix;
  optix.use = true;
  optix.type = DENOISER_OPTIX;
  optix.use_gpu = false;
  optix.start_sample = 1;
  stock.set_denoiser_params(optix);
  bevel.set_denoiser_params(optix);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);

  /* CPU OIDN: stays 12 FPS in both Stock and Bevel. */
  DenoiseParams cpu_oidn;
  cpu_oidn.use = true;
  cpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
  cpu_oidn.use_gpu = false;
  cpu_oidn.start_sample = 1;
  stock.set_denoiser_params(cpu_oidn);
  bevel.set_denoiser_params(cpu_oidn);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 12.0);

  /* Denoiser disabled: both use 30 FPS. */
  DenoiseParams off;
  off.use = false;
  stock.set_denoiser_params(off);
  bevel.set_denoiser_params(off);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 30.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 30.0);
}

TEST(bevel_viewport_scheduler, divider_hysteresis_prevents_boundary_oscillation)
{
  /* With GPU OIDN active in Bevel mode:
   *   desired = 1 / 24 = 0.0416667 s, target_time = desired * 1.4 = 0.0583333 s.
   *   Boundary between divider 1 and 2 is at actual_time = 0.0583333 s.
   *   +/-15% band: [0.0495833 s, 0.0670833 s].
   */
  ViewportFixture fx_bevel(/*use_resolution_divider=*/true);
  InspectableRenderScheduler bevel(fx_bevel.tile_manager, fx_bevel.session_params);
  bevel.set_bevel_mode(true);
  DenoiseParams gpu_oidn;
  gpu_oidn.use = true;
  gpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
  gpu_oidn.use_gpu = true;
  gpu_oidn.start_sample = 1;
  bevel.set_denoiser_params(gpu_oidn);
  bevel.set_sample_params(64, false, 0, 64);
  bevel.reset(fx_bevel.buffer_params);

  /* Initial unmeasured reset starts at default_start_resolution_divider (8). */
  EXPECT_EQ(bevel.start_resolution_divider(), 8);

  /* First real measurement (55 ms < 58.3 ms) jumps directly to divider 1 (no hysteresis on the
   * initial unmeasured guess). */
  EXPECT_EQ(measure_and_reset_divider(bevel, fx_bevel.buffer_params, 0.055), 1);

  /* Slight jitter above boundary (+6.3%, inside +15% band): holds divider 1 (no ping-pong!). */
  EXPECT_EQ(measure_and_reset_divider(bevel, fx_bevel.buffer_params, 0.062), 1);

  /* Genuine slowdown beyond +15% band (75 ms > 67.1 ms): steps UP to divider 2. */
  EXPECT_EQ(measure_and_reset_divider(bevel, fx_bevel.buffer_params, 0.075), 2);

  /* Slight jitter below boundary (-5.7%, inside -15% band): holds divider 2 (no ping-pong!). */
  EXPECT_EQ(measure_and_reset_divider(bevel, fx_bevel.buffer_params, 0.055), 2);

  /* Genuine speedup beyond -15% band (45 ms < 49.6 ms): steps DOWN to divider 1. */
  EXPECT_EQ(measure_and_reset_divider(bevel, fx_bevel.buffer_params, 0.045), 1);

  /* Contrast with Stock mode (12 FPS -> target_time = (1/12)*1.4 = 0.116667 s):
   * minor +/-5% jitter across 0.1167 s oscillates 1 -> 2 -> 1 without hysteresis. */
  ViewportFixture fx_stock(/*use_resolution_divider=*/true);
  InspectableRenderScheduler stock(fx_stock.tile_manager, fx_stock.session_params);
  stock.set_denoiser_params(gpu_oidn);
  stock.set_sample_params(64, false, 0, 64);
  stock.reset(fx_stock.buffer_params);

  EXPECT_EQ(measure_and_reset_divider(stock, fx_stock.buffer_params, 0.110), 1);
  EXPECT_EQ(measure_and_reset_divider(stock, fx_stock.buffer_params, 0.122), 2);
  EXPECT_EQ(measure_and_reset_divider(stock, fx_stock.buffer_params, 0.110), 1);
}

TEST(bevel_viewport_scheduler, early_oidn_pacing_throttles_spam_but_preserves_first_and_final)
{
  DenoiseParams oidn;
  oidn.use = true;
  oidn.type = DENOISER_OPENIMAGEDENOISE;
  oidn.use_gpu = true;
  oidn.start_sample = 1;

  /* Stock mode: rapid early samples (< 150 ms apart) denoise every single increment. */
  {
    ViewportFixture fx(/*use_resolution_divider=*/true);
    RenderScheduler stock(fx.tile_manager, fx.session_params);
    stock.set_denoiser_params(oidn);
    stock.set_sample_params(8, false, 0, 8);
    stock.reset(fx.buffer_params);

    const RenderWork nav = stock.get_render_work();
    EXPECT_GT(nav.resolution_divider, 1.0f);
    EXPECT_TRUE(nav.tile.denoise);

    const RenderWork s0 = stock.get_render_work();
    EXPECT_EQ(s0.resolution_divider, 1.0f);
    EXPECT_TRUE(s0.tile.denoise);
    stock.report_path_trace_time(s0, 0.005, false);

    const RenderWork s1 = stock.get_render_work();
    EXPECT_TRUE(s1.tile.denoise);
    EXPECT_TRUE(s1.display.update);
  }

  /* Bevel mode: navigation frame, first post-nav frame, >150 ms frame, and final sample all
   * denoise; back-to-back < 150 ms early increments are throttled. */
  {
    ViewportFixture fx(/*use_resolution_divider=*/true);
    RenderScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    bevel.set_denoiser_params(oidn);
    bevel.set_sample_params(16, false, 0, 16);
    bevel.reset(fx.buffer_params);

    /* Navigation frame always denoises. */
    const RenderWork nav = bevel.get_render_work();
    EXPECT_GT(nav.resolution_divider, 1.0f);
    EXPECT_TRUE(nav.tile.denoise);

    /* First post-navigation full-res frame always denoises even though nav denoised < 1 ms ago.
     */
    const RenderWork f0 = bevel.get_render_work();
    EXPECT_EQ(f0.resolution_divider, 1.0f);
    EXPECT_EQ(f0.path_trace.start_sample, 0);
    EXPECT_TRUE(f0.tile.denoise);
    EXPECT_TRUE(f0.display.update);
    bevel.report_work_begin(f0);
    bevel.report_path_trace_time(f0, 0.05, false);
    bevel.report_denoise_time(f0, 0.01);

    /* Immediate next work (< 150 ms later): throttled! */
    const RenderWork f1 = bevel.get_render_work();
    EXPECT_FALSE(f1.tile.denoise);
    EXPECT_FALSE(f1.display.update);
    bevel.report_path_trace_time(f1, 0.05 * f1.path_trace.num_samples, false);

    /* After > 150 ms elapses, denoising resumes. */
    time_sleep(0.16);
    const RenderWork f2 = bevel.get_render_work();
    EXPECT_TRUE(f2.tile.denoise);
    EXPECT_TRUE(f2.display.update);
    bevel.report_path_trace_time(f2, 0.05 * f2.path_trace.num_samples, false);
    bevel.report_denoise_time(f2, 0.01);

    /* Drive immediately (< 150 ms) to the final sample: final sample MUST always denoise. */
    RenderWork last;
    int guard = 0;
    while (guard++ < 64) {
      RenderWork w = bevel.get_render_work();
      if (!w) {
        break;
      }
      if (w.path_trace.num_samples > 0) {
        last = w;
        bevel.report_path_trace_time(w, 0.05 * w.path_trace.num_samples, false);
      }
    }
    EXPECT_EQ(bevel.get_total_rendered_samples(), 16);
    EXPECT_TRUE(last.tile.denoise);
    EXPECT_TRUE(last.display.update);
  }
}

TEST(bevel_viewport_scheduler, viewport_sample0_batching_is_time_bounded_to_50ms)
{
  ViewportFixture fx(/*use_resolution_divider=*/false);
  RenderScheduler bevel(fx.tile_manager, fx.session_params);
  bevel.set_bevel_mode(true);
  bevel.set_bevel_sample0_batch(true);
  bevel.set_sample_params(64, false, 0, 64);
  bevel.reset(fx.buffer_params);

  /* Cold start (no timing measured yet): MUST stay 1 sample. */
  const RenderWork cold = bevel.get_render_work();
  EXPECT_EQ(cold.path_trace.start_sample, 0);
  EXPECT_EQ(cold.path_trace.num_samples, 1);

  /* Report fast 10 ms/sample -> next reset's Sample 0 can batch 4 samples (40 ms <= 50 ms). */
  bevel.report_path_trace_time(cold, 0.010, false);
  bevel.reset(fx.buffer_params);
  const RenderWork fast = bevel.get_render_work();
  EXPECT_EQ(fast.path_trace.start_sample, 0);
  EXPECT_EQ(fast.path_trace.num_samples, 4);

  /* Report medium 20 ms/sample -> next reset's Sample 0 caps at 2 samples (40 ms <= 50 ms). */
  bevel.report_path_trace_time(fast, 0.020 * fast.path_trace.num_samples, false);
  bevel.reset(fx.buffer_params);
  const RenderWork medium = bevel.get_render_work();
  EXPECT_EQ(medium.path_trace.start_sample, 0);
  EXPECT_EQ(medium.path_trace.num_samples, 2);

  /* Report heavy 40 ms/sample -> 2 samples would be 80 ms > 50 ms, so stays at 1 sample. */
  bevel.report_path_trace_time(medium, 0.040 * medium.path_trace.num_samples, false);
  bevel.reset(fx.buffer_params);
  const RenderWork heavy = bevel.get_render_work();
  EXPECT_EQ(heavy.path_trace.start_sample, 0);
  EXPECT_EQ(heavy.path_trace.num_samples, 1);

  /* Stock mode (!bevel_mode) always keeps Sample 0 at 1 sample even with fast timing. */
  bevel.set_bevel_mode(false);
  bevel.report_path_trace_time(heavy, 0.005, false);
  bevel.reset(fx.buffer_params);
  const RenderWork stock_after_fast = bevel.get_render_work();
  EXPECT_EQ(stock_after_fast.path_trace.num_samples, 1);
}

TEST(bevel_viewport_scheduler, viewport_adaptive_budget_triggers_first_filter_at_16spp)
{
  auto compute_adaptive = [](const bool bevel_enabled,
                             const bool viewport_mode,
                             const bool adaptive_budget,
                             const int samples,
                             const float threshold,
                             const int user_min_samples = 0) {
    Integrator integrator;
    integrator.set_use_denoise(false);
    integrator.set_use_adaptive_sampling(true);
    integrator.set_adaptive_threshold(threshold);
    integrator.set_adaptive_min_samples(user_min_samples);
    integrator.set_aa_samples(samples);
    integrator.set_bevel_enabled(bevel_enabled);
    integrator.set_bevel_viewport_mode(viewport_mode);
    integrator.set_bevel_adaptive_budget(adaptive_budget);
    return integrator.get_adaptive_sampling();
  };

  /* Stock viewport at threshold 0.1 (min=32 -> first filter at 48 spp, sample index 47) and
   * threshold 0.01 (min=64 -> first filter at 80 spp, sample index 79). */
  const AdaptiveSampling stock_01 = compute_adaptive(false, true, true, 1024, 0.1f);
  EXPECT_EQ(stock_01.min_samples, 32);
  EXPECT_FALSE(stock_01.need_filter(15));
  EXPECT_TRUE(stock_01.need_filter(47));

  const AdaptiveSampling stock_001 = compute_adaptive(false, true, true, 1024, 0.01f);
  EXPECT_EQ(stock_001.min_samples, 64);
  EXPECT_FALSE(stock_001.need_filter(15));
  EXPECT_TRUE(stock_001.need_filter(79));

  /* Bevel viewport with budget >= 32 (or infinite 0 / MAX_SAMPLES): first filter runs at 16 spp
   * (0-based sample index 15). */
  for (const int samples : {0, 32, 64, 128, 1024, Integrator::MAX_SAMPLES}) {
    const AdaptiveSampling bv = compute_adaptive(true, true, true, samples, 0.01f);
    EXPECT_EQ(bv.min_samples, 14) << "samples=" << samples;
    EXPECT_FALSE(bv.need_filter(14)) << "samples=" << samples;
    EXPECT_TRUE(bv.need_filter(15)) << "samples=" << samples;
    EXPECT_EQ(bv.threshold, stock_001.threshold) << "samples=" << samples;
  }

  /* Safe clamp for low viewport sample caps (< 32 spp): keeps stock minimum. */
  for (const int low_cap : {1, 8, 16, 31}) {
    const AdaptiveSampling bv = compute_adaptive(true, true, true, low_cap, 0.01f);
    EXPECT_EQ(bv.min_samples, stock_001.min_samples) << "low_cap=" << low_cap;
  }

  /* Never raises stock minimum (threshold 2.0 -> stock min = 13 < 14). */
  EXPECT_EQ(compute_adaptive(true, true, true, 1024, 2.0f).min_samples, 13);

  /* User-specified adaptive_min_samples always wins. */
  EXPECT_EQ(compute_adaptive(true, true, true, 1024, 0.01f, 24).min_samples, 24);

  /* Final render (viewport_mode=false) keeps exact BV-B1-1 window [64, 128] -> 16, 1024 -> stock.
   */
  EXPECT_EQ(compute_adaptive(true, false, true, 64, 0.01f).min_samples, 16);
  EXPECT_EQ(compute_adaptive(true, false, true, 1024, 0.01f).min_samples, 64);
}

CCL_NAMESPACE_END
