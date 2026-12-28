/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-P1-3 -- Sample-0 batch occupancy fix in RenderScheduler. */

#include <gtest/gtest.h>

#include <vector>

#include "integrator/adaptive_sampling.h"
#include "integrator/denoiser.h"
#include "integrator/render_scheduler.h"

#include "session/buffers.h"
#include "session/session.h"
#include "session/tile.h"

CCL_NAMESPACE_BEGIN

namespace {

BufferParams make_test_buffer_params(const int width = 1920, const int height = 1080)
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

struct SchedulerFixture {
  TileManager tile_manager;
  SessionParams session_params;
  BufferParams buffer_params;

  explicit SchedulerFixture(const bool background,
                            const bool headless,
                            const bool use_resolution_divider = false)
      : buffer_params(make_test_buffer_params())
  {
    session_params.background = background;
    session_params.headless = headless;
    session_params.use_resolution_divider = use_resolution_divider;
    tile_manager.reset_scheduling(buffer_params,
                                  make_int2(buffer_params.width, buffer_params.height));
    tile_manager.next();
  }
};

struct ScheduleSummary {
  int first_start_sample = -1;
  int first_num_samples = 0;
  bool first_init_buffers = false;
  bool first_display_update = false;
  int second_num_samples = 0;
  int total_samples = 0;
  int path_trace_works = 0;
  std::vector<int> filtered_samples;
};

ScheduleSummary run_full_schedule(RenderScheduler &scheduler,
                                  const int expected_sample_offset = 0,
                                  const double time_per_sample = 0.01,
                                  const float occupancy = 0.8f)
{
  ScheduleSummary summary;
  int expected_next_start = expected_sample_offset;
  int guard = 0;

  while (true) {
    RenderWork work = scheduler.get_render_work();
    if (!work) {
      break;
    }

    if (work.path_trace.num_samples > 0) {
      if (summary.path_trace_works == 0) {
        summary.first_start_sample = work.path_trace.start_sample;
        summary.first_num_samples = work.path_trace.num_samples;
        summary.first_init_buffers = work.init_render_buffers;
        summary.first_display_update = work.display.update;
      }
      else if (summary.path_trace_works == 1) {
        summary.second_num_samples = work.path_trace.num_samples;
      }

      EXPECT_EQ(work.path_trace.start_sample, expected_next_start);
      expected_next_start += work.path_trace.num_samples;
      summary.total_samples += work.path_trace.num_samples;
      ++summary.path_trace_works;

      if (work.adaptive_sampling.filter) {
        summary.filtered_samples.push_back(scheduler.get_rendered_sample());
      }

      scheduler.report_work_begin(work);
      scheduler.report_path_trace_time(
          work, time_per_sample * work.path_trace.num_samples, false);
      scheduler.report_path_trace_occupancy(work, occupancy);
    }

    ++guard;
    EXPECT_LT(guard, 512);
    if (guard >= 512) {
      break;
    }
  }

  return summary;
}

}  // namespace

TEST(bevel_scheduler, default_disabled_is_stock_sample0)
{
  /* Default (bevel_sample0_batch = false) preserves Stock Cycles 1-sample initial work. */
  for (const bool headless : {false, true}) {
    SchedulerFixture fx(/*background=*/true, headless);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const RenderWork first = scheduler.get_render_work();
    EXPECT_EQ(first.path_trace.start_sample, 0);
    EXPECT_EQ(first.path_trace.num_samples, 1);
    EXPECT_TRUE(first.init_render_buffers);
  }
}

TEST(bevel_scheduler, enabled_offline_batches_sample0_and_sums_cleanly)
{
  /* Headless + background offline single-device render. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 4);
    EXPECT_TRUE(s.first_init_buffers);
    EXPECT_FALSE(s.first_display_update);
    EXPECT_EQ(s.total_samples, 64);
  }

  /* GUI background (F12) offline single-device render: verifies display update and
   * per-sample timing division (0.02s/sample over 4 samples -> 0.08s total -> next 1.0s
   * interval schedules ~50 -> rounded pot 64 -> clamped to 60 remaining). */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/false);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(
        scheduler, /*expected_sample_offset=*/0, /*time_per_sample=*/0.02, /*occupancy=*/0.8f);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 4);
    EXPECT_TRUE(s.first_init_buffers);
    EXPECT_TRUE(s.first_display_update);
    EXPECT_EQ(s.second_num_samples, 60);
    EXPECT_EQ(s.total_samples, 64);
  }

  /* Headless-only (background = false, headless = true, full resolution). */
  {
    SchedulerFixture fx(/*background=*/false, /*headless=*/true, /*use_resolution_divider=*/false);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 4);
    EXPECT_EQ(s.total_samples, 64);
  }
}

TEST(bevel_scheduler, interactive_viewport_keeps_single_sample0)
{
  /* Interactive viewport without resolution divider. */
  {
    SchedulerFixture fx(
        /*background=*/false, /*headless=*/false, /*use_resolution_divider=*/false);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const RenderWork first = scheduler.get_render_work();
    EXPECT_EQ(first.path_trace.start_sample, 0);
    EXPECT_EQ(first.path_trace.num_samples, 1);
  }

  /* Interactive viewport with resolution divider: once full-res (divider == 1) starts,
   * Sample 0 must still be 1 sample. */
  {
    SchedulerFixture fx(/*background=*/false, /*headless=*/false, /*use_resolution_divider=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    RenderWork nav = scheduler.get_render_work();
    EXPECT_GT(nav.resolution_divider, 1.0f);

    RenderWork full_res_first = scheduler.get_render_work();
    EXPECT_EQ(full_res_first.resolution_divider, 1.0f);
    EXPECT_EQ(full_res_first.path_trace.start_sample, 0);
    EXPECT_EQ(full_res_first.path_trace.num_samples, 1);
  }
}

TEST(bevel_scheduler, time_limit_keeps_single_sample0)
{
  SchedulerFixture fx(/*background=*/true, /*headless=*/true);
  RenderScheduler scheduler(fx.tile_manager, fx.session_params);
  scheduler.set_bevel_sample0_batch(true);
  scheduler.set_sample_params(64, false, 0, 64);
  scheduler.set_time_limit(10.0);
  scheduler.reset(fx.buffer_params);

  const RenderWork first = scheduler.get_render_work();
  EXPECT_EQ(first.path_trace.start_sample, 0);
  EXPECT_EQ(first.path_trace.num_samples, 1);
}

TEST(bevel_scheduler, multi_device_rebalance_keeps_single_sample0)
{
  SchedulerFixture fx(/*background=*/true, /*headless=*/true);
  RenderScheduler scheduler(fx.tile_manager, fx.session_params);
  scheduler.set_bevel_sample0_batch(true);
  scheduler.set_need_schedule_rebalance(true);
  scheduler.set_sample_params(64, false, 0, 64);
  scheduler.reset(fx.buffer_params);

  const RenderWork first = scheduler.get_render_work();
  EXPECT_EQ(first.path_trace.start_sample, 0);
  EXPECT_EQ(first.path_trace.num_samples, 1);
  EXPECT_FALSE(first.rebalance);

  /* Work 1 must still trigger the initial multi-device rebalance armed by Sample 0. */
  const RenderWork second = scheduler.get_render_work();
  EXPECT_TRUE(second.rebalance);
}

TEST(bevel_scheduler, small_sample_count_and_limits_clamp_cleanly)
{
  /* total_samples == 2 -> clamped cleanly to 2. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(2, false, 0, 2);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 2);
    EXPECT_EQ(s.total_samples, 2);
    EXPECT_EQ(s.path_trace_works, 1);
  }

  /* total_samples == 1 -> clamped cleanly to 1. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(1, false, 0, 1);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_num_samples, 1);
    EXPECT_EQ(s.total_samples, 1);
  }

  /* limit_samples_per_update == 2 -> respected on Sample 0. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_limit_samples_per_update(2);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const RenderWork first = scheduler.get_render_work();
    EXPECT_EQ(first.path_trace.start_sample, 0);
    EXPECT_EQ(first.path_trace.num_samples, 2);
  }

  /* Sample subset (offset = 10, length = 2) clamps cleanly and initializes buffers. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, true, 10, 2);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler, /*expected_sample_offset=*/10);
    EXPECT_EQ(s.first_start_sample, 10);
    EXPECT_EQ(s.first_num_samples, 2);
    EXPECT_TRUE(s.first_init_buffers);
    EXPECT_EQ(s.total_samples, 2);
  }
}

TEST(bevel_scheduler, adaptive_sampling_aligns_and_never_skips_filter)
{
  /* Standard adaptive sampling: min_samples = 16, adaptive_step = 16 -> first filter at 31. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    AdaptiveSampling adaptive;
    adaptive.use = true;
    adaptive.min_samples = 16;
    adaptive.adaptive_step = 16;
    adaptive.threshold = 0.05f;
    scheduler.set_adaptive_sampling(adaptive);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 4);
    EXPECT_EQ(s.total_samples, 64);
    EXPECT_EQ(s.filtered_samples, (std::vector<int>{31, 47, 63}));
  }

  /* Low min_samples: min_samples = 2, adaptive_step = 4 -> first_filter_sample = 3.
   * Work 0 renders [0, 4) and triggers filter right on sample 3 without skipping it. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    AdaptiveSampling adaptive;
    adaptive.use = true;
    adaptive.min_samples = 2;
    adaptive.adaptive_step = 4;
    adaptive.threshold = 0.05f;
    scheduler.set_adaptive_sampling(adaptive);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(16, false, 0, 16);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 4);
    EXPECT_EQ(s.total_samples, 16);
    EXPECT_EQ(s.filtered_samples, (std::vector<int>{3, 7, 11, 15}));
  }

  /* Extreme min_samples: min_samples = 0, adaptive_step = 2 -> first_filter_sample = 1.
   * align_samples() must clamp the initial 4-sample batch down to 2 so sample 1 is not skipped. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    AdaptiveSampling adaptive;
    adaptive.use = true;
    adaptive.min_samples = 0;
    adaptive.adaptive_step = 2;
    adaptive.threshold = 0.05f;
    scheduler.set_adaptive_sampling(adaptive);
    scheduler.set_bevel_sample0_batch(true);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    const ScheduleSummary s = run_full_schedule(scheduler);
    EXPECT_EQ(s.first_start_sample, 0);
    EXPECT_EQ(s.first_num_samples, 2);
    EXPECT_EQ(s.total_samples, 8);
    EXPECT_EQ(s.filtered_samples, (std::vector<int>{1, 3, 5, 7}));
  }
}

TEST(bevel_scheduler, interactive_denoiser_keeps_single_sample0)
{
  SchedulerFixture fx(/*background=*/true, /*headless=*/true);
  RenderScheduler scheduler(fx.tile_manager, fx.session_params);
  DenoiseParams denoise;
  denoise.use = true;
  denoise.type = DENOISER_DLSS;
  scheduler.set_denoiser_params(denoise);
  scheduler.set_bevel_sample0_batch(true);
  scheduler.set_sample_params(64, false, 0, 64);
  scheduler.reset(fx.buffer_params);

  const RenderWork first = scheduler.get_render_work();
  EXPECT_EQ(first.path_trace.start_sample, 0);
  EXPECT_EQ(first.path_trace.num_samples, 1);
}

CCL_NAMESPACE_END
