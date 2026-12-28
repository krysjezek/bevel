/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* BEVEL: BV-MG01 -- Multi-GPU Adaptive Work-Stealing unit tests. */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "integrator/adaptive_sampling.h"
#include "integrator/bevel_work_steal.h"
#include "integrator/render_scheduler.h"
#include "integrator/work_balancer.h"

#include "session/buffers.h"
#include "session/session.h"
#include "session/tile.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Exact mirror of `PathTrace`'s `slice_buffer_params` Y-interval computation. */
std::vector<int> slice_cuts_from_weights(const vector<WorkBalanceInfo> &infos,
                                         const int window_height)
{
  const int n = int(infos.size());
  std::vector<int> cuts(size_t(n) + 1, 0);
  int cur_y = 0;
  for (int i = 0; i < n; ++i) {
    cuts[size_t(i)] = cur_y;
    const int slice_h = max(int(std::lround(double(window_height) * infos[size_t(i)].weight)), 1);
    const int remaining = max(0, window_height - cur_y);
    cur_y += (i < n - 1) ? min(slice_h, remaining) : remaining;
  }
  cuts[size_t(n)] = window_height;
  return cuts;
}

void assert_valid_normalized_weights(const vector<WorkBalanceInfo> &infos)
{
  double sum = 0.0;
  for (size_t i = 0; i < infos.size(); ++i) {
    EXPECT_TRUE(std::isfinite(infos[i].weight)) << "device " << i;
    EXPECT_GT(infos[i].weight, 0.0) << "device " << i;
    sum += infos[i].weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-6);
}

void assert_contiguous_coverage(const std::vector<int> &cuts, const int window_height)
{
  ASSERT_GE(cuts.size(), 2u);
  EXPECT_EQ(cuts.front(), 0);
  EXPECT_EQ(cuts.back(), window_height);
  int covered = 0;
  for (size_t i = 0; i + 1 < cuts.size(); ++i) {
    EXPECT_LT(cuts[i], cuts[i + 1]) << "slice " << i << " must have height >= 1";
    covered += (cuts[i + 1] - cuts[i]);
  }
  EXPECT_EQ(covered, window_height);
}

BufferParams make_scheduler_buffer_params(const int width = 1920, const int height = 1080)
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

  explicit SchedulerFixture(const bool background, const bool headless)
      : buffer_params(make_scheduler_buffer_params())
  {
    session_params.background = background;
    session_params.headless = headless;
    session_params.use_resolution_divider = false;
    tile_manager.reset_scheduling(buffer_params,
                                  make_int2(buffer_params.width, buffer_params.height));
    tile_manager.next();
  }
};

}  // namespace

TEST(bevel_work_steal, zero_time_and_div0_safety)
{
  const BevelWorkStealConfig cfg;
  BevelRowActivityState row_state;

  /* Non-adaptive: time_spent = 0.0 and 1e-9 must never produce NaN/Inf. */
  {
    vector<WorkBalanceInfo> infos(2);
    work_balance_do_initial(infos);
    infos[0].time_spent = 0.0;
    infos[1].time_spent = 1.0;

    bevel_work_steal_compute_weights(infos, nullptr, 1080, row_state, cfg);
    assert_valid_normalized_weights(infos);
  }

  /* Non-adaptive: all zeros must remain finite and normalized. */
  {
    vector<WorkBalanceInfo> infos(4);
    work_balance_do_initial(infos);
    for (WorkBalanceInfo &info : infos) {
      info.time_spent = 0.0;
    }

    const bool changed = bevel_work_steal_compute_weights(infos, nullptr, 1080, row_state, cfg);
    EXPECT_FALSE(changed);
    assert_valid_normalized_weights(infos);
  }

  /* Adaptive: tiny time_spent (1e-9) and 0.0 with active rows produce finite cuts & preserve
   * ema_rate when a slice had 0 active pixels. */
  {
    const int H = 1000;
    vector<uint32_t> row_active(size_t(H), 0U);
    for (int y = 600; y < H; ++y) {
      row_active[size_t(y)] = 1000U;
    }

    vector<WorkBalanceInfo> infos(2);
    work_balance_do_initial(infos);
    infos[0].time_spent = 0.0;
    infos[0].active_pixels = 0;
    infos[0].prev_active_pixels = 0;
    infos[0].has_active_pixels = true;
    infos[0].ema_rate = 1.5;

    infos[1].time_spent = 1e-9;
    infos[1].active_pixels = 400000;
    infos[1].prev_active_pixels = 400000;
    infos[1].has_active_pixels = true;
    infos[1].ema_rate = 1.5;

    const bool changed = bevel_work_steal_compute_weights(infos, &row_active, H, row_state, cfg);
    EXPECT_TRUE(changed);
    assert_valid_normalized_weights(infos);
    /* Starved device 0 must preserve its prior ema_rate. */
    EXPECT_DOUBLE_EQ(infos[0].ema_rate, 1.5);
    EXPECT_TRUE(std::isfinite(infos[1].ema_rate));
    EXPECT_GT(infos[1].ema_rate, 0.0);
  }
}

TEST(bevel_work_steal, sky_vs_glass_single_rebalance_2gpu_and_4gpu)
{
  const BevelWorkStealConfig cfg;
  const int H = 1000;
  const uint32_t W = 1000;

  /* Top 60% [0, 600) converged (sky), bottom 40% [600, 1000) active (glass). */
  vector<uint32_t> row_active(size_t(H), 0U);
  for (int y = 600; y < H; ++y) {
    row_active[size_t(y)] = W;
  }

  /* 2-GPU equal speed: single rebalance jumps cut cleanly to y = 800 (80%). */
  {
    BevelRowActivityState row_state;
    vector<WorkBalanceInfo> infos(2);
    work_balance_do_initial(infos);
    infos[0].ema_rate = 1.0;
    infos[1].ema_rate = 1.0;
    infos[0].time_spent = 0.0;
    infos[1].time_spent = 1.0;
    infos[0].active_pixels = 0;
    infos[1].active_pixels = 400ULL * W;
    infos[0].has_active_pixels = true;
    infos[1].has_active_pixels = true;

    const bool changed = bevel_work_steal_compute_weights(infos, &row_active, H, row_state, cfg);
    EXPECT_TRUE(changed);
    assert_valid_normalized_weights(infos);

    const std::vector<int> cuts = slice_cuts_from_weights(infos, H);
    assert_contiguous_coverage(cuts, H);
    EXPECT_NEAR(cuts[1], 800, 2);
    EXPECT_NEAR(infos[0].weight, 0.80, 0.005);
    EXPECT_NEAR(infos[1].weight, 0.20, 0.005);
  }

  /* 4-GPU equal speed: single rebalance splits [600, 1000) into 4x 100-row active bands
   * at y = 700, 800, 900. */
  {
    BevelRowActivityState row_state;
    vector<WorkBalanceInfo> infos(4);
    work_balance_do_initial(infos);
    for (int i = 0; i < 4; ++i) {
      infos[size_t(i)].ema_rate = 1.0;
      infos[size_t(i)].has_active_pixels = true;
    }
    infos[0].active_pixels = 0;
    infos[1].active_pixels = 0;
    infos[2].active_pixels = 150ULL * W;
    infos[3].active_pixels = 250ULL * W;
    infos[0].time_spent = 0.0;
    infos[1].time_spent = 0.0;
    infos[2].time_spent = 0.3;
    infos[3].time_spent = 0.5;

    const bool changed = bevel_work_steal_compute_weights(infos, &row_active, H, row_state, cfg);
    EXPECT_TRUE(changed);
    assert_valid_normalized_weights(infos);

    const std::vector<int> cuts = slice_cuts_from_weights(infos, H);
    assert_contiguous_coverage(cuts, H);
    EXPECT_NEAR(cuts[1], 700, 2);
    EXPECT_NEAR(cuts[2], 800, 2);
    EXPECT_NEAR(cuts[3], 900, 2);
  }
}

TEST(bevel_work_steal, heterogeneous_2to1_gpu_and_5x_row_cost_beats_stock)
{
  const BevelWorkStealConfig cfg;
  const int H = 1000;
  const uint32_t W = 1000;
  const double gpu_speeds[2] = {2.0, 1.0};

  /* Rows [0, 800): easy sky/diffuse (1x cost). Rows [800, 1000): refractive glass (5x cost). */
  std::vector<double> true_row_cost(size_t(H), 1.0);
  for (int y = 800; y < H; ++y) {
    true_row_cost[size_t(y)] = 5.0;
  }

  /* Realistic Cycles sample + adaptive convergence schedule:
   * - Chunk 0: Sample 0 (1 sample), all rows active.
   * - Chunks 1..3: 16-sample chunks after sky [0, 800) converges.
   * - Chunks 4..6: 16-sample chunks after upper glass [800, 940) converges, leaving the hardest
   *   bottom caustic band [940, 1000). */
  auto active_start_for_chunk = [](const int chunk) -> int {
    if (chunk == 0) {
      return 0;
    }
    if (chunk <= 3) {
      return 800;
    }
    return 940;
  };
  auto samples_for_chunk = [](const int chunk) -> int { return (chunk == 0) ? 1 : 16; };

  auto simulate_chunk_times = [&](const std::vector<int> &cuts,
                                  const vector<uint32_t> &row_active,
                                  const int num_samples,
                                  const double launch_overhead) -> std::pair<double, double> {
    double t[2] = {launch_overhead * double(num_samples), launch_overhead * double(num_samples)};
    for (int d = 0; d < 2; ++d) {
      double work = 0.0;
      for (int y = cuts[size_t(d)]; y < cuts[size_t(d) + 1]; ++y) {
        work += double(row_active[size_t(y)]) * true_row_cost[size_t(y)];
      }
      t[d] += (work * double(num_samples)) / gpu_speeds[d];
    }
    return {t[0], t[1]};
  };

  /* 1. Simulate stock `work_balance_do_rebalance` (with small launch overhead so stock doesn't hit
   * div-by-zero NaN when a slice converges completely). */
  vector<WorkBalanceInfo> stock_infos(2);
  work_balance_do_initial(stock_infos);
  double stock_wall = 0.0;

  /* 2. Simulate Bevel `bevel_work_steal_compute_weights`. */
  vector<WorkBalanceInfo> bevel_infos(2);
  work_balance_do_initial(bevel_infos);
  BevelRowActivityState row_state;
  double bevel_wall = 0.0;

  constexpr int kNumChunks = 7;
  constexpr double kLaunchOverhead = 1000.0; /* ~0.1% of glass chunk time (prevents stock NaN). */

  for (int chunk = 0; chunk < kNumChunks; ++chunk) {
    const int active_start = active_start_for_chunk(chunk);
    const int num_samples = samples_for_chunk(chunk);
    vector<uint32_t> row_active(size_t(H), 0U);
    for (int y = active_start; y < H; ++y) {
      row_active[size_t(y)] = W;
    }

    /* Stock step. */
    const std::vector<int> stock_cuts = slice_cuts_from_weights(stock_infos, H);
    assert_contiguous_coverage(stock_cuts, H);
    const auto [st0, st1] = simulate_chunk_times(
        stock_cuts, row_active, num_samples, kLaunchOverhead);
    stock_wall += max(st0, st1);
    stock_infos[0].time_spent += st0;
    stock_infos[1].time_spent += st1;
    work_balance_do_rebalance(stock_infos);

    /* Bevel step: adaptive filter updates active counts for the NEXT chunk right after tracing. */
    const std::vector<int> bevel_cuts = slice_cuts_from_weights(bevel_infos, H);
    assert_contiguous_coverage(bevel_cuts, H);
    const auto [bt0, bt1] = simulate_chunk_times(
        bevel_cuts, row_active, num_samples, kLaunchOverhead);
    bevel_wall += max(bt0, bt1);
    bevel_infos[0].time_spent += bt0;
    bevel_infos[1].time_spent += bt1;

    /* Next chunk's active rows become known right after `adaptive_sample()`. */
    const int next_start = active_start_for_chunk(min(chunk + 1, kNumChunks - 1));
    vector<uint32_t> next_row_active(size_t(H), 0U);
    for (int y = next_start; y < H; ++y) {
      next_row_active[size_t(y)] = W;
    }
    for (int d = 0; d < 2; ++d) {
      uint64_t prev_act = 0;
      uint64_t next_act = 0;
      for (int y = bevel_cuts[size_t(d)]; y < bevel_cuts[size_t(d) + 1]; ++y) {
        prev_act += row_active[size_t(y)];
        next_act += next_row_active[size_t(y)];
      }
      bevel_infos[size_t(d)].prev_active_pixels = prev_act;
      bevel_infos[size_t(d)].active_pixels = next_act;
      bevel_infos[size_t(d)].has_active_pixels = true;
    }

    bevel_work_steal_compute_weights(bevel_infos, &next_row_active, H, row_state, cfg);
    assert_valid_normalized_weights(bevel_infos);
    assert_contiguous_coverage(slice_cuts_from_weights(bevel_infos, H), H);
  }

  const double speedup_fraction = (stock_wall - bevel_wall) / stock_wall;
  EXPECT_GT(speedup_fraction, 0.30)
      << "Expected > 30% wall-clock speedup over stock (stock=" << stock_wall
      << ", bevel=" << bevel_wall << ", speedup=" << (speedup_fraction * 100.0) << "%)";
}

TEST(bevel_work_steal, active_row_buffer_scanner_with_overscan)
{
  /* Construct a buffer with PASS_COMBINED + PASS_ADAPTIVE_AUX_BUFFER and non-zero overscan,
   * exercising both the TBB parallel path (window_height >= 128) and exact window slicing. */
  BufferParams params;
  params.width = 40;
  params.height = 148;
  params.window_x = 4;
  params.window_y = 3;
  params.window_width = 32;
  params.window_height = 140;
  params.full_width = 40;
  params.full_height = 148;

  BufferPass combined_pass;
  combined_pass.type = PASS_COMBINED;
  combined_pass.mode = PassMode::NOISY;
  combined_pass.offset = 0;
  params.passes.push_back(combined_pass);

  BufferPass aux_pass;
  aux_pass.type = PASS_ADAPTIVE_AUX_BUFFER;
  aux_pass.mode = PassMode::NOISY;
  aux_pass.offset = 0;
  params.passes.push_back(aux_pass);

  params.update_passes();
  const int aux_offset = params.get_pass_offset(PASS_ADAPTIVE_AUX_BUFFER);
  ASSERT_NE(aux_offset, PASS_UNUSED);
  ASSERT_GE(params.pass_stride, aux_offset + 4);

  /* Initialize everything to 0.0f (active), including overscan borders, then mark converged
   * pixels (`1.0f`) inside the window according to a per-row pattern. */
  std::vector<float> buf(size_t(params.width) * size_t(params.height) * size_t(params.pass_stride),
                         0.0f);
  std::vector<uint32_t> expected(size_t(params.window_height), 0U);

  for (int wy = 0; wy < params.window_height; ++wy) {
    const int active_in_row = (wy * 7) % (params.window_width + 1);
    expected[size_t(wy)] = uint32_t(active_in_row);
    const int py = params.window_y + wy;
    for (int wx = 0; wx < params.window_width; ++wx) {
      const int px = params.window_x + wx;
      const size_t idx = (size_t(py) * size_t(params.stride) + size_t(px)) *
                             size_t(params.pass_stride) +
                         size_t(aux_offset) + 3;
      /* 0.0f = active, 1.0f = converged. */
      buf[idx] = (wx < active_in_row) ? 0.0f : 1.0f;
    }
  }

  vector<uint32_t> scanned;
  EXPECT_TRUE(bevel_scan_active_rows(buf.data(), params, scanned));
  ASSERT_EQ(int(scanned.size()), params.window_height);
  for (int wy = 0; wy < params.window_height; ++wy) {
    EXPECT_EQ(scanned[size_t(wy)], expected[size_t(wy)]) << "row " << wy;
  }

  /* Null buffer or missing PASS_ADAPTIVE_AUX_BUFFER returns false cleanly. */
  EXPECT_FALSE(bevel_scan_active_rows(nullptr, params, scanned));
  EXPECT_TRUE(scanned.empty());

  BufferParams no_aux = params;
  no_aux.passes.clear();
  no_aux.passes.push_back(combined_pass);
  no_aux.update_passes();
  EXPECT_FALSE(bevel_scan_active_rows(buf.data(), no_aux, scanned));
  EXPECT_TRUE(scanned.empty());
}

TEST(bevel_work_steal, hysteresis_deadband_and_starvation_trigger)
{
  const BevelWorkStealConfig cfg;
  const int H = 1024;
  const uint32_t W = 512;

  /* 1. Dead-band suppression: tiny 2-row midpoint shift (< max(4, 1024/128) = 8) with no
   * starvation returns false and leaves weights unchanged. */
  {
    BevelRowActivityState row_state;
    vector<uint32_t> row_active(size_t(H), W);
    /* Shift active midpoint by ~2 rows (drop 4 rows at the very top). */
    for (int y = 0; y < 4; ++y) {
      row_active[size_t(y)] = 0U;
    }

    vector<WorkBalanceInfo> infos(2);
    work_balance_do_initial(infos);
    infos[0].ema_rate = 1.0;
    infos[1].ema_rate = 1.0;
    infos[0].time_spent = 1.0;
    infos[1].time_spent = 1.0;
    infos[0].active_pixels = uint64_t(508) * W;
    infos[1].active_pixels = uint64_t(512) * W;
    infos[0].prev_active_pixels = infos[0].active_pixels;
    infos[1].prev_active_pixels = infos[1].active_pixels;
    infos[0].has_active_pixels = true;
    infos[1].has_active_pixels = true;

    const bool changed = bevel_work_steal_compute_weights(infos, &row_active, H, row_state, cfg);
    EXPECT_FALSE(changed);
    EXPECT_DOUBLE_EQ(infos[0].weight, 0.5);
    EXPECT_DOUBLE_EQ(infos[1].weight, 0.5);
  }

  /* 2. Starvation immediate trigger in `bevel_work_steal_should_rebalance`. */
  {
    /* Single device -> never triggers. */
    vector<WorkBalanceInfo> single(1);
    single[0].active_pixels = 10000;
    single[0].has_active_pixels = true;
    EXPECT_FALSE(bevel_work_steal_should_rebalance(single, cfg));

    /* Starved (0 vs 256) -> triggers immediately. */
    vector<WorkBalanceInfo> starved(2);
    work_balance_do_initial(starved);
    starved[0].active_pixels = 0;
    starved[1].active_pixels = cfg.starvation_active_threshold;
    starved[0].has_active_pixels = true;
    starved[1].has_active_pixels = true;
    EXPECT_TRUE(bevel_work_steal_should_rebalance(starved, cfg));

    /* Below starvation threshold (0 vs 200 < 256) -> suppressed (nearly finished). */
    starved[1].active_pixels = cfg.starvation_active_threshold - 1;
    EXPECT_FALSE(bevel_work_steal_should_rebalance(starved, cfg));

    /* Imbalance ratio > 1.25 triggers, <= 1.25 stays quiet. */
    vector<WorkBalanceInfo> balanced(2);
    work_balance_do_initial(balanced);
    balanced[0].ema_rate = 1.0;
    balanced[1].ema_rate = 1.0;
    balanced[0].active_pixels = 4000;
    balanced[1].active_pixels = 4800; /* 1.20x <= 1.25x */
    balanced[0].has_active_pixels = true;
    balanced[1].has_active_pixels = true;
    EXPECT_FALSE(bevel_work_steal_should_rebalance(balanced, cfg));

    balanced[1].active_pixels = 6000; /* 1.50x > 1.25x */
    EXPECT_TRUE(bevel_work_steal_should_rebalance(balanced, cfg));
  }
}

TEST(bevel_work_steal, render_scheduler_adaptive_chunk_cap_and_immediate_rebalance)
{
  /* Headless multi-device adaptive render:
   * - Stock mode (`bevel_multi_work_steal = false`) schedules large multi-second chunks (~30s).
   * - Bevel mode (`bevel_multi_work_steal = true`) caps chunks to <= 2.0s so work-stealing can
   *   re-slice promptly when sky/easy regions converge. */
  AdaptiveSampling adaptive;
  adaptive.use = true;
  adaptive.min_samples = 64;
  adaptive.adaptive_step = 16;
  adaptive.threshold = 0.05f;

  auto measure_steady_chunk_samples = [&](const bool work_steal_enabled,
                                          const bool multi_device,
                                          const double time_per_sample,
                                          const float occupancy) -> int {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_need_schedule_rebalance(multi_device);
    scheduler.set_bevel_multi_work_steal(work_steal_enabled);
    scheduler.set_adaptive_sampling(adaptive);
    scheduler.set_sample_params(256, false, 0, 256);
    scheduler.reset(fx.buffer_params);

    /* Work 0 (Sample 0). */
    RenderWork w0 = scheduler.get_render_work();
    scheduler.report_work_begin(w0);
    scheduler.report_path_trace_time(w0, time_per_sample * w0.path_trace.num_samples, false);
    scheduler.report_path_trace_occupancy(w0, occupancy);

    /* Work 1 (initial rebalance). */
    RenderWork w1 = scheduler.get_render_work();
    if (multi_device) {
      EXPECT_TRUE(w1.rebalance);
      scheduler.report_rebalance_time(w1, 0.005, false);
    }
    scheduler.report_work_begin(w1);
    scheduler.report_path_trace_time(w1, time_per_sample * w1.path_trace.num_samples, false);
    scheduler.report_path_trace_occupancy(w1, occupancy);

    /* Work 2 (steady-state chunk). */
    RenderWork w2 = scheduler.get_render_work();
    return w2.path_trace.num_samples;
  };

  /* 1. Normal occupancy (0.8f), 0.5s/sample:
   *    - Bevel multi-device caps chunk to <= 2.0s (4 samples).
   *    - Stock multi-device schedules a 30s chunk (64 samples).
   *    - Single-device renders remain unchanged. */
  const int stock_multi_samples = measure_steady_chunk_samples(false, true, 0.5, 0.8f);
  const int bevel_multi_samples = measure_steady_chunk_samples(true, true, 0.5, 0.8f);
  const int stock_single_samples = measure_steady_chunk_samples(false, false, 0.5, 0.8f);
  const int bevel_single_samples = measure_steady_chunk_samples(true, false, 0.5, 0.8f);

  EXPECT_LE(bevel_multi_samples, 4);
  EXPECT_GT(stock_multi_samples, bevel_multi_samples);
  EXPECT_EQ(bevel_single_samples, stock_single_samples);

  /* 2. Low occupancy (0.1f), 1.0s/sample: occupancy-boosted chunk must also respect the 2.0s
   *    path_tracing_time_limit cap in Bevel multi-device mode. */
  const int stock_low_occ = measure_steady_chunk_samples(false, true, 1.0, 0.1f);
  const int bevel_low_occ = measure_steady_chunk_samples(true, true, 1.0, 0.1f);
  EXPECT_LT(bevel_low_occ, stock_low_occ);

  /* Immediate rebalance bypasses `kRebalanceIntervalInSeconds` when enabled, and is ignored in
   * Stock mode. */
  {
    SchedulerFixture fx(/*background=*/true, /*headless=*/true);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    scheduler.set_need_schedule_rebalance(true);
    scheduler.set_bevel_multi_work_steal(true);
    scheduler.set_adaptive_sampling(adaptive);
    scheduler.set_sample_params(128, false, 0, 128);
    scheduler.reset(fx.buffer_params);

    /* Sample 0 + Work 1 (initial rebalance, no change -> last_rebalance_time = now). */
    RenderWork w0 = scheduler.get_render_work();
    scheduler.report_work_begin(w0);
    scheduler.report_path_trace_time(w0, 0.05, false);

    RenderWork w1 = scheduler.get_render_work();
    EXPECT_TRUE(w1.rebalance);
    scheduler.report_rebalance_time(w1, 0.001, false);
    scheduler.report_path_trace_time(w1, 0.05, false);

    /* Without immediate request, next work within < 1s does NOT rebalance. */
    RenderWork w2 = scheduler.get_render_work();
    EXPECT_FALSE(w2.rebalance);
    scheduler.report_path_trace_time(w2, 0.05, false);

    /* Request immediate rebalance -> next work MUST rebalance immediately and clear flag. */
    scheduler.request_immediate_rebalance();
    RenderWork w3 = scheduler.get_render_work();
    EXPECT_TRUE(w3.rebalance);
    scheduler.report_rebalance_time(w3, 0.001, false);
    scheduler.report_path_trace_time(w3, 0.05, false);

    /* Subsequent work (without another request) does NOT rebalance immediately. */
    RenderWork w4 = scheduler.get_render_work();
    EXPECT_FALSE(w4.rebalance);
  }
}

CCL_NAMESPACE_END
