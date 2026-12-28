/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <cstdint>

#include "integrator/work_balancer.h"

#include "session/buffers.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-MG01 begin */

struct BevelWorkStealConfig {
  /* Lower clamp on measured device time (seconds) to guarantee division-by-zero safety. */
  double min_measured_time = 1e-4;

  /* Minimum normalized slice weight in fallback / tiny-height modes so every device keeps > 0. */
  double min_slice_weight = 1e-3;

  /* Starvation trigger: immediate rebalance if any device has 0 active pixels while another
   * device still has at least this many active pixels. */
  uint64_t starvation_active_threshold = 256;

  /* Predicted remaining work ratio (max_pred / min_pred) above which an immediate rebalance is
   * requested after an adaptive convergence filter pass. */
  double imbalance_ratio_trigger = 1.25;

  /* Maximum chunk duration (seconds) in multi-device adaptive renders so work-stealing can react
   * promptly instead of stalling behind 15-30s chunks. */
  double max_adaptive_chunk_seconds = 2.0;

  /* Exponential moving average blending factor for device throughput and per-row cost density. */
  double cost_ema_alpha = 0.5;
};

struct BevelRowActivityState {
  /* Per-row smoothed relative cost density (cost per active pixel, baseline 1.0f). Resets cleanly
   * whenever the window height changes or a new frame/tile begins. */
  vector<float> row_ema_cost;

  void reset()
  {
    row_ema_cost.clear();
  }

  void ensure_height(const int height)
  {
    if (height <= 0) {
      row_ema_cost.clear();
      return;
    }
    if (int(row_ema_cost.size()) != height) {
      row_ema_cost.assign(size_t(height), 1.0f);
    }
  }
};

/* Scan the host-side render buffer's `PASS_ADAPTIVE_AUX_BUFFER + 3` channel (`0.0f` = active,
 * non-zero = converged) across the visible window `[window_x, window_x + window_width) x
 * [window_y, window_y + window_height)` and write per-row active pixel counts to `row_active`.
 * Returns false if `buffer` is null, dimensions are invalid, or `PASS_ADAPTIVE_AUX_BUFFER` is
 * unused. */
bool bevel_scan_active_rows(const float *buffer,
                            const BufferParams &params,
                            vector<uint32_t> &row_active);

/* Decide whether multi-device work-stealing should request an immediate rebalance right after an
 * adaptive convergence filter pass (starvation or predicted remaining-work imbalance). */
bool bevel_work_steal_should_rebalance(const vector<WorkBalanceInfo> &infos,
                                       const BevelWorkStealConfig &cfg = BevelWorkStealConfig());

/* Compute new normalized multi-device slice weights using division-safe throughput estimation,
 * per-row EMA cost density, active-cost prefix-sum Y-cuts, and dead-band hysteresis.
 * Falls back to division-safe damped time equalization when `row_active` is null or has 0 active
 * pixels. Returns true if weights changed and the caller should re-slice & upload buffers; false
 * when suppressed by dead-band hysteresis (no redundant PCIe round-trip). */
bool bevel_work_steal_compute_weights(vector<WorkBalanceInfo> &infos,
                                      const vector<uint32_t> *row_active,
                                      int window_height,
                                      BevelRowActivityState &row_state,
                                      const BevelWorkStealConfig &cfg = BevelWorkStealConfig());

/* BEVEL: BV-MG01 end */

CCL_NAMESPACE_END
