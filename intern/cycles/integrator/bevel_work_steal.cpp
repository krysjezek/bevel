/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "integrator/bevel_work_steal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "util/math_base.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-MG01 begin */

namespace {

constexpr double kMinRowCost = 0.1;
constexpr double kMaxRowCost = 20.0;
constexpr double kRowCostEpsilon = 1e-6;
constexpr double kRateEpsilon = 1e-12;

double clamp_double(const double v, const double lo, const double hi)
{
  return min(max(v, lo), hi);
}

double sanitize_time(const double time_spent, const double min_measured_time)
{
  const double floor_t = (std::isfinite(min_measured_time) && min_measured_time > 0.0) ?
                             min_measured_time :
                             1e-4;
  if (!std::isfinite(time_spent) || time_spent < floor_t) {
    return floor_t;
  }
  return time_spent;
}

double sanitize_weight(const double weight, const int num_works)
{
  if (!std::isfinite(weight) || weight <= 0.0) {
    return (num_works > 0) ? (1.0 / double(num_works)) : 1.0;
  }
  return weight;
}

bool weights_need_repair(const vector<WorkBalanceInfo> &infos)
{
  double sum = 0.0;
  for (const WorkBalanceInfo &info : infos) {
    if (!std::isfinite(info.weight) || info.weight <= 0.0) {
      return true;
    }
    sum += info.weight;
  }
  return !std::isfinite(sum) || std::fabs(sum - 1.0) > 1e-2;
}

/* Replicates `slice_buffer_params()` Y-interval calculation so hysteresis and per-band statistics
 * match the exact rows assigned to each device. */
void compute_slice_cuts_from_weights(const vector<WorkBalanceInfo> &infos,
                                     const int window_height,
                                     vector<int> &cuts)
{
  const int num_works = int(infos.size());
  cuts.assign(size_t(num_works) + 1, 0);
  if (num_works <= 0 || window_height <= 0) {
    return;
  }

  int cur_y = 0;
  for (int i = 0; i < num_works; ++i) {
    cuts[size_t(i)] = cur_y;
    const double w = sanitize_weight(infos[size_t(i)].weight, num_works);
    const int slice_h = max(int(std::lround(double(window_height) * w)), 1);
    const int remaining = max(0, window_height - cur_y);
    cur_y += (i < num_works - 1) ? min(slice_h, remaining) : remaining;
  }
  cuts[size_t(num_works)] = window_height;
}

void normalize_weights_with_floor(vector<double> &weights, const double min_slice_weight)
{
  const int num_works = int(weights.size());
  if (num_works <= 0) {
    return;
  }

  double sum = 0.0;
  for (int i = 0; i < num_works; ++i) {
    if (!std::isfinite(weights[size_t(i)]) || weights[size_t(i)] < 0.0) {
      weights[size_t(i)] = 0.0;
    }
    sum += weights[size_t(i)];
  }

  const double floor_req = (std::isfinite(min_slice_weight) && min_slice_weight > 0.0) ?
                               min_slice_weight :
                               1e-3;
  const double min_w = min(floor_req, 0.5 / double(num_works));
  const double free_w = max(0.0, 1.0 - double(num_works) * min_w);

  if (sum <= 0.0 || !std::isfinite(sum)) {
    const double eq = 1.0 / double(num_works);
    for (int i = 0; i < num_works; ++i) {
      weights[size_t(i)] = eq;
    }
    return;
  }

  double final_sum = 0.0;
  for (int i = 0; i < num_works; ++i) {
    weights[size_t(i)] = min_w + free_w * (weights[size_t(i)] / sum);
    final_sum += weights[size_t(i)];
  }
  if (final_sum > 0.0 && std::isfinite(final_sum)) {
    const double inv_sum = 1.0 / final_sum;
    for (int i = 0; i < num_works; ++i) {
      weights[size_t(i)] *= inv_sum;
    }
  }
}

void place_prefix_sum_cuts(const vector<double> &row_cost,
                           const vector<double> &eff_rates,
                           const int window_height,
                           vector<int> &new_cuts)
{
  const int num_works = int(eff_rates.size());
  new_cuts.assign(size_t(num_works) + 1, 0);
  new_cuts[size_t(num_works)] = window_height;

  vector<double> prefix(size_t(window_height) + 1, 0.0);
  for (int y = 0; y < window_height; ++y) {
    prefix[size_t(y) + 1] = prefix[size_t(y)] + row_cost[size_t(y)];
  }

  const double total_cost = prefix[size_t(window_height)];
  double total_rate = 0.0;
  for (int i = 0; i < num_works; ++i) {
    total_rate += eff_rates[size_t(i)];
  }
  if (total_rate <= 0.0 || !std::isfinite(total_rate)) {
    total_rate = double(num_works);
  }

  double acc_rate = 0.0;
  for (int k = 1; k < num_works; ++k) {
    acc_rate += eff_rates[size_t(k - 1)];
    const double target = total_cost * (acc_rate / total_rate);

    /* Clamp search range so every slice keeps >= 1 row (`height > 0` invariant). */
    const int lo = new_cuts[size_t(k - 1)] + 1;
    const int hi = window_height - (num_works - k);

    int l = lo;
    int r = hi;
    while (l < r) {
      const int mid = l + ((r - l) >> 1);
      if (prefix[size_t(mid)] < target) {
        l = mid + 1;
      }
      else {
        r = mid;
      }
    }

    int best = l;
    if (best > lo &&
        std::fabs(prefix[size_t(best - 1)] - target) < std::fabs(prefix[size_t(best)] - target))
    {
      best = best - 1;
    }
    new_cuts[size_t(k)] = clamp(best, lo, hi);
  }
}

bool compute_weights_non_adaptive_fallback(vector<WorkBalanceInfo> &infos,
                                           const int window_height,
                                           const BevelWorkStealConfig &cfg)
{
  const int num_works = int(infos.size());
  const bool need_repair = weights_need_repair(infos);
  const double alpha = clamp_double(
      std::isfinite(cfg.cost_ema_alpha) ? cfg.cost_ema_alpha : 0.5, 0.05, 1.0);

  bool any_positive_time = false;
  for (const WorkBalanceInfo &info : infos) {
    if (std::isfinite(info.time_spent) && info.time_spent > 0.0) {
      any_positive_time = true;
      break;
    }
  }

  if (!any_positive_time) {
    if (!need_repair) {
      for (WorkBalanceInfo &info : infos) {
        info.time_spent = 0.0;
      }
      return false;
    }
    vector<double> repaired(size_t(num_works), 1.0 / double(num_works));
    normalize_weights_with_floor(repaired, cfg.min_slice_weight);
    for (int i = 0; i < num_works; ++i) {
      infos[size_t(i)].weight = repaired[size_t(i)];
      infos[size_t(i)].time_spent = 0.0;
    }
    return true;
  }

  vector<double> safe_t(size_t(num_works), 0.0);
  vector<double> old_w(size_t(num_works), 0.0);
  vector<double> raw_rate(size_t(num_works), 0.0);
  double total_safe_time = 0.0;
  double sum_raw_rate = 0.0;

  for (int i = 0; i < num_works; ++i) {
    safe_t[size_t(i)] = sanitize_time(infos[size_t(i)].time_spent, cfg.min_measured_time);
    old_w[size_t(i)] = sanitize_weight(infos[size_t(i)].weight, num_works);
    total_safe_time += safe_t[size_t(i)];

    const double work_proxy = (infos[size_t(i)].total_pixels > 0) ?
                                  double(infos[size_t(i)].total_pixels) :
                                  old_w[size_t(i)];
    raw_rate[size_t(i)] = work_proxy / safe_t[size_t(i)];
    sum_raw_rate += raw_rate[size_t(i)];
  }

  /* Update normalized dimensionless `ema_rate` safely. */
  if (sum_raw_rate > 0.0 && std::isfinite(sum_raw_rate)) {
    const double rate_scale = double(num_works) / sum_raw_rate;
    for (int i = 0; i < num_works; ++i) {
      const double rel_rate = raw_rate[size_t(i)] * rate_scale;
      if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
        infos[size_t(i)].ema_rate = (1.0 - alpha) * infos[size_t(i)].ema_rate + alpha * rel_rate;
      }
      else {
        infos[size_t(i)].ema_rate = rel_rate;
      }
    }
  }

  const double time_avg = total_safe_time / double(num_works);
  const double lerp_weight = 1.0 / double(num_works);

  vector<double> new_weights(size_t(num_works), 0.0);
  bool has_big_difference = need_repair;

  for (int i = 0; i < num_works; ++i) {
    const double time_target = mix(safe_t[size_t(i)], time_avg, lerp_weight);
    new_weights[size_t(i)] = old_w[size_t(i)] * (time_target / safe_t[size_t(i)]);
    if (std::fabs(1.0 - time_target / max(time_avg, kRateEpsilon)) > 0.02) {
      has_big_difference = true;
    }
  }

  normalize_weights_with_floor(new_weights, cfg.min_slice_weight);

  if (window_height >= num_works && !need_repair) {
    vector<int> old_cuts;
    compute_slice_cuts_from_weights(infos, window_height, old_cuts);

    vector<WorkBalanceInfo> candidate_infos = infos;
    for (int i = 0; i < num_works; ++i) {
      candidate_infos[size_t(i)].weight = new_weights[size_t(i)];
    }
    vector<int> new_cuts;
    compute_slice_cuts_from_weights(candidate_infos, window_height, new_cuts);

    int max_shift = 0;
    for (int k = 1; k < num_works; ++k) {
      max_shift = max(max_shift, std::abs(new_cuts[size_t(k)] - old_cuts[size_t(k)]));
    }
    const int dead_band = max(4, window_height / 128);
    if (max_shift < dead_band) {
      for (WorkBalanceInfo &info : infos) {
        info.time_spent = 0.0;
      }
      return false;
    }
  }
  else if (!has_big_difference) {
    for (WorkBalanceInfo &info : infos) {
      info.time_spent = 0.0;
    }
    return false;
  }

  for (int i = 0; i < num_works; ++i) {
    infos[size_t(i)].weight = new_weights[size_t(i)];
    infos[size_t(i)].time_spent = 0.0;
  }
  return true;
}

}  // namespace

bool bevel_scan_active_rows(const float *buffer,
                            const BufferParams &params,
                            vector<uint32_t> &row_active)
{
  if (buffer == nullptr) {
    row_active.clear();
    return false;
  }

  const int aux_offset = params.get_pass_offset(PASS_ADAPTIVE_AUX_BUFFER);
  if (aux_offset == PASS_UNUSED || params.pass_stride <= 0 ||
      aux_offset + 3 >= params.pass_stride)
  {
    row_active.clear();
    return false;
  }

  const int window_w = params.window_width;
  const int window_h = params.window_height;
  const int stride = (params.stride > 0) ? params.stride : params.width;
  if (window_w <= 0 || window_h <= 0 || stride <= 0 || params.height <= 0 || params.window_x < 0 ||
      params.window_y < 0 || params.window_x + window_w > stride ||
      params.window_y + window_h > params.height)
  {
    row_active.clear();
    return false;
  }

  row_active.assign(size_t(window_h), 0U);

  const int64_t pass_stride = int64_t(params.pass_stride);
  const int64_t row_stride = int64_t(stride) * pass_stride;
  const int64_t aux_w_offset = int64_t(aux_offset) + 3;
  const float *window_base = buffer + int64_t(params.window_y) * row_stride +
                             int64_t(params.window_x) * pass_stride;

  auto scan_row = [&](const int y) {
    const float *px = window_base + int64_t(y) * row_stride + aux_w_offset;
    uint32_t active = 0;
    for (int x = 0; x < window_w; ++x) {
      if (px[int64_t(x) * pass_stride] == 0.0f) {
        ++active;
      }
    }
    row_active[size_t(y)] = active;
  };

  if (window_h >= 128) {
    parallel_for(0, window_h, scan_row);
  }
  else {
    for (int y = 0; y < window_h; ++y) {
      scan_row(y);
    }
  }

  return true;
}

bool bevel_work_steal_should_rebalance(const vector<WorkBalanceInfo> &infos,
                                       const BevelWorkStealConfig &cfg)
{
  const int num_works = int(infos.size());
  if (num_works <= 1) {
    return false;
  }

  bool any_has_active = false;
  bool any_starved = false;
  uint64_t max_active = 0;
  for (const WorkBalanceInfo &info : infos) {
    if (info.has_active_pixels || info.active_pixels > 0) {
      any_has_active = true;
    }
    if (info.active_pixels == 0) {
      any_starved = true;
    }
    if (info.active_pixels > max_active) {
      max_active = info.active_pixels;
    }
  }

  /* Immediate trigger when any device is starved while another has significant work left. */
  if (any_has_active && any_starved && max_active >= cfg.starvation_active_threshold) {
    return true;
  }

  /* If adaptive active pixel counts are tracked and EVERY device is below the starvation
   * threshold, remaining work is tiny and does not warrant a PCIe rebalance. */
  if (any_has_active && max_active < cfg.starvation_active_threshold) {
    return false;
  }

  const double trigger = (std::isfinite(cfg.imbalance_ratio_trigger) &&
                          cfg.imbalance_ratio_trigger > 1.0) ?
                             cfg.imbalance_ratio_trigger :
                             1.25;
  const double alpha = clamp_double(
      std::isfinite(cfg.cost_ema_alpha) ? cfg.cost_ema_alpha : 0.5, 0.05, 1.0);

  if (!any_has_active) {
    /* Non-adaptive timing-only imbalance check. */
    bool any_measured = false;
    double min_pred = 0.0;
    double max_pred = 0.0;
    for (int i = 0; i < num_works; ++i) {
      if (std::isfinite(infos[size_t(i)].time_spent) &&
          infos[size_t(i)].time_spent > cfg.min_measured_time)
      {
        any_measured = true;
      }
      const double pred = sanitize_time(infos[size_t(i)].time_spent, cfg.min_measured_time);
      if (i == 0 || pred < min_pred) {
        min_pred = pred;
      }
      if (i == 0 || pred > max_pred) {
        max_pred = pred;
      }
    }
    if (!any_measured) {
      return false;
    }
    return (max_pred / max(min_pred, kRateEpsilon)) > trigger;
  }

  /* Adaptive predicted remaining work ratio using safe time clamping and smoothed rates.
   * Anchor instantaneous rates to the same dimensionless scale as `ema_rate` so sample batch-size
   * changes never distort relative device predictions. */
  vector<double> raw_rate(size_t(num_works), 0.0);
  double sum_raw = 0.0;
  double sum_existing_ema = 0.0;
  double sum_raw_with_ema = 0.0;
  int count_measured = 0;

  for (int i = 0; i < num_works; ++i) {
    const WorkBalanceInfo &info = infos[size_t(i)];
    const double prev_work = (info.prev_active_pixels > 0) ?
                                 double(info.prev_active_pixels) :
                                 ((info.total_pixels > 0) ?
                                      double(info.total_pixels) :
                                      max(sanitize_weight(info.weight, num_works),
                                          cfg.min_slice_weight));
    if (std::isfinite(info.time_spent) && info.time_spent >= cfg.min_measured_time &&
        prev_work > 0.0)
    {
      const double safe_t = sanitize_time(info.time_spent, cfg.min_measured_time);
      raw_rate[size_t(i)] = prev_work / safe_t;
      sum_raw += raw_rate[size_t(i)];
      ++count_measured;
      if (info.ema_rate > 0.0 && std::isfinite(info.ema_rate)) {
        sum_existing_ema += info.ema_rate;
        sum_raw_with_ema += raw_rate[size_t(i)];
      }
    }
  }

  double rate_scale = 0.0;
  if (sum_existing_ema > 0.0 && sum_raw_with_ema > 0.0) {
    rate_scale = sum_existing_ema / sum_raw_with_ema;
  }
  else if (count_measured > 0 && sum_raw > 0.0) {
    rate_scale = double(count_measured) / sum_raw;
  }

  double sum_pos_rate = 0.0;
  int count_pos_rate = 0;
  vector<double> eff_rate(size_t(num_works), 0.0);
  for (int i = 0; i < num_works; ++i) {
    const WorkBalanceInfo &info = infos[size_t(i)];
    const bool has_ema = (info.ema_rate > 0.0 && std::isfinite(info.ema_rate));
    const bool has_obs = (raw_rate[size_t(i)] > 0.0 && rate_scale > 0.0);
    if (has_ema && has_obs) {
      eff_rate[size_t(i)] = (1.0 - alpha) * info.ema_rate + alpha * (raw_rate[size_t(i)] * rate_scale);
    }
    else if (has_obs) {
      eff_rate[size_t(i)] = raw_rate[size_t(i)] * rate_scale;
    }
    else if (has_ema) {
      eff_rate[size_t(i)] = info.ema_rate;
    }

    if (eff_rate[size_t(i)] > 0.0 && std::isfinite(eff_rate[size_t(i)])) {
      sum_pos_rate += eff_rate[size_t(i)];
      ++count_pos_rate;
    }
  }

  const double fallback_rate = (count_pos_rate > 0) ? (sum_pos_rate / double(count_pos_rate)) : 1.0;

  double min_pred = 0.0;
  double max_pred = 0.0;
  for (int i = 0; i < num_works; ++i) {
    const double rate = (eff_rate[size_t(i)] > 0.0 && std::isfinite(eff_rate[size_t(i)])) ?
                            eff_rate[size_t(i)] :
                            fallback_rate;
    const double pred = double(infos[size_t(i)].active_pixels) / max(rate, kRateEpsilon);
    if (i == 0 || pred < min_pred) {
      min_pred = pred;
    }
    if (i == 0 || pred > max_pred) {
      max_pred = pred;
    }
  }

  return (max_pred / max(min_pred, kRateEpsilon)) > trigger;
}

bool bevel_work_steal_compute_weights(vector<WorkBalanceInfo> &infos,
                                      const vector<uint32_t> *row_active,
                                      const int window_height,
                                      BevelRowActivityState &row_state,
                                      const BevelWorkStealConfig &cfg)
{
  const int num_works = int(infos.size());
  if (num_works == 0) {
    return false;
  }
  if (num_works == 1) {
    infos[0].weight = 1.0;
    infos[0].time_spent = 0.0;
    return false;
  }

  const bool have_row_active = (row_active != nullptr && window_height > 0 &&
                                int(row_active->size()) >= window_height);
  uint64_t total_new_active = 0;
  if (have_row_active) {
    for (int y = 0; y < window_height; ++y) {
      total_new_active += (*row_active)[size_t(y)];
    }
  }

  if (!have_row_active || total_new_active == 0) {
    return compute_weights_non_adaptive_fallback(infos, window_height, cfg);
  }

  row_state.ensure_height(window_height);

  vector<int> old_cuts;
  compute_slice_cuts_from_weights(infos, window_height, old_cuts);

  vector<uint64_t> new_band_active(size_t(num_works), 0);
  vector<double> band_mean_cost(size_t(num_works), 1.0);
  for (int i = 0; i < num_works; ++i) {
    const int y0 = old_cuts[size_t(i)];
    const int y1 = old_cuts[size_t(i) + 1];
    uint64_t act_sum = 0;
    double wcost_sum = 0.0;
    double cost_sum = 0.0;
    for (int y = y0; y < y1; ++y) {
      const uint32_t ra = (*row_active)[size_t(y)];
      const double rc = double(row_state.row_ema_cost[size_t(y)]);
      act_sum += ra;
      wcost_sum += double(ra) * rc;
      cost_sum += rc;
    }
    new_band_active[size_t(i)] = act_sum;
    if (act_sum > 0) {
      band_mean_cost[size_t(i)] = wcost_sum / double(act_sum);
    }
    else if (y1 > y0) {
      band_mean_cost[size_t(i)] = cost_sum / double(y1 - y0);
    }
  }

  /* Determine active work completed during the finished slice for each device. A device with 0
   * finished active work preserves its existing `ema_rate`. */
  vector<uint64_t> finished_active(size_t(num_works), 0);
  uint64_t total_finished_active = 0;
  for (int i = 0; i < num_works; ++i) {
    const WorkBalanceInfo &info = infos[size_t(i)];
    if (info.prev_active_pixels > 0) {
      finished_active[size_t(i)] = info.prev_active_pixels;
    }
    else if (info.has_active_pixels) {
      finished_active[size_t(i)] = info.active_pixels;
    }
    else {
      finished_active[size_t(i)] = new_band_active[size_t(i)];
    }
    total_finished_active += finished_active[size_t(i)];
  }
  if (total_finished_active == 0) {
    for (int i = 0; i < num_works; ++i) {
      finished_active[size_t(i)] = new_band_active[size_t(i)];
      total_finished_active += finished_active[size_t(i)];
    }
  }

  const double alpha = clamp_double(
      std::isfinite(cfg.cost_ema_alpha) ? cfg.cost_ema_alpha : 0.5, 0.05, 1.0);

  bool any_existing_ema = false;
  for (const WorkBalanceInfo &info : infos) {
    if (info.ema_rate > 0.0 && std::isfinite(info.ema_rate)) {
      any_existing_ema = true;
      break;
    }
  }

  vector<double> safe_t(size_t(num_works), cfg.min_measured_time);
  vector<double> raw_rate(size_t(num_works), 0.0);
  int num_active_devs = 0;
  double sum_all_raw = 0.0;
  double sum_existing_ema = 0.0;
  double sum_raw_with_ema = 0.0;

  for (int i = 0; i < num_works; ++i) {
    if (finished_active[size_t(i)] > 0) {
      safe_t[size_t(i)] = sanitize_time(infos[size_t(i)].time_spent, cfg.min_measured_time);
      const double finished_wcost = double(finished_active[size_t(i)]) * band_mean_cost[size_t(i)];
      raw_rate[size_t(i)] = finished_wcost / safe_t[size_t(i)];
      sum_all_raw += raw_rate[size_t(i)];
      ++num_active_devs;
      if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
        sum_existing_ema += infos[size_t(i)].ema_rate;
        sum_raw_with_ema += raw_rate[size_t(i)];
      }
    }
  }

  double rate_scale = 0.0;
  if (sum_existing_ema > 0.0 && sum_raw_with_ema > 0.0) {
    rate_scale = sum_existing_ema / sum_raw_with_ema;
  }
  else if (num_active_devs > 0 && sum_all_raw > 0.0) {
    rate_scale = double(num_active_devs) / sum_all_raw;
  }

  /* Update per-device `ema_rate` and per-row `row_ema_cost`.
   * On cold start, split observed rate contrast via sqrt across device speed and row cost density
   * so neither factor double-counts the other; subsequent chunks naturally separate true hardware
   * speed from per-row shading cost as slices shift across rows. */
  if (!any_existing_ema) {
    double sum_sqrt_rate = 0.0;
    for (int i = 0; i < num_works; ++i) {
      if (finished_active[size_t(i)] > 0 && raw_rate[size_t(i)] > 0.0 && rate_scale > 0.0) {
        const double obs_r = raw_rate[size_t(i)] * rate_scale;
        const double sr = std::sqrt(max(obs_r, kRateEpsilon));
        infos[size_t(i)].ema_rate = sr;
        sum_sqrt_rate += sr;

        if (num_active_devs >= 2) {
          const double obs_cost = clamp_double(1.0 / sr, kMinRowCost, kMaxRowCost);
          const int y0 = old_cuts[size_t(i)];
          const int y1 = old_cuts[size_t(i) + 1];
          for (int y = y0; y < y1; ++y) {
            const double blended = (1.0 - alpha) * double(row_state.row_ema_cost[size_t(y)]) +
                                   alpha * obs_cost;
            row_state.row_ema_cost[size_t(y)] = float(
                clamp_double(blended, kMinRowCost, kMaxRowCost));
          }
        }
      }
    }
    if (num_active_devs > 0 && sum_sqrt_rate > 0.0) {
      const double norm = double(num_active_devs) / sum_sqrt_rate;
      for (int i = 0; i < num_works; ++i) {
        if (infos[size_t(i)].ema_rate > 0.0) {
          infos[size_t(i)].ema_rate *= norm;
        }
      }
    }
  }
  else {
    for (int i = 0; i < num_works; ++i) {
      if (finished_active[size_t(i)] > 0 && raw_rate[size_t(i)] > 0.0 && rate_scale > 0.0) {
        const double obs_r = raw_rate[size_t(i)] * rate_scale;
        if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
          infos[size_t(i)].ema_rate = (1.0 - alpha) * infos[size_t(i)].ema_rate + alpha * obs_r;
        }
        else {
          infos[size_t(i)].ema_rate = obs_r;
        }
      }
    }

    /* Update per-row EMA cost density from hardware-compensated observed time per active pixel. */
    if (num_active_devs >= 2) {
      vector<double> comp_cost(size_t(num_works), 0.0);
      double weighted_comp_sum = 0.0;
      uint64_t comp_active_sum = 0;
      for (int i = 0; i < num_works; ++i) {
        if (finished_active[size_t(i)] > 0 && infos[size_t(i)].ema_rate > 0.0) {
          comp_cost[size_t(i)] = (safe_t[size_t(i)] * infos[size_t(i)].ema_rate) /
                                 double(finished_active[size_t(i)]);
          weighted_comp_sum += double(finished_active[size_t(i)]) * comp_cost[size_t(i)];
          comp_active_sum += finished_active[size_t(i)];
        }
      }

      const double mean_comp = (comp_active_sum > 0) ?
                                   (weighted_comp_sum / double(comp_active_sum)) :
                                   0.0;
      if (mean_comp > 0.0 && std::isfinite(mean_comp)) {
        const double row_alpha = 0.5 * alpha;
        for (int i = 0; i < num_works; ++i) {
          if (finished_active[size_t(i)] > 0 && comp_cost[size_t(i)] > 0.0) {
            const double obs_cost = clamp_double(
                comp_cost[size_t(i)] / mean_comp, kMinRowCost, kMaxRowCost);
            const int y0 = old_cuts[size_t(i)];
            const int y1 = old_cuts[size_t(i) + 1];
            for (int y = y0; y < y1; ++y) {
              const double blended = (1.0 - row_alpha) * double(row_state.row_ema_cost[size_t(y)]) +
                                     row_alpha * obs_cost;
              row_state.row_ema_cost[size_t(y)] = float(
                  clamp_double(blended, kMinRowCost, kMaxRowCost));
            }
          }
        }
      }
    }
  }

  /* Normalize active rows' mean cost density to 1.0 to avoid long-term scale drift. */
  {
    double act_cost_sum = 0.0;
    for (int y = 0; y < window_height; ++y) {
      act_cost_sum += double((*row_active)[size_t(y)]) * double(row_state.row_ema_cost[size_t(y)]);
    }
    const double mean_row_cost = act_cost_sum / double(total_new_active);
    if (mean_row_cost > 1e-6 && std::isfinite(mean_row_cost)) {
      const double inv_mean = 1.0 / mean_row_cost;
      for (int y = 0; y < window_height; ++y) {
        row_state.row_ema_cost[size_t(y)] = float(clamp_double(
            double(row_state.row_ema_cost[size_t(y)]) * inv_mean, kMinRowCost, kMaxRowCost));
      }
    }
  }

  /* If all devices were active, re-center `ema_rate` mean to 1.0. */
  if (num_active_devs == num_works) {
    double ema_sum = 0.0;
    for (int i = 0; i < num_works; ++i) {
      if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
        ema_sum += infos[size_t(i)].ema_rate;
      }
    }
    if (ema_sum > 0.0 && std::isfinite(ema_sum)) {
      const double norm = double(num_works) / ema_sum;
      for (int i = 0; i < num_works; ++i) {
        infos[size_t(i)].ema_rate *= norm;
      }
    }
  }

  /* Build effective per-device rates (falling back to mean positive rate for unmeasured devices).
   */
  double sum_pos_ema = 0.0;
  int count_pos_ema = 0;
  for (int i = 0; i < num_works; ++i) {
    if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
      sum_pos_ema += infos[size_t(i)].ema_rate;
      ++count_pos_ema;
    }
  }
  const double fallback_rate = (count_pos_ema > 0) ? (sum_pos_ema / double(count_pos_ema)) : 1.0;

  vector<double> eff_rates(size_t(num_works), fallback_rate);
  for (int i = 0; i < num_works; ++i) {
    if (infos[size_t(i)].ema_rate > 0.0 && std::isfinite(infos[size_t(i)].ema_rate)) {
      eff_rates[size_t(i)] = infos[size_t(i)].ema_rate;
    }
  }

  const bool need_repair = weights_need_repair(infos);

  /* Tiny-height edge case (`window_height < num_works`): cannot give >= 1 row per device, so
   * output positive normalized weights proportional to `eff_rates`. */
  if (window_height < num_works) {
    vector<double> new_weights = eff_rates;
    normalize_weights_with_floor(new_weights, cfg.min_slice_weight);
    bool changed = need_repair;
    for (int i = 0; i < num_works; ++i) {
      if (std::fabs(new_weights[size_t(i)] - infos[size_t(i)].weight) > 0.02) {
        changed = true;
      }
    }
    for (int i = 0; i < num_works; ++i) {
      if (changed) {
        infos[size_t(i)].weight = new_weights[size_t(i)];
      }
      infos[size_t(i)].time_spent = 0.0;
    }
    return changed;
  }

  /* Active-cost prefix-sum Y-cuts. */
  vector<double> row_cost(size_t(window_height), kRowCostEpsilon);
  for (int y = 0; y < window_height; ++y) {
    row_cost[size_t(y)] = double((*row_active)[size_t(y)]) *
                              double(row_state.row_ema_cost[size_t(y)]) +
                          kRowCostEpsilon;
  }

  vector<int> new_cuts;
  place_prefix_sum_cuts(row_cost, eff_rates, window_height, new_cuts);

  /* Dead-band hysteresis: skip redundant PCIe rebalance round-trips when boundary shifts are
   * tiny and no device is starved. */
  bool any_starved = false;
  uint64_t max_active = 0;
  for (int i = 0; i < num_works; ++i) {
    const uint64_t act = infos[size_t(i)].has_active_pixels ? infos[size_t(i)].active_pixels :
                                                              new_band_active[size_t(i)];
    if (act == 0) {
      any_starved = true;
    }
    if (act > max_active) {
      max_active = act;
    }
  }
  const bool is_starved = any_starved && (max_active >= cfg.starvation_active_threshold);

  int max_shift = 0;
  for (int k = 1; k < num_works; ++k) {
    max_shift = max(max_shift, std::abs(new_cuts[size_t(k)] - old_cuts[size_t(k)]));
  }
  const int dead_band = max(4, window_height / 128);

  if (!need_repair && (max_shift == 0 || (!is_starved && max_shift < dead_band))) {
    for (WorkBalanceInfo &info : infos) {
      info.time_spent = 0.0;
    }
    return false;
  }

  const double inv_h = 1.0 / double(window_height);
  for (int i = 0; i < num_works; ++i) {
    const int slice_rows = max(1, new_cuts[size_t(i) + 1] - new_cuts[size_t(i)]);
    infos[size_t(i)].weight = double(slice_rows) * inv_h;
    infos[size_t(i)].time_spent = 0.0;
  }

  return true;
}

/* BEVEL: BV-MG01 end */

CCL_NAMESPACE_END
