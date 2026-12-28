/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B1-4 -- larger GPU path-state pool for final renders. */

#include "integrator/bevel_path_pool.h"

#include <algorithm>
#include <climits>

CCL_NAMESPACE_BEGIN

size_t bevel_path_pool_pending_buffer_bytes(const size_t next_bytes,
                                            const size_t current_bytes,
                                            const bool current_on_device)
{
  const size_t freed_bytes = current_on_device ? current_bytes : 0;
  return (next_bytes > freed_bytes) ? next_bytes - freed_bytes : 0;
}

size_t bevel_path_pool_freeable_bytes(const size_t state_soa_bytes,
                                      const size_t queued_paths_bytes)
{
  return state_soa_bytes + queued_paths_bytes;
}

size_t bevel_path_pool_denoiser_reserve_bytes(const BevelPathPoolMemory &memory)
{
  /* A tiled render denoises the full frame after the pool is released. */
  if (!memory.gpu_denoiser || memory.tiled || memory.denoise_pixels <= 0) {
    return 0;
  }
  const size_t bytes_per_pixel = memory.denoiser_resident ?
                                     BEVEL_PATH_POOL_DENOISER_RESIDENT_EXTRA_BYTES_PER_PIXEL :
                                     BEVEL_PATH_POOL_DENOISER_PEAK_BYTES_PER_PIXEL;
  size_t reserve = size_t(memory.denoise_pixels) * bytes_per_pixel;
  if (memory.denoiser_copies_buffer) {
    reserve += memory.full_frame_buffer_bytes;
  }
  return reserve;
}

size_t bevel_path_pool_frame_reserve_bytes(const BevelPathPoolMemory &memory)
{
  return bevel_path_pool_reserve_bytes(memory.total_bytes) + memory.pending_buffer_bytes +
         bevel_path_pool_denoiser_reserve_bytes(memory);
}

int64_t bevel_path_pool_frame_num_states(const int64_t stock_states,
                                         const int factor,
                                         const size_t bytes_per_state,
                                         const BevelPathPoolMemory &memory)
{
  /* Host-mapped memory means the device already ran out once: never trade more VRAM. */
  if (memory.host_mapped_bytes > 0) {
    return stock_states;
  }
  return bevel_path_pool_num_states(stock_states,
                                    factor,
                                    bytes_per_state,
                                    memory.free_bytes,
                                    /* BEVEL: BV-B1-4: the jitter slack on top (hysteresis). */
                                    bevel_path_pool_sizing_reserve_bytes(memory),
                                    /* BEVEL: BV-VP-1: 25% free-VRAM cap in interactive viewport,
                                     * 50% (`free_bytes / 2`) for F12. */
                                    memory.viewport ? 4 : 2);
}

bool bevel_path_pool_should_reallocate(const int64_t current_states,
                                       const int64_t target_states,
                                       const int64_t stock_states,
                                       const size_t bytes_per_state,
                                       const BevelPathPoolMemory &memory)
{
  if (target_states < current_states) {
    /* Back to stock while device memory is host-mapped. */
    if (memory.host_mapped_bytes > 0) {
      return true;
    }
    /* Shrink only when the current pool would eat into the frame reserve. */
    const size_t current_bytes = size_t(current_states) * bytes_per_state;
    if (current_bytes >= memory.free_bytes) {
      return true;
    }
    return memory.free_bytes - current_bytes < bevel_path_pool_frame_reserve_bytes(memory);
  }
  return target_states - current_states >= std::max(stock_states / 4, int64_t(1));
}

/* BEVEL: BV-B1-4 begin */
size_t bevel_path_pool_jitter_slack_bytes(const size_t total_bytes)
{
  return bevel_path_pool_reserve_bytes(total_bytes) / 8;
}

size_t bevel_path_pool_sizing_reserve_bytes(const BevelPathPoolMemory &memory)
{
  return bevel_path_pool_frame_reserve_bytes(memory) +
         bevel_path_pool_jitter_slack_bytes(memory.total_bytes);
}

bool bevel_path_pool_under_pressure(const size_t host_mapped_at_alloc,
                                    const size_t pool_bytes,
                                    const BevelPathPoolMemory &memory)
{
  if (memory.host_mapped_bytes > host_mapped_at_alloc) {
    return true;
  }
  if (pool_bytes >= memory.free_bytes) {
    return true;
  }
  return memory.free_bytes - pool_bytes < bevel_path_pool_frame_reserve_bytes(memory);
}

int64_t bevel_path_pool_chunk_num_states(const int64_t current_states,
                                         const int64_t stock_states,
                                         const int factor,
                                         const size_t bytes_per_state,
                                         const size_t host_mapped_at_alloc,
                                         const BevelPathPoolMemory &memory)
{
  if (current_states <= stock_states ||
      !bevel_path_pool_under_pressure(
          host_mapped_at_alloc, size_t(current_states) * bytes_per_state, memory))
  {
    return current_states;
  }
  const int64_t target = bevel_path_pool_frame_num_states(
      stock_states, factor, bytes_per_state, memory);
  return std::min(target, current_states);
}

int64_t bevel_path_pool_apply_shrink_cap(const int64_t target,
                                         const int64_t shrink_cap,
                                         const int64_t stock_states)
{
  if (shrink_cap <= 0 || target <= shrink_cap) {
    return target;
  }
  return std::max(shrink_cap, stock_states);
}

int64_t bevel_path_pool_stock_floor(const int64_t session_stock,
                                    const int64_t stock_now,
                                    const size_t bytes_per_state,
                                    const size_t free_bytes)
{
  /* Fits in the raw `free_bytes`, with no frame reserve on purpose: stock itself keeps its
   * session count and never frees its pool, and Bevel never goes below
   * stock. Under heavy pressure this can leave about nothing free for the tile's render buffer
   * (which then spills textures to the host), exactly as stock does. Do not add the reserve. */
  if (session_stock <= stock_now || bytes_per_state == 0) {
    return stock_now;
  }
  const int64_t fit = int64_t(std::min(free_bytes / bytes_per_state, size_t(INT_MAX)));
  const int64_t fit_rounded = (fit / BEVEL_PATH_POOL_GRANULARITY) * BEVEL_PATH_POOL_GRANULARITY;
  return std::max(stock_now, std::min(session_stock, fit_rounded));
}

size_t bevel_path_pool_max_tile_buffer_bytes(const size_t next_bytes,
                                             const int64_t next_pixels,
                                             const int64_t max_tile_pixels)
{
  if (next_pixels <= 0 || max_tile_pixels <= next_pixels) {
    return next_bytes;
  }
  /* Bytes per pixel of this work's buffer (same passes), times the largest tile. */
  return size_t(double(next_bytes) * (double(max_tile_pixels) / double(next_pixels)) + 0.5);
}
/* BEVEL: BV-B1-4 end */

bool bevel_path_pool_same_gpu(const string &id_a, const string &id_b)
{
  if (id_a.empty() || id_b.empty()) {
    return false;
  }
  if (id_a == id_b) {
    return true;
  }
  const string &shorter = (id_a.size() < id_b.size()) ? id_a : id_b;
  const string &longer = (id_a.size() < id_b.size()) ? id_b : id_a;
  return longer.compare(0, shorter.size(), shorter) == 0 && longer[shorter.size()] == '_';
}

int bevel_path_pool_effective_factor(const int factor,
                                     const DeviceType device_type,
                                     const bool display_device,
                                     const bool stock_env_factor_set,
                                     const bool wddm_display_device,
                                     const bool explicit_bevel_env_override)
{
  if (factor <= 1 || stock_env_factor_set || display_device) {
    return 1;
  }
  if (device_type != DEVICE_CUDA && device_type != DEVICE_OPTIX) {
    return 1;
  }
  if (wddm_display_device && !explicit_bevel_env_override) {
    return std::min(factor, BEVEL_PATH_POOL_DISPLAY_CAP);
  }
  return factor;
}

int64_t bevel_path_pool_num_states(const int64_t stock_states,
                                   const int factor,
                                   const size_t bytes_per_state,
                                   const size_t free_bytes,
                                   const size_t reserve_bytes,
                                   const size_t free_share_divisor)
{
  if (factor <= 1 || stock_states <= 0 || bytes_per_state == 0) {
    return stock_states;
  }

  const int64_t target = std::min(stock_states * int64_t(factor), int64_t(INT_MAX));
  /* Keep the reserve free. */
  const size_t reserve_budget = (free_bytes > reserve_bytes) ? free_bytes - reserve_bytes : 0;
  const int64_t fit_reserve = int64_t(std::min(reserve_budget / bytes_per_state, size_t(INT_MAX)));
  /* The extra states take at most 1/free_share_divisor of the free memory (half for F12,
   * one quarter for interactive viewport). */
  const size_t share_divisor = std::max<size_t>(free_share_divisor, 1);
  const int64_t fit_share =
      stock_states +
      int64_t(std::min((free_bytes / share_divisor) / bytes_per_state, size_t(INT_MAX)));
  const int64_t fit = std::min(fit_reserve, fit_share);

  int64_t num_states = target;
  if (fit < target) {
    /* Limited by memory: round down so sort partitions divide evenly. */
    num_states = (fit / BEVEL_PATH_POOL_GRANULARITY) * BEVEL_PATH_POOL_GRANULARITY;
  }

  return std::max(num_states, stock_states);
}

/* BEVEL: BV-PATH-POOL-SLIM begin */
BevelPathPoolPlan bevel_path_pool_plan_states(const int64_t stock_states,
                                              const int factor,
                                              const size_t main_bytes_per_state,
                                              const size_t shadow_bytes_per_state,
                                              const BevelPathPoolMemory &memory,
                                              const bool allow_split_shadow,
                                              const bool force_half_shadow)
{
  BevelPathPoolPlan plan;
  plan.main_states = stock_states;
  plan.shadow_states = stock_states;
  plan.split_shadow = false;

  const size_t full_bytes_per_state = main_bytes_per_state + shadow_bytes_per_state;
  if (factor <= 1 || stock_states <= 0 || memory.host_mapped_bytes > 0 ||
      full_bytes_per_state == 0)
  {
    return plan;
  }

  const int64_t target_states = std::min(stock_states * int64_t(factor), int64_t(INT_MAX));
  const int64_t n_full = bevel_path_pool_frame_num_states(
      stock_states, factor, full_bytes_per_state, memory);

  /* 1. When 1:1 shadow fits full `factor * stock_states` (and env does not force 0.5x shadow),
   *    allocate 1:1 shadow for full wavefront throughput. */
  if (!allow_split_shadow || (!force_half_shadow && n_full >= target_states)) {
    plan.main_states = n_full;
    plan.shadow_states = n_full;
    plan.split_shadow = false;
    return plan;
  }

  /* 2. Tight VRAM (or `BEVEL_PATH_POOL_SHADOW_HALF=1`): evaluate 0.5x split shadow
   *    (`shadow = max(main / 2, stock_states)`) at `factor` FIRST before shrinking `main`. */
  const size_t reserve_bytes = bevel_path_pool_sizing_reserve_bytes(memory);
  const size_t reserve_budget = (memory.free_bytes > reserve_bytes) ?
                                    (memory.free_bytes - reserve_bytes) :
                                    0;
  const size_t share_divisor = memory.viewport ? 4 : 2;
  const size_t stock_bytes = size_t(stock_states) * full_bytes_per_state;
  const size_t extra_share_bytes = memory.free_bytes / share_divisor;
  const size_t share_budget = (extra_share_bytes <= SIZE_MAX - stock_bytes) ?
                                  (stock_bytes + extra_share_bytes) :
                                  SIZE_MAX;
  const size_t total_budget = std::min(reserve_budget, share_budget);

  auto split_shadow_for = [&](const int64_t main_n) -> int64_t {
    if (main_n <= stock_states) {
      return main_n;
    }
    return std::max(main_n / 2, stock_states);
  };

  auto plan_fits = [&](const int64_t main_n, const int64_t shadow_n) -> bool {
    const size_t main_total = size_t(main_n) * main_bytes_per_state;
    const size_t shadow_total = size_t(shadow_n) * shadow_bytes_per_state;
    return main_total <= total_budget && shadow_total <= (total_budget - main_total);
  };

  int64_t n_split = stock_states;
  const int64_t target_shadow = split_shadow_for(target_states);
  if (plan_fits(target_states, target_shadow)) {
    n_split = target_states;
  }
  else {
    int64_t fit = stock_states;
    const int64_t two_stock = std::min(stock_states * 2, int64_t(INT_MAX));
    if (target_states >= two_stock && plan_fits(two_stock, stock_states)) {
      /* Regime 1 (`main >= 2 * stock`, `shadow = main / 2`):
       * solve `main * (2 * main_bps + shadow_bps) <= 2 * total_budget` without overflow. */
      const size_t denom = 2 * main_bytes_per_state + shadow_bytes_per_state;
      if (denom > 0) {
        const size_t q = total_budget / denom;
        const size_t r = total_budget % denom;
        const size_t max_main = (q <= size_t(INT_MAX) / 2) ? (2 * q + (2 * r) / denom) :
                                                             size_t(INT_MAX);
        fit = int64_t(std::min(max_main, size_t(target_states)));
      }
    }
    else {
      /* Regime 2 (`stock <= main < 2 * stock`, `shadow = stock`):
       * solve `main * main_bps + stock * shadow_bps <= total_budget`. */
      const size_t stock_shadow_bytes = size_t(stock_states) * shadow_bytes_per_state;
      if (total_budget > stock_shadow_bytes && main_bytes_per_state > 0) {
        const size_t max_main = (total_budget - stock_shadow_bytes) / main_bytes_per_state;
        fit = int64_t(std::min(max_main, size_t(std::min(two_stock, target_states))));
      }
    }

    if (fit < target_states) {
      fit = (fit / BEVEL_PATH_POOL_GRANULARITY) * BEVEL_PATH_POOL_GRANULARITY;
    }
    n_split = std::max(fit, stock_states);

    while (n_split > stock_states && !plan_fits(n_split, split_shadow_for(n_split))) {
      n_split = std::max(n_split - BEVEL_PATH_POOL_GRANULARITY, stock_states);
    }
  }

  /* Never split shadow when main cannot exceed stock. */
  if (n_split <= stock_states) {
    plan.main_states = stock_states;
    plan.shadow_states = stock_states;
    plan.split_shadow = false;
    return plan;
  }

  /* If not forced to half shadow and 1:1 already achieves the same main state count after granule
   * rounding, keep 1:1 shadow for full throughput. */
  if (!force_half_shadow && n_split <= n_full) {
    plan.main_states = n_full;
    plan.shadow_states = n_full;
    plan.split_shadow = false;
    return plan;
  }

  plan.main_states = n_split;
  plan.shadow_states = split_shadow_for(n_split);
  plan.split_shadow = (plan.shadow_states < plan.main_states);
  return plan;
}

BevelPathPoolPlan bevel_path_pool_apply_shrink_cap(const BevelPathPoolPlan &plan,
                                                   const int64_t shrink_cap,
                                                   const int64_t stock_states)
{
  if (shrink_cap <= 0 || plan.main_states <= shrink_cap) {
    return plan;
  }
  BevelPathPoolPlan capped = plan;
  capped.main_states = bevel_path_pool_apply_shrink_cap(
      plan.main_states, shrink_cap, stock_states);
  if (capped.main_states <= stock_states) {
    capped.shadow_states = capped.main_states;
    capped.split_shadow = false;
  }
  else if (capped.split_shadow) {
    capped.shadow_states = std::max(capped.main_states / 2, stock_states);
  }
  else {
    capped.shadow_states = capped.main_states;
  }
  return capped;
}

bool bevel_path_pool_plan_should_reallocate(const BevelPathPoolPlan &current,
                                            const BevelPathPoolPlan &target,
                                            const int64_t stock_states,
                                            const size_t main_bytes_per_state,
                                            const size_t shadow_bytes_per_state,
                                            const BevelPathPoolMemory &memory,
                                            const bool shrink_capped)
{
  const bool shrinks = (target.main_states < current.main_states) ||
                       (target.shadow_states < current.shadow_states);
  if (shrinks) {
    if (memory.host_mapped_bytes > 0) {
      return true;
    }
    const size_t current_bytes = current.pool_bytes(main_bytes_per_state, shadow_bytes_per_state);
    if (current_bytes >= memory.free_bytes) {
      return true;
    }
    return memory.free_bytes - current_bytes < bevel_path_pool_frame_reserve_bytes(memory);
  }
  if (shrink_capped) {
    return false;
  }
  const int64_t min_grow = std::max(stock_states / 4, int64_t(1));
  if (target.main_states - current.main_states >= min_grow) {
    return true;
  }
  if (target.main_states == current.main_states &&
      target.shadow_states - current.shadow_states >= min_grow)
  {
    return true;
  }
  return false;
}
/* BEVEL: BV-PATH-POOL-SLIM end */

CCL_NAMESPACE_END
