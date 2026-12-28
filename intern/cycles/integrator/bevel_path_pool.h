/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B1-4 -- larger GPU path-state pool (concurrent integrator states) for final renders.
 *
 * Pure sizing helpers, kept free of device state so they can be unit tested. */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "device/bevel_device_memory.h" /* BEVEL: BV-B1-4 */
#include "device/device.h"              /* DeviceType. */
#include "util/string.h"

CCL_NAMESPACE_BEGIN

/* Pool factor the sync code sets when the `bevel_path_pool` switch is on. */
/* BEVEL: BV-B1-4 / BV-PATH-POOL-SLIM: 4x default main pool with VRAM-pressure-adaptive 1:1 ->
 * 0.5x shadow pool. Active Windows WDDM display GPUs cap the default multiplier to 2x
 * (`BEVEL_PATH_POOL_DISPLAY_CAP`) to keep desktop responsiveness smooth and avoid WDDM TDR
 * timeouts, while headless/non-display GPUs keep full 4x. Override with
 * `BEVEL_PATH_POOL_FACTOR=<1..16>` and `BEVEL_PATH_POOL_SHADOW_HALF=1`. */
inline constexpr int BEVEL_PATH_POOL_FACTOR = 4;
inline constexpr int BEVEL_PATH_POOL_DISPLAY_CAP = 2;

/* A memory-limited pool is rounded down to a multiple of this, so the sort partitions divide
 * evenly. It mirrors the divisor stock uses for `num_sort_partitions` (`device/queue.cpp`,
 * `device/cuda/queue.cpp`). */
inline constexpr int64_t BEVEL_PATH_POOL_GRANULARITY = 65536;

/* GPU denoiser (OIDN GPU, OptiX) working memory per denoised pixel. Neither library reports its
 * memory before the first run, so this is a formula from a measurement: OIDN GPU at 3840x2160
 * (8,294,400 px) on the RTX 3080, BV-B1-4 E1 debug run 2026-12-09 (nvidia-smi):
 * - first denoise: about 2.4 GB peak (289 B/px), rounded up to 300 B/px;
 * - after it, about 1.6 GB stays resident (filter scratch kept by the denoiser object); a later
 *   denoise adds about 0.75 GB on top (89 B/px), rounded up to 100 B/px. */
inline constexpr size_t BEVEL_PATH_POOL_DENOISER_PEAK_BYTES_PER_PIXEL = 300;
inline constexpr size_t BEVEL_PATH_POOL_DENOISER_RESIDENT_EXTRA_BYTES_PER_PIXEL = 100;

/* Base VRAM kept free after the enlarged pool: max(1 GiB, 10 % of total device memory). The 10 %
 * part matches stock's CUDA reserve (ConcurrentStatesParams::reserve_percent). It covers display
 * and interop buffers and, on persistent-data frames, newly uploaded scene data and
 * texture-cache tiles. Render buffers and the denoiser have their own terms
 * (`bevel_path_pool_frame_reserve_bytes`). */
/* BEVEL: BV-B9-0: inline so the shared VRAM budget (`device/bevel_vram_budget.h`) can use it
 * from device code without linking the integrator library. */
inline size_t bevel_path_pool_reserve_bytes(const size_t total_bytes)
{
  const size_t min_reserve = size_t(1) << 30;
  return (total_bytes / 10 > min_reserve) ? total_bytes / 10 : min_reserve;
}

/* BEVEL: BV-B1-4: `bevel_device_free_bytes` lives in `device/bevel_device_memory.h` (included
 * above), so the device layer needs no integrator header for it. */

/* What the device looks like when the pool is (re-)sized at a render reset (frame or tile). */
struct BevelPathPoolMemory {
  /* Device memory as the driver reports it, with the current pool counted as free. */
  size_t total_bytes = 0;
  size_t free_bytes = 0;
  /* Device memory Cycles has placed in mapped host memory (`GPUDevice::map_host_used`), i.e.
   * textures moved to the host or allocations that did not fit. */
  size_t host_mapped_bytes = 0;
  /* Growth of the work's render buffer for the coming tile (the full frame when untiled), which
   * is re-allocated after the pool (`bevel_path_pool_pending_buffer_bytes`). */
  size_t pending_buffer_bytes = 0;
  /* The render is split into tiles. The full-frame denoise of a tiled render runs after the pool
   * is released (`PathTraceWorkGPU::bevel_release_path_pool`), so the denoiser never shares the
   * device with the enlarged pool. */
  bool tiled = false;
  /* A GPU denoiser (OIDN GPU, OptiX) runs on this GPU. */
  bool gpu_denoiser = false;
  /* It has run before: its resident memory is in use already (not in `free_bytes`). */
  bool denoiser_resident = false;
  /* It copies the render buffer to its own device memory first (a separate denoise device). */
  bool denoiser_copies_buffer = false;
  /* Pixels of the denoised buffer and the bytes of a full-frame render buffer copy. */
  int64_t denoise_pixels = 0;
  size_t full_frame_buffer_bytes = 0;
  /* BEVEL: BV-VP-1 begin */
  /* Interactive viewport caps extra pool growth at 25% of free VRAM (`free_bytes / 4`). */
  bool viewport = false;
  /* BEVEL: BV-VP-1 end */
};

/* Device memory the next render buffer still needs: `next_bytes` for the coming tile (or frame),
 * minus the buffer of `current_bytes` it replaces when that one is on the device (it is freed
 * first, or kept when the size is the same). Never negative. */
size_t bevel_path_pool_pending_buffer_bytes(size_t next_bytes,
                                            size_t current_bytes,
                                            bool current_on_device);

/* BEVEL: BV-B1-4 begin */
/* Device memory a re-allocation of the pool frees, counted as free by the no-free re-check at a
 * render reset (`PathTraceWorkGPU::bevel_path_pool_needs_realloc`): the state arrays plus the
 * `queued_paths_` index. Both are part of `bytes_per_state`, so the re-check's estimate of the
 * free memory and its `current_states * bytes_per_state` count the same bytes. */
size_t bevel_path_pool_freeable_bytes(size_t state_soa_bytes, size_t queued_paths_bytes);
/* BEVEL: BV-B1-4 end */

/* Device memory the GPU denoiser still allocates while the pool is in place: 0 without a GPU
 * denoiser on this GPU or for a tiled render, else the peak formula (first run) or the extra
 * over the resident part (later runs), plus the buffer copy when the denoiser makes one. */
size_t bevel_path_pool_denoiser_reserve_bytes(const BevelPathPoolMemory &memory);

/* Everything kept free after the pool: base reserve + pending render buffer + denoiser. */
size_t bevel_path_pool_frame_reserve_bytes(const BevelPathPoolMemory &memory);

/* Pool size for one render reset: `bevel_path_pool_num_states` keeping the frame reserve plus the
 * jitter slack free (`bevel_path_pool_sizing_reserve_bytes`, BEVEL: BV-B1-4). Returns
 * `stock_states` (never grows) while any device memory is host-mapped: growing could only push
 * more textures to the host. */
int64_t bevel_path_pool_frame_num_states(int64_t stock_states,
                                         int factor,
                                         size_t bytes_per_state,
                                         const BevelPathPoolMemory &memory);

/* Whether a re-check at a render reset re-allocates the pool from `current_states` to
 * `target_states` (`bevel_path_pool_frame_num_states` for `memory`, which counts the current pool
 * as free):
 * - shrink only when the current pool no longer leaves the frame reserve free
 *   (free - current * bytes_per_state < reserve), or to return to the stock size while device
 *   memory is host-mapped; a target a granule smaller from free-memory jitter keeps the pool;
 *   the pool is kept while it leaves the frame reserve free, even when it is above the half-free
 *   cap a fresh sizing would apply (`bevel_path_pool_num_states`);
 * - grow only by at least a quarter of the stock pool (an allocation per tile for a few states
 *   is not worth it). */
bool bevel_path_pool_should_reallocate(int64_t current_states,
                                       int64_t target_states,
                                       int64_t stock_states,
                                       size_t bytes_per_state,
                                       const BevelPathPoolMemory &memory);

/* BEVEL: BV-B1-4 begin */
/* Pressure handling (E2, 2026-12-10: another process took 3.2 GB right after the pool was sized;
 * the enlarged pool was over-committed by the driver and every sample ran 56-120x slower until
 * the next tile reset, 23 minutes later).
 *
 * - Sizing keeps `bevel_path_pool_jitter_slack_bytes` free on top of the frame reserve, and the
 *   re-checks shrink only below the frame reserve: free-memory jitter between two re-checks no
 *   longer re-allocates the pool (hysteresis band; the 1 GiB rule is never undercut).
 * - Between two chunks of one tile (`bevel_path_pool_chunk_num_states`) the pool is re-checked
 *   for pressure and may only shrink; it grows only at tile or frame resets.
 * - The stock count the pool falls back to is the session's unpressured stock count
 *   (`bevel_path_pool_stock_floor`), never stock's own pressure-halved count. */

/* Extra free memory a fresh sizing leaves above the frame reserve: 1/8 of the base reserve
 * (128 MiB on cards up to 10 GiB). Shrinking needs the reserve itself to be short, so jitter
 * smaller than this keeps the pool. */
size_t bevel_path_pool_jitter_slack_bytes(size_t total_bytes);

/* What a fresh sizing keeps free: the frame reserve plus the jitter slack. */
size_t bevel_path_pool_sizing_reserve_bytes(const BevelPathPoolMemory &memory);

/* The device is under pressure for an allocated pool of `pool_bytes`: Cycles placed more memory
 * in host-mapped memory than when the pool was allocated (`host_mapped_at_alloc`), or the pool no
 * longer leaves the frame reserve free (`memory.free_bytes` counts the pool as free). */
bool bevel_path_pool_under_pressure(size_t host_mapped_at_alloc,
                                    size_t pool_bytes,
                                    const BevelPathPoolMemory &memory);

/* Pool size for the next chunk of the same tile (no render reset): `current_states` unless the
 * device is under pressure (`bevel_path_pool_under_pressure`), then the smaller of the current
 * size and `bevel_path_pool_frame_num_states` (the stock floor while host-mapped). Never grows. */
int64_t bevel_path_pool_chunk_num_states(int64_t current_states,
                                         int64_t stock_states,
                                         int factor,
                                         size_t bytes_per_state,
                                         size_t host_mapped_at_alloc,
                                         const BevelPathPoolMemory &memory);

/* Pool size `target` capped by a between-chunks pressure shrink earlier in the same frame
 * (`shrink_cap`, 0 = none): never above the cap, never below `stock_states`. The cap lasts until
 * the next frame reset, not only until the next tile reset: an external process whose VRAM use
 * drops at a tile reset and rises again mid-tile would otherwise regrow the pool at every tile
 * reset and shrink it again at the next chunk. Growth waits for the next frame. */
int64_t bevel_path_pool_apply_shrink_cap(int64_t target, int64_t shrink_cap, int64_t stock_states);

/* Stock count the pool is based on: the largest stock count of the session (`session_stock`,
 * stock's own unpressured count, which stock keeps for the whole session) or `stock_now`
 * (`DeviceQueue::num_concurrent_states` right now, halved under pressure), whichever is larger,
 * as long as it fits in `free_bytes` (measured with the old pool freed, rounded down to
 * BEVEL_PATH_POOL_GRANULARITY). Never below `stock_now`.
 * The fit ignores the frame reserve on purpose (never goes below stock, which keeps its
 * session count and never frees its pool). Not a bug: do not add the reserve here. */
int64_t bevel_path_pool_stock_floor(int64_t session_stock,
                                    int64_t stock_now,
                                    size_t bytes_per_state,
                                    size_t free_bytes);

/* Render buffer bytes of the largest tile of the frame for a work whose buffer for the coming
 * tile is `next_bytes` (`next_pixels` pixels): scaled to `max_tile_pixels`, never below
 * `next_bytes`. The pool reserves the growth to it, so the per-tile buffer sizes (690 / 604 /
 * 39 / 34 MB at 4K tile 2048) do not make the pool grow on small tiles and shrink again at the
 * next frame. */
size_t bevel_path_pool_max_tile_buffer_bytes(size_t next_bytes,
                                             int64_t next_pixels,
                                             int64_t max_tile_pixels);
/* BEVEL: BV-B1-4 end */

/* Two Cycles device ids name the same GPU: equal, or one is the other plus a back-end suffix
 * (`CUDA_<name>_<pci>` and `CUDA_<name>_<pci>_OptiX`). */
bool bevel_path_pool_same_gpu(const string &id_a, const string &id_b);

/* Factor that actually applies on a device. Returns 1 (stock) when:
 * - factor <= 1,
 * - the device is not CUDA or OptiX (the measured backends with a driver-reported free-memory
 *   query; Metal already grows its own pool, HIP / oneAPI / CPU are unmeasured),
 * - the device drives a display without compute preemption (`DeviceInfo::display_device`):
 *   longer kernel launches risk a driver timeout (TDR),
 * - the stock CYCLES_CONCURRENT_STATES_FACTOR env var is set (any value, including 0): the stock
 *   override wins.
 * When `wddm_display_device` is true (a modern Windows WDDM GPU with compute preemption that has
 * an active monitor attached) and `explicit_bevel_env_override` is false, caps the factor at
 * `BEVEL_PATH_POOL_DISPLAY_CAP` (2x) for smooth desktop responsiveness and WDDM TDR safety. */
int bevel_path_pool_effective_factor(int factor,
                                     DeviceType device_type,
                                     bool display_device,
                                     bool stock_env_factor_set,
                                     bool wddm_display_device = false,
                                     bool explicit_bevel_env_override = false);

/* Number of path states for a pool `factor` times the stock count, limited by memory to the
 * smaller of:
 * - what fits in `free_bytes - reserve_bytes`,
 * - the stock pool plus at most 1/free_share_divisor of `free_bytes` for the extra states (1/2 by
 *   default for F12, 1/4 for interactive viewport, leaving room for other GPU applications),
 * at `bytes_per_state`. A memory-limited count is rounded down to a multiple of
 * BEVEL_PATH_POOL_GRANULARITY; the result is clamped to INT_MAX. Never returns less than
 * `stock_states`; factor <= 1 returns `stock_states` exactly. `free_bytes` is measured right
 * before the pool is allocated (the old pool already freed). */
int64_t bevel_path_pool_num_states(int64_t stock_states,
                                   int factor,
                                   size_t bytes_per_state,
                                   size_t free_bytes,
                                   size_t reserve_bytes,
                                   size_t free_share_divisor = 2);

/* BEVEL: BV-PATH-POOL-SLIM begin */
/* Number of shadow path states for a 0.5x split shadow pool with `max_main_states` main path
 * states and `stock_states` stock baseline states.
 * - Stock / non-enlarged pool (`max_main_states <= stock_states`): equals `max_main_states`
 *   (1:1 with main states).
 * - Enlarged Bevel split pool (`max_main_states > stock_states`): `max(max_main_states / 2,
 *   stock_states)` (never below stock). */
inline int bevel_path_pool_shadow_states(const int max_main_states, const int stock_states)
{
  if (max_main_states <= 0) {
    return 0;
  }
  if (stock_states <= 0 || max_main_states <= stock_states) {
    return max_main_states;
  }
  const int half_main = max_main_states / 2;
  return (half_main > stock_states) ? half_main : stock_states;
}

/* Applies an optional `BEVEL_PATH_POOL_FACTOR` environment override when `base_factor > 1`
 * (Bevel path pool enabled). Never modifies Stock mode (`base_factor <= 1`). */
inline int bevel_path_pool_apply_env_override(const int base_factor, const char *env_val)
{
  if (base_factor <= 1 || env_val == nullptr || env_val[0] == '\0') {
    return base_factor;
  }
  char *end = nullptr;
  const long parsed = std::strtol(env_val, &end, 10);
  if (end == env_val || *end != '\0' || parsed < 1 || parsed > 16) {
    return base_factor;
  }
  return int(parsed);
}

/* Returns true when `BEVEL_PATH_POOL_SHADOW_HALF` env override is enabled (non-empty and != "0")
 * to force 0.5x split shadow states for testing even when 1:1 fits in free VRAM. */
inline bool bevel_path_pool_shadow_half_override(const char *env_val)
{
  return env_val != nullptr && env_val[0] != '\0' && std::strcmp(env_val, "0") != 0;
}

/* Adaptive main + shadow path-pool sizing result. */
struct BevelPathPoolPlan {
  int64_t main_states = 0;
  int64_t shadow_states = 0;
  bool split_shadow = false;

  size_t pool_bytes(const size_t main_bytes_per_state,
                    const size_t shadow_bytes_per_state) const
  {
    return size_t(main_states) * main_bytes_per_state +
           size_t(shadow_states) * shadow_bytes_per_state;
  }
};

/* VRAM-pressure-adaptive sizing of `(main_states, shadow_states)`:
 * 1. When full `factor * stock_states` fits with 1:1 shadow (`shadow == main`), allocates 1:1
 *    shadow for peak throughput (unless `force_half_shadow` is set).
 * 2. When 1:1 shadow at `factor` does not fit the free-VRAM budget and `allow_split_shadow` is
 *    true, tries 0.5x split shadow (`shadow = max(main / 2, stock_states)`) at `factor` FIRST
 *    before shrinking `main_states`.
 * 3. Never goes below `stock_states` and never splits shadow when `main_states <= stock_states`. */
BevelPathPoolPlan bevel_path_pool_plan_states(int64_t stock_states,
                                              int factor,
                                              size_t main_bytes_per_state,
                                              size_t shadow_bytes_per_state,
                                              const BevelPathPoolMemory &memory,
                                              bool allow_split_shadow,
                                              bool force_half_shadow = false);

/* Apply an active between-chunks shrink cap to an adaptive path-pool plan. */
BevelPathPoolPlan bevel_path_pool_apply_shrink_cap(const BevelPathPoolPlan &plan,
                                                   int64_t shrink_cap,
                                                   int64_t stock_states);

/* Hysteresis check for re-allocating between two adaptive `(main, shadow)` plans at a reset. */
bool bevel_path_pool_plan_should_reallocate(const BevelPathPoolPlan &current,
                                            const BevelPathPoolPlan &target,
                                            int64_t stock_states,
                                            size_t main_bytes_per_state,
                                            size_t shadow_bytes_per_state,
                                            const BevelPathPoolMemory &memory,
                                            bool shrink_capped = false);
/* BEVEL: BV-PATH-POOL-SLIM end */

CCL_NAMESPACE_END
