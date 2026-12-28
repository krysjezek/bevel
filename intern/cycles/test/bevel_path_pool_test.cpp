/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B1-4 -- larger GPU path-state pool for final renders. */

#include <algorithm>
#include <climits>

#include <gtest/gtest.h>

#include "integrator/bevel_path_pool.h"
#include "scene/integrator.h"
#include "test/bevel_test_util.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;

/* RTX 3080 stock pool from experiment E4: 1,671,168 states, ~600 MB. */
constexpr int64_t STOCK_STATES = 1671168;
constexpr size_t STATE_BYTES = 384;

}  // namespace

TEST(bevel_path_pool, reserve_is_max_of_1gib_and_10_percent)
{
  EXPECT_EQ(bevel_path_pool_reserve_bytes(0), GiB);
  EXPECT_EQ(bevel_path_pool_reserve_bytes(8 * GiB), GiB);
  EXPECT_EQ(bevel_path_pool_reserve_bytes(10 * GiB), GiB);
  EXPECT_EQ(bevel_path_pool_reserve_bytes(16 * GiB), 16 * GiB / 10);
  EXPECT_EQ(bevel_path_pool_reserve_bytes(24 * GiB), 24 * GiB / 10);
}

TEST(bevel_path_pool, factor_one_is_stock_exactly)
{
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 1, STATE_BYTES, 20 * GiB, GiB), STOCK_STATES);
  /* Odd stock counts are passed through untouched. */
  EXPECT_EQ(bevel_path_pool_num_states(123457, 1, STATE_BYTES, 20 * GiB, GiB), 123457);
  /* Non-positive factors behave as stock too. */
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 0, STATE_BYTES, 20 * GiB, GiB), STOCK_STATES);
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, -3, STATE_BYTES, 20 * GiB, GiB),
            STOCK_STATES);
}

TEST(bevel_path_pool, factor_four_with_ample_vram_is_four_times_stock)
{
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, 9 * GiB, GiB),
            4 * STOCK_STATES);
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 2, STATE_BYTES, 9 * GiB, GiB),
            2 * STOCK_STATES);
}

TEST(bevel_path_pool, tight_vram_gives_largest_count_that_fits)
{
  /* 2 GiB free, 1 GiB reserve: 1 GiB budget fits 2,796,202 states of 384 bytes. The result is
   * rounded down to a multiple of 65536 so sort partitions divide evenly. */
  const size_t free_bytes = 2 * GiB;
  const size_t reserve = GiB;
  const int64_t n = bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, free_bytes, reserve);
  EXPECT_GT(n, STOCK_STATES);
  EXPECT_LT(n, 4 * STOCK_STATES);
  EXPECT_LE(size_t(n) * STATE_BYTES, free_bytes - reserve);
  EXPECT_EQ(n % BEVEL_PATH_POOL_GRANULARITY, 0);
  EXPECT_EQ(n,
            (int64_t((free_bytes - reserve) / STATE_BYTES) / BEVEL_PATH_POOL_GRANULARITY) *
                BEVEL_PATH_POOL_GRANULARITY);
}

TEST(bevel_path_pool, extra_states_use_at_most_half_the_free_vram)
{
  /* 1 KiB states: stock pool 1.6 GiB, 4x target 6.4 GiB. 8 GiB free, 1 GiB reserve: the reserve
   * alone would allow the full target (7 GiB budget), but the extra states may only take half of
   * free VRAM (4 GiB) by default (`free_share_divisor = 2`). */
  const size_t state_bytes = 1024;
  const size_t free_bytes = 8 * GiB;
  const int64_t n = bevel_path_pool_num_states(STOCK_STATES, 4, state_bytes, free_bytes, GiB);
  EXPECT_LT(n, 4 * STOCK_STATES);
  EXPECT_GT(n, STOCK_STATES);
  EXPECT_LE(size_t(n - STOCK_STATES) * state_bytes, free_bytes / 2);
  EXPECT_EQ(n % BEVEL_PATH_POOL_GRANULARITY, 0);
  EXPECT_EQ(
      n,
      ((STOCK_STATES + int64_t((free_bytes / 2) / state_bytes)) / BEVEL_PATH_POOL_GRANULARITY) *
          BEVEL_PATH_POOL_GRANULARITY);
  /* The reserve still wins when it leaves more free (see
   * tight_vram_gives_largest_count_that_fits), and ample VRAM still gives the full target. */
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, state_bytes, 20 * GiB, GiB),
            4 * STOCK_STATES);
}

TEST(bevel_path_pool, never_below_stock)
{
  /* Budget fits a little more than stock, but rounding to the granularity would go below: keep
   * stock. */
  const size_t budget = size_t(STOCK_STATES + 1000) * STATE_BYTES;
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, budget + GiB, GiB),
            STOCK_STATES);
  /* Budget fits less than stock. */
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, GiB + 100 * MiB, GiB),
            STOCK_STATES);
}

TEST(bevel_path_pool, vram_too_small_even_for_stock_returns_stock)
{
  /* Free memory below the reserve: never shrink, stock's own sizing applies. */
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, 512 * MiB, GiB),
            STOCK_STATES);
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, STATE_BYTES, 0, GiB), STOCK_STATES);
  /* A stock count that was already shrunk by stock's own fit stays as it is. */
  EXPECT_EQ(bevel_path_pool_num_states(65536, 4, STATE_BYTES, 0, GiB), 65536);
}

TEST(bevel_path_pool, degenerate_inputs_return_stock)
{
  EXPECT_EQ(bevel_path_pool_num_states(STOCK_STATES, 4, 0, 20 * GiB, GiB), STOCK_STATES);
  EXPECT_EQ(bevel_path_pool_num_states(0, 4, STATE_BYTES, 20 * GiB, GiB), 0);
}

TEST(bevel_path_pool, clamped_to_int_max)
{
  const int64_t stock = int64_t(INT_MAX) / 2 + 1;
  const int64_t n = bevel_path_pool_num_states(stock, 4, 1, size_t(1) << 40, GiB);
  EXPECT_LE(n, int64_t(INT_MAX));
  EXPECT_GE(n, stock);
}

TEST(bevel_path_pool, effective_factor_backend_and_env_precedence)
{
  /* Measured backends with a driver-reported free-memory query. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, false, false), 4);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, false), 4);
  /* Everything else is a no-op (stock size). */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_METAL, false, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_HIP, false, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_ONEAPI, false, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CPU, false, false), 1);
  /* The stock CYCLES_CONCURRENT_STATES_FACTOR env var wins: Bevel steps aside. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, true), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, false, true), 1);
  /* Off / invalid factor. */
  EXPECT_EQ(bevel_path_pool_effective_factor(1, DEVICE_OPTIX, false, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(0, DEVICE_OPTIX, false, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(-2, DEVICE_CUDA, false, false), 1);
}

TEST(bevel_path_pool, display_device_keeps_stock_size)
{
  /* A GPU that drives a display risks a driver timeout (TDR) on longer launches: stock size. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, true, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, true, false), 1);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, true, true), 1);
  /* And the sizing function then returns stock exactly. */
  EXPECT_EQ(
      bevel_path_pool_num_states(STOCK_STATES,
                                 bevel_path_pool_effective_factor(4, DEVICE_OPTIX, true, false),
                                 STATE_BYTES,
                                 20 * GiB,
                                 GiB),
      STOCK_STATES);
}

TEST(bevel_path_pool, wddm_display_device_caps_to_2x_unless_overridden)
{
  /* Modern Windows WDDM GPU driving an active monitor (display_device=false,
   * wddm_display_device=true): default 4x is safely capped to BEVEL_PATH_POOL_DISPLAY_CAP (2x)
   * for desktop responsiveness / WDDM TDR safety. */
  EXPECT_EQ(BEVEL_PATH_POOL_DISPLAY_CAP, 2);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, false, false, true, false), 2);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, false, true, false), 2);
  /* Smaller factors stay as requested. */
  EXPECT_EQ(bevel_path_pool_effective_factor(2, DEVICE_OPTIX, false, false, true, false), 2);
  /* Explicit BEVEL_PATH_POOL_FACTOR override bypasses the WDDM display cap. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, false, false, true, true), 4);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, false, true, true), 4);
  /* Headless / non-display GPU keeps full 4x by default. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_CUDA, false, false, false, false), 4);
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, false, false, false), 4);
  /* Legacy non-preempting display_device still forces stock 1x even with explicit override. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, true, false, true, true), 1);
  /* Stock CYCLES_CONCURRENT_STATES_FACTOR still wins over everything. */
  EXPECT_EQ(bevel_path_pool_effective_factor(4, DEVICE_OPTIX, false, true, true, true), 1);
}

/* Per-reset sizing (E1 fix, 2026-12-09). Device numbers are from a 4K interior benchmark on RTX 3080 at
 * 3840x2160, tile 2048, OIDN GPU, persistent data (E1 debug log). */
namespace {

constexpr int64_t PIXELS_4K = int64_t(3840) * 2160;
constexpr size_t TOTAL_3080 = 10 * GiB;
/* "2.54G of 5.37G free" at the first pool sizing. */
constexpr size_t FREE_FRAME1 = size_t(5.37 * double(GiB));
/* OIDN GPU stays resident with about 1.6 GB after the first full-frame denoise. */
constexpr size_t OIDN_RESIDENT = size_t(1.6e9);
/* First tile render buffer (2048 + overscan), allocated right after the pool. */
constexpr size_t TILE_BUFFER = 724241088;
/* Full-frame render buffer (3840x2160, 43 floats per pixel). */
constexpr size_t FULL_BUFFER = 1426636800;

BevelPathPoolMemory memory_3080(const bool tiled, const bool resident, const size_t free_bytes)
{
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = free_bytes;
  memory.pending_buffer_bytes = tiled ? TILE_BUFFER : FULL_BUFFER;
  memory.tiled = tiled;
  memory.gpu_denoiser = true;
  memory.denoiser_resident = resident;
  memory.denoise_pixels = PIXELS_4K;
  memory.full_frame_buffer_bytes = FULL_BUFFER;
  return memory;
}

}  // namespace

TEST(bevel_path_pool, denoiser_reserve_off_without_gpu_denoiser)
{
  BevelPathPoolMemory memory = memory_3080(false, false, FREE_FRAME1);
  memory.gpu_denoiser = false;
  memory.denoiser_copies_buffer = true;
  EXPECT_EQ(bevel_path_pool_denoiser_reserve_bytes(memory), size_t(0));
  /* Without a denoiser the frame reserve is the Block 1 reserve plus the pending buffer. */
  EXPECT_EQ(bevel_path_pool_frame_reserve_bytes(memory),
            bevel_path_pool_reserve_bytes(TOTAL_3080) + FULL_BUFFER);
}

TEST(bevel_path_pool, denoiser_reserve_first_run_covers_measured_peak)
{
  const BevelPathPoolMemory memory = memory_3080(false, false, FREE_FRAME1);
  const size_t reserve = bevel_path_pool_denoiser_reserve_bytes(memory);
  /* Measured 2.4 GB peak at 3840x2160. */
  EXPECT_GE(reserve, size_t(2.4e9));
  EXPECT_EQ(reserve, size_t(PIXELS_4K) * BEVEL_PATH_POOL_DENOISER_PEAK_BYTES_PER_PIXEL);
  /* Scales with the denoised pixels. */
  BevelPathPoolMemory hd = memory;
  hd.denoise_pixels = PIXELS_4K / 4;
  EXPECT_EQ(bevel_path_pool_denoiser_reserve_bytes(hd), reserve / 4);
}

TEST(bevel_path_pool, denoiser_reserve_resident_is_the_extra_only)
{
  const BevelPathPoolMemory memory = memory_3080(false, true, FREE_FRAME1);
  const size_t reserve = bevel_path_pool_denoiser_reserve_bytes(memory);
  EXPECT_EQ(reserve, size_t(PIXELS_4K) * BEVEL_PATH_POOL_DENOISER_RESIDENT_EXTRA_BYTES_PER_PIXEL);
  /* Measured peak minus resident: about 0.75 GB. */
  EXPECT_GE(reserve, size_t(0.75e9));
  EXPECT_LT(reserve, bevel_path_pool_denoiser_reserve_bytes(memory_3080(false, false, 0)));
}

TEST(bevel_path_pool, denoiser_reserve_tiled_is_zero_pool_released_first)
{
  /* A tiled render denoises the full frame after the pool is released. */
  EXPECT_EQ(bevel_path_pool_denoiser_reserve_bytes(memory_3080(true, false, FREE_FRAME1)),
            size_t(0));
  EXPECT_EQ(bevel_path_pool_denoiser_reserve_bytes(memory_3080(true, true, FREE_FRAME1)),
            size_t(0));
}

TEST(bevel_path_pool, denoiser_reserve_adds_the_buffer_copy)
{
  BevelPathPoolMemory memory = memory_3080(false, true, FREE_FRAME1);
  const size_t in_place = bevel_path_pool_denoiser_reserve_bytes(memory);
  memory.denoiser_copies_buffer = true;
  EXPECT_EQ(bevel_path_pool_denoiser_reserve_bytes(memory), in_place + FULL_BUFFER);
}

TEST(bevel_path_pool, frame_reserve_is_base_plus_pending_buffer_plus_denoiser)
{
  const BevelPathPoolMemory memory = memory_3080(false, false, FREE_FRAME1);
  EXPECT_EQ(bevel_path_pool_frame_reserve_bytes(memory),
            bevel_path_pool_reserve_bytes(TOTAL_3080) + FULL_BUFFER +
                bevel_path_pool_denoiser_reserve_bytes(memory));
  const BevelPathPoolMemory tiled = memory_3080(true, false, FREE_FRAME1);
  EXPECT_EQ(bevel_path_pool_frame_reserve_bytes(tiled),
            bevel_path_pool_reserve_bytes(TOTAL_3080) + TILE_BUFFER);
}

TEST(bevel_path_pool, frame_without_denoiser_or_pending_buffer_is_block1_sizing)
{
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = FREE_FRAME1;
  EXPECT_EQ(
      bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, memory),
      bevel_path_pool_num_states(
          STOCK_STATES, 4, STATE_BYTES, FREE_FRAME1, bevel_path_pool_reserve_bytes(TOTAL_3080)));
  EXPECT_EQ(bevel_path_pool_frame_num_states(STOCK_STATES, 1, STATE_BYTES, memory), STOCK_STATES);
}

TEST(bevel_path_pool, frame_untiled_with_denoiser_is_smaller_than_tiled)
{
  const int64_t tiled = bevel_path_pool_frame_num_states(
      STOCK_STATES, 4, STATE_BYTES, memory_3080(true, false, FREE_FRAME1));
  const int64_t untiled = bevel_path_pool_frame_num_states(
      STOCK_STATES, 4, STATE_BYTES, memory_3080(false, false, FREE_FRAME1));
  EXPECT_LT(untiled, tiled);
  EXPECT_GE(untiled, STOCK_STATES);
}

TEST(bevel_path_pool, frame_host_mapped_memory_keeps_stock)
{
  BevelPathPoolMemory memory = memory_3080(true, true, 20 * GiB);
  memory.total_bytes = 24 * GiB;
  EXPECT_EQ(bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, memory),
            4 * STOCK_STATES);
  memory.host_mapped_bytes = 64 * MiB;
  EXPECT_EQ(bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, memory), STOCK_STATES);
}

TEST(bevel_path_pool, frame2_recheck_shrinks_the_pool_3080_home_tiled)
{
  /* Frame 1: OIDN not created yet. */
  const BevelPathPoolMemory frame1 = memory_3080(true, false, FREE_FRAME1);
  const int64_t n1 = bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, frame1);
  /* Frame 2: OIDN resident since the frame-1 full-frame denoise. */
  const BevelPathPoolMemory frame2 = memory_3080(true, true, FREE_FRAME1 - OIDN_RESIDENT);
  const int64_t n2 = bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, frame2);
  EXPECT_LT(n2, n1);
  /* Both still above stock: the speed-up stays. */
  EXPECT_GT(n2, STOCK_STATES);
  /* What is left after the pool covers the frame reserve on both frames. */
  EXPECT_GE(frame1.free_bytes - size_t(n1) * STATE_BYTES,
            bevel_path_pool_frame_reserve_bytes(frame1));
  EXPECT_GE(frame2.free_bytes - size_t(n2) * STATE_BYTES,
            bevel_path_pool_frame_reserve_bytes(frame2));
  /* The frame-1 pool no longer leaves the frame-2 reserve: the re-check re-allocates. */
  EXPECT_LT(frame2.free_bytes - size_t(n1) * STATE_BYTES,
            bevel_path_pool_frame_reserve_bytes(frame2));
  EXPECT_TRUE(bevel_path_pool_should_reallocate(n1, n2, STOCK_STATES, STATE_BYTES, frame2));
}

TEST(bevel_path_pool, should_reallocate_shrinks_only_when_the_reserve_is_short)
{
  /* 12 GiB free (current pool counted as free), 1 GiB base reserve, nothing pending: a 4x pool
   * (2.4 GiB) leaves plenty. */
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = 12 * GiB;
  const int64_t pool = 4 * STOCK_STATES;
  EXPECT_FALSE(bevel_path_pool_should_reallocate(pool, pool, STOCK_STATES, STATE_BYTES, memory));
  EXPECT_FALSE(bevel_path_pool_should_reallocate(
      STOCK_STATES, STOCK_STATES, STOCK_STATES, STATE_BYTES, memory));
  /* Free-memory jitter makes the target one granule smaller: the pool still leaves the reserve,
   * keep it (no free + re-allocate of GBs per tile). */
  EXPECT_FALSE(bevel_path_pool_should_reallocate(
      pool, pool - BEVEL_PATH_POOL_GRANULARITY, STOCK_STATES, STATE_BYTES, memory));
  /* The current pool would eat into the reserve: shrink, even by one granule. */
  BevelPathPoolMemory tight = memory;
  tight.free_bytes = size_t(pool) * STATE_BYTES + GiB - MiB;
  EXPECT_TRUE(bevel_path_pool_should_reallocate(
      pool, pool - BEVEL_PATH_POOL_GRANULARITY, STOCK_STATES, STATE_BYTES, tight));
  /* Free below the pool itself. */
  tight.free_bytes = size_t(pool) * STATE_BYTES / 2;
  EXPECT_TRUE(
      bevel_path_pool_should_reallocate(pool, STOCK_STATES, STOCK_STATES, STATE_BYTES, tight));
  /* Host-mapped memory: back to the stock size. */
  BevelPathPoolMemory mapped = memory;
  mapped.host_mapped_bytes = 64 * MiB;
  EXPECT_TRUE(
      bevel_path_pool_should_reallocate(pool, STOCK_STATES, STOCK_STATES, STATE_BYTES, mapped));
  EXPECT_FALSE(bevel_path_pool_should_reallocate(
      STOCK_STATES, STOCK_STATES, STOCK_STATES, STATE_BYTES, mapped));
}

/* BEVEL: BV-B1-4 begin */
TEST(bevel_path_pool, reset_recheck_counts_queued_paths_and_keeps_an_exact_fit_pool)
{
  /* Untiled render on the 3080: the pool is memory-limited and lands exactly on a granule, so it
   * leaves exactly the sizing reserve free (base reserve + jitter slack, no rounding slack). Per
   * state: 380 bytes of state arrays plus the 4-byte `queued_paths_` index (STATE_BYTES). */
  const size_t soa_bytes_per_state = STATE_BYTES - sizeof(int);
  const int64_t n = 64 * BEVEL_PATH_POOL_GRANULARITY;
  BevelPathPoolMemory alloc;
  alloc.total_bytes = TOTAL_3080;
  alloc.free_bytes = bevel_path_pool_sizing_reserve_bytes(alloc) + size_t(n) * STATE_BYTES;
  ASSERT_EQ(bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, alloc), n);

  /* Next frame, nothing else changed: the driver reports the pool and the index as used. */
  const size_t driver_free = alloc.free_bytes - size_t(n) * STATE_BYTES;
  BevelPathPoolMemory reset = alloc;
  reset.free_bytes = driver_free + bevel_path_pool_freeable_bytes(size_t(n) * soa_bytes_per_state,
                                                                  size_t(n) * sizeof(int));
  /* The re-check sees the same memory the pool was sized with: same target, no re-allocation
   * (counting only the state arrays made it shrink and re-allocate ~1.6 GB every frame). */
  EXPECT_EQ(reset.free_bytes, alloc.free_bytes);
  const int64_t target = bevel_path_pool_frame_num_states(STOCK_STATES, 4, STATE_BYTES, reset);
  EXPECT_EQ(target, n);
  EXPECT_FALSE(bevel_path_pool_should_reallocate(n, target, STOCK_STATES, STATE_BYTES, reset));
}
/* BEVEL: BV-B1-4 end */

TEST(bevel_path_pool, should_reallocate_grows_by_a_quarter_of_stock)
{
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = 12 * GiB;
  /* Small growth: keep the pool. */
  EXPECT_FALSE(bevel_path_pool_should_reallocate(2 * STOCK_STATES,
                                                 2 * STOCK_STATES + BEVEL_PATH_POOL_GRANULARITY,
                                                 STOCK_STATES,
                                                 STATE_BYTES,
                                                 memory));
  /* Growth by a quarter of stock or more. */
  EXPECT_TRUE(bevel_path_pool_should_reallocate(
      2 * STOCK_STATES, 2 * STOCK_STATES + STOCK_STATES / 4, STOCK_STATES, STATE_BYTES, memory));
  EXPECT_TRUE(bevel_path_pool_should_reallocate(
      STOCK_STATES, 4 * STOCK_STATES, STOCK_STATES, STATE_BYTES, memory));
}

TEST(bevel_path_pool, pending_buffer_is_the_growth_of_the_next_tile_buffer)
{
  /* Frame 1, first tile: nothing on the device yet, the whole tile buffer is pending. */
  EXPECT_EQ(bevel_path_pool_pending_buffer_bytes(TILE_BUFFER, 0, false), TILE_BUFFER);
  /* Same size as the buffer on the device: it is kept, nothing pending. */
  EXPECT_EQ(bevel_path_pool_pending_buffer_bytes(TILE_BUFFER, TILE_BUFFER, true), size_t(0));
  /* Next frame after a small last tile (34 MB -> 690 MB): the old one is freed first. */
  EXPECT_EQ(bevel_path_pool_pending_buffer_bytes(TILE_BUFFER, 35833792, true),
            TILE_BUFFER - 35833792);
  /* A smaller next tile frees memory: nothing pending. */
  EXPECT_EQ(bevel_path_pool_pending_buffer_bytes(40941504, TILE_BUFFER, true), size_t(0));
  /* A host-only buffer of another size does not count as allocated. */
  EXPECT_EQ(bevel_path_pool_pending_buffer_bytes(FULL_BUFFER, TILE_BUFFER, false), FULL_BUFFER);
}

TEST(bevel_path_pool, same_gpu_ids)
{
  const string cuda = "CUDA_NVIDIA GeForce RTX 3080_0000:01:00";
  const string optix = "CUDA_NVIDIA GeForce RTX 3080_0000:01:00_OptiX";
  EXPECT_TRUE(bevel_path_pool_same_gpu(optix, optix));
  EXPECT_TRUE(bevel_path_pool_same_gpu(cuda, optix));
  EXPECT_TRUE(bevel_path_pool_same_gpu(optix, cuda));
  EXPECT_FALSE(bevel_path_pool_same_gpu(optix, "CUDA_NVIDIA GeForce RTX 3080_0000:02:00_OptiX"));
  EXPECT_FALSE(bevel_path_pool_same_gpu(cuda, "CUDA_NVIDIA GeForce RTX 3080_0000:01:001"));
  EXPECT_FALSE(bevel_path_pool_same_gpu("", optix));
  EXPECT_FALSE(bevel_path_pool_same_gpu("CPU", optix));
}

TEST(bevel_path_pool, integrator_socket_defaults_to_stock)
{
  EXPECT_EQ(bevel_socket_default<int>(Integrator::get_node_type(), "bevel_path_pool_factor"), 1);
  Integrator integrator;
  EXPECT_EQ(integrator.get_bevel_path_pool_factor(), 1);
}

/* BEVEL: BV-B1-4 begin */
/* Pressure handling (10 GB GPU, 4K render, tile 2048). */
namespace {

/* "concurrent states 1671168 -> 5439488 (factor 4, 2.07G of 3.72G free, reserve 1.64G, tiled,
 * GPU denoiser resident)": 2.07 GiB / 5,439,488 states. */
constexpr size_t E2_STATE_BYTES = 408;
constexpr size_t E2_FREE_AT_SIZING = size_t(3.72 * double(GiB));
constexpr int64_t E2_POOL = 5439488;
/* Tile 1 buffer after the frame's last (34 MiB) tile: the pending growth in the 1.64G reserve. */
constexpr size_t E2_LAST_TILE_BUFFER = 35833792;
/* Per-tile render buffers of a 4K frame at tile 2048 (690 / 604 / 39 / 34 MiB). */
constexpr size_t E2_TILE_BUFFERS[4] = {TILE_BUFFER, 633339904, 40941504, E2_LAST_TILE_BUFFER};
/* With the hog: the card is full, about 200 MiB free as the driver reports it. */
constexpr size_t E2_DRIVER_FREE_WITH_HOG = 200 * MiB;

BevelPathPoolMemory e2_tile_memory(const size_t free_bytes, const size_t pending_bytes)
{
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = free_bytes;
  memory.pending_buffer_bytes = pending_bytes;
  memory.tiled = true;
  memory.gpu_denoiser = true;
  memory.denoiser_resident = true;
  memory.denoise_pixels = PIXELS_4K;
  memory.full_frame_buffer_bytes = FULL_BUFFER;
  return memory;
}

}  // namespace

TEST(bevel_path_pool, jitter_slack_is_an_eighth_of_the_base_reserve)
{
  EXPECT_EQ(bevel_path_pool_jitter_slack_bytes(TOTAL_3080), 128 * MiB);
  EXPECT_EQ(bevel_path_pool_jitter_slack_bytes(8 * GiB), 128 * MiB);
  EXPECT_EQ(bevel_path_pool_jitter_slack_bytes(24 * GiB),
            bevel_path_pool_reserve_bytes(24 * GiB) / 8);
  const BevelPathPoolMemory memory = e2_tile_memory(E2_FREE_AT_SIZING, 0);
  EXPECT_EQ(bevel_path_pool_sizing_reserve_bytes(memory),
            bevel_path_pool_frame_reserve_bytes(memory) + 128 * MiB);
}

TEST(bevel_path_pool, sizing_leaves_the_slack_above_the_frame_reserve)
{
  /* The E2 sizing: same inputs, the pool now leaves the reserve plus the slack free. */
  const BevelPathPoolMemory memory = e2_tile_memory(E2_FREE_AT_SIZING,
                                                    TILE_BUFFER - E2_LAST_TILE_BUFFER);
  const int64_t n = bevel_path_pool_frame_num_states(STOCK_STATES, 4, E2_STATE_BYTES, memory);
  EXPECT_LT(n, E2_POOL);
  EXPECT_GT(n, STOCK_STATES);
  EXPECT_GE(memory.free_bytes - size_t(n) * E2_STATE_BYTES,
            bevel_path_pool_sizing_reserve_bytes(memory));
}

TEST(bevel_path_pool, pressure_detects_host_mapped_growth_and_a_short_reserve)
{
  const size_t pool_bytes = size_t(E2_POOL) * E2_STATE_BYTES;
  /* Frame 365 (no hog), mid-tile: the pool leaves the reserve free, nothing host-mapped. */
  const BevelPathPoolMemory calm = e2_tile_memory(pool_bytes + GiB + 160 * MiB, 0);
  EXPECT_FALSE(bevel_path_pool_under_pressure(0, pool_bytes, calm));
  /* Host-mapped memory that was there when the pool was allocated is not new pressure. */
  BevelPathPoolMemory old_mapped = calm;
  old_mapped.host_mapped_bytes = 192 * MiB;
  EXPECT_FALSE(bevel_path_pool_under_pressure(192 * MiB, pool_bytes, old_mapped));
  /* 0 -> 64 MiB host-mapped (E2 chunk 1 end: `full_image_byte4_007` moved). */
  BevelPathPoolMemory spilled = calm;
  spilled.host_mapped_bytes = 64 * MiB;
  EXPECT_TRUE(bevel_path_pool_under_pressure(0, pool_bytes, spilled));
  /* E2 with the hog: free (pool counted) is 2.07G + 200 MiB, the pool leaves 200 MiB < 1 GiB. */
  const BevelPathPoolMemory hog = e2_tile_memory(E2_DRIVER_FREE_WITH_HOG + pool_bytes, 0);
  EXPECT_TRUE(bevel_path_pool_under_pressure(0, pool_bytes, hog));
  /* Exactly the frame reserve left: not under pressure (the slack may be used up). */
  const BevelPathPoolMemory edge = e2_tile_memory(pool_bytes + GiB, 0);
  EXPECT_FALSE(bevel_path_pool_under_pressure(0, pool_bytes, edge));
  const BevelPathPoolMemory short1 = e2_tile_memory(pool_bytes + GiB - 1, 0);
  EXPECT_TRUE(bevel_path_pool_under_pressure(0, pool_bytes, short1));
}

TEST(bevel_path_pool, chunk_recheck_shrinks_to_stock_mid_tile_e2)
{
  const size_t pool_bytes = size_t(E2_POOL) * E2_STATE_BYTES;
  /* E2 frame 366 after chunk 1 (31 samples, 460 s): card full, 64 MiB host-mapped. */
  BevelPathPoolMemory memory = e2_tile_memory(E2_DRIVER_FREE_WITH_HOG + pool_bytes, 0);
  memory.host_mapped_bytes = 64 * MiB;
  EXPECT_EQ(bevel_path_pool_chunk_num_states(E2_POOL, STOCK_STATES, 4, E2_STATE_BYTES, 0, memory),
            STOCK_STATES);
  /* Before any host move: the reserve is short, shrink to what leaves it free (and well below
   * the pool the hog over-committed). */
  memory.host_mapped_bytes = 0;
  const int64_t n = bevel_path_pool_chunk_num_states(
      E2_POOL, STOCK_STATES, 4, E2_STATE_BYTES, 0, memory);
  EXPECT_LT(n, E2_POOL);
  EXPECT_GE(n, STOCK_STATES);
  EXPECT_GE(memory.free_bytes - size_t(n) * E2_STATE_BYTES,
            bevel_path_pool_frame_reserve_bytes(memory));
}

TEST(bevel_path_pool, chunk_recheck_never_grows)
{
  /* Plenty of free memory between two chunks: the pool keeps its size (growth waits for a tile
   * or frame reset). */
  BevelPathPoolMemory memory = e2_tile_memory(12 * GiB, 0);
  memory.total_bytes = 24 * GiB;
  EXPECT_EQ(bevel_path_pool_chunk_num_states(
                2 * STOCK_STATES, STOCK_STATES, 4, E2_STATE_BYTES, 0, memory),
            2 * STOCK_STATES);
  /* Under pressure with a stock-size pool: stays stock (the floor). */
  BevelPathPoolMemory full = e2_tile_memory(E2_DRIVER_FREE_WITH_HOG, 0);
  full.host_mapped_bytes = 64 * MiB;
  EXPECT_EQ(
      bevel_path_pool_chunk_num_states(STOCK_STATES, STOCK_STATES, 4, E2_STATE_BYTES, 0, full),
      STOCK_STATES);
  /* A short reserve while a fresh sizing would give more than the current pool (the half-free
   * cap and the slack differ from the shrink rule): never grows between chunks. */
  const int64_t current = STOCK_STATES + BEVEL_PATH_POOL_GRANULARITY;
  BevelPathPoolMemory tight = e2_tile_memory(size_t(current) * E2_STATE_BYTES + GiB - MiB, 0);
  EXPECT_LE(bevel_path_pool_chunk_num_states(current, STOCK_STATES, 4, E2_STATE_BYTES, 0, tight),
            current);
}

TEST(bevel_path_pool, stock_floor_is_the_unpressured_session_count)
{
  /* E2 tile 2 reset: stock's own count was halved ("1671168 -> 835584 (321.94M of 1.08G free)").
   * The pool goes back to the session's stock count, which fits in the 1.08G. */
  const size_t free_bytes = size_t(1.08 * double(GiB));
  EXPECT_EQ(bevel_path_pool_stock_floor(STOCK_STATES, 835584, E2_STATE_BYTES, free_bytes),
            STOCK_STATES);
  /* First sizing of the session: the count itself. */
  EXPECT_EQ(bevel_path_pool_stock_floor(0, STOCK_STATES, E2_STATE_BYTES, 9 * GiB), STOCK_STATES);
  /* Not enough free for the full count: as much as fits (granule-rounded), never below now. */
  const int64_t partial = bevel_path_pool_stock_floor(
      STOCK_STATES, 835584, E2_STATE_BYTES, 512 * MiB);
  EXPECT_EQ(partial % BEVEL_PATH_POOL_GRANULARITY, 0);
  EXPECT_LE(size_t(partial) * E2_STATE_BYTES, 512 * MiB);
  EXPECT_GT(partial, 835584);
  EXPECT_LT(partial, STOCK_STATES);
  EXPECT_EQ(bevel_path_pool_stock_floor(STOCK_STATES, 835584, E2_STATE_BYTES, 100 * MiB), 835584);
  /* A larger count now is taken as it is. */
  EXPECT_EQ(bevel_path_pool_stock_floor(835584, STOCK_STATES, E2_STATE_BYTES, 0), STOCK_STATES);
  /* The E2 tile-2 re-size with the floor: host-mapped memory gives the real stock count, not
   * stock's pressure-halved one (which stuck for frames 367-383). */
  BevelPathPoolMemory memory = e2_tile_memory(free_bytes, 0);
  memory.host_mapped_bytes = 192 * MiB;
  const int64_t floor_states = bevel_path_pool_stock_floor(
      STOCK_STATES, 835584, E2_STATE_BYTES, free_bytes);
  EXPECT_EQ(bevel_path_pool_frame_num_states(floor_states, 4, E2_STATE_BYTES, memory),
            STOCK_STATES);
}

TEST(bevel_path_pool, max_tile_buffer_scales_to_the_largest_tile)
{
  const int64_t tile_pixels = int64_t(2056) * 2056;
  const int64_t sliver_pixels = int64_t(2056) * 116;
  /* The largest tile itself. */
  EXPECT_EQ(bevel_path_pool_max_tile_buffer_bytes(TILE_BUFFER, tile_pixels, tile_pixels),
            TILE_BUFFER);
  /* A sliver: the largest tile's bytes. */
  const size_t sliver_bytes = size_t(sliver_pixels) * 43 * 4;
  EXPECT_EQ(bevel_path_pool_max_tile_buffer_bytes(sliver_bytes, sliver_pixels, tile_pixels),
            size_t(tile_pixels) * 43 * 4);
  /* Never below the coming tile; degenerate pixel counts keep it. */
  EXPECT_EQ(bevel_path_pool_max_tile_buffer_bytes(TILE_BUFFER, tile_pixels, sliver_pixels),
            TILE_BUFFER);
  EXPECT_EQ(bevel_path_pool_max_tile_buffer_bytes(TILE_BUFFER, 0, tile_pixels), TILE_BUFFER);
}

TEST(bevel_path_pool, no_realloc_on_jitter_over_tiled_frames)
{
  /* Frame-365 behaviour without pressure: 4 tiles per frame, the pool is re-checked at every tile
   * reset (the release before the full-frame denoise is a separate per-frame step, not modelled
   * here). VRAM the render may use with the pool counted as free: the E2 sizing (3.72G free with
   * the last tile's 34 MiB buffer on the device). The driver's free memory jitters by up to
   * +-50 MiB between two re-checks. Before the fix the pool re-allocated on most tiles. */
  const size_t avail = E2_FREE_AT_SIZING + E2_LAST_TILE_BUFFER;
  const int64_t jitter_mib[] = {0,   -50, 37, -21, 50,  -44, 12,  -50, 29, 3,
                                -37, 44,  -8, 50,  -50, 21,  -29, 0,   46, -50};
  int64_t pool = 0;
  int reallocs = 0;
  int step = 0;
  size_t current_buffer = E2_LAST_TILE_BUFFER;
  for (int frame = 0; frame < 5; frame++) {
    for (int tile = 0; tile < 4; tile++, step++) {
      const size_t next_buffer = E2_TILE_BUFFERS[tile];
      const int64_t jitter = jitter_mib[step % 20] * int64_t(MiB);
      const size_t free_bytes = size_t(int64_t(avail - current_buffer) + jitter);
      /* The pool reserves the growth to the frame's largest tile buffer. */
      const size_t max_tile = bevel_path_pool_max_tile_buffer_bytes(
          next_buffer, int64_t(next_buffer), int64_t(TILE_BUFFER));
      const BevelPathPoolMemory memory = e2_tile_memory(
          free_bytes, bevel_path_pool_pending_buffer_bytes(max_tile, current_buffer, true));
      const int64_t target = bevel_path_pool_frame_num_states(
          STOCK_STATES, 4, E2_STATE_BYTES, memory);
      if (pool == 0) {
        pool = target; /* First sizing of the session. */
      }
      else if (bevel_path_pool_should_reallocate(
                   pool, target, STOCK_STATES, E2_STATE_BYTES, memory))
      {
        pool = target;
        reallocs++;
      }
      current_buffer = next_buffer;
    }
  }
  EXPECT_EQ(reallocs, 0);
  EXPECT_GT(pool, STOCK_STATES);
  /* The kept pool leaves the 1 GiB base reserve free next to the largest tile buffer. */
  EXPECT_GE(avail - TILE_BUFFER - size_t(pool) * E2_STATE_BYTES, GiB);
}

TEST(bevel_path_pool, shrink_cap_bounds_the_target_until_the_frame_reset)
{
  EXPECT_EQ(bevel_path_pool_apply_shrink_cap(E2_POOL, 0, STOCK_STATES), E2_POOL);
  EXPECT_EQ(bevel_path_pool_apply_shrink_cap(E2_POOL, 3 * STOCK_STATES / 2, STOCK_STATES),
            3 * STOCK_STATES / 2);
  EXPECT_EQ(bevel_path_pool_apply_shrink_cap(STOCK_STATES + 1, 2 * STOCK_STATES, STOCK_STATES),
            STOCK_STATES + 1);
  /* Never below the stock floor, even when the cap was (an older, smaller floor). */
  EXPECT_EQ(bevel_path_pool_apply_shrink_cap(E2_POOL, STOCK_STATES / 2, STOCK_STATES),
            STOCK_STATES);
}

TEST(bevel_path_pool, fluctuating_external_use_does_not_cycle_the_pool_every_tile)
{
  /* An external process holds little VRAM at every tile reset and 1.5 GB more mid-tile.
   * 2 frames of 4 tiles; each tile has a reset re-check and one between-chunks re-check.
   * Before the fix the shrink cap lasted one allocation: the pool grew at every tile reset and
   * shrank again at the next chunk (2 re-allocations per tile). With the cap kept until the frame
   * reset: one shrink per frame and no regrowth inside it; the next frame may grow again. */
  const size_t hog_rise = size_t(1.5 * double(GiB));
  auto run = [&](const bool cap_until_frame_reset, int &grows, int &shrinks, int &frame2_grows) {
    int64_t pool = 0;
    int64_t cap = 0;
    grows = shrinks = frame2_grows = 0;
    for (int frame = 0; frame < 2; frame++) {
      cap = 0; /* Frame reset. */
      for (int tile = 0; tile < 4; tile++) {
        if (!cap_until_frame_reset) {
          cap = 0; /* Old behaviour: the cap was consumed by the next allocation. */
        }
        /* Tile reset: free memory with the pool counted as free, hog low. */
        const BevelPathPoolMemory reset_memory = e2_tile_memory(E2_FREE_AT_SIZING, 0);
        const int64_t target = bevel_path_pool_apply_shrink_cap(
            bevel_path_pool_frame_num_states(STOCK_STATES, 4, E2_STATE_BYTES, reset_memory),
            cap,
            STOCK_STATES);
        if (pool == 0) {
          pool = target;
        }
        else if (bevel_path_pool_should_reallocate(
                     pool, target, STOCK_STATES, E2_STATE_BYTES, reset_memory))
        {
          if (target > pool) {
            grows++;
            frame2_grows += (frame == 1);
          }
          else {
            shrinks++;
          }
          pool = target;
        }
        /* Mid-tile: the hog takes 1.5 GB more. */
        const BevelPathPoolMemory chunk_memory = e2_tile_memory(E2_FREE_AT_SIZING - hog_rise, 0);
        const int64_t chunk = bevel_path_pool_chunk_num_states(
            pool, STOCK_STATES, 4, E2_STATE_BYTES, 0, chunk_memory);
        if (chunk < pool) {
          shrinks++;
          pool = chunk;
          cap = chunk;
        }
        EXPECT_GE(pool, STOCK_STATES);
      }
    }
    return pool;
  };
  int grows = 0, shrinks = 0, frame2_grows = 0;
  run(false, grows, shrinks, frame2_grows);
  EXPECT_EQ(grows, 7);   /* Every tile reset after the first shrink. */
  EXPECT_EQ(shrinks, 8); /* Every tile. */
  const int64_t pool = run(true, grows, shrinks, frame2_grows);
  EXPECT_EQ(shrinks, 2); /* One per frame. */
  EXPECT_EQ(grows, 1);   /* Only at the second frame's reset. */
  EXPECT_EQ(frame2_grows, 1);
  EXPECT_GT(pool, STOCK_STATES);
}

TEST(bevel_path_pool, device_free_is_the_device_wide_figure_when_smaller)
{
  /* Under WDDM when another process holds 7.6 GB, cuMemGetInfo can still report 9097 MiB free
   * while NVML (nvidia-smi) reports 1185 MiB free. */
  EXPECT_EQ(bevel_device_free_bytes(9097 * MiB, true, 1185 * MiB), 1185 * MiB);
  /* Idle: the per-process figure is the smaller one (the CUDA context's reservation). */
  EXPECT_EQ(bevel_device_free_bytes(9097 * MiB, true, 9811 * MiB), 9097 * MiB);
  /* No NVML: the per-process figure. */
  EXPECT_EQ(bevel_device_free_bytes(9097 * MiB, false, 0), 9097 * MiB);
}
/* BEVEL: BV-B1-4 end */

/* BEVEL: BV-PATH-POOL-SLIM begin */
TEST(bevel_path_pool, default_factor_is_four_and_env_overrides_work)
{
  EXPECT_EQ(BEVEL_PATH_POOL_FACTOR, 4);

  /* Stock mode (`base_factor <= 1`) ignores env override completely. */
  EXPECT_EQ(bevel_path_pool_apply_env_override(1, "4"), 1);
  EXPECT_EQ(bevel_path_pool_apply_env_override(0, "4"), 0);

  /* Bevel mode (`base_factor > 1`) accepts valid positive integer overrides [1..16]. */
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, nullptr), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, ""), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "1"), 1);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "2"), 2);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "8"), 8);
  /* Invalid or out-of-range strings fall back to `base_factor`. */
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "0"), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "-2"), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "99"), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "4x"), 4);
  EXPECT_EQ(bevel_path_pool_apply_env_override(4, "abc"), 4);

  /* `BEVEL_PATH_POOL_SHADOW_HALF` env toggle. */
  EXPECT_FALSE(bevel_path_pool_shadow_half_override(nullptr));
  EXPECT_FALSE(bevel_path_pool_shadow_half_override(""));
  EXPECT_FALSE(bevel_path_pool_shadow_half_override("0"));
  EXPECT_TRUE(bevel_path_pool_shadow_half_override("1"));
  EXPECT_TRUE(bevel_path_pool_shadow_half_override("true"));
}

TEST(bevel_path_pool, shadow_states_split_ratio_and_stock_identity)
{
  const int stock = int(STOCK_STATES);

  /* Stock mode (`max_main <= stock`): shadow states match main states 1:1. */
  EXPECT_EQ(bevel_path_pool_shadow_states(stock, stock), stock);
  EXPECT_EQ(bevel_path_pool_shadow_states(stock / 2, stock), stock / 2);

  /* 2x Bevel split main pool: shadow states stay at 1x stock. */
  EXPECT_EQ(bevel_path_pool_shadow_states(2 * stock, stock), stock);

  /* Intermediate 1.5x main pool: shadow states floor at 1x stock (never below stock). */
  EXPECT_EQ(bevel_path_pool_shadow_states(stock + stock / 2, stock), stock);

  /* 4x split main pool: shadow states scale to 2x stock (`max_main / 2`). */
  EXPECT_EQ(bevel_path_pool_shadow_states(4 * stock, stock), 2 * stock);

  /* Degenerate inputs. */
  EXPECT_EQ(bevel_path_pool_shadow_states(0, stock), 0);
  EXPECT_EQ(bevel_path_pool_shadow_states(-100, stock), 0);
  EXPECT_EQ(bevel_path_pool_shadow_states(stock, 0), stock);
}

TEST(bevel_path_pool, adaptive_shadow_prefers_1_to_1_and_falls_back_to_half_under_tight_vram)
{
  constexpr size_t MAIN_BPS = 240;
  constexpr size_t SHADOW_BPS = 160;
  constexpr size_t FULL_BPS = MAIN_BPS + SHADOW_BPS;

  BevelPathPoolMemory ample;
  ample.total_bytes = TOTAL_3080;
  ample.free_bytes = 7 * GiB;

  /* 1. Ample VRAM: full 4x main AND 1:1 shadow (`4x / 4x`), matching Phase 11 speed. */
  const BevelPathPoolPlan full_plan = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, ample, /*allow_split_shadow=*/true);
  EXPECT_EQ(full_plan.main_states, 4 * STOCK_STATES);
  EXPECT_EQ(full_plan.shadow_states, 4 * STOCK_STATES);
  EXPECT_FALSE(full_plan.split_shadow);

  /* 2. `BEVEL_PATH_POOL_SHADOW_HALF=1` forces 0.5x shadow even when 1:1 fits. */
  const BevelPathPoolPlan forced_half = bevel_path_pool_plan_states(STOCK_STATES,
                                                                    4,
                                                                    MAIN_BPS,
                                                                    SHADOW_BPS,
                                                                    ample,
                                                                    /*allow_split_shadow=*/true,
                                                                    /*force_half_shadow=*/true);
  EXPECT_EQ(forced_half.main_states, 4 * STOCK_STATES);
  EXPECT_EQ(forced_half.shadow_states, 2 * STOCK_STATES);
  EXPECT_TRUE(forced_half.split_shadow);

  /* 3. Tight VRAM where 4x main + 4x shadow (`4 * STOCK * 400 B = 2.49 GiB`) does NOT fit,
   *    but 4x main + 2x shadow (`4 * STOCK * 240 + 2 * STOCK * 160 = 1.99 GiB`) FITS:
   *    keeps full 4x main and adaptively drops shadow to 0.5x BEFORE shrinking main! */
  const size_t full_4x_bytes = size_t(4 * STOCK_STATES) * FULL_BPS;
  const size_t split_4x_bytes = size_t(4 * STOCK_STATES) * MAIN_BPS +
                                size_t(2 * STOCK_STATES) * SHADOW_BPS;
  BevelPathPoolMemory tight = ample;
  tight.free_bytes = bevel_path_pool_sizing_reserve_bytes(tight) + split_4x_bytes + 64 * MiB;
  ASSERT_LT(tight.free_bytes - bevel_path_pool_sizing_reserve_bytes(tight), full_4x_bytes);

  const BevelPathPoolPlan split_plan = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, tight, /*allow_split_shadow=*/true);
  EXPECT_EQ(split_plan.main_states, 4 * STOCK_STATES);
  EXPECT_EQ(split_plan.shadow_states, 2 * STOCK_STATES);
  EXPECT_TRUE(split_plan.split_shadow);
  EXPECT_LE(split_plan.pool_bytes(MAIN_BPS, SHADOW_BPS),
            tight.free_bytes - bevel_path_pool_sizing_reserve_bytes(tight));

  /* Without split-shadow permission (e.g. COMPACT_ASYNC off), the same budget shrinks main. */
  const BevelPathPoolPlan nosplit_plan = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, tight, /*allow_split_shadow=*/false);
  EXPECT_LT(nosplit_plan.main_states, 4 * STOCK_STATES);
  EXPECT_EQ(nosplit_plan.shadow_states, nosplit_plan.main_states);
  EXPECT_FALSE(nosplit_plan.split_shadow);

  /* 4. Very tight VRAM where even 4x/2x does not fit: shrinks main gracefully while keeping
   *    more main states than 1:1 and never exceeding the reserve budget or going below stock. */
  BevelPathPoolMemory tighter = ample;
  tighter.free_bytes = bevel_path_pool_sizing_reserve_bytes(tighter) +
                       size_t(3 * STOCK_STATES) * MAIN_BPS +
                       size_t(3 * STOCK_STATES / 2) * SHADOW_BPS;
  const BevelPathPoolPlan shrunk_split = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, tighter, /*allow_split_shadow=*/true);
  const BevelPathPoolPlan shrunk_nosplit = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, tighter, /*allow_split_shadow=*/false);
  EXPECT_GT(shrunk_split.main_states, shrunk_nosplit.main_states);
  EXPECT_LT(shrunk_split.main_states, 4 * STOCK_STATES);
  EXPECT_EQ(shrunk_split.shadow_states,
            std::max(shrunk_split.main_states / 2, STOCK_STATES));
  EXPECT_TRUE(shrunk_split.split_shadow);
  EXPECT_LE(shrunk_split.pool_bytes(MAIN_BPS, SHADOW_BPS),
            tighter.free_bytes - bevel_path_pool_sizing_reserve_bytes(tighter));

  /* 5. Exhausted VRAM / host-mapped memory / factor 1: falls back to 1:1 stock, never splits. */
  BevelPathPoolMemory exhausted = ample;
  exhausted.free_bytes = GiB;
  const BevelPathPoolPlan stock_plan = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, exhausted, /*allow_split_shadow=*/true);
  EXPECT_EQ(stock_plan.main_states, STOCK_STATES);
  EXPECT_EQ(stock_plan.shadow_states, STOCK_STATES);
  EXPECT_FALSE(stock_plan.split_shadow);

  BevelPathPoolMemory mapped = ample;
  mapped.host_mapped_bytes = 64 * MiB;
  const BevelPathPoolPlan mapped_plan = bevel_path_pool_plan_states(
      STOCK_STATES, 4, MAIN_BPS, SHADOW_BPS, mapped, /*allow_split_shadow=*/true);
  EXPECT_EQ(mapped_plan.main_states, STOCK_STATES);
  EXPECT_EQ(mapped_plan.shadow_states, STOCK_STATES);
  EXPECT_FALSE(mapped_plan.split_shadow);

  /* 6. Hysteresis on reallocation: upgrading 0.5x -> 1:1 reallocates unless shrink-capped,
   *    while stepping 1:1 -> 0.5x only reallocates when the reserve is actually undercut. */
  EXPECT_TRUE(bevel_path_pool_plan_should_reallocate(
      split_plan, full_plan, STOCK_STATES, MAIN_BPS, SHADOW_BPS, ample, false));
  EXPECT_FALSE(bevel_path_pool_plan_should_reallocate(
      split_plan, full_plan, STOCK_STATES, MAIN_BPS, SHADOW_BPS, ample, true));
  BevelPathPoolMemory calm_for_full = ample;
  calm_for_full.free_bytes = full_4x_bytes + GiB + 32 * MiB;
  EXPECT_FALSE(bevel_path_pool_plan_should_reallocate(
      full_plan, split_plan, STOCK_STATES, MAIN_BPS, SHADOW_BPS, calm_for_full, false));
  BevelPathPoolMemory short_for_full = ample;
  short_for_full.free_bytes = full_4x_bytes + GiB - 32 * MiB;
  EXPECT_TRUE(bevel_path_pool_plan_should_reallocate(
      full_plan, split_plan, STOCK_STATES, MAIN_BPS, SHADOW_BPS, short_for_full, false));
}
/* BEVEL: BV-PATH-POOL-SLIM end */

CCL_NAMESPACE_END
