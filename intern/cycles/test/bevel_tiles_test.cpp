/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-1 -- balanced tiles and untiled default-size frames that fit in video memory. */

#include <algorithm>
#include <cstdint>

#include <gtest/gtest.h>

#include "session/bevel_tiles.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;
constexpr size_t TOTAL_3080 = 10 * GiB;

int divide_up_i(const int a, const int b)
{
  return (a + b - 1) / b;
}

/* Stock `Session::get_effective_tile_size` + `TileManager::compute_render_tile_size`, written out
 * again here so the copy in `bevel_tiles.cpp` is checked against an independent one. */
int2 stock_rule(const int w, const int h, const int tile_size, const bool use_auto_tile = true)
{
  if (!use_auto_tile) {
    return make_int2(w, h);
  }
  int t = (tile_size <= 128) ? tile_size : ((tile_size + 127) / 128) * 128;
  t = std::min(t, 8192);
  if (int64_t(t) * t >= int64_t(w) * h && w <= 8192 && h <= 8192) {
    return make_int2(w, h);
  }
  return make_int2(t, t);
}

BevelTileInputs inputs(const int w, const int h, const int tile_size, const bool balanced)
{
  BevelTileInputs in;
  in.width = w;
  in.height = h;
  in.tile_size = tile_size;
  in.use_auto_tile = true;
  in.balanced = balanced;
  in.untile_at_default = BEVEL_TILES_UNTILE_AT_DEFAULT;
  return in;
}

/* A device with far more free VRAM than any frame here needs. */
BevelTileInputs with_ample_memory(BevelTileInputs in)
{
  in.have_memory_info = true;
  in.budget.vram.total = 80 * GiB;
  in.budget.vram.free = 78 * GiB;
  in.budget.full_frame_bytes = size_t(in.width) * size_t(in.height) * 256;
  in.budget.gpu_denoiser = true;
  return in;
}

/* 4K untiled budget example: 3840 x 2160 at 256 B/px (1.98 GiB) on a fresh 10 GB GPU session
 * with a GPU denoiser that has not run yet. Need = 2 x 1.98 GiB = 3.96 GiB (buffer + denoise
 * buffer); reserve = 768 MiB fallback scratch + 1 GiB base = 1.75 GiB; fits from 5.71 GiB free. */
BevelUntiledBudget fresh_4k_budget(const size_t free_bytes)
{
  BevelUntiledBudget b;
  b.vram.total = TOTAL_3080;
  b.vram.free = free_bytes;
  b.full_frame_bytes = size_t(3840) * 2160 * 256;
  b.gpu_denoiser = true;
  return b;
}

bool equal(const int2 a, const int2 b)
{
  return a.x == b.x && a.y == b.y;
}

struct AxisStats {
  int count;
  int min_side;
};

AxisStats axis_stats(const int length, const int tile)
{
  const int count = divide_up_i(length, tile);
  return {count, length - (count - 1) * tile};
}

}  // namespace

TEST(BevelTiles, StockRuleCopy)
{
  const int sizes[] = {64, 100, 1000, 1920, 2160, 3840, 4096, 8192, 9000};
  const int tiles[] = {8, 64, 100, 128, 200, 256, 2048, 4096, 9000};
  for (const int w : sizes) {
    for (const int h : sizes) {
      for (const int t : tiles) {
        BevelTileInputs in = inputs(w, h, t, false);
        EXPECT_TRUE(equal(bevel_stock_tile_size(in), stock_rule(w, h, t)))
            << w << "x" << h << " tile " << t;
        in.use_auto_tile = false;
        EXPECT_TRUE(equal(bevel_stock_tile_size(in), make_int2(w, h)));
      }
    }
  }
  EXPECT_EQ(bevel_render_tile_size(100), 100);
  EXPECT_EQ(bevel_render_tile_size(200), 256);
  EXPECT_EQ(bevel_render_tile_size(2048), 2048);
  EXPECT_EQ(bevel_render_tile_size(9000), 8192);
}

TEST(BevelTiles, StockWhenOff)
{
  const int sizes[] = {64, 100, 1000, 1920, 2160, 3840, 4096, 8192, 9000};
  const int tiles[] = {8, 64, 128, 256, 2048, 4096};
  for (const int w : sizes) {
    for (const int h : sizes) {
      for (const int t : tiles) {
        /* Off with memory info and room to spare: still stock. */
        const BevelTileInputs in = with_ample_memory(inputs(w, h, t, false));
        const BevelTileDecision d = bevel_tile_decision(in);
        EXPECT_TRUE(equal(d.size, stock_rule(w, h, t))) << w << "x" << h << " tile " << t;
        EXPECT_EQ(d.kind, BEVEL_TILES_STOCK);
        EXPECT_TRUE(equal(bevel_effective_tile_size(in), stock_rule(w, h, t)));
      }
    }
  }
}

TEST(BevelTiles, StockUntiledFrameStaysStock)
{
  /* Stock already renders 1920 x 1080 at tile 2048 untiled. */
  const BevelTileDecision d = bevel_tile_decision(inputs(1920, 1080, 2048, true));
  EXPECT_TRUE(equal(d.size, make_int2(1920, 1080)));
  EXPECT_EQ(d.kind, BEVEL_TILES_STOCK);
  /* No auto tiling: stock (the full buffer). */
  BevelTileInputs in = with_ample_memory(inputs(3840, 2160, 2048, true));
  in.use_auto_tile = false;
  EXPECT_EQ(bevel_tile_decision(in).kind, BEVEL_TILES_STOCK);
  EXPECT_TRUE(equal(bevel_tile_decision(in).size, make_int2(3840, 2160)));
}

TEST(BevelTiles, Balanced4K)
{
  EXPECT_TRUE(equal(bevel_balanced_tile_size(3840, 2160, bevel_render_tile_size(2048)),
                    make_int2(1920, 1152)));
  /* The Python test's frame: 1000 x 600 at tile 512. */
  EXPECT_TRUE(equal(bevel_balanced_tile_size(1000, 600, 512), make_int2(512, 384)));
}

TEST(BevelTiles, BalancedSweep)
{
  const int render_tiles[] = {256, 512, 1024, 2048, 4096};
  for (const int t_render : render_tiles) {
    for (int length = 129; length <= 8192; length += 97) {
      /* Both axes run through the same rule: check it on x and on y. */
      for (int axis = 0; axis < 2; axis++) {
        const int2 size = (axis == 0) ? bevel_balanced_tile_size(length, 1000, t_render) :
                                        bevel_balanced_tile_size(1000, length, t_render);
        const int t = (axis == 0) ? size.x : size.y;
        ASSERT_EQ(t % BEVEL_TILE_ALIGN, 0) << length << " T " << t_render;
        ASSERT_LE(t, t_render) << length << " T " << t_render;
        const AxisStats ours = axis_stats(length, t);
        const AxisStats stock = axis_stats(length, t_render);
        ASSERT_LE(ours.count, stock.count) << length << " T " << t_render;
        ASSERT_GE(ours.min_side, stock.min_side) << length << " T " << t_render;
        /* Brute force: no 128-aligned size up to T with the same count has a larger min side. */
        for (int other = BEVEL_TILE_ALIGN; other <= t_render; other += BEVEL_TILE_ALIGN) {
          const AxisStats s = axis_stats(length, other);
          if (s.count == ours.count) {
            ASSERT_LE(s.min_side, ours.min_side)
                << length << " T " << t_render << " ours " << t << " other " << other;
          }
        }
      }
    }
  }
}

TEST(BevelTiles, SmallTileStock)
{
  const int tiles[] = {8, 64, 100, 128};
  for (const int t : tiles) {
    const BevelTileInputs in = inputs(1000, 600, t, true);
    const BevelTileDecision d = bevel_tile_decision(in);
    EXPECT_TRUE(equal(d.size, stock_rule(1000, 600, t))) << t;
    EXPECT_EQ(d.kind, BEVEL_TILES_STOCK) << t;
  }
}

TEST(BevelTiles, OversizeFrameStaysTiled)
{
  const BevelTileInputs in = with_ample_memory(inputs(9000, 2000, 2048, true));
  EXPECT_FALSE(bevel_untile_candidate(in));
  const BevelTileDecision d = bevel_tile_decision(in);
  EXPECT_NE(d.kind, BEVEL_TILES_UNTILED);
  EXPECT_EQ(d.kind, BEVEL_TILES_BALANCED);
  EXPECT_LE(d.size.x, 2048);
  EXPECT_LE(d.size.y, 2048);
}

TEST(BevelTiles, UntiledFitsBudget)
{
  /* Fits iff need <= available - frame reserve (no next buffers). */
  EXPECT_TRUE(bevel_untiled_fits(fresh_4k_budget(6 * GiB)));
  EXPECT_FALSE(bevel_untiled_fits(fresh_4k_budget(5 * GiB + 512 * MiB)));
  const size_t full = size_t(3840) * 2160 * 256;
  EXPECT_EQ(bevel_untiled_need_bytes(fresh_4k_budget(6 * GiB)), 2 * full);
  EXPECT_EQ(bevel_untiled_headroom_bytes(fresh_4k_budget(6 * GiB)),
            6 * GiB - BEVEL_DENOISER_SCRATCH_FALLBACK - GiB);

  /* No GPU denoiser: only the render buffer. */
  BevelUntiledBudget b = fresh_4k_budget(5 * GiB + 512 * MiB);
  b.gpu_denoiser = false;
  EXPECT_EQ(bevel_untiled_need_bytes(b), full);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* A resident GPU denoiser holds its memory already (outside `free`): no denoise buffer. */
  b = fresh_4k_budget(5 * GiB + 512 * MiB);
  b.denoiser_resident = true;
  EXPECT_EQ(bevel_untiled_need_bytes(b), full);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* The current (tile) buffers are replaced: only the growth to the full frame is new. */
  b = fresh_4k_budget(4 * GiB);
  EXPECT_FALSE(bevel_untiled_fits(b));
  b.current_buffer_bytes = size_t(2048) * 2048 * 256; /* the stock 2048 tile, 1 GiB */
  EXPECT_EQ(bevel_untiled_need_bytes(b), 2 * full - GiB);
  b.denoiser_resident = true;
  EXPECT_EQ(bevel_untiled_need_bytes(b), full - GiB);
  EXPECT_TRUE(bevel_untiled_fits(b));
  /* Current buffers larger than the full frame (never negative). */
  b.current_buffer_bytes = 3 * full;
  EXPECT_EQ(bevel_untiled_need_bytes(b), size_t(0));
}

TEST(BevelTiles, UntiledSharesTheBudgetWithPoolAndScratch)
{
  /* The path pool and a measured denoiser scratch are in the frame reserve; while they are
   * resident they also count as available, so they neither help nor hurt. */
  BevelUntiledBudget b = fresh_4k_budget(6 * GiB);
  b.vram.pool_bytes = 2 * GiB;
  b.vram.resident_pool_bytes = 2 * GiB;
  b.vram.denoiser_scratch = 1600 * MiB;
  b.vram.resident_denoiser_scratch = 1600 * MiB;
  EXPECT_EQ(bevel_untiled_headroom_bytes(b), 6 * GiB - GiB);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* A pool that is not allocated yet but will be (a released pool): reserved, not available. */
  b = fresh_4k_budget(6 * GiB);
  b.vram.pool_bytes = 2 * GiB;
  EXPECT_FALSE(bevel_untiled_fits(b));

  /* `next_buffers_bytes` is the stock-tile buffer the reserve would hold: the untiled need
   * replaces it, so it never counts twice. */
  b = fresh_4k_budget(6 * GiB);
  b.vram.next_buffers_bytes = GiB;
  EXPECT_EQ(bevel_untiled_headroom_bytes(b), 6 * GiB - BEVEL_DENOISER_SCRATCH_FALLBACK - GiB);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* Almost nothing new to allocate (the current buffers are 1 byte short of the full frame) and no
   * GPU denoiser: fits exactly while available covers the reserve. */
  b = fresh_4k_budget(GiB + BEVEL_DENOISER_SCRATCH_FALLBACK + 1);
  b.current_buffer_bytes = b.full_frame_bytes - 1;
  b.gpu_denoiser = false;
  EXPECT_EQ(bevel_untiled_need_bytes(b), size_t(1));
  EXPECT_TRUE(bevel_untiled_fits(b));
  b.vram.free -= 1;
  EXPECT_FALSE(bevel_untiled_fits(b));
}

/* BEVEL: BV-B5-1 begin */
TEST(BevelTiles, ResidentDenoiserScratch)
{
  /* No denoiser, or one that has not denoised yet: nothing resident, the reserve holds it. */
  EXPECT_EQ(bevel_pipe_resident_denoiser_scratch(false, true, 900 * MiB), size_t(0));
  EXPECT_EQ(bevel_pipe_resident_denoiser_scratch(true, false, 0), size_t(0));
  /* Measured (hygiene on): the measurement. */
  EXPECT_EQ(bevel_pipe_resident_denoiser_scratch(true, true, 900 * MiB), 900 * MiB);
  /* Denoised but not measured (hygiene off): the fallback the reserve holds is resident too. */
  EXPECT_EQ(bevel_pipe_resident_denoiser_scratch(true, true, 0), BEVEL_DENOISER_SCRATCH_FALLBACK);
}

TEST(BevelTiles, UntiledFrame2Accounting)
{
  /* Steady-state frame 2 of a 4K interior render on a 10 GB GPU:
   * 1711 MiB free, pool 739 MiB resident, full frame 1360 MiB resident, OIDN GPU
   * resident, scratch not measured (hygiene off), nothing host-mapped. */
  BevelUntiledBudget b;
  b.vram.total = TOTAL_3080;
  b.vram.free = 1711 * MiB;
  b.vram.pool_bytes = 739 * MiB;
  b.vram.resident_pool_bytes = 739 * MiB;
  b.full_frame_bytes = 1360 * MiB;
  b.current_buffer_bytes = 1360 * MiB;
  b.gpu_denoiser = true;
  b.denoiser_resident = true;
  EXPECT_EQ(bevel_untiled_need_bytes(b), size_t(0));

  /* Before the fix: the reserve held the 768 MiB fallback scratch while 0 was credited as
   * resident, so the frame read 81 MiB short (739 + 768 + 1024 vs 1711 + 739) and flipped back
   * to tiles. That was a double count, not a real shortfall. */
  EXPECT_EQ(bevel_untiled_reserve_bytes(b), bevel_pipe_available(b.vram) + 81 * MiB);
  EXPECT_FALSE(bevel_untiled_fits(b));

  /* Fixed accounting: the resident denoiser's scratch is outside `free`, credit it. Untiled under
   * the normal rule, 687 MiB headroom, no bypass. */
  b.vram.resident_denoiser_scratch = bevel_pipe_resident_denoiser_scratch(true, true, 0);
  EXPECT_EQ(bevel_untiled_headroom_bytes(b), 687 * MiB);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* Yield order: with the stock-size pool known (1,671,168 states, 727 MiB) only it is
   * reserved. */
  b.vram.pool_stock_bytes = 727 * MiB;
  EXPECT_EQ(bevel_untiled_headroom_bytes(b), 699 * MiB);
  EXPECT_TRUE(bevel_untiled_fits(b));

  /* Another VRAM user took 720 MiB since: the reserve is no longer held, back to balanced tiles
   * (no steady-state bypass keeps a short device untiled). */
  BevelUntiledBudget short_b = b;
  short_b.vram.free -= 720 * MiB;
  EXPECT_FALSE(bevel_untiled_fits(short_b));

  /* The full-frame buffers on the device do not imply "the previous frame was untiled" any more:
   * a two-GPU slice (680 MiB of the 1360 MiB frame per device) is judged by the budget only, with
   * the growth to the full frame counted (conservative for slices). */
  BevelUntiledBudget slice = b;
  slice.current_buffer_bytes = 680 * MiB;
  EXPECT_EQ(bevel_untiled_need_bytes(slice), 680 * MiB);
  EXPECT_TRUE(bevel_untiled_fits(slice)); /* 680 <= 699 */
  slice.vram.free -= 20 * MiB;
  EXPECT_FALSE(bevel_untiled_fits(slice));
}

TEST(BevelTiles, YieldOrderPoolBeforeUntiled)
{
  /* Untiled rendering takes priority over an enlarged path pool. The tile decision reserves the
   * stock-size pool only; the enlarged pool then sizes into what the untiled frame leaves. 4K on
   * the RTX 3080: full frame 1360 MiB, a 680 MiB tile buffer on the device, OIDN resident (scratch
   * credited), an enlarged 2400 MiB pool resident, stock pool 727 MiB, 500 MiB free. */
  const size_t full = 1360 * MiB;
  const size_t tile = 680 * MiB;
  const size_t pool = 2400 * MiB;
  const size_t stock_pool = 727 * MiB;
  const size_t state_bytes = 456;
  const int64_t stock_states = int64_t(stock_pool / state_bytes);
  BevelTileInputs in = inputs(3840, 2160, 2048, true);
  in.have_memory_info = true;
  BevelUntiledBudget &b = in.budget;
  b.vram.total = TOTAL_3080;
  b.vram.free = 500 * MiB;
  b.vram.pool_bytes = pool;
  b.vram.resident_pool_bytes = pool;
  b.vram.pool_stock_bytes = stock_pool;
  b.vram.resident_denoiser_scratch = bevel_pipe_resident_denoiser_scratch(true, true, 0);
  b.full_frame_bytes = full;
  b.current_buffer_bytes = tile;
  b.gpu_denoiser = true;
  b.denoiser_resident = true;

  /* 1. The tile decision: untiled (the enlarged part of the pool counts as available). */
  EXPECT_EQ(bevel_tile_decision(in).kind, BEVEL_TILES_UNTILED);
  /* Had it reserved the whole enlarged pool, the frame would stay tiled (the pool would win). */
  BevelTileInputs pool_first = in;
  pool_first.budget.vram.pool_stock_bytes = 0;
  EXPECT_EQ(bevel_tile_decision(pool_first).kind, BEVEL_TILES_BALANCED);

  /* 2. Then the pool re-check at the reset (`alloc_work_memory()` after the decision): untiled,
   * the full-frame growth pending, the resident denoiser's extra reserved. The pool shrinks to its
   * stock floor. */
  BevelPathPoolMemory memory;
  memory.total_bytes = TOTAL_3080;
  memory.free_bytes = b.vram.free + pool; /* the current pool counts as free */
  memory.pending_buffer_bytes = bevel_path_pool_pending_buffer_bytes(full, tile, true);
  memory.tiled = false;
  memory.gpu_denoiser = true;
  memory.denoiser_resident = true;
  memory.denoise_pixels = int64_t(3840) * 2160;
  memory.full_frame_buffer_bytes = full;
  const int64_t current = int64_t(pool / state_bytes);
  const int64_t target = bevel_path_pool_frame_num_states(stock_states, 4, state_bytes, memory);
  EXPECT_EQ(target, stock_states);
  EXPECT_TRUE(
      bevel_path_pool_should_reallocate(current, target, stock_states, state_bytes, memory));
  /* What is left free with the untiled buffers and the stock pool: at least the base reserve. */
  const size_t left = memory.free_bytes - size_t(target) * state_bytes - (full - tile);
  EXPECT_GE(left, bevel_path_pool_reserve_bytes(TOTAL_3080));

  /* 3. Untiled yields second: when even the stock pool leaves no room, balanced tiles. */
  in.budget.vram.free = 10 * MiB;
  EXPECT_EQ(bevel_tile_decision(in).kind, BEVEL_TILES_BALANCED);
}

TEST(BevelTiles, BakingKeepsStock)
{
  BevelTileInputs in = with_ample_memory(inputs(3840, 2160, 2048, true));
  ASSERT_EQ(bevel_tile_decision(in).kind, BEVEL_TILES_UNTILED);
  in.baking = true;
  EXPECT_FALSE(bevel_untile_candidate(in));
  const BevelTileDecision d = bevel_tile_decision(in);
  EXPECT_EQ(d.kind, BEVEL_TILES_STOCK);
  EXPECT_TRUE(equal(d.size, bevel_stock_tile_size(in)));
  /* Balanced too: a bake with a non-default tile size keeps stock. */
  BevelTileInputs bake_1000 = inputs(3000, 3000, 1000, true);
  bake_1000.baking = true;
  EXPECT_EQ(bevel_tile_decision(bake_1000).kind, BEVEL_TILES_STOCK);
}
/* BEVEL: BV-B5-1 end */

TEST(BevelTiles, UntiledWhenItFits)
{
  BevelTileInputs in = inputs(3840, 2160, 2048, true);
  in.have_memory_info = true;
  in.budget = fresh_4k_budget(6 * GiB);
  EXPECT_TRUE(bevel_untile_candidate(in));
  BevelTileDecision d = bevel_tile_decision(in);
  EXPECT_EQ(d.kind, BEVEL_TILES_UNTILED);
  EXPECT_TRUE(equal(d.size, make_int2(3840, 2160)));

  /* Too little memory: balanced tiles. */
  in.budget = fresh_4k_budget(5 * GiB);
  d = bevel_tile_decision(in);
  EXPECT_EQ(d.kind, BEVEL_TILES_BALANCED);
  EXPECT_TRUE(equal(d.size, make_int2(1920, 1152)));

  /* The untiled part off: balanced even with room. */
  in.budget = fresh_4k_budget(6 * GiB);
  in.untile_at_default = false;
  EXPECT_EQ(bevel_tile_decision(in).kind, BEVEL_TILES_BALANCED);

  /* 4K product benchmark: 3840 x 3840 untiled with room. */
  in = with_ample_memory(inputs(3840, 3840, 2048, true));
  d = bevel_tile_decision(in);
  EXPECT_EQ(d.kind, BEVEL_TILES_UNTILED);
  EXPECT_TRUE(equal(d.size, make_int2(3840, 3840)));
}

TEST(BevelTiles, UserTileSizeNeverExceeded)
{
  const int tiles[] = {256, 1024, 1920, 2047, 2049, 4096};
  for (const int t : tiles) {
    const BevelTileInputs in = with_ample_memory(inputs(3840, 2160, t, true));
    EXPECT_FALSE(bevel_untile_candidate(in)) << t;
    const BevelTileDecision d = bevel_tile_decision(in);
    EXPECT_NE(d.kind, BEVEL_TILES_UNTILED) << t;
    if (d.kind == BEVEL_TILES_BALANCED) {
      EXPECT_LE(d.size.x, bevel_render_tile_size(t)) << t;
      EXPECT_LE(d.size.y, bevel_render_tile_size(t)) << t;
    }
  }
  /* 4096 covers 3840 x 2160: stock renders it untiled already. */
  EXPECT_EQ(bevel_tile_decision(with_ample_memory(inputs(3840, 2160, 4096, true))).kind,
            BEVEL_TILES_STOCK);
}

TEST(BevelTiles, NoMemoryInfoMeansBalanced)
{
  const BevelTileInputs in = inputs(3840, 2160, 2048, true);
  EXPECT_TRUE(bevel_untile_candidate(in));
  const BevelTileDecision d = bevel_tile_decision(in);
  EXPECT_EQ(d.kind, BEVEL_TILES_BALANCED);
  EXPECT_TRUE(equal(d.size, make_int2(1920, 1152)));
  EXPECT_TRUE(equal(bevel_effective_tile_size(in), make_int2(1920, 1152)));
}

TEST(BevelTiles, KindNames)
{
  EXPECT_STREQ(bevel_tile_kind_name(BEVEL_TILES_STOCK), "stock");
  EXPECT_STREQ(bevel_tile_kind_name(BEVEL_TILES_BALANCED), "balanced");
  EXPECT_STREQ(bevel_tile_kind_name(BEVEL_TILES_UNTILED), "untiled");
}

CCL_NAMESPACE_END
