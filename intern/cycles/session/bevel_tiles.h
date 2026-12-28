/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B5-1 begin */
/* Balanced tiles and untiled default-size frames that fit in video memory (Block 5 P1).
 *
 * Pure tile-size decision, free of device and session state so the GTest runs it on the CPU.
 * `Session` fills `BevelTileInputs` and applies the result (`Session::get_effective_tile_size`,
 * `Session::bevel_tiles_after_scene_update`).
 *
 * - Switch off, no auto tiling, or a frame stock already renders untiled: stock's tile size.
 * - Untiled (E1: 8.7 % / 11.1 % faster at 4K, no tile file round trip) when the user kept the
 *   default tile size, both sides are at most `BEVEL_MAX_TILE_SIZE`, the device has a VRAM query
 *   and the full frame fits the shared VRAM budget (`bevel_untiled_fits`).
 * - Else balanced tiles: the same tile count per axis as stock, split evenly (no thin slivers),
 *   each side a multiple of `BEVEL_TILE_ALIGN`. A render tile size of 128 or less keeps stock. */

#include <cstddef>
#include <cstdint>

#include "device/bevel_vram_budget.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* `SessionParams::tile_size` default (the UI default). Only this value may render untiled. */
inline constexpr int BEVEL_DEFAULT_TILE_SIZE = 2048;
/* Allow untiled rendering at the default tile size when the frame fits in VRAM. */
inline constexpr bool BEVEL_TILES_UNTILE_AT_DEFAULT = true;
/* Mirrors `TileManager::IMAGE_TILE_SIZE` and `TileManager::MAX_TILE_SIZE`. */
inline constexpr int BEVEL_TILE_ALIGN = 128;
inline constexpr int BEVEL_MAX_TILE_SIZE = 8192;

/* What the untiled fit is judged on: the shared Block 9 VRAM budget plus the frame's buffers. */
struct BevelUntiledBudget {
  /* `Session::bevel_vram_state` at the tile decision (after the scene update). Its `free` is the
   * single free-memory input of the decision (`free_effective` when VRAM hygiene is active).
   * Yield order (untiled is preferred over an enlarged path pool): the reserve
   * holds only the stock-size pool (`vram.pool_stock_bytes`) while the whole resident pool counts
   * as available, so an enlarged pool never keeps a frame tiled. The pool sizes itself after this
   * decision (`alloc_work_memory()`), into what the untiled buffers leave, down to its stock
   * floor: the pool yields first, untiled (falling back to balanced tiles) second. */
  BevelVramState vram;
  /* Full-frame render buffer: width x height x pass stride x 4 bytes. */
  size_t full_frame_bytes = 0;
  /* Render buffers of the path-trace work on the device now (the previous frame's tile or frame);
   * the next reset replaces them, so only the growth to the full frame is new. */
  size_t current_buffer_bytes = 0;
  /* A GPU denoiser (OIDN GPU, OptiX) denoises the frame. */
  bool gpu_denoiser = false;
  /* It has denoised before in this session: its working memory is allocated already. */
  bool denoiser_resident = false;
};

struct BevelTileInputs {
  /* Buffer size (`BufferParams::width/height`). */
  int width = 0, height = 0;
  /* `SessionParams::tile_size` (the user value). */
  int tile_size = BEVEL_DEFAULT_TILE_SIZE;
  bool use_auto_tile = true;
  /* The `bevel_balanced_tiles` switch (forced off in Stock mode and the viewport). */
  bool balanced = false;
  /* A bake (`BakeManager::get_baking()`): stock tiles, the switch does not apply. */
  bool baking = false;
  bool untile_at_default = false;
  /* `budget` is filled: the device has a VRAM query (CUDA/OptiX) and the scene is on it. */
  bool have_memory_info = false;
  BevelUntiledBudget budget;
};

enum BevelTileKind {
  BEVEL_TILES_STOCK = 0,
  BEVEL_TILES_BALANCED = 1,
  BEVEL_TILES_UNTILED = 2,
};

struct BevelTileDecision {
  int2 size = make_int2(0, 0);
  BevelTileKind kind = BEVEL_TILES_STOCK;
};

/* Copy of `TileManager::compute_render_tile_size`. */
int bevel_render_tile_size(int tile_size);

/* Copy of stock's rule (`Session::get_effective_tile_size`). */
int2 bevel_stock_tile_size(const BevelTileInputs &in);

/* Balanced tiles for a render tile size: per axis `n = divide_up(W, T)` tiles of
 * `align_up(divide_up(W, n), BEVEL_TILE_ALIGN)`. */
int2 bevel_balanced_tile_size(int width, int height, int render_tile_size);

/* The untiled part may apply: switch and `untile_at_default` on, auto tiling, the user tile size
 * is `BEVEL_DEFAULT_TILE_SIZE`, both sides at most `BEVEL_MAX_TILE_SIZE`, and stock would tile. */
bool bevel_untile_candidate(const BevelTileInputs &in);

/* New device memory an untiled frame needs: the full-frame render buffer less the buffers it
 * replaces, plus a full-frame buffer for the denoise while a GPU denoiser is not resident yet. */
size_t bevel_untiled_need_bytes(const BevelUntiledBudget &b);

/* The frame reserve the untiled need is judged against: `bevel_pipe_frame_reserve` with no next
 * render buffers (the untiled buffers are the need) and the stock-size pool in place of the
 * current one (`vram.pool_stock_bytes`, when known): the base reserve, the denoiser scratch and
 * the pool's floor. */
size_t bevel_untiled_reserve_bytes(const BevelUntiledBudget &b);

/* Room for it: `bevel_pipe_available` (free + resident pool + resident denoiser scratch) minus
 * `bevel_untiled_reserve_bytes`, never negative. The pool, the denoiser and the untiled buffers
 * draw from one budget. */
size_t bevel_untiled_headroom_bytes(const BevelUntiledBudget &b);

/* `bevel_untiled_need_bytes(b)` plus the reserve within `bevel_pipe_available`. There is no
 * steady-state bypass and no hysteresis: after an untiled frame the next one needs nothing new
 * (same buffers, resident denoiser), so it fits while the device still holds the reserve; a
 * device that lost the reserve to something else goes back to balanced tiles. */
bool bevel_untiled_fits(const BevelUntiledBudget &b);

BevelTileDecision bevel_tile_decision(const BevelTileInputs &in);
int2 bevel_effective_tile_size(const BevelTileInputs &in);

const char *bevel_tile_kind_name(BevelTileKind kind);

CCL_NAMESPACE_END
/* BEVEL: BV-B5-1 end */
