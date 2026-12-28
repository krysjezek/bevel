/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-1 begin */
#include "session/bevel_tiles.h"

#include <algorithm>

CCL_NAMESPACE_BEGIN

namespace {

int bevel_divide_up(const int a, const int b)
{
  return (a + b - 1) / b;
}

int bevel_align_up(const int a, const int b)
{
  return bevel_divide_up(a, b) * b;
}

/* One axis of the balanced split: the stock tile count, the smallest aligned side for it. */
int bevel_balanced_side(const int length, const int render_tile_size)
{
  if (length <= 0) {
    return render_tile_size;
  }
  const int count = bevel_divide_up(length, render_tile_size);
  return std::min(bevel_align_up(bevel_divide_up(length, count), BEVEL_TILE_ALIGN),
                  render_tile_size);
}

}  // namespace

int bevel_render_tile_size(const int tile_size)
{
  const int computed = (tile_size <= BEVEL_TILE_ALIGN) ?
                           tile_size :
                           bevel_align_up(tile_size, BEVEL_TILE_ALIGN);
  return std::min(computed, BEVEL_MAX_TILE_SIZE);
}

int2 bevel_stock_tile_size(const BevelTileInputs &in)
{
  if (!in.use_auto_tile) {
    return make_int2(in.width, in.height);
  }
  const int64_t image_area = int64_t(in.width) * in.height;
  const int tile_size = bevel_render_tile_size(in.tile_size);
  const int64_t tile_area = int64_t(tile_size) * tile_size;
  if (tile_area >= image_area && in.width <= BEVEL_MAX_TILE_SIZE &&
      in.height <= BEVEL_MAX_TILE_SIZE)
  {
    return make_int2(in.width, in.height);
  }
  return make_int2(tile_size, tile_size);
}

int2 bevel_balanced_tile_size(const int width, const int height, const int render_tile_size)
{
  return make_int2(bevel_balanced_side(width, render_tile_size),
                   bevel_balanced_side(height, render_tile_size));
}

bool bevel_untile_candidate(const BevelTileInputs &in)
{
  if (!in.balanced || !in.untile_at_default || !in.use_auto_tile || in.baking ||
      in.tile_size != BEVEL_DEFAULT_TILE_SIZE)
  {
    return false;
  }
  if (in.width <= 0 || in.height <= 0 || in.width > BEVEL_MAX_TILE_SIZE ||
      in.height > BEVEL_MAX_TILE_SIZE)
  {
    return false;
  }
  const int2 stock = bevel_stock_tile_size(in);
  return !(stock.x == in.width && stock.y == in.height);
}

size_t bevel_untiled_need_bytes(const BevelUntiledBudget &b)
{
  /* The full-frame buffer replaces the current one (freed first, or kept when the size is the
   * same), as `bevel_path_pool_pending_buffer_bytes` counts it. */
  size_t need = bevel_vram_sat_sub(b.full_frame_bytes, b.current_buffer_bytes);
  if (b.gpu_denoiser && !b.denoiser_resident) {
    /* The full-frame denoise buffer of a GPU denoiser that has not allocated its memory yet.
     * Once it is resident its memory is outside `free`, and the next denoise only adds the scratch
     * the frame reserve holds. */
    need = bevel_vram_sat_add(need, b.full_frame_bytes);
  }
  return need;
}

size_t bevel_untiled_reserve_bytes(const BevelUntiledBudget &b)
{
  BevelVramState state = b.vram;
  /* The untiled need replaces the next render buffers. */
  state.next_buffers_bytes = 0;
  /* Yield order: reserve only the pool's stock-size floor; an enlarged pool shrinks into what the
   * untiled frame leaves (the whole resident pool counts as available). */
  if (state.pool_stock_bytes) {
    state.pool_bytes = state.pool_stock_bytes;
  }
  return bevel_pipe_frame_reserve(state);
}

size_t bevel_untiled_headroom_bytes(const BevelUntiledBudget &b)
{
  return bevel_vram_sat_sub(bevel_pipe_available(b.vram), bevel_untiled_reserve_bytes(b));
}

bool bevel_untiled_fits(const BevelUntiledBudget &b)
{
  /* need + reserve <= available. */
  return bevel_vram_sat_add(bevel_untiled_need_bytes(b), bevel_untiled_reserve_bytes(b)) <=
         bevel_pipe_available(b.vram);
}

BevelTileDecision bevel_tile_decision(const BevelTileInputs &in)
{
  BevelTileDecision d;
  d.size = bevel_stock_tile_size(in);
  d.kind = BEVEL_TILES_STOCK;
  if (!in.balanced || !in.use_auto_tile || in.baking) {
    return d;
  }
  if (d.size.x == in.width && d.size.y == in.height) {
    /* Stock renders it untiled already. */
    return d;
  }
  if (bevel_untile_candidate(in) && in.have_memory_info && bevel_untiled_fits(in.budget)) {
    d.size = make_int2(in.width, in.height);
    d.kind = BEVEL_TILES_UNTILED;
    return d;
  }
  const int render_tile_size = bevel_render_tile_size(in.tile_size);
  if (render_tile_size <= BEVEL_TILE_ALIGN) {
    return d;
  }
  d.size = bevel_balanced_tile_size(in.width, in.height, render_tile_size);
  d.kind = BEVEL_TILES_BALANCED;
  return d;
}

int2 bevel_effective_tile_size(const BevelTileInputs &in)
{
  return bevel_tile_decision(in).size;
}

const char *bevel_tile_kind_name(const BevelTileKind kind)
{
  switch (kind) {
    case BEVEL_TILES_STOCK:
      return "stock";
    case BEVEL_TILES_BALANCED:
      return "balanced";
    case BEVEL_TILES_UNTILED:
      return "untiled";
  }
  return "stock";
}

CCL_NAMESPACE_END
/* BEVEL: BV-B5-1 end */
