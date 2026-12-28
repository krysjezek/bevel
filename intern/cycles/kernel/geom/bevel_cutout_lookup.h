/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Fast Cut-Out Shadows: texture-space grid lookup and shadow any-hit filter
 * decision (pure, host-testable).
 *
 * A shadow-ray hit on a static triangle of an eligible object/shader interpolates its UV and
 * queries the conservative 2-bit block grid:
 * - TRANSPARENT: counted toward `max_transparent_hits` exactly like a stock transparent hit (past
 *   the limit the ray is blocked), then skipped (not recorded, no shader);
 * - OPAQUE: ray is blocked immediately (stock opaque branch);
 * - UNKNOWN, or ineligible object/shader/UV: stock path (record, shade).
 *
 * Portable across CUDA, OptiX, HIP, Metal, oneAPI, and CPU: uses only 32-bit integer and float
 * arithmetic, `floorf`, `min` / `max`, `abs`, `isfinite_safe`; no `double`, recursion, function
 * pointers, atomics, 64-bit integers, templates, or `std::`. */

#pragma once

#include "kernel/geom/bevel_cutout_bake.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* Sentinel values for ineligible shaders and objects. */
#define BEVEL_CUTOUT_GRID_NONE 0xFFFFFFFFu
#define BEVEL_CUTOUT_UV_NONE (-2147483647 - 1)

/* BEVEL: BV-GLASS-SHADOW begin */
/* Architectural Glass Shadow Shortcut sentinels stored in `bevel_cutout_shader[shader].x`
 * (reusing the per-shader table with zero new device arrays). Values `< SENTINEL_MIN` are
 * D1 texture-space cut-out grid indices; `BEVEL_CUTOUT_GRID_NONE` is ineligible. */
#define BEVEL_GLASS_SHADOW_CONST_OPAQUE 0xFFFFFFFEu
#define BEVEL_GLASS_SHADOW_CONST_WHITE 0xFFFFFFFDu
#define BEVEL_GLASS_SHADOW_CONST_TINT 0xFFFFFFFCu
#define BEVEL_GLASS_SHADOW_BACK_TRANS 0xFFFFFFFBu
#define BEVEL_GLASS_SHADOW_FRONT_TRANS 0xFFFFFFFAu
#define BEVEL_GLASS_SHADOW_SENTINEL_MIN 0xFFFFFFFAu
/* BEVEL: BV-GLASS-SHADOW end */

/* Packed flag bits in `bevel_cutout_shader[shader].y`. */
#define BEVEL_CUTOUT_FLAG_INVERT (1u << 0)
#define BEVEL_CUTOUT_FLAG_EXT_SHIFT 1u
#define BEVEL_CUTOUT_FLAG_EXT_MASK 3u
#define BEVEL_CUTOUT_FLAG_ALPHA_ONE (1u << 3)
#define BEVEL_CUTOUT_FLAG_INTERP_SHIFT 4u
#define BEVEL_CUTOUT_FLAG_INTERP_MASK 3u
#define BEVEL_CUTOUT_FLAG_PROBE_OPAQUE (1u << 6)
#define BEVEL_CUTOUT_FLAG_PROBE_INVERT (1u << 7)

/* Actions returned to the shadow any-hit filter. */
#define BEVEL_CUTOUT_FILTER_STOCK 0 /* stock path */
#define BEVEL_CUTOUT_FILTER_SKIP 1  /* counted, not recorded, no shader: continue traversal */
#define BEVEL_CUTOUT_FILTER_BLOCK 2 /* blocked: throughput 0, stop */

/* Pack shader flags for `bevel_cutout_shader[shader].y`. */
ccl_device_inline uint bevel_cutout_pack_shader_flags(const bool invert,
                                                      const int extension,
                                                      const bool alpha_is_one,
                                                      const int interpolation,
                                                      const bool probe_opaque,
                                                      const bool probe_invert)
{
  return (invert ? BEVEL_CUTOUT_FLAG_INVERT : 0u) |
         ((uint(extension) & BEVEL_CUTOUT_FLAG_EXT_MASK) << BEVEL_CUTOUT_FLAG_EXT_SHIFT) |
         (alpha_is_one ? BEVEL_CUTOUT_FLAG_ALPHA_ONE : 0u) |
         ((uint(interpolation) & BEVEL_CUTOUT_FLAG_INTERP_MASK) << BEVEL_CUTOUT_FLAG_INTERP_SHIFT) |
         (probe_opaque ? BEVEL_CUTOUT_FLAG_PROBE_OPAQUE : 0u) |
         (probe_invert ? BEVEL_CUTOUT_FLAG_PROBE_INVERT : 0u);
}

/* Pack grid block dimensions into `bevel_cutout_grid[grid_id].z`. */
ccl_device_inline uint bevel_cutout_pack_grid_dims(const int bw, const int bh)
{
  return (uint(bw) & 0xFFFFu) | ((uint(bh) & 0xFFFFu) << 16);
}

/* Whether the lookup applies to primitive type `type`: static triangles only (motion triangles,
 * curves, and points take the stock path). */
ccl_device_inline bool bevel_cutout_hit_applies(const int type)
{
  return type == PRIMITIVE_TRIANGLE;
}

/* Exact match to `ImageInterpolator::wrap_periodic` (`kernel/util/image.h`). */
ccl_device_inline int bevel_cutout_wrap_periodic(int x, const int size)
{
  x %= size;
  if (x < 0) {
    x += size;
  }
  return x;
}

/* Exact match to `ImageInterpolator::wrap_mirror` (`kernel/util/image.h`). */
ccl_device_inline int bevel_cutout_wrap_mirror(const int x, const int size)
{
  const int m = abs(x + ((x < 0) ? 1 : 0)) % (2 * size);
  return (m >= size) ? (2 * size - m - 1) : m;
}

/* Swap `TRANSPARENT <-> OPAQUE` while keeping `UNKNOWN` unchanged (used by `probe_invert`). */
ccl_device_inline uint bevel_cutout_invert_known_state(const uint state)
{
  if (state == BEVEL_CUTOUT_TRANSPARENT) {
    return BEVEL_CUTOUT_OPAQUE;
  }
  if (state == BEVEL_CUTOUT_OPAQUE) {
    return BEVEL_CUTOUT_TRANSPARENT;
  }
  return BEVEL_CUTOUT_UNKNOWN;
}

/* Look up the conservative 2-bit state for interpolated `uv` against a baked block grid. */
ccl_device_inline uint bevel_cutout_uv_state(const float2 uv,
                                             const int w,
                                             const int h,
                                             const int bw,
                                             const int bh,
                                             const int block_shift,
                                             const int extension,
                                             const int interpolation,
                                             const bool invert,
                                             const bool alpha_one,
                                             const bool probe_invert,
                                             const ccl_global uint *grid_words)
{
  if (w <= 0 || h <= 0 || bw <= 0 || bh <= 0 || block_shift < 0 || block_shift > 15) {
    return BEVEL_CUTOUT_UNKNOWN;
  }
  if (!(isfinite_safe(uv.x) && isfinite_safe(uv.y))) {
    return BEVEL_CUTOUT_UNKNOWN;
  }
  const float maxuv = fmaxf(fabsf(uv.x), fabsf(uv.y));
  const float size = float(max(w, h));
  if (!(maxuv * size < BEVEL_CUTOUT_MAX_TEXEL_COORD)) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  int ix = int(floorf(uv.x * float(w)));
  int iy = int(floorf(uv.y * float(h)));

  if (extension == BEVEL_CUTOUT_EXT_REPEAT) {
    ix = bevel_cutout_wrap_periodic(ix, w);
    iy = bevel_cutout_wrap_periodic(iy, h);
  }
  else if (extension == BEVEL_CUTOUT_EXT_EXTEND) {
    ix = min(max(ix, 0), w - 1);
    iy = min(max(iy, 0), h - 1);
  }
  else if (extension == BEVEL_CUTOUT_EXT_MIRROR) {
    ix = bevel_cutout_wrap_mirror(ix, w);
    iy = bevel_cutout_wrap_mirror(iy, h);
  }
  else if (extension == BEVEL_CUTOUT_EXT_CLIP) {
    const int pad = bevel_cutout_block_pad(interpolation);
    if (ix < -pad || ix >= w + pad || iy < -pad || iy >= h + pad) {
      uint state = (alpha_one != invert) ? BEVEL_CUTOUT_OPAQUE : BEVEL_CUTOUT_TRANSPARENT;
      if (probe_invert) {
        state = bevel_cutout_invert_known_state(state);
      }
      return state;
    }
    if (ix < 0 || ix >= w || iy < 0 || iy >= h) {
      return BEVEL_CUTOUT_UNKNOWN;
    }
  }
  else {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  if (grid_words == nullptr) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  const int bx = ix >> block_shift;
  const int by = iy >> block_shift;
  if (bx < 0 || bx >= bw || by < 0 || by >= bh) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  uint state = bevel_cutout_unpack_state(grid_words, uint(by) * uint(bw) + uint(bx));
  if (probe_invert) {
    state = bevel_cutout_invert_known_state(state);
  }
  return state;
}

/* Filter decision for conservative state `state`; a TRANSPARENT hit increments
 * `*num_transparent_hits` to preserve stock's transparent-bounce limit semantics. When
 * `accum_done` is true (Round 2+ of a multi-round shadow ray), TRANSPARENT hits were already
 * counted during Round 1's full `[tmin, tmax]` traversal and are skipped without re-counting. */
ccl_device_inline int bevel_cutout_filter_action_round(const uint state,
                                                       const bool accum_done,
                                                       ccl_private uint *num_transparent_hits,
                                                       const uint max_transparent_hits)
{
  if (state == BEVEL_CUTOUT_TRANSPARENT) {
    if (accum_done) {
      return BEVEL_CUTOUT_FILTER_SKIP;
    }
    *num_transparent_hits += 1;
    return (*num_transparent_hits > max_transparent_hits) ? BEVEL_CUTOUT_FILTER_BLOCK :
                                                            BEVEL_CUTOUT_FILTER_SKIP;
  }
  if (state == BEVEL_CUTOUT_OPAQUE) {
    return BEVEL_CUTOUT_FILTER_BLOCK;
  }
  return BEVEL_CUTOUT_FILTER_STOCK;
}

ccl_device_inline int bevel_cutout_filter_action(const uint state,
                                                 ccl_private uint *num_transparent_hits,
                                                 const uint max_transparent_hits)
{
  return bevel_cutout_filter_action_round(state, false, num_transparent_hits, max_transparent_hits);
}

CCL_NAMESPACE_END
