/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-GLASS-SHADOW -- Architectural Glass Shadow Shortcut: pure, host-testable sentinel
 * packing/unpacking and shadow any-hit filter decision.
 *
 * Reuses the existing `bevel_cutout_shader` (`uint4` per shader) device array via high sentinel
 * values in `.x`:
 * - `BEVEL_GLASS_SHADOW_CONST_OPAQUE` (0xFFFFFFFEu): Tier 0, shadow ray is constant opaque (0,0,0).
 * - `BEVEL_GLASS_SHADOW_CONST_WHITE`  (0xFFFFFFFDu): Tier 1, shadow ray is constant Transparent(1,1,1).
 * - `BEVEL_GLASS_SHADOW_CONST_TINT`   (0xFFFFFFFCu): Tier 2, shadow ray is constant Transparent(r,g,b)
 *   stored bit-exactly as IEEE-754 floats via `__float_as_uint` in `.y, .z, .w`.
 * - `BEVEL_GLASS_SHADOW_BACK_TRANS`   (0xFFFFFFFBu): Tier 3a, frontfacing=opaque, backfacing=Transparent(r,g,b).
 * - `BEVEL_GLASS_SHADOW_FRONT_TRANS`  (0xFFFFFFFAu): Tier 3b, frontfacing=Transparent(r,g,b), backfacing=opaque.
 *
 * Portable across CPU, CUDA, and OptiX: uses only 32-bit integer and float arithmetic. */

#pragma once

#include "kernel/geom/bevel_cutout_lookup.h"
#include "kernel/types.h"
#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

/* Actions returned to the shadow any-hit filter. */
#define BEVEL_GLASS_SHADOW_ACTION_STOCK 0 /* not a glass-shadow hit: fall through */
#define BEVEL_GLASS_SHADOW_ACTION_BLOCK 1 /* opaque or exceeded bounce limit: stop traversal */
#define BEVEL_GLASS_SHADOW_ACTION_SKIP 2  /* transparent handled in filter: continue traversal */

ccl_device_inline bool bevel_glass_shadow_is_sentinel(const uint x)
{
  return (x >= BEVEL_GLASS_SHADOW_SENTINEL_MIN) && (x < BEVEL_CUTOUT_GRID_NONE);
}

ccl_device_inline bool bevel_glass_shadow_is_backfacing_sentinel(const uint x)
{
  return (x == BEVEL_GLASS_SHADOW_BACK_TRANS) || (x == BEVEL_GLASS_SHADOW_FRONT_TRANS);
}

ccl_device_inline uint4 bevel_glass_shadow_pack_opaque()
{
  return make_uint4(BEVEL_GLASS_SHADOW_CONST_OPAQUE, 0u, 0u, 0u);
}

ccl_device_inline uint4 bevel_glass_shadow_pack_white()
{
  return make_uint4(BEVEL_GLASS_SHADOW_CONST_WHITE, 0u, 0u, 0u);
}

ccl_device_inline uint4 bevel_glass_shadow_pack_tint(const float3 tint)
{
  return make_uint4(BEVEL_GLASS_SHADOW_CONST_TINT,
                    __float_as_uint(tint.x),
                    __float_as_uint(tint.y),
                    __float_as_uint(tint.z));
}

ccl_device_inline uint4 bevel_glass_shadow_pack_back_trans(const float3 tint)
{
  return make_uint4(BEVEL_GLASS_SHADOW_BACK_TRANS,
                    __float_as_uint(tint.x),
                    __float_as_uint(tint.y),
                    __float_as_uint(tint.z));
}

ccl_device_inline uint4 bevel_glass_shadow_pack_front_trans(const float3 tint)
{
  return make_uint4(BEVEL_GLASS_SHADOW_FRONT_TRANS,
                    __float_as_uint(tint.x),
                    __float_as_uint(tint.y),
                    __float_as_uint(tint.z));
}

ccl_device_inline float3 bevel_glass_shadow_unpack_tint(const uint4 sh)
{
  return make_float3(__uint_as_float(sh.y), __uint_as_float(sh.z), __uint_as_float(sh.w));
}

/* Pure filter decision for a packed `bevel_cutout_shader[shader]` entry.
 *
 * - `backfacing_valid`: must be true when `sh.x` is a Tier 3 sentinel (`BACK_TRANS` /
 *   `FRONT_TRANS`); if false (e.g. motion triangle or motion-blurred object), returns `STOCK`.
 * - `backfacing`: `dot(Ng, -ray_D) < 0.0f` matching `shader_setup_from_ray`.
 * - `accum_done`: true on Round 2+ of a multi-round shadow ray (`PATH_RAY_BEVEL_SHADOW_ACCUM_DONE`);
 *   transparent hits were already accumulated and counted during Round 1's full `[tmin, tmax]`
 *   traversal, so they are skipped without re-multiplying `*throughput` or re-incrementing
 *   `*num_transparent_hits`. */
ccl_device_inline int bevel_glass_shadow_filter_action(const uint4 sh,
                                                       const bool backfacing_valid,
                                                       const bool backfacing,
                                                       const bool accum_done,
                                                       ccl_private uint *num_transparent_hits,
                                                       const uint max_transparent_hits,
                                                       ccl_private float3 *throughput)
{
  if (!bevel_glass_shadow_is_sentinel(sh.x)) {
    return BEVEL_GLASS_SHADOW_ACTION_STOCK;
  }

  if (sh.x == BEVEL_GLASS_SHADOW_CONST_OPAQUE) {
    return BEVEL_GLASS_SHADOW_ACTION_BLOCK;
  }

  bool is_white = false;
  float3 tint = one_float3();

  if (sh.x == BEVEL_GLASS_SHADOW_CONST_WHITE) {
    is_white = true;
  }
  else if (sh.x == BEVEL_GLASS_SHADOW_CONST_TINT) {
    tint = bevel_glass_shadow_unpack_tint(sh);
  }
  else {
    /* Tier 3 (`BEVEL_GLASS_SHADOW_BACK_TRANS` or `BEVEL_GLASS_SHADOW_FRONT_TRANS`). */
    if (!backfacing_valid) {
      return BEVEL_GLASS_SHADOW_ACTION_STOCK;
    }
    const bool is_transparent = (sh.x == BEVEL_GLASS_SHADOW_BACK_TRANS) ? backfacing : !backfacing;
    if (!is_transparent) {
      return BEVEL_GLASS_SHADOW_ACTION_BLOCK;
    }
    tint = bevel_glass_shadow_unpack_tint(sh);
    is_white = (tint.x == 1.0f && tint.y == 1.0f && tint.z == 1.0f);
  }

  if (accum_done) {
    return BEVEL_GLASS_SHADOW_ACTION_SKIP;
  }

  *num_transparent_hits += 1;
  if (*num_transparent_hits > max_transparent_hits) {
    return BEVEL_GLASS_SHADOW_ACTION_BLOCK;
  }

  if (!is_white) {
    *throughput *= tint;
    if (is_zero(*throughput)) {
      return BEVEL_GLASS_SHADOW_ACTION_BLOCK;
    }
  }

  return BEVEL_GLASS_SHADOW_ACTION_SKIP;
}

CCL_NAMESPACE_END
