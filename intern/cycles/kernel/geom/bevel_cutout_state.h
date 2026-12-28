/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 / BV-GLASS-SHADOW -- Fast Cut-Out Shadows and Architectural Glass Shadow
 * Shortcut: kernel-data side of the per-shader lookup (`kernel/bevel_data_arrays.h`). Included by
 * `kernel/bvh/intersect_filter.h` only where `__BEVEL_CUTOUT__` or `__BEVEL_GLASS_SHADOW__` is
 * defined. */

#pragma once

#include "kernel/geom/bevel_cutout_lookup.h"
#include "kernel/geom/bevel_glass_shadow.h"
/* BEVEL: Phase 5B begin */
#ifdef __BEVEL_GEOM_COMPACT__
#  include "kernel/geom/bevel_geom_compact.h"
#endif
/* BEVEL: Phase 5B end */
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

#if defined(__BEVEL_CUTOUT__) || defined(__BEVEL_GLASS_SHADOW__)

/* The CPU stores the Bevel arrays in `kg->bevel` (`kernel/device/cpu/globals.h`); GPU backends
 * place them at the tail of `kernel_params`. */
#  ifndef bevel_kernel_data_fetch
#    define bevel_kernel_data_fetch(name, index) kernel_data_fetch(name, index)
#  endif

/* Never inlined on Stock CPU (keeps stock traversal code-size and register allocation unaffected)
 * or CUDA (protects `intersect_shadow` (256, 128) launch bounds from spilling). Force-inlined on
 * OptiX (eliminates `__noinline__` PTX ABI call overhead on shadow any-hit) and on the dedicated
 * Bevel CPU megakernel (`__KERNEL_BEVEL_CPU_VARIANT__`). */
#  if defined(__KERNEL_OPTIX__) || defined(__KERNEL_BEVEL_CPU_VARIANT__)
#    define BEVEL_CUTOUT_NOINLINE ccl_device_forceinline
#  elif defined(__KERNEL_GPU__)
#    define BEVEL_CUTOUT_NOINLINE ccl_device_noinline
#  else
/* On the stock CPU TU `ccl_device_noinline` expands to `static inline`; force an out-of-line
 * function. */
#    define BEVEL_CUTOUT_NOINLINE ccl_attr_maybe_unused static ccl_never_inline
#  endif

/* Actions returned by `bevel_shadow_filter_resolve` to the shadow any-hit filter. */
#  define BEVEL_SHADOW_FILTER_STOCK 0 /* not handled: fall through to stock path */
#  define BEVEL_SHADOW_FILTER_BLOCK 1 /* opaque or exceeded bounce limit: stop traversal */
#  define BEVEL_SHADOW_FILTER_SKIP 2  /* transparent handled in filter: continue traversal */

#  ifdef __BEVEL_CUTOUT__
ccl_device_forceinline uint bevel_cutout_state_from_shader(
    KernelGlobals kg,
    const uint4 sh,
    const int object,
    const int prim,
    const float u,
    const float v)
{
  const int4 obj = bevel_kernel_data_fetch(bevel_cutout_object, object);
  if (obj.x == BEVEL_CUTOUT_UV_NONE || obj.z != int(sh.z)) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  const uint flags = sh.y;
  if ((flags & BEVEL_CUTOUT_FLAG_PROBE_OPAQUE) != 0u) {
    return BEVEL_CUTOUT_OPAQUE;
  }

  float2 uv;
  if (obj.y == ATTR_ELEMENT_CORNER) {
    const int base = obj.x + prim * 3;
    const float2 uv0 = kernel_data_fetch(attributes_float2, base + 0);
    const float2 uv1 = kernel_data_fetch(attributes_float2, base + 1);
    const float2 uv2 = kernel_data_fetch(attributes_float2, base + 2);
    uv = (1.0f - u - v) * uv0 + u * uv1 + v * uv2;
  }
  /* BEVEL: Phase 5B begin */
#    ifdef __BEVEL_GEOM_COMPACT__
  else if (obj.y == ATTR_ELEMENT_CORNER_UNORM16) {
    const int base = obj.x + prim * 3;
    const float2 uv0 = bevel_geom_compact_decode_uv_unorm16(
        kernel_data_fetch(attributes_normal, base + 0).value);
    const float2 uv1 = bevel_geom_compact_decode_uv_unorm16(
        kernel_data_fetch(attributes_normal, base + 1).value);
    const float2 uv2 = bevel_geom_compact_decode_uv_unorm16(
        kernel_data_fetch(attributes_normal, base + 2).value);
    uv = (1.0f - u - v) * uv0 + u * uv1 + v * uv2;
  }
#    endif
  /* BEVEL: Phase 5B end */
  else if (obj.y == ATTR_ELEMENT_VERTEX) {
    const packed_uint3 vi = kernel_data_fetch(tri_vindex, prim);
    const float2 uv0 = kernel_data_fetch(attributes_float2, obj.x + int(vi.x));
    const float2 uv1 = kernel_data_fetch(attributes_float2, obj.x + int(vi.y));
    const float2 uv2 = kernel_data_fetch(attributes_float2, obj.x + int(vi.z));
    uv = (1.0f - u - v) * uv0 + u * uv1 + v * uv2;
  }
  else if (obj.y == ATTR_ELEMENT_FACE) {
    uv = kernel_data_fetch(attributes_float2, obj.x + prim);
  }
  else {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  const uint4 grid = bevel_kernel_data_fetch(bevel_cutout_grid, int(sh.x));
  const int bw = int(grid.z & 0xFFFFu);
  const int bh = int(grid.z >> 16);
  if (bw <= 0 || bh <= 0) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  const ccl_global uint *words = &bevel_kernel_data_fetch(bevel_cutout_states, int(grid.w));
  return bevel_cutout_uv_state(
      uv,
      int(grid.x),
      int(grid.y),
      bw,
      bh,
      int(sh.w),
      int((flags >> BEVEL_CUTOUT_FLAG_EXT_SHIFT) & BEVEL_CUTOUT_FLAG_EXT_MASK),
      int((flags >> BEVEL_CUTOUT_FLAG_INTERP_SHIFT) & BEVEL_CUTOUT_FLAG_INTERP_MASK),
      (flags & BEVEL_CUTOUT_FLAG_INVERT) != 0u,
      (flags & BEVEL_CUTOUT_FLAG_ALPHA_ONE) != 0u,
      (flags & BEVEL_CUTOUT_FLAG_PROBE_INVERT) != 0u,
      words);
}

BEVEL_CUTOUT_NOINLINE uint bevel_cutout_state(
    KernelGlobals kg, const int object, const int prim, const float u, const float v)
{
  const uint shader = kernel_data_fetch(tri_shader, prim) & SHADER_MASK;
  const uint4 sh = bevel_kernel_data_fetch(bevel_cutout_shader, int(shader));
  /* Check glass-shadow sentinels and BEVEL_CUTOUT_GRID_NONE BEFORE touching bevel_cutout_object,
   * because bevel_cutout_object is not allocated when only glass-shadow is active. */
  if (sh.x >= BEVEL_GLASS_SHADOW_SENTINEL_MIN) {
    return BEVEL_CUTOUT_UNKNOWN;
  }

  return bevel_cutout_state_from_shader(kg, sh, object, prim, u, v);
}
#  endif /* __BEVEL_CUTOUT__ */

#  ifdef __BEVEL_GLASS_SHADOW__
/* BEVEL: BV-GLASS-SHADOW begin */
ccl_device_forceinline int bevel_glass_shadow_eval_from_shader(
    KernelGlobals kg,
    IntegratorShadowState state,
    const uint4 sh,
    const int object,
    const int prim,
    const int type,
    ccl_private uint *num_transparent_hits,
    const uint max_transparent_hits,
    ccl_private float3 *throughput)
{
  if (!bevel_glass_shadow_is_sentinel(sh.x)) {
    return BEVEL_GLASS_SHADOW_ACTION_STOCK;
  }

  bool backfacing_valid = false;
  bool backfacing = false;

  if (bevel_glass_shadow_is_backfacing_sentinel(sh.x)) {
    /* Static triangles only; motion triangles and motion-blurred objects bail to stock. */
    if (type != PRIMITIVE_TRIANGLE) {
      return BEVEL_GLASS_SHADOW_ACTION_STOCK;
    }
    const uint object_flag = kernel_data_fetch(object_flag, object);
#    ifdef __OBJECT_MOTION__
    if ((object_flag & SD_OBJECT_MOTION) != 0u) {
      return BEVEL_GLASS_SHADOW_ACTION_STOCK;
    }
#    endif

    const int position_offset = kernel_data_fetch(objects, object).position_offset;
    const uint3 vindex = kernel_data_fetch(tri_vindex, prim);
    const float3 v0 = kernel_data_fetch(tri_verts, position_offset + vindex.x);
    const float3 v1 = kernel_data_fetch(tri_verts, position_offset + vindex.y);
    const float3 v2 = kernel_data_fetch(tri_verts, position_offset + vindex.z);

    float3 Ng;
    if ((object_flag & SD_OBJECT_NEGATIVE_SCALE) && (object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
      Ng = normalize(cross(v2 - v0, v1 - v0));
    }
    else {
      Ng = normalize(cross(v1 - v0, v2 - v0));
    }

    if (!(object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
      const Transform itfm = kernel_data_fetch(objects, object).itfm;
      Ng = normalize(transform_direction_transposed(&itfm, Ng));
    }

    const float3 ray_D = INTEGRATOR_STATE(state, shadow_ray, D);
    backfacing = (dot(Ng, -ray_D) < 0.0f);
    backfacing_valid = true;
  }

  const bool accum_done = (INTEGRATOR_STATE(state, shadow_path, flag) &
                           PATH_RAY_BEVEL_SHADOW_ACCUM_DONE) != 0u;

  return bevel_glass_shadow_filter_action(
      sh, backfacing_valid, backfacing, accum_done, num_transparent_hits, max_transparent_hits, throughput);
}

/* Shadow any-hit evaluation for Architectural Glass Shadow Shortcut.
 * Reads `shadow_ray.D` and `shadow_path.flag` directly from `state` so the
 * `bvh_shadow_all_anyhit_filter` signature remains unchanged. Kept intact for unit tests;
 * hot path uses the fused `bevel_shadow_filter_resolve`. */
BEVEL_CUTOUT_NOINLINE int bevel_glass_shadow_eval(KernelGlobals kg,
                                                  IntegratorShadowState state,
                                                  const int object,
                                                  const int prim,
                                                  const int type,
                                                  ccl_private uint *num_transparent_hits,
                                                  const uint max_transparent_hits,
                                                  ccl_private float3 *throughput)
{
  const uint shader = kernel_data_fetch(tri_shader, prim) & SHADER_MASK;
  const uint4 sh = bevel_kernel_data_fetch(bevel_cutout_shader, int(shader));
  return bevel_glass_shadow_eval_from_shader(
      kg, state, sh, object, prim, type, num_transparent_hits, max_transparent_hits, throughput);
}
/* BEVEL: BV-GLASS-SHADOW end */
#  endif /* __BEVEL_GLASS_SHADOW__ */

/* BEVEL: BV-OPTIX-SHADOW-FILTER-FUSE begin */
/* Fused single-lookup shadow any-hit filter handling both Architectural Glass Shadow Shortcut
 * (`sh.x >= BEVEL_GLASS_SHADOW_SENTINEL_MIN`) and Fast Cut-Out Shadows
 * (`sh.x < BEVEL_GLASS_SHADOW_SENTINEL_MIN`). Accepts the already-fetched `shader` index
 * (`shader_id & SHADER_MASK`) and reads `bevel_cutout_shader[shader]` once. */
BEVEL_CUTOUT_NOINLINE int bevel_shadow_filter_resolve(KernelGlobals kg,
                                                      IntegratorShadowState state,
                                                      const int shader,
                                                      const int object,
                                                      const int prim,
                                                      const int type,
                                                      const float u,
                                                      const float v,
                                                      ccl_private uint *num_transparent_hits,
                                                      const uint max_transparent_hits,
                                                      ccl_private float3 *throughput)
{
  if ((type & PRIMITIVE_TRIANGLE) == 0) {
    return BEVEL_SHADOW_FILTER_STOCK;
  }

  const uint64_t bevel_features = kernel_data.kernel_features &
                                  (KERNEL_FEATURE_BEVEL_GLASS_SHADOW |
                                   KERNEL_FEATURE_BEVEL_CUTOUT);
  if (bevel_features == 0ULL) {
    return BEVEL_SHADOW_FILTER_STOCK;
  }

  const uint4 sh = bevel_kernel_data_fetch(bevel_cutout_shader, shader);

  if (sh.x >= BEVEL_GLASS_SHADOW_SENTINEL_MIN) {
#  ifdef __BEVEL_GLASS_SHADOW__
    if ((bevel_features & KERNEL_FEATURE_BEVEL_GLASS_SHADOW) != 0ULL &&
        sh.x < BEVEL_CUTOUT_GRID_NONE)
    {
      const int glass_action = bevel_glass_shadow_eval_from_shader(kg,
                                                                     state,
                                                                     sh,
                                                                     object,
                                                                     prim,
                                                                     type,
                                                                     num_transparent_hits,
                                                                     max_transparent_hits,
                                                                     throughput);
      if (glass_action == BEVEL_GLASS_SHADOW_ACTION_BLOCK) {
        return BEVEL_SHADOW_FILTER_BLOCK;
      }
      if (glass_action == BEVEL_GLASS_SHADOW_ACTION_SKIP) {
        return BEVEL_SHADOW_FILTER_SKIP;
      }
    }
#  else
    (void)throughput;
#  endif
    return BEVEL_SHADOW_FILTER_STOCK;
  }

#  ifdef __BEVEL_CUTOUT__
  if ((bevel_features & KERNEL_FEATURE_BEVEL_CUTOUT) != 0ULL && bevel_cutout_hit_applies(type)) {
    const uint bevel_state = bevel_cutout_state_from_shader(kg, sh, object, prim, u, v);
    const bool bevel_accum_done = (bevel_state == BEVEL_CUTOUT_TRANSPARENT) &&
                                  ((INTEGRATOR_STATE(state, shadow_path, flag) &
                                    PATH_RAY_BEVEL_SHADOW_ACCUM_DONE) != 0u);
    const int cutout_action = bevel_cutout_filter_action_round(
        bevel_state, bevel_accum_done, num_transparent_hits, max_transparent_hits);
    if (cutout_action == BEVEL_CUTOUT_FILTER_BLOCK) {
      return BEVEL_SHADOW_FILTER_BLOCK;
    }
    if (cutout_action == BEVEL_CUTOUT_FILTER_SKIP) {
      return BEVEL_SHADOW_FILTER_SKIP;
    }
  }
#  else
  (void)u;
  (void)v;
#  endif

  return BEVEL_SHADOW_FILTER_STOCK;
}
/* BEVEL: BV-OPTIX-SHADOW-FILTER-FUSE end */

/* Mark a multi-round shadow ray after Round 1 has traversed the full `[tmin, tmax]` segment so
 * Round 2+ skips already-accumulated glass-shadow and cut-out hits without double-counting. */
BEVEL_CUTOUT_NOINLINE void bevel_shadow_mark_accum_done(IntegratorShadowState state)
{
  INTEGRATOR_STATE_WRITE(state, shadow_path, flag) |= PATH_RAY_BEVEL_SHADOW_ACCUM_DONE;
}

#endif /* __BEVEL_CUTOUT__ || __BEVEL_GLASS_SHADOW__ */

CCL_NAMESPACE_END
