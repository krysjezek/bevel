/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

#include "kernel/bvh/bvh.h"

#include "kernel/integrator/state.h"
#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/state_util.h"
#ifdef __BEVEL_LT04__
/* BEVEL: BV-LT04 begin */
#  include "kernel/light/bevel_lt04.h"
/* BEVEL: BV-LT04 end */
#endif
#ifdef __BEVEL_SHADOW_DIRECT__
/* BEVEL: BV-SHADOW-DIRECT begin */
#  include "kernel/integrator/bevel_shadow_direct.h"
/* BEVEL: BV-SHADOW-DIRECT end */
#endif

CCL_NAMESPACE_BEGIN

/* Visibility for the shadow ray. */
ccl_device_forceinline uint integrate_intersect_shadow_visibility(ConstIntegratorShadowState state)
{
  uint visibility = PATH_RAY_VISIBILITY_SHADOW;

#ifdef __SHADOW_CATCHER__
  const uint32_t path_flag = INTEGRATOR_STATE(state, shadow_path, flag);
  visibility = SHADOW_CATCHER_PATH_VISIBILITY(path_flag, visibility);
#endif

  return visibility;
}

#ifdef __BEVEL_SHADOW_DIRECT__
/* Keep noinline on CUDA (`BEVEL_SHADOW_DIRECT_WRITE_ATTR`) so `bvh_intersect_shadow` stays
 * isolated from `kernel_gpu_integrator_intersect_shadow` (0 spills at (256, 128)) and is not
 * duplicated into `bevel_lt04_intersect_shadow_cold`. */
BEVEL_SHADOW_DIRECT_WRITE_ATTR bool integrate_intersect_shadow_opaque(
    KernelGlobals kg,
    IntegratorShadowState state,
    const ccl_private Ray *ray,
    const uint visibility,
    const bool write_num_hits = true)
#else
ccl_device bool integrate_intersect_shadow_opaque(KernelGlobals kg,
                                                  IntegratorShadowState state,
                                                  const ccl_private Ray *ray,
                                                  const uint visibility)
#endif
{
  /* Mask which will pick only opaque visibility bits from the `visibility`.
   * Calculate the mask at compile time: the visibility will either be a high bits for the shadow
   * catcher objects, or lower bits for the regular objects (there is no need to check the path
   * state here again). */
  constexpr const uint opaque_mask = SHADOW_CATCHER_VISIBILITY_SHIFT(
                                         PATH_RAY_VISIBILITY_SHADOW_OPAQUE) |
                                     PATH_RAY_VISIBILITY_SHADOW_OPAQUE;

  const bool opaque_hit = scene_intersect_shadow(kg, ray, visibility & opaque_mask);

  /* Only record the number of hits if nothing was hit, so that the shadow shading kernel does not
   * consider any intersections. There is no need to write anything to the state if the hit is
   * opaque because in this case the path is terminated. */
#ifdef __BEVEL_SHADOW_DIRECT__
  if (!opaque_hit && write_num_hits) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  }
#else
  if (!opaque_hit) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  }
#endif

  return opaque_hit;
}

ccl_device_forceinline int integrate_shadow_max_transparent_hits(KernelGlobals kg,
                                                                 ConstIntegratorShadowState state)
{
  const int transparent_max_bounce = kernel_data.integrator.transparent_max_bounce;
  const int transparent_bounce = INTEGRATOR_STATE(state, shadow_path, transparent_bounce);

  return max(transparent_max_bounce - transparent_bounce, 0);
}

#ifdef __TRANSPARENT_SHADOWS__
#  ifndef __KERNEL_GPU__
ccl_device int shadow_intersections_compare(const void *a, const void *b)
{
  const Intersection *isect_a = (const Intersection *)a;
  const Intersection *isect_b = (const Intersection *)b;

  if (isect_a->t < isect_b->t) {
    return -1;
  }
  if (isect_a->t > isect_b->t) {
    return 1;
  }
  return 0;
}
#  endif

ccl_device_inline void sort_shadow_intersections(IntegratorShadowState state, uint num_hits)
{
  kernel_assert(num_hits > 0);

#  ifdef __KERNEL_GPU__
  /* Use bubble sort which has more friendly memory pattern on GPU. */
  bool swapped;
  do {
    swapped = false;
    for (int j = 0; j < num_hits - 1; ++j) {
      if (INTEGRATOR_STATE_ARRAY(state, shadow_isect, j, t) >
          INTEGRATOR_STATE_ARRAY(state, shadow_isect, j + 1, t))
      {
        struct Intersection tmp_j ccl_optional_struct_init;
        struct Intersection tmp_j_1 ccl_optional_struct_init;
        integrator_state_read_shadow_isect(state, &tmp_j, j);
        integrator_state_read_shadow_isect(state, &tmp_j_1, j + 1);
        integrator_state_write_shadow_isect(state, &tmp_j_1, j);
        integrator_state_write_shadow_isect(state, &tmp_j, j + 1);
        swapped = true;
      }
    }
    --num_hits;
  } while (swapped);
#  else
  Intersection *isect_array = (Intersection *)state->shadow_isect;
  qsort(isect_array, num_hits, sizeof(Intersection), shadow_intersections_compare);
#  endif
}

#  ifdef __BEVEL_SHADOW_DIRECT__
/* Returns: 0 = unoccluded with 0 recorded hits, 1 = unoccluded with >= 1 hits, 2 = opaque hit.
 * Keep noinline on CUDA (`BEVEL_SHADOW_DIRECT_WRITE_ATTR`) so `sort_shadow_intersections` and
 * transparent-shadow register pressure stay isolated from `kernel_gpu_integrator_intersect_shadow`
 * (0 local memory spills at (256, 128)). */
BEVEL_SHADOW_DIRECT_WRITE_ATTR int integrate_intersect_shadow_transparent_direct(
    KernelGlobals kg,
    IntegratorShadowState state,
    const ccl_private Ray *ray,
    const uint visibility)
{
  const uint max_transparent_hits = integrate_shadow_max_transparent_hits(kg, state);
  uint num_hits = 0;
  float3 throughput = one_float3();
  scene_intersect_shadow_all(
      kg, state, ray, visibility, max_transparent_hits, &num_hits, &throughput);

  const bool opaque_hit = is_zero(throughput);

  if (!isequal(throughput, one_float3())) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
  }

  if (!opaque_hit) {
    if (num_hits == 0) {
      return 0;
    }

    const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
    sort_shadow_intersections(state, num_recorded_hits);
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;

#    if defined(__BEVEL_CUTOUT__) || defined(__BEVEL_GLASS_SHADOW__)
    /* BEVEL: BV-GLASS-SHADOW begin */
    if ((kernel_data.kernel_features &
         (KERNEL_FEATURE_BEVEL_CUTOUT | KERNEL_FEATURE_BEVEL_GLASS_SHADOW)) &&
        num_hits >= INTEGRATOR_SHADOW_ISECT_SIZE)
    {
      bevel_shadow_mark_accum_done(state);
    }
    /* BEVEL: BV-GLASS-SHADOW end */
#    endif
    return 1;
  }

  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  return 2;
}
#  else
ccl_device bool integrate_intersect_shadow_transparent(KernelGlobals kg,
                                                       IntegratorShadowState state,
                                                       const ccl_private Ray *ray,
                                                       const uint visibility)
{
  /* Limit the number hits to the max transparent bounces allowed and the size that we
   * have available in the integrator state. */
  const uint max_transparent_hits = integrate_shadow_max_transparent_hits(kg, state);
  uint num_hits = 0;
  float3 throughput = one_float3();
  scene_intersect_shadow_all(
      kg, state, ray, visibility, max_transparent_hits, &num_hits, &throughput);

  const bool opaque_hit = is_zero(throughput);

  /* Computed throughput from baked shadow transparency, where we can bypass recording
   * intersections and shader evaluation.
   * The hypothesis here is that the majority of the shadow rays do not hit anything, and the
   * kernel is memory-bound. Try to avoid unnecessary access and writes to the global memory. */
  if (!isequal(throughput, one_float3())) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
  }

  if (!opaque_hit) {
    const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);

    if (num_recorded_hits > 0) {
      sort_shadow_intersections(state, num_recorded_hits);
    }

    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;

#    if defined(__BEVEL_CUTOUT__) || defined(__BEVEL_GLASS_SHADOW__)
    /* BEVEL: BV-GLASS-SHADOW begin */
    if ((kernel_data.kernel_features &
         (KERNEL_FEATURE_BEVEL_CUTOUT | KERNEL_FEATURE_BEVEL_GLASS_SHADOW)) &&
        num_hits >= INTEGRATOR_SHADOW_ISECT_SIZE)
    {
      bevel_shadow_mark_accum_done(state);
    }
    /* BEVEL: BV-GLASS-SHADOW end */
#    endif
  }
  else {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  }

  return opaque_hit;
}
#  endif
#endif

#ifdef __BEVEL_LT04__
/* BEVEL: BV-LT04 begin */
BEVEL_LT04_COLD void bevel_lt04_intersect_shadow_cold(KernelGlobals kg,
                                                      IntegratorShadowState state,
                                                      const ccl_private Ray *ray,
                                                      const uint visibility,
                                                      ccl_private bool *ccl_restrict r_handled)
{
  /* Reuse `shadow_path.unshadowed_throughput` ONLY on direct-light shadow rays so it never
   * conflicts with `KERNEL_FEATURE_AO_ADDITIVE` (`PATH_RAY_SHADOW_FOR_AO`). */
  if ((INTEGRATOR_STATE(state, shadow_path, flag) & PATH_RAY_SHADOW_FOR_AO) != 0U) {
    *r_handled = false;
    return;
  }

  const float shadow_opacity = bevel_lt04_shadow_opacity(kg, ray);
  if (shadow_opacity >= 1.0f) {
    *r_handled = false;
    return;
  }

  *r_handled = true;

  if (shadow_opacity <= 0.0f) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
    INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = ray->tmax;
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }

  /* Light does not cast shadows (`SHADER_CAST_SHADOW == 0` sets `tmin == tmax`), or degenerate
   * zero-length ray: skip tracing and skip shadow opacity resolution in `SHADE_SHADOW`. */
  if (ray->tmin >= ray->tmax) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }

  /* Save original unoccluded throughput ONCE on the first shadow intersection batch.
   * Subsequent transparent-hit batches always enter with
   * `ray->tmin = intersection_t_offset(...) > 0.0f`. */
  if (ray->tmin == 0.0f) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, unshadowed_throughput) = INTEGRATOR_STATE(
        state, shadow_path, throughput);
  }

#  ifdef __TRANSPARENT_SHADOWS__
  if (kernel_data.integrator.transparent_shadows) {
    const uint max_transparent_hits = integrate_shadow_max_transparent_hits(kg, state);
    uint num_hits = 0;
    float3 baked_throughput = one_float3();
    scene_intersect_shadow_all(
        kg, state, ray, visibility, max_transparent_hits, &num_hits, &baked_throughput);

    if (is_zero(baked_throughput)) {
      /* Opaque blocker hit (in batch 1 or any subsequent batch): resolve ONCE from original
       * unoccluded throughput (`T_total = 0 -> unshadowed * (1 - shadow_opacity)`). */
      const Spectrum unshadowed = INTEGRATOR_STATE(state, shadow_path, unshadowed_throughput);
      INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) =
          bevel_lt04_resolve_shadow_throughput(unshadowed, zero_spectrum(), shadow_opacity);
      INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
      INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = ray->tmax;
      integrator_shadow_path_next(
          state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
      return;
    }

    /* Accumulate raw baked curve/hair/glass shadow transmittance without mixing `shadow_opacity`
     * yet. */
    if (!isequal(baked_throughput, one_float3())) {
      INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= baked_throughput;
    }

    const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
    if (num_recorded_hits > 0) {
      sort_shadow_intersections(state, num_recorded_hits);
    }
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;
#    if defined(__BEVEL_CUTOUT__) || defined(__BEVEL_GLASS_SHADOW__)
    if ((kernel_data.kernel_features &
         (KERNEL_FEATURE_BEVEL_CUTOUT | KERNEL_FEATURE_BEVEL_GLASS_SHADOW)) &&
        num_hits >= INTEGRATOR_SHADOW_ISECT_SIZE)
    {
      bevel_shadow_mark_accum_done(state);
    }
#    endif
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }
#  endif

  const bool opaque_hit = integrate_intersect_shadow_opaque(kg, state, ray, visibility);
  if (opaque_hit) {
    const Spectrum unshadowed = INTEGRATOR_STATE(state, shadow_path, unshadowed_throughput);
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) = bevel_lt04_resolve_shadow_throughput(
        unshadowed, zero_spectrum(), shadow_opacity);
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
    INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = ray->tmax;
  }
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}
/* BEVEL: BV-LT04 end */
#endif

#ifdef __BEVEL_SHADOW_DIRECT__
/* BEVEL: BV-SHADOW-DIRECT begin */
ccl_device void integrator_intersect_shadow(KernelGlobals kg,
                                            IntegratorShadowState state,
                                            ccl_global float *ccl_restrict render_buffer = nullptr)
/* BEVEL: BV-SHADOW-DIRECT end */
#else
ccl_device void integrator_intersect_shadow(KernelGlobals kg, IntegratorShadowState state)
#endif
{
  PROFILING_INIT(kg, PROFILING_INTERSECT_SHADOW);

  /* Read ray from integrator state into local memory. */
  Ray ray ccl_optional_struct_init;
  integrator_state_read_shadow_ray(state, &ray);
  integrator_state_read_shadow_ray_self(state, &ray);
  /* Compute visibility. */
  const uint visibility = integrate_intersect_shadow_visibility(state);

#ifdef __BEVEL_LT04__
  /* BEVEL: BV-LT04 begin */
  if (UNLIKELY((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_LT04_SHADOW) != 0ULL)) {
    bool bevel_handled = false;
    bevel_lt04_intersect_shadow_cold(kg, state, &ray, visibility, &bevel_handled);
    if (bevel_handled) {
      return;
    }
  }
  /* BEVEL: BV-LT04 end */
#endif

#ifdef __BEVEL_SHADOW_DIRECT__
  /* BEVEL: BV-SHADOW-DIRECT begin */
#  ifdef __TRANSPARENT_SHADOWS__
  const int shadow_result = (kernel_data.integrator.transparent_shadows) ?
                                integrate_intersect_shadow_transparent_direct(
                                    kg, state, &ray, visibility) :
                                (integrate_intersect_shadow_opaque(
                                     kg, state, &ray, visibility, false) ?
                                     2 :
                                     0);
#  else
  const int shadow_result = integrate_intersect_shadow_opaque(
                                kg, state, &ray, visibility, false) ?
                                2 :
                                0;
#  endif

  if (shadow_result == 2) {
    /* Hit an opaque surface, shadow path ends here. */
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

  if (shadow_result == 0) {
    bevel_shadow_direct_finish_zero_hits(kg, state, render_buffer);
    return;
  }
  /* BEVEL: BV-SHADOW-DIRECT end */
#else
#  ifdef __TRANSPARENT_SHADOWS__
  /* TODO: compile different kernels depending on this? Especially for OptiX
   * conditional trace calls are bad. */
  const bool opaque_hit = (kernel_data.integrator.transparent_shadows) ?
                              integrate_intersect_shadow_transparent(kg, state, &ray, visibility) :
                              integrate_intersect_shadow_opaque(kg, state, &ray, visibility);
#  else
  const bool opaque_hit = integrate_intersect_shadow_opaque(kg, state, &ray, visibility);
#  endif

  if (opaque_hit) {
    /* Hit an opaque surface, shadow path ends here. */
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }
#endif

  /* Hit nothing or transparent surfaces, continue to shadow kernel
   * for shading and render buffer output.
   *
   * TODO: could also write to render buffer directly if no transparent shadows?
   * Could save a kernel execution for the common case. */
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

CCL_NAMESPACE_END
