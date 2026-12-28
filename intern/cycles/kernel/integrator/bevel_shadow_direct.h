/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/features.h"
#include "kernel/types.h"

#ifdef __BEVEL_SHADOW_DIRECT__
#  include "kernel/globals.h"

#  include "kernel/film/light_passes.h"

#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"
#endif

CCL_NAMESPACE_BEGIN

/* BV-SHADOW-DIRECT (Phase 4A + P15-B2, feature bit 49):
 * Unoccluded Shadow Ray Direct-Write & Shadow-Queue Bypass.
 *
 * When a GPU shadow ray finishes `integrator_intersect_shadow` unoccluded with zero remaining
 * surface hits to shade (`num_hits == 0`, including hits already resolved in-filter by
 * `BV-CUTOUT`, `BV-GLASS-SHADOW`, or baked curve shadow transparency), and none of the
 * `SHADE_SHADOW`-only features apply (non-empty volume stack, shadow catcher, light passes,
 * AO shadow rays, or `BV-LT04` shadow opacity), write the direct-light contribution directly to
 * `render_buffer` (including volume scattering guiding passes when active) and terminate the
 * shadow path here.
 *
 * This bypasses queuing `DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW` and lets `compact_shadow_paths()`
 * hit its `num_active_paths == 0` early-out when no transparent/volume shadow rays remain.
 *
 * Pure host- and device-callable policy predicate kept outside `#ifdef __BEVEL_SHADOW_DIRECT__`
 * so unit tests can verify every bypass/fallback branch directly. */
ccl_device_forceinline bool bevel_shadow_direct_eligible(const uint64_t kernel_features,
                                                         const bool has_render_buffer,
                                                         const bool has_shadow_catcher,
                                                         const uint32_t path_flag,
                                                         const bool volume_stack_is_empty)
{
  if (!has_render_buffer || (kernel_features & KERNEL_FEATURE_BEVEL_SHADOW_DIRECT) == 0ULL) {
    return false;
  }

  /* Fall back to `integrator_shade_shadow` whenever scene-level features require extra pass
   * routing or shadow-opacity resolution beyond Combined + Adaptive Aux + Volume Guiding +
   * Lightgroup.
   * Note: `__PATH_GUIDING__` is CPU-only (`kernel/features.h`), so `guiding_record_direct_light`
   * is always a no-op on GPU. */
  constexpr uint64_t kDisallowedFeatures = KERNEL_FEATURE_SHADOW_CATCHER |
                                           KERNEL_FEATURE_LIGHT_PASSES | KERNEL_FEATURE_AO |
                                           KERNEL_FEATURE_BEVEL_LT04_SHADOW;
  if ((kernel_features & kDisallowedFeatures) != 0ULL) {
    return false;
  }

  if (has_shadow_catcher) {
    return false;
  }

  if ((path_flag & (PATH_RAY_SHADOW_FOR_AO | PATH_RAY_SHADOW_CATCHER_HIT |
                    PATH_RAY_SHADOW_CATCHER_PASS)) != 0U)
  {
    return false;
  }

  if (!volume_stack_is_empty) {
    return false;
  }

  return true;
}

#ifdef __BEVEL_SHADOW_DIRECT__

#  ifndef BEVEL_SHADOW_DIRECT_WRITE_ATTR
#    ifdef __KERNEL_OPTIX__
/* Function calls are discouraged in OptiX PTX (`optix/compat.h`); inline in raygen. */
#      define BEVEL_SHADOW_DIRECT_WRITE_ATTR ccl_device_forceinline
#    else
/* Keep register usage isolated from `integrator_intersect_shadow`'s BVH traversal hot loop on
 * CUDA so `kernel_gpu_integrator_intersect_shadow` stays at 0 spills under (256, 128). */
#      define BEVEL_SHADOW_DIRECT_WRITE_ATTR ccl_device_noinline
#    endif
#  endif

ccl_device_forceinline bool bevel_shadow_direct_can_bypass(
    KernelGlobals kg,
    ConstIntegratorShadowState state,
    const ccl_global float *ccl_restrict render_buffer)
{
  if (!bevel_shadow_direct_eligible(kernel_data.kernel_features,
                                    render_buffer != nullptr,
                                    kernel_data.integrator.has_shadow_catcher != 0,
                                    INTEGRATOR_STATE(state, shadow_path, flag),
                                    true))
  {
    return false;
  }

#  ifdef __VOLUME__
  /* `integrator_shade_shadow` still marches the shadow volume stack even when `num_hits == 0`
   * (world volume or ray originating inside an object volume). When `KERNEL_FEATURE_VOLUME` is
   * disabled, `integrator_state_shadow_volume_stack_is_empty` returns true with zero memory reads.
   */
  if (!integrator_state_shadow_volume_stack_is_empty(kg, state)) {
    return false;
  }
#  endif

  return true;
}

ccl_device_forceinline void bevel_shadow_direct_write_and_terminate(
    KernelGlobals kg,
    IntegratorShadowState state,
    ccl_global float *ccl_restrict render_buffer)
{
  /* Exact match to `film_write_direct_light` (`kernel/film/light_passes.h`) for unoccluded
   * non-AO, non-shadow-catcher, non-light-pass shadow paths (including volume guiding passes). */
  Spectrum contribution = INTEGRATOR_STATE(state, shadow_path, throughput);
#  ifdef __BEVEL_SMART_CLAMP__
  /* BEVEL: BV-SMART-CLAMP begin */
  if (UNLIKELY((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_SMART_CLAMP) != 0ULL)) {
    bevel_smart_clamp_light_cold(kg,
                                 &contribution,
                                 INTEGRATOR_STATE(state, shadow_path, bounce),
                                 INTEGRATOR_STATE(state, shadow_path, diffuse_bounce),
                                 INTEGRATOR_STATE(state, shadow_path, flag));
  }
  else
  /* BEVEL: BV-SMART-CLAMP end */
#  endif
  {
    film_clamp_light(kg, &contribution, INTEGRATOR_STATE(state, shadow_path, bounce));
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer_shadow(kg, state, render_buffer);

  if (kernel_data.film.light_pass_flag & PASSMASK(COMBINED)) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_combined, contribution);
  }

  if (kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED) {
    const int sample = INTEGRATOR_STATE(state, shadow_path, sample);
    film_write_adaptive_buffer(kg, sample, contribution, buffer);
  }

  /* BEVEL: P15-B2 begin */
  if (kernel_data.film.pass_volume_scatter != PASS_UNUSED ||
      kernel_data.film.pass_volume_transmit != PASS_UNUSED)
  {
    film_write_volume_scattering_guiding_pass(kg,
                                              buffer,
                                              INTEGRATOR_STATE(state, shadow_path, visibility),
                                              INTEGRATOR_STATE(state, shadow_path, flag),
                                              contribution);
  }
  /* BEVEL: P15-B2 end */

#  ifdef __PASSES__
  if ((kernel_data.film.light_pass_flag & PASS_ANY) &&
      kernel_data.film.pass_lightgroup != PASS_UNUSED)
  {
    /* Write lightgroup pass. LIGHTGROUP_NONE is ~0 so decode from unsigned to signed. */
    const int lightgroup = (int)(INTEGRATOR_STATE(state, shadow_path, lightgroup)) - 1;
    if (lightgroup != LIGHTGROUP_NONE) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_lightgroup + 3 * lightgroup,
                               contribution);
    }
  }
#  endif

  integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
}

/* Tail-called cold/epilogue helper for unoccluded zero-hit shadow paths.
 * Keeping both the eligibility check and the render-buffer write inside a single
 * `ccl_device_noinline` tail call on CUDA prevents register pressure from leaking into
 * `integrator_intersect_shadow`'s BVH traversal hot loop (0 local memory spills). */
BEVEL_SHADOW_DIRECT_WRITE_ATTR void bevel_shadow_direct_finish_zero_hits(
    KernelGlobals kg,
    IntegratorShadowState state,
    ccl_global float *ccl_restrict render_buffer)
{
  if (bevel_shadow_direct_can_bypass(kg, state, render_buffer)) {
    bevel_shadow_direct_write_and_terminate(kg, state, render_buffer);
    return;
  }

  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

#endif /* __BEVEL_SHADOW_DIRECT__ */

CCL_NAMESPACE_END
