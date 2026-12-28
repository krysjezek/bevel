/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/features.h"
#include "kernel/types.h"

#if defined(__BEVEL_SHADOW_DIRECT__) && !defined(__KERNEL_OPTIX__)
#  include "kernel/globals.h"

#  include "kernel/film/light_passes.h"

#  include "kernel/integrator/path_state.h"
#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"

#  include "kernel/light/common.h"
#endif

CCL_NAMESPACE_BEGIN

/* BV-BG-DIRECT (Phase 12, shares `KERNEL_FEATURE_BEVEL_SHADOW_DIRECT` / `__BEVEL_SHADOW_DIRECT__`):
 * Direct-write background-miss termination inside `integrator_intersect_closest`.
 *
 * When a GPU ray misses all geometry and none of the `SHADE_BACKGROUND`-only features apply
 * (zero sun lights, no shadow catcher / light passes / AO / BV-LT04 / data passes / cryptomatte /
 * volume guiding passes / active denoising-feature pass / MNEE cull), and either:
 *   (a) the ray is a transparent-background ray without a Background light pass (writes alpha
 *       only), OR
 *   (b) the background shader has constant emission (`SD_HAS_CONSTANT_EMISSION`) and unit forward
 *       MIS weight (`!use_mis || camera_ray || PATH_RAY_MIS_SKIP`),
 * write the exact background contribution directly to `render_buffer` and terminate the path here,
 * bypassing `DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND` completely.
 *
 * Pure host- and device-callable policy predicate kept outside `#ifdef __BEVEL_SHADOW_DIRECT__`
 * so unit tests can verify every bypass/fallback branch directly. */
ccl_device_forceinline bool bevel_bg_direct_eligible(const uint64_t kernel_features,
                                                     const bool has_render_buffer,
                                                     const int num_distant_lights,
                                                     const int num_background_lights,
                                                     const bool has_shadow_catcher,
                                                     const bool ao_bounce,
                                                     const int pass_flag,
                                                     const int cryptomatte_passes,
                                                     const int denoising_pass_flag,
                                                     const int light_pass_flag,
                                                     const bool has_volume_guiding_passes,
                                                     const uint32_t path_flag,
                                                     const uint32_t path_visibility,
                                                     const bool mnee_cull_light_connection,
                                                     const bool bg_transparent,
                                                     const bool bg_constant_emission,
                                                     const bool bg_use_mis)
{
  if (!has_render_buffer || (kernel_features & KERNEL_FEATURE_BEVEL_SHADOW_DIRECT) == 0ULL) {
    return false;
  }

  /* Must have zero sun lights so `integrate_sun_lights` is a guaranteed no-op. */
  if (num_distant_lights != num_background_lights) {
    return false;
  }

  constexpr uint64_t kDisallowedFeatures = KERNEL_FEATURE_SHADOW_CATCHER |
                                           KERNEL_FEATURE_LIGHT_PASSES | KERNEL_FEATURE_AO |
                                           KERNEL_FEATURE_BEVEL_LT04;
  if ((kernel_features & kDisallowedFeatures) != 0ULL) {
    return false;
  }

  if (has_shadow_catcher || ao_bounce || has_volume_guiding_passes) {
    return false;
  }

  if (pass_flag != 0 || cryptomatte_passes != 0) {
    return false;
  }

  /* Indirect misses have `PATH_RAY_DENOISING_FEATURES` cleared even when OIDN is enabled. */
  if (denoising_pass_flag != 0 && (path_flag & PATH_RAY_DENOISING_FEATURES) != 0U) {
    return false;
  }

  if (mnee_cull_light_connection) {
    return false;
  }

  const bool is_transparent_background_ray = bg_transparent &&
                                             ((path_flag & PATH_RAY_TRANSPARENT_BACKGROUND) != 0U);
  if (is_transparent_background_ray) {
    /* Transparent background ray skips background eval unless the Background pass is requested. */
    return (light_pass_flag & PASSMASK(BACKGROUND)) == 0;
  }

  /* Non-transparent background ray requires a constant-emission shader and unit MIS weight. */
  if (!bg_constant_emission) {
    return false;
  }

  return !bg_use_mis || ((path_visibility & PATH_RAY_VISIBILITY_CAMERA) != 0U) ||
         ((path_flag & PATH_RAY_MIS_SKIP) != 0U);
}

/* BEVEL: P15-B2 begin */
/* Phase 15 policy predicate used by `bevel_try_background_direct_write`: volume scattering
 * guiding passes (`pass_volume_scatter` / `pass_volume_transmit`) are now written inline,
 * matching `film_write_transparent` and `film_write_combined_transparent_pass` verbatim. */
ccl_device_forceinline bool bevel_bg_direct_eligible_with_volume_guiding(
    const uint64_t kernel_features,
    const bool has_render_buffer,
    const int num_distant_lights,
    const int num_background_lights,
    const bool has_shadow_catcher,
    const bool ao_bounce,
    const int pass_flag,
    const int cryptomatte_passes,
    const int denoising_pass_flag,
    const int light_pass_flag,
    const uint32_t path_flag,
    const uint32_t path_visibility,
    const bool mnee_cull_light_connection,
    const bool bg_transparent,
    const bool bg_constant_emission,
    const bool bg_use_mis)
{
  return bevel_bg_direct_eligible(kernel_features,
                                  has_render_buffer,
                                  num_distant_lights,
                                  num_background_lights,
                                  has_shadow_catcher,
                                  ao_bounce,
                                  pass_flag,
                                  cryptomatte_passes,
                                  denoising_pass_flag,
                                  light_pass_flag,
                                  /*has_volume_guiding_passes=*/false,
                                  path_flag,
                                  path_visibility,
                                  mnee_cull_light_connection,
                                  bg_transparent,
                                  bg_constant_emission,
                                  bg_use_mis);
}
/* BEVEL: P15-B2 end */

#if defined(__BEVEL_SHADOW_DIRECT__) && !defined(__KERNEL_OPTIX__)

#  ifndef BEVEL_SHADOW_DIRECT_WRITE_ATTR
/* Keep register usage isolated from `integrator_intersect_closest`'s BVH traversal hot loop on
 * CUDA so `kernel_gpu_integrator_intersect_closest` stays at 0 spills under (256, 128).
 * Disabled inside OptiX raygen (where inlining bloats register pressure on monster/junkshop). */
#    define BEVEL_SHADOW_DIRECT_WRITE_ATTR ccl_device_noinline
#  endif

/* Cold/epilogue helper for background-miss rays in `integrator_intersect_closest`.
 * Returns true if the background contribution was written directly and the path terminated;
 * returns false to fall through to `DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND`. */
BEVEL_SHADOW_DIRECT_WRITE_ATTR bool bevel_try_background_direct_write(
    KernelGlobals kg,
    IntegratorState state,
    ccl_global float *ccl_restrict render_buffer,
    const DeviceKernel current_kernel)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  const int bg_shader = kernel_data.background.surface_shader;
  const int bg_shader_index = bg_shader & SHADER_MASK;
  const bool bg_constant_emission = (kernel_data_fetch(shaders, bg_shader_index).flags &
                                     SD_HAS_CONSTANT_EMISSION) != 0;

#  ifdef __MNEE__
  const bool mnee_cull = (INTEGRATOR_STATE(state, path, mnee) &
                          PATH_MNEE_CULL_LIGHT_CONNECTION) != 0U;
#  else
  const bool mnee_cull = false;
#  endif

  if (!bevel_bg_direct_eligible_with_volume_guiding(kernel_data.kernel_features,
                                                    render_buffer != nullptr,
                                                    kernel_data.integrator.num_distant_lights,
                                                    kernel_data.integrator.num_background_lights,
                                                    kernel_data.integrator.has_shadow_catcher != 0,
                                                    path_state_ao_bounce(kg, state),
                                                    kernel_data.film.pass_flag,
                                                    kernel_data.film.cryptomatte_passes,
                                                    kernel_data.film.denoising_pass_flag,
                                                    kernel_data.film.light_pass_flag,
                                                    path_flag,
                                                    uint32_t(path_visibility),
                                                    mnee_cull,
                                                    kernel_data.background.transparent != 0,
                                                    bg_constant_emission,
                                                    kernel_data.background.use_mis != 0))
  {
    return false;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const bool is_transparent_background_ray = (kernel_data.background.transparent != 0) &&
                                             ((path_flag & PATH_RAY_TRANSPARENT_BACKGROUND) != 0U);

  if (is_transparent_background_ray) {
    /* Exact match to `integrate_background` + `film_write_transparent` for transparent rays with
     * no Background pass and no shadow catcher (including volume transmit guiding pass). */
    const float transparent = average(INTEGRATOR_STATE(state, path, throughput));
    if (kernel_data.film.light_pass_flag & PASSMASK(COMBINED)) {
      film_write_pass_float(buffer + kernel_data.film.pass_combined + 3, transparent);
    }
    /* BEVEL: P15-B2 begin */
    if ((path_flag & PATH_RAY_VOLUME_PRIMARY_TRANSMIT) != 0U &&
        kernel_data.film.pass_volume_transmit != PASS_UNUSED)
    {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_volume_transmit,
                               make_spectrum(transparent));
    }
    /* BEVEL: P15-B2 end */
  }
  else if (is_light_shader_visible_to_path(bg_shader, path_visibility, path_flag)) {
    const float3 emission_rgb = make_float3(
        kernel_data_fetch(shaders, bg_shader_index).constant_emission[0],
        kernel_data_fetch(shaders, bg_shader_index).constant_emission[1],
        kernel_data_fetch(shaders, bg_shader_index).constant_emission[2]);
    const Spectrum L = rgb_to_spectrum(emission_rgb);
    Spectrum contribution = INTEGRATOR_STATE(state, path, throughput) * L;

#  ifdef __BEVEL_SMART_CLAMP__
    /* BEVEL: BV-SMART-CLAMP begin */
    if (UNLIKELY((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_SMART_CLAMP) != 0ULL)) {
      bevel_smart_clamp_light_cold(kg,
                                   &contribution,
                                   INTEGRATOR_STATE(state, path, bounce) - 1,
                                   INTEGRATOR_STATE(state, path, diffuse_bounce),
                                   path_flag);
    }
    else
    /* BEVEL: BV-SMART-CLAMP end */
#  endif
    {
      film_clamp_light(kg, &contribution, INTEGRATOR_STATE(state, path, bounce) - 1);
    }

    if (!is_zero(contribution)) {
      if (kernel_data.film.light_pass_flag & PASSMASK(COMBINED)) {
        film_write_pass_spectrum(buffer + kernel_data.film.pass_combined, contribution);
      }

      if (kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED) {
        const int sample = INTEGRATOR_STATE(state, path, sample);
        film_write_adaptive_buffer(kg, sample, contribution, buffer);
      }

      /* BEVEL: P15-B2 begin */
      if (kernel_data.film.pass_volume_scatter != PASS_UNUSED ||
          kernel_data.film.pass_volume_transmit != PASS_UNUSED)
      {
        film_write_volume_scattering_guiding_pass(
            kg, buffer, path_visibility, path_flag, contribution);
      }
      /* BEVEL: P15-B2 end */

#  ifdef __PASSES__
      if (kernel_data.film.light_pass_flag & PASS_ANY) {
        if (kernel_data.background.lightgroup != LIGHTGROUP_NONE &&
            kernel_data.film.pass_lightgroup != PASS_UNUSED)
        {
          film_write_pass_spectrum(
              buffer + kernel_data.film.pass_lightgroup + 3 * kernel_data.background.lightgroup,
              contribution);
        }
        if (!(path_flag & PATH_RAY_ANY_PASS) && kernel_data.film.pass_background != PASS_UNUSED) {
          film_write_pass_spectrum(buffer + kernel_data.film.pass_background, contribution);
        }
      }
#  endif
    }
  }

  integrator_path_terminate(kg, state, render_buffer, current_kernel);
  return true;
}

#endif /* defined(__BEVEL_SHADOW_DIRECT__) && !defined(__KERNEL_OPTIX__) */

CCL_NAMESPACE_END
