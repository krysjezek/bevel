/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/types.h"

#include "device/denoise.h" /* For the parameters and type enum. */
#include "graph/node.h"
#include "integrator/adaptive_sampling.h"
#include "integrator/guiding.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceScene;
class Scene;

struct HaltonSequence {
  HaltonSequence()
  {
    reset();
  }

  void reset()
  {
    a2 = 0;
    b2 = 1;
    a3 = 0;
    b3 = 1;
  }
  float2 next();

  int a2, b2;
  int a3, b3;
};

class Integrator : public Node {
 public:
  NODE_DECLARE

  NODE_SOCKET_API(int, min_bounce)
  NODE_SOCKET_API(int, max_bounce)

  NODE_SOCKET_API(int, max_diffuse_bounce)
  NODE_SOCKET_API(int, max_glossy_bounce)
  NODE_SOCKET_API(int, max_transmission_bounce)
  NODE_SOCKET_API(int, max_volume_bounce)

#ifdef WITH_CYCLES_DEBUG
  NODE_SOCKET_API(DirectLightSamplingType, direct_light_sampling_type)
#endif

  NODE_SOCKET_API(int, transparent_min_bounce)
  NODE_SOCKET_API(int, transparent_max_bounce)

  NODE_SOCKET_API(int, ao_bounces)
  NODE_SOCKET_API(float, ao_factor)
  NODE_SOCKET_API(float, ao_distance)
  NODE_SOCKET_API(float, ao_additive_factor)

  NODE_SOCKET_API(bool, volume_ray_marching)
  NODE_SOCKET_API(int, volume_max_steps)
  NODE_SOCKET_API(float, volume_step_rate)

  NODE_SOCKET_API(bool, use_guiding);
  NODE_SOCKET_API(bool, deterministic_guiding);
  NODE_SOCKET_API(bool, use_surface_guiding);
  NODE_SOCKET_API(float, surface_guiding_probability);
  NODE_SOCKET_API(bool, use_volume_guiding);
  NODE_SOCKET_API(float, volume_guiding_probability);
  NODE_SOCKET_API(int, guiding_training_samples);
  NODE_SOCKET_API(bool, use_guiding_direct_light);
  NODE_SOCKET_API(bool, use_guiding_mis_weights);
  NODE_SOCKET_API(GuidingDistributionType, guiding_distribution_type);
  NODE_SOCKET_API(GuidingDirectionalSamplingType, guiding_directional_sampling_type);
  NODE_SOCKET_API(float, guiding_roughness_threshold);

  NODE_SOCKET_API(bool, caustics_reflective)
  NODE_SOCKET_API(bool, caustics_refractive)
  NODE_SOCKET_API(float, filter_glossy)

  NODE_SOCKET_API(bool, use_direct_light);
  NODE_SOCKET_API(bool, use_indirect_light);
  NODE_SOCKET_API(bool, use_diffuse);
  NODE_SOCKET_API(bool, use_glossy);
  NODE_SOCKET_API(bool, use_transmission);
  NODE_SOCKET_API(bool, use_emission);

  NODE_SOCKET_API(int, seed)

  NODE_SOCKET_API(float, sample_clamp_direct)
  NODE_SOCKET_API(float, sample_clamp_indirect)
  NODE_SOCKET_API(bool, motion_blur)

  /* Maximum number of samples, beyond which we are likely to run into
   * precision issues for sampling patterns. */
  static const int MAX_SAMPLES = (1 << 24);

  NODE_SOCKET_API(int, aa_samples)

  NODE_SOCKET_API(bool, use_sample_subset)
  NODE_SOCKET_API(int, sample_subset_offset)
  NODE_SOCKET_API(int, sample_subset_length)

  NODE_SOCKET_API(bool, use_light_tree)
  NODE_SOCKET_API(float, light_sampling_threshold)

  NODE_SOCKET_API(bool, use_adaptive_sampling)
  NODE_SOCKET_API(int, adaptive_min_samples)
  NODE_SOCKET_API(float, adaptive_threshold)

  NODE_SOCKET_API(SamplingPattern, sampling_pattern)
  NODE_SOCKET_API(float, scrambling_distance)

  NODE_SOCKET_API(bool, use_pixel_jitter);
  NODE_SOCKET_API(bool, use_custom_pixel_jitter_sample);
  NODE_SOCKET_API_ARRAY(array<float>, custom_pixel_jitter_sample);
  HaltonSequence pixel_jitter_state;
  int pixel_jitter_frame = 0;

  NODE_SOCKET_API(bool, use_denoise);
  NODE_SOCKET_API(DenoiserType, denoiser_type);
  NODE_SOCKET_API(int, denoise_start_sample);
  NODE_SOCKET_API(DenoiserPassMask, denoiser_passes);
  NODE_SOCKET_API(DenoiserPrefilter, denoiser_prefilter);
  NODE_SOCKET_API(bool, denoise_use_gpu);
  NODE_SOCKET_API(DenoiserQuality, denoiser_quality);
  NODE_SOCKET_API(float, denoiser_upscale_factor);

  /* BEVEL: F0 begin */
  NODE_SOCKET_API(bool, bevel_enabled);
  /* BEVEL: F0 end */

  /* BEVEL: BV-B1-1 / BV-VP-1 begin */
  /* Lower the automatic adaptive minimum for mid-size final budgets and interactive viewports. */
  NODE_SOCKET_API(bool, bevel_adaptive_budget);
  /* BEVEL: BV-B1-1 / BV-VP-1 end */

  /* BEVEL: BV-B1-4 / BV-VP-1 begin */
  /* GPU path-state pool size as a multiple of the stock count (1 = stock; 4x final, 2x max in
   * interactive viewport). Host-side only: it never reaches kernel data. */
  NODE_SOCKET_API(int, bevel_path_pool_factor);
  /* BEVEL: BV-B1-4 / BV-VP-1 end */

  /* BEVEL: BV-B10-1 begin */
  /* Fast Cut-Out Shadows inputs, as synced (host-side only, never in kernel data). The policy
   * (`scene/bevel_cutout.h`) decides from these and Bevel mode. */
  NODE_SOCKET_API(bool, bevel_cutout_switch);
  NODE_SOCKET_API(bool, bevel_cutout_baking);
  NODE_SOCKET_API(int, bevel_cutout_debug_mode);
  NODE_SOCKET_API(int, bevel_cutout_debug_block_shift);
  NODE_SOCKET_API(bool, bevel_cutout_verify);
  NODE_SOCKET_API(int, bevel_cutout_cap_mb);
  /* BEVEL: BV-B10-1 end */

  /* BEVEL: BV-P1-4 begin */
  /* Bounded VNDF GGX sampling switch (host-side only, never in kernel data). */
  NODE_SOCKET_API(bool, bevel_bounded_vndf);
  /* BEVEL: BV-P1-4 end */

  /* BEVEL: BV-LT02 begin */
  /* Interactive Light Mixer per-light-group OIDN denoising (host-side only). */
  NODE_SOCKET_API(bool, bevel_light_mixer_denoise);
  /* BEVEL: BV-LT02 end */

  /* BEVEL: BV-DISP begin */
  /* Core One-Switch Adaptive Displacement host-side settings (never in kernel data). */
  NODE_SOCKET_API(bool, bevel_disp_shot_freeze);
  NODE_SOCKET_API(int, bevel_disp_vram_budget_mb);
  /* BEVEL: BV-DISP end */

  /* BEVEL: Phase 2B begin */
  /* Architectural Glass Shadow Shortcut, Turbo Transport, and Fast Volume Indirect switches
   * (host-side only, never in kernel data). */
  NODE_SOCKET_API(bool, bevel_glass_shadow);
  NODE_SOCKET_API(bool, bevel_turbo_transport);
  NODE_SOCKET_API(bool, bevel_fast_volume_indirect);
  /* BEVEL: Phase 2B end */

  /* BEVEL: Phase 2C begin */
  /* Clean Glass Shadows (BV-LT03) and Ray-Free Round Edges (BV-MAT08) switches
   * (host-side only, never in kernel data). */
  NODE_SOCKET_API(bool, bevel_lt03_glass_shadows);
  NODE_SOCKET_API(bool, bevel_mat08_round_edges);
  /* BEVEL: Phase 2C end */

  /* BEVEL: Phase 4A begin */
  /* Unoccluded Shadow Ray Direct-Write (BV-SHADOW-DIRECT), Perceptual Denoiser-Guide Adaptive
   * Sampling (BV-PERCEPTUAL-AS), and Smart Upscale / OptiX 2x AMD FSR 1.0 RCAS Sharpen
   * (host-side only, never in kernel data). */
  NODE_SOCKET_API(bool, bevel_shadow_direct);
  NODE_SOCKET_API(bool, bevel_perceptual_as);
  NODE_SOCKET_API(bool, bevel_optix_upscale2x_sharpen);
  /* BEVEL: Phase 4A end */

  /* BEVEL: BV-MG01 begin */
  /* Multi-GPU Adaptive Work-Stealing switch (host-side only, never in kernel data). */
  NODE_SOCKET_API(bool, bevel_multi_work_steal);
  /* BEVEL: BV-MG01 end */

  /* BEVEL: Phase 5A begin */
  /* Automatic window-glass sky portals (BV-AUTO-PORTALS) and specular-chain preserving C1
   * soft-knee firefly suppression (BV-SMART-CLAMP) switches (host-side only). */
  NODE_SOCKET_API(bool, bevel_auto_portals);
  NODE_SOCKET_API(bool, bevel_smart_clamp);
  /* BEVEL: Phase 5A end */

  enum : uint32_t {
    AO_PASS_MODIFIED = (1 << 0),
    OBJECT_MANAGER = (1 << 1),

    /* tag everything in the manager for an update */
    UPDATE_ALL = ~0u,

    UPDATE_NONE = 0u,
  };

  bool shadow_catcher_needs_recalc_ = true;
  mutable bool scene_has_shadow_catcher_ = false;
  /* BEVEL: BV-SMART-UPSCALE begin */
  /* Defer `Scene::has_shadow_catcher()` evaluation out of `Integrator::tag_update()` so adding
   * N objects during sync stays O(N) instead of O(N^2), while still resolving before
   * `device_update()` when `get_denoise_params()` / `get_adaptive_sampling()` are queried. */
  Scene *shadow_catcher_scene_ = nullptr;
  mutable bool shadow_catcher_cache_dirty_ = false;
  bool resolve_scene_has_shadow_catcher() const;
  /* BEVEL: BV-SMART-UPSCALE end */

  /* BEVEL: BV-VP-1 / BV-VP-FOCUS-AS / BV-VP-BN-BLOCK / BV-VP-BLUENOISE begin */
  /* Bit 0 of unused `KernelIntegrator::pad1`: enables viewport-only radial focus-priority
   * adaptive sampling (`BV-VP-FOCUS-AS`). Always 0 in F12 final renders and Stock mode. */
#ifndef BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS
#  define BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS (1 << 0)
#endif
  /* Bit 1 of unused `KernelIntegrator::pad1`: enables viewport-only 2D Hilbert-curve blue-noise
   * pixel indexing (`BV-VP-BLUENOISE`). Always 0 in F12 final renders and Stock mode so F12
   * renders preserve exact Morton2D RNG parity across Stock, GPU, and CPU TUs. */
#ifndef BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE
#  define BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE (1 << 1)
#endif
  /* Progressive power-of-2 blue-noise block length for interactive viewport `BLUE_NOISE_FIRST`. */
  static constexpr int BEVEL_VP_BLUE_NOISE_BLOCK_LEN = 32;

  /* Host-side flag indicating interactive viewport rendering (`background == false`). Defaults to
   * false so offline renders and existing final-render tests keep final-render budget rules. */
  bool bevel_viewport_mode_ = false;
  void set_bevel_viewport_mode(bool enabled)
  {
    if (bevel_viewport_mode_ != enabled) {
      bevel_viewport_mode_ = enabled;
      tag_modified();
    }
  }
  bool get_bevel_viewport_mode() const
  {
    return bevel_viewport_mode_;
  }
  /* BEVEL: BV-VP-1 / BV-VP-FOCUS-AS / BV-VP-BN-BLOCK end */

  Integrator();
  ~Integrator() override;

  void device_update(Device *device, DeviceScene *dscene, Scene *scene);
  void device_free(Device *device, DeviceScene *dscene, bool force_free = false);

  void tag_update(Scene *scene, const uint32_t flag);

  uint64_t get_kernel_features() const;

  AdaptiveSampling get_adaptive_sampling() const;
  DenoiseParams get_denoise_params() const;
  GuidingParams get_guiding_params(const Device *device) const;

  bool is_modified() const;
  void clear_modified();
};

CCL_NAMESPACE_END
