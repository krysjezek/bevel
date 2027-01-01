/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-PERCEPTUAL-AS-V3 begin */
#include <cstdlib>
#include <cstring>
/* BEVEL: BV-PERCEPTUAL-AS-V3 end */

#include "device/device.h"

/* BEVEL: P15-A begin */
#include "integrator/render_scheduler.h"
/* BEVEL: P15-A end */

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
/* BEVEL: BV-DISP begin */
#include "scene/bevel_displacement.h"
#include "scene/geometry.h"
/* BEVEL: BV-DISP end */
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/stats.h"
#include "scene/tabulated_sobol.h"
#include "scene/volume.h"

#include "kernel/types.h"

#include "util/hash.h"
#include "util/log.h"
#include "util/task.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-PERCEPTUAL-AS-V3 begin */
static bool bevel_as_v3_min_samples_disabled()
{
  const char *val = std::getenv("BEVEL_DISABLE_AS_V3");
  return val != nullptr && val[0] != '\0' && std::strcmp(val, "0") != 0;
}
/* BEVEL: BV-PERCEPTUAL-AS-V3 end */

/* Halton sequence generator using only integer numbers.
 * See https://doi.org/10.1016/0010-4655(91)90064-R for details. */
static float halton(int &a, int &b, int base)
{
  int x = b - a;
  if (x == 1) {
    a = 1;
    b *= base;
  }
  else {
    int y = b / base;
    while (x <= y) {
      y /= base;
    }
    a = (1 + base) * y - x;
  }
  return static_cast<float>(a) / static_cast<float>(b);
}
float2 HaltonSequence::next()
{
  return make_float2(halton(a2, b2, 2) - 0.5f, halton(a3, b3, 3) - 0.5f);
}

NODE_DEFINE(Integrator)
{
  NodeType *type = NodeType::add("integrator", create);

  SOCKET_INT(min_bounce, "Min Bounce", 0);
  SOCKET_INT(max_bounce, "Max Bounce", 7);

  SOCKET_INT(max_diffuse_bounce, "Max Diffuse Bounce", 7);
  SOCKET_INT(max_glossy_bounce, "Max Glossy Bounce", 7);
  SOCKET_INT(max_transmission_bounce, "Max Transmission Bounce", 7);
  SOCKET_INT(max_volume_bounce, "Max Volume Bounce", 7);

  SOCKET_INT(transparent_min_bounce, "Transparent Min Bounce", 0);
  SOCKET_INT(transparent_max_bounce, "Transparent Max Bounce", 7);

#ifdef WITH_CYCLES_DEBUG
  static NodeEnum direct_light_sampling_type_enum;
  direct_light_sampling_type_enum.insert("multiple_importance_sampling",
                                         DIRECT_LIGHT_SAMPLING_MIS);
  direct_light_sampling_type_enum.insert("forward_path_tracing", DIRECT_LIGHT_SAMPLING_FORWARD);
  direct_light_sampling_type_enum.insert("next_event_estimation", DIRECT_LIGHT_SAMPLING_NEE);
  SOCKET_ENUM(direct_light_sampling_type,
              "Direct Light Sampling Type",
              direct_light_sampling_type_enum,
              DIRECT_LIGHT_SAMPLING_MIS);
#endif

  SOCKET_INT(ao_bounces, "AO Bounces", 0);
  SOCKET_FLOAT(ao_factor, "AO Factor", 0.0f);
  SOCKET_FLOAT(ao_distance, "AO Distance", FLT_MAX);
  SOCKET_FLOAT(ao_additive_factor, "AO Additive Factor", 0.0f);

  SOCKET_BOOLEAN(volume_ray_marching, "Biased", false);
  SOCKET_INT(volume_max_steps, "Volume Max Steps", 1024);
  SOCKET_FLOAT(volume_step_rate, "Volume Step Rate", 1.0f);

  static NodeEnum guiding_distribution_enum;
  guiding_distribution_enum.insert("PARALLAX_AWARE_VMM", GUIDING_TYPE_PARALLAX_AWARE_VMM);
  guiding_distribution_enum.insert("DIRECTIONAL_QUAD_TREE", GUIDING_TYPE_DIRECTIONAL_QUAD_TREE);
  guiding_distribution_enum.insert("VMM", GUIDING_TYPE_VMM);

  static NodeEnum guiding_directional_sampling_type_enum;
  guiding_directional_sampling_type_enum.insert("MIS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_PRODUCT_MIS);
  guiding_directional_sampling_type_enum.insert("RIS", GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  guiding_directional_sampling_type_enum.insert("ROUGHNESS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_ROUGHNESS);

  SOCKET_BOOLEAN(use_guiding, "Guiding", false);
  SOCKET_BOOLEAN(deterministic_guiding, "Deterministic Guiding", true);
  SOCKET_BOOLEAN(use_surface_guiding, "Surface Guiding", true);
  SOCKET_FLOAT(surface_guiding_probability, "Surface Guiding Probability", 0.5f);
  SOCKET_BOOLEAN(use_volume_guiding, "Volume Guiding", true);
  SOCKET_FLOAT(volume_guiding_probability, "Volume Guiding Probability", 0.5f);
  SOCKET_INT(guiding_training_samples, "Training Samples", 128);
  SOCKET_BOOLEAN(use_guiding_direct_light, "Guide Direct Light", true);
  SOCKET_BOOLEAN(use_guiding_mis_weights, "Use MIS Weights", true);
  SOCKET_ENUM(guiding_distribution_type,
              "Guiding Distribution Type",
              guiding_distribution_enum,
              GUIDING_TYPE_PARALLAX_AWARE_VMM);
  SOCKET_ENUM(guiding_directional_sampling_type,
              "Guiding Directional Sampling Type",
              guiding_directional_sampling_type_enum,
              GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  SOCKET_FLOAT(guiding_roughness_threshold, "Guiding Roughness Threshold", 0.05f);

  SOCKET_BOOLEAN(caustics_reflective, "Reflective Caustics", true);
  SOCKET_BOOLEAN(caustics_refractive, "Refractive Caustics", true);
  SOCKET_FLOAT(filter_glossy, "Filter Glossy", 1.0f);

  SOCKET_BOOLEAN(use_direct_light, "Use Direct Light", true);
  SOCKET_BOOLEAN(use_indirect_light, "Use Indirect Light", true);
  SOCKET_BOOLEAN(use_diffuse, "Use Diffuse", true);
  SOCKET_BOOLEAN(use_glossy, "Use Glossy", true);
  SOCKET_BOOLEAN(use_transmission, "Use Transmission", true);
  SOCKET_BOOLEAN(use_emission, "Use Emission", true);

  SOCKET_INT(seed, "Seed", 0);

  SOCKET_FLOAT(sample_clamp_direct, "Sample Clamp Direct", 0.0f);
  SOCKET_FLOAT(sample_clamp_indirect, "Sample Clamp Indirect", 10.0f);
  SOCKET_BOOLEAN(motion_blur, "Motion Blur", false);

  SOCKET_INT(aa_samples, "AA Samples", 0);
  SOCKET_BOOLEAN(use_sample_subset, "Use Sample Subset", false);
  SOCKET_INT(sample_subset_offset, "Sample Subset Offset", 0);
  SOCKET_INT(sample_subset_length, "Sample Subset Length", MAX_SAMPLES);

  SOCKET_BOOLEAN(use_adaptive_sampling, "Use Adaptive Sampling", true);
  SOCKET_FLOAT(adaptive_threshold, "Adaptive Threshold", 0.01f);
  SOCKET_INT(adaptive_min_samples, "Adaptive Min Samples", 0);

  SOCKET_BOOLEAN(use_light_tree, "Use light tree to optimize many light sampling", true);
  SOCKET_FLOAT(light_sampling_threshold, "Light Sampling Threshold", 0.0f);

  static NodeEnum sampling_pattern_enum;
  sampling_pattern_enum.insert("sobol_burley", SAMPLING_PATTERN_SOBOL_BURLEY);
  sampling_pattern_enum.insert("tabulated_sobol", SAMPLING_PATTERN_TABULATED_SOBOL);
  sampling_pattern_enum.insert("blue_noise_pure", SAMPLING_PATTERN_BLUE_NOISE_PURE);
  sampling_pattern_enum.insert("blue_noise_round", SAMPLING_PATTERN_BLUE_NOISE_ROUND);
  sampling_pattern_enum.insert("blue_noise_first", SAMPLING_PATTERN_BLUE_NOISE_FIRST);
  SOCKET_ENUM(sampling_pattern,
              "Sampling Pattern",
              sampling_pattern_enum,
              SAMPLING_PATTERN_TABULATED_SOBOL);
  SOCKET_FLOAT(scrambling_distance, "Scrambling Distance", 1.0f);

  SOCKET_BOOLEAN(use_pixel_jitter, "Use Pixel Jitter", false);
  SOCKET_BOOLEAN(use_custom_pixel_jitter_sample, "Use custom pixel jitter sample value", false);
  SOCKET_FLOAT_ARRAY(
      custom_pixel_jitter_sample, "Custom pixel jitter sample overwrite value", array<float>());

  static NodeEnum denoiser_type_enum;
  denoiser_type_enum.insert("none", DENOISER_NONE);
  denoiser_type_enum.insert("optix", DENOISER_OPTIX);
  denoiser_type_enum.insert("openimagedenoise", DENOISER_OPENIMAGEDENOISE);
  denoiser_type_enum.insert("dlss", DENOISER_DLSS);
  /* BEVEL: BV-DN05 begin */
  denoiser_type_enum.insert("metalfx", DENOISER_METALFX);
  /* BEVEL: BV-DN05 end */

  static NodeEnum denoiser_prefilter_enum;
  denoiser_prefilter_enum.insert("none", DENOISER_PREFILTER_NONE);
  denoiser_prefilter_enum.insert("fast", DENOISER_PREFILTER_FAST);
  denoiser_prefilter_enum.insert("accurate", DENOISER_PREFILTER_ACCURATE);

  static NodeEnum denoiser_quality_enum;
  denoiser_quality_enum.insert("high", DENOISER_QUALITY_HIGH);
  denoiser_quality_enum.insert("balanced", DENOISER_QUALITY_BALANCED);
  denoiser_quality_enum.insert("fast", DENOISER_QUALITY_FAST);

  /* Default to accurate denoising with OpenImageDenoise. For interactive viewport
   * it's best use OptiX and disable the normal pass since it does not always have
   * the desired effect for that denoiser. */
  SOCKET_BOOLEAN(use_denoise, "Use Denoiser", false);
  SOCKET_ENUM(denoiser_type, "Denoiser Type", denoiser_type_enum, DENOISER_OPENIMAGEDENOISE);
  SOCKET_INT(denoise_start_sample, "Start Sample to Denoise", 0);
  SOCKET_INT(denoiser_passes, "Denoiser Passes", DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL);
  SOCKET_ENUM(denoiser_prefilter,
              "Denoiser Prefilter",
              denoiser_prefilter_enum,
              DENOISER_PREFILTER_ACCURATE);
  SOCKET_BOOLEAN(denoise_use_gpu, "Denoise on GPU", true);
  SOCKET_ENUM(denoiser_quality, "Denoiser Quality", denoiser_quality_enum, DENOISER_QUALITY_HIGH);
  SOCKET_FLOAT(denoiser_upscale_factor, "Denoiser Upscale Factor", 1.0f);

  /* BEVEL: F0 begin */
  SOCKET_BOOLEAN(bevel_enabled, "Bevel Enabled", true);
  /* BEVEL: F0 end */

  /* BEVEL: BV-B1-1 begin */
  SOCKET_BOOLEAN(bevel_adaptive_budget, "Bevel Adaptive Budget", false);
  /* BEVEL: BV-B1-1 end */

  /* BEVEL: BV-B1-4 begin */
  SOCKET_INT(bevel_path_pool_factor, "Bevel Path Pool Factor", 1);
  /* BEVEL: BV-B1-4 end */

  /* BEVEL: BV-B10-1 begin */
  SOCKET_BOOLEAN(bevel_cutout_switch, "Bevel Cut-Out Switch", false);
  SOCKET_BOOLEAN(bevel_cutout_baking, "Bevel Cut-Out Baking", false);
  SOCKET_INT(bevel_cutout_debug_mode, "Bevel Cut-Out Debug Mode", 0);
  SOCKET_INT(bevel_cutout_debug_block_shift, "Bevel Cut-Out Debug Block Shift", 0);
  SOCKET_BOOLEAN(bevel_cutout_verify, "Bevel Cut-Out Verify", false);
  SOCKET_INT(bevel_cutout_cap_mb, "Bevel Cut-Out Cap MB", 0);
  /* BEVEL: BV-B10-1 end */

  /* BEVEL: BV-P1-4 begin */
  SOCKET_BOOLEAN(bevel_bounded_vndf, "Bevel Bounded VNDF", false);
  /* BEVEL: BV-P1-4 end */

  /* BEVEL: BV-LT02 begin */
  SOCKET_BOOLEAN(bevel_light_mixer_denoise, "Bevel Light Mixer Denoise", false);
  /* BEVEL: BV-LT02 end */

  /* BEVEL: BV-DISP begin */
  SOCKET_BOOLEAN(bevel_disp_shot_freeze, "Bevel Displacement Shot Freeze", false);
  SOCKET_INT(bevel_disp_vram_budget_mb, "Bevel Displacement VRAM Budget MB", 1024);
  /* BEVEL: BV-DISP end */

  /* BEVEL: Phase 2B begin */
  SOCKET_BOOLEAN(bevel_glass_shadow, "Bevel Glass Shadow", false);
  SOCKET_BOOLEAN(bevel_turbo_transport, "Bevel Turbo Transport", false);
  SOCKET_BOOLEAN(bevel_fast_volume_indirect, "Bevel Fast Volume Indirect", false);
  /* BEVEL: Phase 2B end */

  /* BEVEL: Phase 2C begin */
  SOCKET_BOOLEAN(bevel_lt03_glass_shadows, "Bevel Glass Shadows", false);
  SOCKET_BOOLEAN(bevel_mat08_round_edges, "Bevel Ray-Free Round Edges", false);
  /* BEVEL: Phase 2C end */

  /* BEVEL: Phase 4A begin */
  SOCKET_BOOLEAN(bevel_shadow_direct, "Bevel Shadow Direct", false);
  SOCKET_BOOLEAN(bevel_perceptual_as, "Bevel Perceptual Adaptive Sampling", false);
  SOCKET_BOOLEAN(bevel_optix_upscale2x_sharpen, "Bevel OptiX Upscale 2x Sharpen", true);
  /* BEVEL: Phase 4A end */

  /* BEVEL: BV-MG01 begin */
  SOCKET_BOOLEAN(bevel_multi_work_steal, "Bevel Multi-GPU Work Stealing", false);
  /* BEVEL: BV-MG01 end */

  /* BEVEL: Phase 5A begin */
  SOCKET_BOOLEAN(bevel_auto_portals, "Bevel Auto Portals", false);
  SOCKET_BOOLEAN(bevel_smart_clamp, "Bevel Smart Clamp", false);
  /* BEVEL: Phase 5A end */

  return type;
}

Integrator::Integrator() : Node(get_node_type()) {}

Integrator::~Integrator() = default;

void Integrator::device_update(Device *device, DeviceScene *dscene, Scene *scene)
{
  if (!is_modified()) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->integrator.times.add_entry({"device_update", time});
    }
  });

  if (use_denoise &&
      (denoiser_type == DENOISER_DLSS
       /* BEVEL: BV-DN05 begin */
       || (bevel_enabled && denoiser_type == DENOISER_METALFX)
       /* BEVEL: BV-DN05 end */
       ))
  {
    use_pixel_jitter = true;
  }

  KernelIntegrator *kintegrator = &dscene->data.integrator;

  device_free(device, dscene);

  /* integrator parameters */

  /* Plus one so that a bounce of 0 indicates no global illumination, only direct illumination. */
  kintegrator->min_bounce = min_bounce + 1;
  kintegrator->max_bounce = max_bounce + 1;

  kintegrator->max_diffuse_bounce = max_diffuse_bounce + 1;
  kintegrator->max_glossy_bounce = max_glossy_bounce + 1;
  kintegrator->max_transmission_bounce = max_transmission_bounce + 1;
  kintegrator->max_volume_bounce = max_volume_bounce + 1;

  kintegrator->transparent_min_bounce = transparent_min_bounce + 1;

  /* Unlike other type of bounces, 0 transparent bounce means there is no transparent bounce in the
   * scene. */
  kintegrator->transparent_max_bounce = transparent_max_bounce;

  kintegrator->ao_bounces = (ao_factor != 0.0f) ? ao_bounces : 0;
  kintegrator->ao_bounces_distance = ao_distance;
  kintegrator->ao_bounces_factor = ao_factor;
  kintegrator->ao_additive_factor = ao_additive_factor;

#ifdef WITH_CYCLES_DEBUG
  kintegrator->direct_light_sampling_type = direct_light_sampling_type;
#else
  kintegrator->direct_light_sampling_type = DIRECT_LIGHT_SAMPLING_MIS;
#endif

  /* Transparent Shadows
   * We only need to enable transparent shadows, if we actually have
   * transparent shaders in the scene. Otherwise we can disable it
   * to improve performance a bit. */
  kintegrator->transparent_shadows = false;
  for (Shader *shader : scene->shaders) {
    if (shader->reference_count() == 0) {
      continue;
    }
    /* keep this in sync with SD_HAS_TRANSPARENT_SHADOW in shader.cpp */
    if ((shader->has_surface_transparent && shader->get_use_transparent_shadow()) ||
        /* BEVEL: BV-LT03 begin */
        (bevel_enabled && bevel_lt03_glass_shadows && shader->bevel_is_arch_glass &&
         shader->get_use_transparent_shadow()) ||
        /* BEVEL: BV-LT03 end */
        shader->has_volume)
    {
      kintegrator->transparent_shadows = true;
      break;
    }
  }

  /* TODO(sergey): Treat Gaussian splats as semi-transparent objects. */
  /* It will allow accumulation of transparency in the intersect_shadows_all(). */

  kintegrator->volume_ray_marching = volume_ray_marching;
  kintegrator->volume_max_steps = volume_max_steps;

  kintegrator->caustics_reflective = caustics_reflective;
  kintegrator->caustics_refractive = caustics_refractive;
  kintegrator->filter_glossy = (filter_glossy == 0.0f) ? FLT_MAX : 1.0f / filter_glossy;
  kintegrator->differential_widen_scale = min(1.0f, filter_glossy);

  kintegrator->filter_closures = 0;
  if (!use_direct_light) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIRECT_LIGHT;
  }
  if (!use_indirect_light) {
    kintegrator->min_bounce = 1;
    kintegrator->max_bounce = 1;
  }
  if (!use_diffuse) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIFFUSE;
  }
  if (!use_glossy) {
    kintegrator->filter_closures |= FILTER_CLOSURE_GLOSSY;
  }
  if (!use_transmission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSMISSION;
  }
  if (!use_emission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_EMISSION;
  }
  if (scene->bake_manager->get_baking()) {
    /* Baking does not need to trace through transparency, we only want to bake
     * the object itself. */
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSPARENT;
  }

  const GuidingParams guiding_params = get_guiding_params(device);
  kintegrator->use_guiding = guiding_params.use;
  kintegrator->train_guiding = kintegrator->use_guiding;
  kintegrator->use_surface_guiding = guiding_params.use_surface_guiding;
  kintegrator->use_volume_guiding = guiding_params.use_volume_guiding;
  kintegrator->surface_guiding_probability = surface_guiding_probability;
  kintegrator->volume_guiding_probability = volume_guiding_probability;
  kintegrator->use_guiding_direct_light = use_guiding_direct_light;
  kintegrator->use_guiding_mis_weights = use_guiding_mis_weights;
  kintegrator->guiding_distribution_type = guiding_params.type;
  kintegrator->guiding_directional_sampling_type = guiding_params.sampling_type;
  kintegrator->guiding_roughness_threshold = guiding_params.roughness_threshold;

  kintegrator->sample_clamp_direct = (sample_clamp_direct == 0.0f) ? FLT_MAX :
                                                                     sample_clamp_direct * 3.0f;
  kintegrator->sample_clamp_indirect = (sample_clamp_indirect == 0.0f) ?
                                           FLT_MAX :
                                           sample_clamp_indirect * 3.0f;

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  kintegrator->sampling_pattern = sampling_pattern;
  kintegrator->scrambling_distance = scrambling_distance;
  kintegrator->sobol_index_mask = reverse_integer_bits(next_power_of_two(clamped_aa_samples - 1) -
                                                       1);
  kintegrator->blue_noise_sequence_length = clamped_aa_samples;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_ROUND) {
    if (!is_power_of_two(clamped_aa_samples)) {
      kintegrator->blue_noise_sequence_length = next_power_of_two(clamped_aa_samples);
    }
    kintegrator->sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_PURE;
  }
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST) {
    kintegrator->blue_noise_sequence_length -= 1;
    /* BEVEL: BV-VP-BN-BLOCK begin */
    /* Clamp interactive viewport blue-noise sequence length to a progressive power-of-2 block
     * (32) so samples 1..31 retain crisp spatial anti-correlation instead of only sample 0.
     * Strictly disabled in F12 final renders (`!bevel_viewport_mode_`) and Stock mode. */
    if (bevel_enabled && bevel_viewport_mode_) {
      if (kintegrator->blue_noise_sequence_length <= 0 ||
          kintegrator->blue_noise_sequence_length > BEVEL_VP_BLUE_NOISE_BLOCK_LEN)
      {
        kintegrator->blue_noise_sequence_length = BEVEL_VP_BLUE_NOISE_BLOCK_LEN;
      }
    }
    /* BEVEL: BV-VP-BN-BLOCK end */
  }

  /* Randomize the seed every frame when applying pixel jitter. */
  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->seed = hash_uint2(seed, pixel_jitter_frame);
    }
    else {
      kintegrator->seed = hash_uint3(seed, pixel_jitter_state.a2, pixel_jitter_state.a3);
    }
  }
  /* The blue-noise sampler needs a randomized seed to scramble properly, providing e.g. 0 won't
   * work properly. Therefore, hash the seed in those cases. */
  else if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST ||
           kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_PURE)
  {
    kintegrator->seed = hash_uint(seed);
  }
  else {
    kintegrator->seed = seed;
  }

  /* NOTE: The kintegrator->use_light_tree is assigned to the efficient value in the light manager,
   * and the synchronization code is expected to tag the light manager for update when the
   * `use_light_tree` is changed. */
  /* BEVEL: BV-TURBO-TRANSPORT begin */
  if (bevel_enabled && bevel_turbo_transport) {
    const float bevel_rr_threshold = (light_sampling_threshold > 0.0f) ?
                                         min(light_sampling_threshold, 0.005f) :
                                         0.005f;
    kintegrator->light_inv_rr_threshold = scene->film->get_exposure() / bevel_rr_threshold;
  }
  else
  /* BEVEL: BV-TURBO-TRANSPORT end */
  if (light_sampling_threshold > 0.0f && !kintegrator->use_light_tree) {
    kintegrator->light_inv_rr_threshold = scene->film->get_exposure() / light_sampling_threshold;
  }
  else {
    kintegrator->light_inv_rr_threshold = 0.0f;
  }

  /* Build pre-tabulated Sobol samples if needed. */
  const int sequence_size = clamp(
      next_power_of_two(clamped_aa_samples - 1), MIN_TAB_SOBOL_SAMPLES, MAX_TAB_SOBOL_SAMPLES);
  const int table_size = sequence_size * NUM_TAB_SOBOL_PATTERNS * NUM_TAB_SOBOL_DIMENSIONS;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL &&
      dscene->sample_pattern_lut.size() != table_size)
  {
    kintegrator->tabulated_sobol_sequence_size = sequence_size;

    if (dscene->sample_pattern_lut.size() != 0) {
      dscene->sample_pattern_lut.free();
    }
    float4 *directions = (float4 *)dscene->sample_pattern_lut.alloc(table_size);
    TaskPool pool;
    for (int j = 0; j < NUM_TAB_SOBOL_PATTERNS; ++j) {
      float4 *sequence = directions + j * sequence_size;
      pool.push([sequence, sequence_size, j] {
        tabulated_sobol_generate_4D(sequence, sequence_size, j);
      });
    }
    pool.wait_work();

    dscene->sample_pattern_lut.copy_to_device();
  }

  scene_has_shadow_catcher_ = scene->has_shadow_catcher();
  /* BEVEL: BV-SMART-UPSCALE begin */
  shadow_catcher_scene_ = scene;
  shadow_catcher_cache_dirty_ = false;
  /* BEVEL: BV-SMART-UPSCALE end */
  kintegrator->has_shadow_catcher = scene_has_shadow_catcher_;

  /* BEVEL: BV-VP-FOCUS-AS / BV-VP-BLUENOISE begin */
  /* Viewport-only flags stored in unused `KernelIntegrator::pad1` (zero `KernelData` ABI change;
   * strictly 0 in F12 final renders and Stock mode):
   * - Bit 0 (`BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS`): radial focus-priority adaptive sampling.
   * - Bit 1 (`BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE`): 2D Hilbert-curve blue-noise pixel indexing. */
  int bevel_vp_flags = 0;
  if (bevel_enabled && bevel_viewport_mode_) {
    if (bevel_perceptual_as && use_adaptive_sampling) {
      bevel_vp_flags |= BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS;
    }
    const char *env_disable_vp_bn = std::getenv("BEVEL_DISABLE_VP_BLUENOISE");
    const bool vp_bn_disabled = (env_disable_vp_bn != nullptr && env_disable_vp_bn[0] != '\0' &&
                                 std::strcmp(env_disable_vp_bn, "0") != 0);
    if (!vp_bn_disabled) {
      bevel_vp_flags |= BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE;
    }
  }
  kintegrator->pad1 = bevel_vp_flags;
  /* BEVEL: BV-VP-FOCUS-AS / BV-VP-BLUENOISE end */

  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->pixel_jitter = make_float2(custom_pixel_jitter_sample[0],
                                              custom_pixel_jitter_sample[1]);
      ++pixel_jitter_frame;
    }
    else {
      kintegrator->pixel_jitter = pixel_jitter_state.next();
    }
  }
  else {
    kintegrator->pixel_jitter = make_float2(FLT_MAX);
    pixel_jitter_state.reset();
  }

  dscene->sample_pattern_lut.clear_modified();
  clear_modified();
}

void Integrator::device_free(Device * /*unused*/, DeviceScene *dscene, bool force_free)
{
  dscene->sample_pattern_lut.free_if_need_realloc(force_free);
}

bool Integrator::is_modified() const
{
  return Node::is_modified() || shadow_catcher_needs_recalc_;
}

void Integrator::clear_modified()
{
  Node::clear_modified();
  shadow_catcher_needs_recalc_ = false;
}

void Integrator::tag_update(Scene *scene, const uint32_t flag)
{
  if (flag == UPDATE_ALL) {
    tag_modified();
  }

  if (flag & AO_PASS_MODIFIED) {
    /* tag only the ao_bounces socket as modified so we avoid updating sample_pattern_lut
     * unnecessarily */
    tag_ao_bounces_modified();
  }

  if (flag & OBJECT_MANAGER) {
    shadow_catcher_needs_recalc_ = true;
    /* BEVEL: BV-SMART-UPSCALE begin */
    if (scene != nullptr) {
      shadow_catcher_scene_ = scene;
      shadow_catcher_cache_dirty_ = true;
    }
    /* BEVEL: BV-SMART-UPSCALE end */
  }
  else if (flag == UPDATE_ALL && scene != nullptr) {
    /* BEVEL: BV-SMART-UPSCALE begin */
    shadow_catcher_scene_ = scene;
    shadow_catcher_cache_dirty_ = true;
    /* BEVEL: BV-SMART-UPSCALE end */
  }

  if (motion_blur_is_modified()) {
    scene->object_manager->tag_update(scene, ObjectManager::MOTION_BLUR_MODIFIED);
    scene->camera->tag_modified();
  }

  if (volume_ray_marching_is_modified()) {
    scene->volume_manager->tag_update_algorithm();
    scene->geometry_manager->tag_update(scene, GeometryManager::VOLUME_MODIFIED);
  }

  /* BEVEL: F0 begin */
  if (bevel_enabled_is_modified()
      /* BEVEL: BV-LT02 begin */
      || bevel_light_mixer_denoise_is_modified()
      /* BEVEL: BV-LT02 end */
      /* BEVEL: BV-DISP begin */
      || bevel_disp_shot_freeze_is_modified() || bevel_disp_vram_budget_mb_is_modified()
      /* BEVEL: BV-DISP end */
      /* BEVEL: Phase 2B begin */
      || bevel_glass_shadow_is_modified() || bevel_turbo_transport_is_modified() ||
      bevel_fast_volume_indirect_is_modified()
      /* BEVEL: Phase 2B end */
      /* BEVEL: Phase 2C begin */
      || bevel_lt03_glass_shadows_is_modified() || bevel_mat08_round_edges_is_modified()
      /* BEVEL: Phase 2C end */
  )
  {
    if (scene->shader_manager) {
      scene->shader_manager->tag_update(
          scene,
          (bevel_enabled_is_modified() || bevel_lt03_glass_shadows_is_modified() ||
           bevel_mat08_round_edges_is_modified()) ?
              ShaderManager::UPDATE_ALL :
              ShaderManager::SHADER_MODIFIED);
    }
    if (scene->film) {
      scene->film->tag_modified();
    }
    /* BEVEL: Phase 2C begin */
    if ((bevel_enabled_is_modified() || bevel_lt03_glass_shadows_is_modified()) &&
        scene->object_manager)
    {
      scene->object_manager->need_flags_update = true;
    }
    if (bevel_enabled_is_modified() && scene->light_manager) {
      scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
    }
    if (bevel_mat08_round_edges_is_modified()) {
      for (Shader *shader : scene->shaders) {
        shader->need_update_attribute = true;
        shader->tag_modified();
      }
    }
    /* BEVEL: Phase 2C end */
    /* BEVEL: BV-DISP begin */
    if ((bevel_disp_shot_freeze_is_modified() && !bevel_disp_shot_freeze) ||
        (bevel_enabled_is_modified() && !bevel_enabled))
    {
      bevel_disp_clear_shot_freeze_cache();
    }
    if ((bevel_enabled_is_modified() || bevel_disp_shot_freeze_is_modified() ||
         bevel_disp_vram_budget_mb_is_modified() || bevel_mat08_round_edges_is_modified()) &&
        scene->geometry_manager)
    {
      for (Geometry *geom : scene->geometry) {
        if (geom->is_mesh()) {
          geom->tag_update(scene, true);
          geom->tag_modified();
        }
      }
      scene->geometry_manager->need_flags_update = true;
      scene->geometry_manager->tag_update(scene, GeometryManager::UPDATE_ALL);
    }
    /* BEVEL: BV-DISP end */
    /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
    if (bevel_enabled_is_modified() && !bevel_enabled && scene->image_manager) {
      scene->image_manager->bevel_revert_packed_tiled(scene);
    }
    /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */
  }
  /* BEVEL: Phase 4A begin */
  if (bevel_perceptual_as_is_modified() && scene->film) {
    scene->film->tag_modified();
  }
  /* BEVEL: Phase 4A end */
  /* BEVEL: F0 end */
}

uint64_t Integrator::get_kernel_features() const
{
  uint64_t kernel_features = 0;

  if (ao_additive_factor != 0.0f) {
    kernel_features |= KERNEL_FEATURE_AO_ADDITIVE;
  }

  if (get_use_light_tree()) {
    kernel_features |= KERNEL_FEATURE_LIGHT_TREE;
  }

  return kernel_features;
}

/* BEVEL: BV-SMART-UPSCALE begin */
bool Integrator::resolve_scene_has_shadow_catcher() const
{
  if (shadow_catcher_cache_dirty_ && shadow_catcher_scene_ != nullptr) {
    scene_has_shadow_catcher_ = shadow_catcher_scene_->has_shadow_catcher();
    shadow_catcher_cache_dirty_ = false;
  }
  return scene_has_shadow_catcher_;
}
/* BEVEL: BV-SMART-UPSCALE end */

AdaptiveSampling Integrator::get_adaptive_sampling() const
{
  AdaptiveSampling adaptive_sampling;

  adaptive_sampling.use = use_adaptive_sampling;

  /* Disable sample count pass with upscaling (except Bevel spatial upscalers). */
  /* BEVEL: P15-A begin */
  const float effective_upscale_factor = resolve_scene_has_shadow_catcher() ?
                                             1.0f :
                                             denoiser_upscale_factor;
  if (!bevel_upscale_allows_adaptive_sampling(
          bevel_enabled, use_denoise, denoiser_type, effective_upscale_factor))
  {
    adaptive_sampling.use = false;
  }
  /* BEVEL: P15-A end */

  if (!adaptive_sampling.use) {
    return adaptive_sampling;
  }

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  if (clamped_aa_samples > 0 && adaptive_threshold == 0.0f) {
    adaptive_sampling.threshold = max(0.001f, 1.0f / (float)aa_samples);
    LOG_INFO << "Adaptive sampling: automatic threshold = " << adaptive_sampling.threshold;
  }
  else {
    adaptive_sampling.threshold = adaptive_threshold;
  }

  if (use_sample_subset && clamped_aa_samples > 0) {
    const int subset_samples = max(
        min(sample_subset_offset + sample_subset_length, clamped_aa_samples) -
            sample_subset_offset,
        0);

    adaptive_sampling.threshold *= sqrtf((float)subset_samples / (float)clamped_aa_samples);
  }

  if (adaptive_sampling.threshold > 0 && adaptive_min_samples == 0) {
    /* Threshold 0.1 -> 32, 0.01 -> 64, 0.001 -> 128.
     * This is highly scene dependent, we make a guess that seemed to work well
     * in various test scenes. */
    const int min_samples = (int)ceilf(16.0f / powf(adaptive_sampling.threshold, 0.3f));
    adaptive_sampling.min_samples = max(4, min_samples);
    LOG_INFO << "Adaptive sampling: automatic min samples = " << adaptive_sampling.min_samples;

    /* BEVEL: BV-B1-1 / BV-VP-1 / BV-PERCEPTUAL-AS-V3 begin */
    /* Budget-aware automatic minimum:
     * - Final renders (!bevel_viewport_mode_):
     *   - For a mid-size budget (`64 <= budget <= 128`, the samples actually rendered, i.e. the
     *     subset length when a subset is used), let pixels stop after 16 samples instead of the
     *     threshold-based guess.
     *   - With denoised perceptual adaptive sampling (`bevel_perceptual_as && use_denoise`) and
     *     `128 < budget <= 512`, lower automatic `min_samples` to 30 so the first adaptive filter
     *     runs at exact 32 spp (`(30 + 1) | 15 = 31`) instead of 64/80 spp.
     * - Interactive viewport (bevel_viewport_mode_): lower automatic min_samples to 14 so the
     *   first adaptive filter runs at 16 spp (`(14 + 1) | 15 = 15`) instead of 48/80 spp, with a
     *   safe clamp keeping low viewport sample caps (< 32 spp) at the stock minimum.
     * Never raises the stock minimum; only the automatic minimum is affected (a user-set minimum
     * wins); threshold and step stay stock. */
    if (bevel_enabled && bevel_adaptive_budget) {
      int budget = clamped_aa_samples;
      if (use_sample_subset && clamped_aa_samples > 0) {
        budget = max(min(sample_subset_offset + sample_subset_length, clamped_aa_samples) -
                         sample_subset_offset,
                     0);
      }
      if (bevel_viewport_mode_) {
        if (budget == 0 || budget >= 32) {
          adaptive_sampling.min_samples = min(adaptive_sampling.min_samples, 14);
          LOG_INFO << "Adaptive sampling: Bevel viewport min samples = "
                   << adaptive_sampling.min_samples << " (budget " << budget << ")";
        }
      }
      else if (budget >= 64 && budget <= 128) {
        adaptive_sampling.min_samples = min(adaptive_sampling.min_samples, 16);
        LOG_INFO << "Adaptive sampling: Bevel budget-aware min samples = "
                 << adaptive_sampling.min_samples << " (budget " << budget << ")";
      }
      else if (bevel_perceptual_as && use_denoise && budget > 128 && budget <= 512 &&
               !bevel_as_v3_min_samples_disabled())
      {
        /* min_samples = 30 -> AdaptiveSampling::align_samples: first_filter_sample = (30 + 1) | 15
         * = 31 (exact 32 spp instead of 64 spp). Note 31 or 32 would align to 48 spp! */
        adaptive_sampling.min_samples = min(adaptive_sampling.min_samples, 30);
        LOG_INFO << "Adaptive sampling: Bevel denoised perceptual min samples = "
                 << adaptive_sampling.min_samples << " (budget " << budget << ")";
      }
    }
    /* BEVEL: BV-B1-1 / BV-VP-1 / BV-PERCEPTUAL-AS-V3 end */
  }
  else {
    adaptive_sampling.min_samples = max(4, adaptive_min_samples);
  }

  /* Arbitrary factor that makes the threshold more similar to what is was before,
   * and gives arguably more intuitive values. */
  adaptive_sampling.threshold *= 5.0f;

  adaptive_sampling.adaptive_step = 16;

  DCHECK(is_power_of_two(adaptive_sampling.adaptive_step))
      << "Adaptive step must be a power of two for bitwise operations to work";

  return adaptive_sampling;
}

DenoiseParams Integrator::get_denoise_params() const
{
  DenoiseParams denoise_params;

  denoise_params.use = use_denoise;

  denoise_params.type = denoiser_type;

  denoise_params.use_gpu = denoise_use_gpu;

  denoise_params.start_sample = denoise_start_sample;

  denoise_params.passes = denoiser_passes;

  denoise_params.prefilter = denoiser_prefilter;
  denoise_params.quality = denoiser_quality;
  denoise_params.upscale_factor = denoiser_upscale_factor;

  /* BEVEL: BV-LT02 begin */
  denoise_params.bevel_light_mixer_denoise = (bevel_enabled && !bevel_viewport_mode_ &&
                                              use_denoise && bevel_light_mixer_denoise);
  /* BEVEL: BV-LT02 end */

  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE / BV-DN05 begin */
  if (!bevel_enabled &&
      (denoiser_type == DENOISER_OPTIX || denoiser_type == DENOISER_OPENIMAGEDENOISE ||
       denoiser_type == DENOISER_METALFX))
  {
    denoise_params.upscale_factor = 1.0f;
    if (denoiser_type == DENOISER_METALFX) {
      denoise_params.use = false;
      denoise_params.type = DENOISER_NONE;
    }
  }
  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE / BV-DN05 end */

  if (resolve_scene_has_shadow_catcher()) {
    /* Disable upscaling with shadow catcher, since not all passes required for shadow catcher
     * compositing can be upscaled currently. */
    denoise_params.upscale_factor = 1.0f;
  }

  return denoise_params;
}

GuidingParams Integrator::get_guiding_params(const Device *device) const
{
  const bool use = use_guiding && device->info.has_guiding;

  GuidingParams guiding_params;
  guiding_params.use_surface_guiding = use && use_surface_guiding &&
                                       surface_guiding_probability > 0.0f;
  guiding_params.use_volume_guiding = use && use_volume_guiding &&
                                      volume_guiding_probability > 0.0f;
  guiding_params.use = guiding_params.use_surface_guiding || guiding_params.use_volume_guiding;
  guiding_params.type = guiding_distribution_type;
  guiding_params.training_samples = guiding_training_samples;
  guiding_params.deterministic = deterministic_guiding;
  guiding_params.sampling_type = guiding_directional_sampling_type;
  // In Blender/Cycles the user set roughness is squared to behave more linear.
  guiding_params.roughness_threshold = guiding_roughness_threshold * guiding_roughness_threshold;
  return guiding_params;
}
CCL_NAMESPACE_END
