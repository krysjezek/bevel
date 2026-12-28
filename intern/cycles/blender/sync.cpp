/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "BKE_appdir.hh"
#include "BKE_geometry_set.hh"
#include "BKE_object_types.hh"
#include "BKE_scene.hh"
#include "DEG_depsgraph_query.hh"
#include "DNA_camera_types.h"
#include "DNA_scene_types.h"
#include "DNA_userdef_types.h"
#include "DNA_world_types.h"
#include "RE_engine.h"
#include "RNA_prototypes.hh"
#include "RNA_types.hh"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/curves.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/procedural.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "device/bevel_vram_budget.h" /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "device/device.h"

#include "blender/device.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

/* BEVEL: BV-B1-4 begin */
#include "integrator/bevel_path_pool.h"
/* BEVEL: BV-B1-4 end */
/* BEVEL: BV-B2-1 begin */
#include "integrator/bevel_denoise_guides.h"
/* BEVEL: BV-B2-1 end */
/* BEVEL: BV-B3-3 begin */
#include "blender/bevel_temporal_session.h"
/* BEVEL: BV-B3-3 end */
/* BEVEL: BV-B5-5 begin */
#include "blender/bevel_seed.h"
/* BEVEL: BV-B5-5 end */
/* BEVEL: BV-B5-1 begin */
#include "session/bevel_tiles.h"
/* BEVEL: BV-B5-1 end */
/* BEVEL: BV-DN05 begin */
#include "integrator/bevel_metalfx_config.h"
/* BEVEL: BV-DN05 end */
#include "integrator/denoiser.h"

#include "util/debug.h"

#include "util/hash.h"
#include "util/log.h"

/* BEVEL: BV-VP-BLUENOISE begin */
#include <cstdlib>
#include <cstring>
/* BEVEL: BV-VP-BLUENOISE end */

CCL_NAMESPACE_BEGIN

static const char *cryptomatte_prefix = "Crypto";

/* Constructor */

BlenderSync::BlenderSync(blender::RenderEngine &b_engine,
                         blender::Main &b_data,
                         blender::Scene &b_scene,
                         Scene *scene,
                         bool preview,
                         bool use_developer_ui,
                         Progress &progress)
    : b_engine(&b_engine),
      b_data(&b_data),
      b_scene(&b_scene),
      b_bake_target(nullptr),
      shader_map(scene),
      object_map(scene),
      procedural_map(scene),
      geometry_map(scene),
      particle_system_map(scene),
      world_map(nullptr),
      world_recalc(false),
      scene(scene),
      preview(preview),
      use_developer_ui(use_developer_ui),
      dicing_rate(1.0f),
      max_subdivisions(12),
      progress(progress)

{
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  dicing_rate = preview ? RNA_float_get(&cscene, "preview_dicing_rate") :
                          RNA_float_get(&cscene, "dicing_rate");
  max_subdivisions = RNA_int_get(&cscene, "max_subdivisions");
}

BlenderSync::~BlenderSync() = default;

void BlenderSync::reset(blender::Main &b_data, blender::Scene &b_scene)
{
  /* Update data and scene pointers in case they change in session reset,
   * for example after undo.
   * Note that we do not modify the `has_updates_` flag here because the sync
   * reset is also used during viewport navigation. */
  this->b_data = &b_data;
  this->b_scene = &b_scene;
}

void BlenderSync::tag_update()
{
  has_updates_ = true;
}

void BlenderSync::set_bake_target(blender::Object &b_object)
{
  b_bake_target = &b_object;
}

/* Sync */

void BlenderSync::sync_recalc(blender::Depsgraph &b_depsgraph,
                              blender::bScreen *b_screen,
                              blender::View3D *b_v3d,
                              blender::RegionView3D *b_rv3d)
{
  /* Sync recalc flags from blender to cycles. Actual update is done separate,
   * so we can do it later on if doing it immediate is not suitable. */
  blender::Object *b_dicing_camera_object = get_dicing_camera_object(b_v3d, b_rv3d);
  bool dicing_camera_updated = false;

  /* Iterate over all IDs in this depsgraph. */
  blender::DEGIDIterData deg_iter_data{};
  deg_iter_data.graph = &b_depsgraph;
  deg_iter_data.only_updated = true;
  ITER_BEGIN (blender::DEG_iterator_ids_begin,
              blender::DEG_iterator_ids_next,
              blender::DEG_iterator_ids_end,
              &deg_iter_data,
              blender::ID *,
              b_id)
  {
    /* TODO(sergey): Can do more selective filter here. For example, ignore changes made to
     * screen data-block. Note that sync_data() needs to be called after object deletion, and
     * currently this is ensured by the scene ID tagged for update, which sets the `has_updates_`
     * flag. */
    has_updates_ = true;

    const bool updated_shading = ((b_id->recalc & (blender::ID_RECALC_SHADING |
                                                   blender::ID_RECALC_ANIMATION)) != 0);

    /* Material */
    if (b_id->id_type() == blender::ID_MA) {
      shader_map.set_recalc(b_id);
    }
    /* Light */
    else if (b_id->id_type() == blender::ID_LA) {
      shader_map.set_recalc(b_id);
      geometry_map.set_recalc(b_id);
    }
    /* Object */
    else if (b_id->id_type() == blender::ID_OB) {
      blender::Object *b_ob = blender::id_cast<blender::Object *>(b_id);
      const bool can_have_geometry = object_can_have_geometry(*b_ob);
      const bool is_light = !can_have_geometry && object_is_light(*b_ob);

      if (((b_ob->transflag & blender::OB_DUPLI) != 0) && updated_shading) {
        /* Needed for object color updates on instancer, among other things. */
        object_map.set_recalc(b_ob);
      }

      if (can_have_geometry || is_light) {
        const bool updated_geometry = (b_id->recalc & blender::ID_RECALC_GEOMETRY) != 0 ||
                                      (b_ob->data &&
                                       (b_ob->data->recalc & blender::ID_RECALC_ALL) != 0);
        const bool updated_transform = (b_id->recalc & blender::ID_RECALC_TRANSFORM) != 0;

        /* Geometry (mesh, hair, volume). */
        if (can_have_geometry) {
          if (updated_transform || updated_shading) {
            object_map.set_recalc(b_ob);
          }

          const bool use_adaptive_subdiv = object_subdivision_type(
                                               *b_ob, preview, use_adaptive_subdivision) !=
                                           Mesh::SUBDIVISION_NONE;

          /* Need to recompute geometry if the geometry changed, or the transform changed
           * and using adaptive subdivision. */
          if (updated_geometry || (updated_transform && use_adaptive_subdiv)) {
            blender::ID *key = BKE_object_is_modified(*b_ob) ?
                                   &b_ob->id :
                                   object_get_data(*b_ob, use_adaptive_subdiv);
            geometry_map.set_recalc(key);

            /* Sync all contained geometry instances as well when the object changed.. */
            const map<void *, set<blender::ID *>>::const_iterator instance_geometries =
                instance_geometries_by_object.find(b_ob);
            if (instance_geometries != instance_geometries_by_object.end()) {
              for (blender::ID *geometry : instance_geometries->second) {
                geometry_map.set_recalc(geometry);
              }
            }
          }

          if (updated_geometry) {
            if (!b_ob->particlesystem.is_empty()) {
              particle_system_map.set_recalc(b_ob);
            }
          }
        }
        /* Light */
        else if (is_light) {
          if (updated_transform || updated_shading) {
            object_map.set_recalc(b_ob);
            geometry_map.set_recalc(b_ob);
          }

          if (updated_geometry) {
            geometry_map.set_recalc(b_ob);
          }
        }
      }
      else if (object_is_camera(*b_ob)) {
        shader_map.set_recalc(b_ob);
      }

      if (b_dicing_camera_object == b_ob) {
        dicing_camera_updated = true;
      }
    }
    /* Mesh */
    else if (b_id->id_type() == blender::ID_ME) {
      geometry_map.set_recalc(b_id);
    }
    /* World */
    else if (b_id->id_type() == blender::ID_WO) {
      const blender::World *b_world = blender::id_cast<blender::World *>(b_id);
      if (world_map == b_world) {
        world_recalc = true;
      }
      shader_map.set_recalc(b_id);
    }
    /* Scene */
    else if (b_id->id_type() == blender::ID_SCE) {
      shader_map.set_recalc(b_id);
    }
    /* Volume */
    else if (b_id->id_type() == blender::ID_VO) {
      geometry_map.set_recalc(b_id);
    }
    /* Camera */
    else if (b_id->id_type() == blender::ID_CA) {
      if (b_dicing_camera_object && b_dicing_camera_object->data == b_id) {
        dicing_camera_updated = true;
      }
    }
  }
  ITER_END;

  if (use_adaptive_subdivision) {
    /* Mark all meshes as needing to be exported again if dicing changed. */
    blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
    blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
    bool dicing_prop_changed = false;

    const float updated_dicing_rate = preview ? RNA_float_get(&cscene, "preview_dicing_rate") :
                                                RNA_float_get(&cscene, "dicing_rate");

    if (dicing_rate != updated_dicing_rate) {
      dicing_rate = updated_dicing_rate;
      dicing_prop_changed = true;
    }

    const int updated_max_subdivisions = RNA_int_get(&cscene, "max_subdivisions");

    if (max_subdivisions != updated_max_subdivisions) {
      max_subdivisions = updated_max_subdivisions;
      dicing_prop_changed = true;
    }

    if ((dicing_camera_updated && !region_view3d_navigating_or_transforming(b_rv3d)) ||
        dicing_prop_changed)
    {
      has_updates_ = true;

      for (const pair<const GeometryKey, Geometry *> &iter : geometry_map.key_to_scene_data()) {
        Geometry *geom = iter.second;
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE) {
            geometry_map.set_recalc(iter.first.id);
          }
        }
      }
    }
  }

  if (b_v3d) {
    const BlenderViewportParameters new_viewport_parameters(b_screen, b_v3d, use_developer_ui);

    if (viewport_parameters.shader_modified(new_viewport_parameters)) {
      world_recalc = true;
      has_updates_ = true;
    }

    has_updates_ |= viewport_parameters.modified(new_viewport_parameters);
  }
}

void BlenderSync::sync_data(blender::RenderData &b_render,
                            blender::Depsgraph &b_depsgraph,
                            blender::bScreen *b_screen,
                            blender::View3D *b_v3d,
                            blender::RegionView3D *b_rv3d,
                            const int width,
                            const int height,
                            const DeviceInfo &denoise_device_info)
{
  /* For auto refresh images. */
  ImageManager *image_manager = scene->image_manager.get();
  const float frame = BKE_scene_frame_get(b_scene);
  const bool frame_update = frame_last_synced != frame;
  const bool auto_refresh_update = image_manager->set_animation_frame_update(frame);

  if (frame_update) {
    frame_last_synced = frame;
    has_updates_ = true;
  }

  if (!has_updates_ && !auto_refresh_update) {
    return;
  }

  const scoped_timer timer;

  blender::ViewLayer &b_view_layer = *DEG_get_evaluated_view_layer(&b_depsgraph);

  /* TODO(sergey): This feels weak to pass view layer to the integrator, and even weaker to have an
   * implicit check on whether it is a background render or not. What is the nicer thing here? */
  const bool background = !b_v3d;

  sync_scene_attributes();
  sync_view_layer(b_view_layer);
  sync_integrator(b_view_layer, background, denoise_device_info);
  sync_film(b_view_layer, b_screen, b_v3d);
  sync_shaders(b_depsgraph, b_screen, b_v3d, auto_refresh_update, frame_update);
  sync_images();

  geometry_synced.clear(); /* use for objects and motion sync */

  sync_objects_and_motion(b_render, b_depsgraph, b_screen, b_v3d, b_rv3d, width, height);

  geometry_synced.clear();

  /* Shader sync done at the end, since object sync uses it.
   * false = don't delete unused shaders, not supported. */
  shader_map.post_sync(false);

  LOG_INFO << "Total time spent synchronizing data: " << timer.get_time();

  has_updates_ = false;
}

/* Integrator */

void BlenderSync::sync_integrator(blender::ViewLayer &b_view_layer,
                                  bool background,
                                  const DeviceInfo &denoise_device_info)
{
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  /* No adaptive subdivision for baking, mesh needs to match Blender exactly. */
  use_adaptive_subdivision = !b_bake_target;

  Integrator *integrator = scene->integrator;

  /* BEVEL: F0 begin */
  const int bevel_mode = get_enum(cscene, "bevel_mode", 2, 0);
  integrator->set_bevel_enabled(bevel_mode == 0);
  /* BEVEL: F0 end */

  /* BEVEL: BV-VP-1 begin */
  integrator->set_bevel_viewport_mode(!background);
  /* BEVEL: BV-VP-1 end */

  /* BEVEL: BV-P1-1 begin */
  /* Compact 1-channel BYTE upload for opaque grayscale packed/builtin images (Bevel mode only;
   * strictly off in Stock Cycles mode). Runs before `sync_shaders` and `builtin_images_load`. */
  scene->image_manager->set_bevel_compact_grayscale(bevel_mode == 0);
  /* BEVEL: BV-P1-1 end */

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  /* Pressure-triggered mip/tile streaming for packed/builtin images (Bevel mode only; strictly
   * off in Stock Cycles mode). Runs before `sync_shaders` and `builtin_images_load`. */
  {
    BevelPackedStreamPolicy packed_stream_policy = BEVEL_PACKED_STREAM_OFF;
    if (bevel_mode == 0) {
      const bool enabled = !RNA_struct_find_property(&cscene, "bevel_packed_mip_streaming") ||
                           get_boolean(cscene, "bevel_packed_mip_streaming");
      packed_stream_policy = enabled ? BEVEL_PACKED_STREAM_AUTO : BEVEL_PACKED_STREAM_OFF;
      bevel_packed_stream_env_policy(packed_stream_policy);
    }
    scene->image_manager->set_bevel_packed_streaming_policy(packed_stream_policy);
    if (packed_stream_policy == BEVEL_PACKED_STREAM_OFF) {
      scene->image_manager->bevel_revert_packed_tiled(scene);
    }
  }
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

  integrator->set_min_bounce(get_int(cscene, "min_light_bounces"));
  integrator->set_max_bounce(get_int(cscene, "max_bounces"));

  integrator->set_max_diffuse_bounce(get_int(cscene, "diffuse_bounces"));
  integrator->set_max_glossy_bounce(get_int(cscene, "glossy_bounces"));
  integrator->set_max_transmission_bounce(get_int(cscene, "transmission_bounces"));
  integrator->set_max_volume_bounce(get_int(cscene, "volume_bounces"));
  integrator->set_transparent_min_bounce(get_int(cscene, "min_transparent_bounces"));
  integrator->set_transparent_max_bounce(get_int(cscene, "transparent_max_bounces"));

  integrator->set_volume_ray_marching(get_boolean(cscene, "volume_biased"));
  integrator->set_volume_max_steps(get_int(cscene, "volume_max_steps"));
  const float volume_step_rate = (preview) ? get_float(cscene, "volume_preview_step_rate") :
                                             get_float(cscene, "volume_step_rate");
  integrator->set_volume_step_rate(volume_step_rate);

  integrator->set_caustics_reflective(get_boolean(cscene, "caustics_reflective"));
  integrator->set_caustics_refractive(get_boolean(cscene, "caustics_refractive"));
  integrator->set_filter_glossy(get_float(cscene, "blur_glossy"));

  integrator->set_use_pixel_jitter(get_boolean(cscene, "use_pixel_jitter"));

  bool use_custom_pixel_jitter_sample = false;
  blender::PropertyRNA *override_pixel_jitter_sample_prop = RNA_struct_find_property(
      &scene_rna_ptr, "[\"override_pixel_jitter_sample\"]");
  if (override_pixel_jitter_sample_prop) {
    const int array_length = RNA_property_array_length(&scene_rna_ptr,
                                                       override_pixel_jitter_sample_prop);
    if (array_length == 2) {
      array<float> pixel_jitter_sample_arr(2);
      RNA_property_float_get_array(
          &scene_rna_ptr, override_pixel_jitter_sample_prop, &pixel_jitter_sample_arr[0]);
      integrator->set_custom_pixel_jitter_sample(pixel_jitter_sample_arr);
      use_custom_pixel_jitter_sample = true;
    }
    else if (array_length != 0) {
      printf("%s: scene.custom_pixel_jitter_sample length is not 0 or 2.\n", __func__);
    }
  }
  integrator->set_use_custom_pixel_jitter_sample(use_custom_pixel_jitter_sample);

  /* BEVEL: BV-B3-3 begin */
  /* Temporal denoising takes part only in final animation renders in Bevel mode under a temporal
   * stage set by the temporal operator/CLI; everything else stays stock. */
  bevel_temporal_sync_activation(
      bevel_temporal_inputs(b_view_layer, background, denoise_device_info));
  /* BEVEL: BV-B3-3 end */

  int seed = get_int(cscene, "seed");
  if (get_boolean(cscene, "use_animated_seed") /* BEVEL: BV-B3-3 begin */ ||
      bevel_temporal_bake_active() /* BEVEL: BV-B3-3 end */
      /* BEVEL: BV-B5-5 begin */
      /* Per-frame noise in Bevel final renders; the saved checkbox is not read or changed. */
      || bevel_animated_seed_active(bevel_mode == 0,
                                    get_boolean(cscene, "bevel_animated_seed"),
                                    !background,
                                    (b_engine->flag & blender::RE_ENGINE_PREVIEW) != 0,
                                    b_bake_target != nullptr)
      /* BEVEL: BV-B5-5 end */)
  {
    seed = hash_uint2(b_scene->r.cfra, get_int(cscene, "seed"));
    if (b_scene->r.subframe != 0.0f) {
      /* TODO(sergey): Ideally should be some sort of hash_merge,
       * but this is good enough for now.
       */
      seed += hash_uint2((int)(b_scene->r.subframe * (float)INT_MAX), get_int(cscene, "seed"));
    }
  }

  integrator->set_seed(seed);

  integrator->set_sample_clamp_direct(get_float(cscene, "sample_clamp_direct"));
  integrator->set_sample_clamp_indirect(get_float(cscene, "sample_clamp_indirect"));
  if (!preview) {
    integrator->set_motion_blur(view_layer.use_motion_blur);
  }

  const bool use_light_tree = get_boolean(cscene, "use_light_tree");
  integrator->set_use_light_tree(use_light_tree);
  integrator->set_light_sampling_threshold(get_float(cscene, "light_sampling_threshold"));

  if (integrator->use_light_tree_is_modified()) {
    scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
  }

  SamplingPattern sampling_pattern = (SamplingPattern)get_enum(
      cscene, "sampling_pattern", SAMPLING_NUM_PATTERNS, SAMPLING_PATTERN_TABULATED_SOBOL);

  switch (sampling_pattern) {
    case SAMPLING_PATTERN_AUTOMATIC:
      if (!background) {
        /* For interactive rendering, ensure that the first sample is in itself
         * blue-noise-distributed for smooth viewport navigation. */
        sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_FIRST;
      }
      else {
        /* For non-interactive rendering, default to a full blue-noise pattern. */
        sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_PURE;
      }
      break;
    case SAMPLING_PATTERN_TABULATED_SOBOL:
    case SAMPLING_PATTERN_BLUE_NOISE_PURE:
      /* Always allowed. */
      break;
    default:
      /* If not using developer UI, default to blue noise for "advanced" patterns. */
      if (!use_developer_ui) {
        sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_PURE;
      }
      break;
  }

  /* BEVEL: BV-VP-BLUENOISE begin */
  /* Upgrade legacy `TABULATED_SOBOL` scenes to 1-SPP-optimized blue-noise (`BLUE_NOISE_FIRST`)
   * strictly in interactive Bevel viewport renders (unless `BEVEL_DISABLE_VP_BLUENOISE` is set).
   * Never alter F12 background renders, material previews, baking, or Stock Cycles mode. */
  {
    const bool is_engine_preview = (b_engine->flag & blender::RE_ENGINE_PREVIEW) != 0;
    if (bevel_mode == 0 && !background && !is_engine_preview && b_bake_target == nullptr &&
        sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL)
    {
      const char *env_disable = std::getenv("BEVEL_DISABLE_VP_BLUENOISE");
      const bool disabled = (env_disable != nullptr && env_disable[0] != '\0' &&
                             std::strcmp(env_disable, "0") != 0);
      if (!disabled) {
        sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_FIRST;
      }
    }
  }
  /* BEVEL: BV-VP-BLUENOISE end */

  const bool is_vertex_baking = b_bake_target &&
                                b_scene->r.bake.target != blender::R_BAKE_TARGET_IMAGE_TEXTURES;
  scene->bake_manager->set_use_seed(is_vertex_baking);
  if (is_vertex_baking) {
    /* When baking vertex colors, the "pixels" in the output are unrelated to their neighbors,
     * so blue-noise sampling makes no sense. */
    sampling_pattern = SAMPLING_PATTERN_TABULATED_SOBOL;
  }

  integrator->set_sampling_pattern(sampling_pattern);

  int samples = 1;
  bool use_adaptive_sampling = false;
  if (preview) {
    samples = get_int(cscene, "preview_samples");
    use_adaptive_sampling = RNA_boolean_get(&cscene, "use_preview_adaptive_sampling");
    integrator->set_use_adaptive_sampling(use_adaptive_sampling);
    integrator->set_adaptive_threshold(get_float(cscene, "preview_adaptive_threshold"));
    integrator->set_adaptive_min_samples(get_int(cscene, "preview_adaptive_min_samples"));
  }
  else {
    samples = get_int(cscene, "samples");
    use_adaptive_sampling = RNA_boolean_get(&cscene, "use_adaptive_sampling");
    integrator->set_use_adaptive_sampling(use_adaptive_sampling);
    integrator->set_adaptive_threshold(get_float(cscene, "adaptive_threshold"));
    integrator->set_adaptive_min_samples(get_int(cscene, "adaptive_min_samples"));
  }

  /* BEVEL: BV-B1-1 / BV-VP-1 begin */
  /* Final renders and interactive viewport in Bevel mode; material previews and Stock Cycles mode
   * keep the stock minimum. */
  const bool engine_preview = (b_engine->flag & blender::RE_ENGINE_PREVIEW) != 0;
  integrator->set_bevel_adaptive_budget(bevel_mode == 0 && !engine_preview &&
                                        get_boolean(cscene, "bevel_adaptive_budget"));
  /* BEVEL: BV-B1-1 / BV-VP-1 end */

  /* BEVEL: BV-B1-4 / BV-VP-1 begin */
  /* Final renders use the full pool factor (4x); interactive viewport caps at 2x max so VRAM
   * headroom stays safe; material previews and Stock Cycles mode keep the stock pool (1x). */
  const int path_pool_factor = (bevel_mode == 0 && !engine_preview &&
                                get_boolean(cscene, "bevel_path_pool")) ?
                                   (preview ? min(BEVEL_PATH_POOL_FACTOR, 2) :
                                              BEVEL_PATH_POOL_FACTOR) :
                                   1;
  integrator->set_bevel_path_pool_factor(path_pool_factor);
  /* BEVEL: BV-B1-4 / BV-VP-1 end */

  /* BEVEL: BV-B10-1 begin */
  /* Fast Cut-Out Shadows inputs. The switch and debug overrides read as off outside Bevel mode;
   * baking is a mode-independent host input. Works in both final renders and rendered viewport. */
  {
    const bool cutout_switch = bevel_mode == 0 && get_boolean(cscene, "bevel_omm");
    integrator->set_bevel_cutout_switch(cutout_switch);
    integrator->set_bevel_cutout_baking(b_bake_target != nullptr);
    integrator->set_bevel_cutout_debug_mode(
        cutout_switch ? clamp(get_int(cscene, "debug_bevel_cutout_mode"), 0, 2) : 0);
    integrator->set_bevel_cutout_debug_block_shift(
        cutout_switch ? clamp(get_int(cscene, "debug_bevel_cutout_block_shift"), 0, 3) : 0);
    integrator->set_bevel_cutout_verify(cutout_switch &&
                                        get_boolean(cscene, "debug_bevel_cutout_verify"));
    integrator->set_bevel_cutout_cap_mb(
        cutout_switch ? max(get_int(cscene, "debug_bevel_cutout_cap_mb"), 0) : 0);
  }
  /* BEVEL: BV-B10-1 end */

  /* BEVEL: BV-P1-4 begin */
  /* Bounded VNDF GGX sampling: active in Bevel mode when enabled; forced off in Stock mode. */
  integrator->set_bevel_bounded_vndf(bevel_mode == 0 &&
                                     get_boolean(cscene, "bevel_bounded_vndf"));
  /* BEVEL: BV-P1-4 end */

  /* BEVEL: BV-LT02 begin */
  bool bevel_light_mixer_denoise = false;
  if (bevel_mode == 0 && b_bake_target == nullptr && background && !preview && !engine_preview &&
      RNA_struct_find_property(&cscene, "bevel_light_mixer_denoise"))
  {
    bevel_light_mixer_denoise = get_boolean(cscene, "bevel_light_mixer_denoise");
  }
  integrator->set_bevel_light_mixer_denoise(bevel_light_mixer_denoise);
  /* BEVEL: BV-LT02 end */

  /* BEVEL: BV-DISP begin */
  bool bevel_disp_shot_freeze = false;
  int bevel_disp_vram_budget_mb = 1024;
  if (bevel_mode == 0 && b_bake_target == nullptr) {
    bevel_disp_shot_freeze = RNA_struct_find_property(&cscene, "bevel_disp_shot_freeze") ?
                                 get_boolean(cscene, "bevel_disp_shot_freeze") :
                                 false;
    bevel_disp_vram_budget_mb =
        RNA_struct_find_property(&cscene, "bevel_disp_vram_budget_mb") ?
            clamp(get_int(cscene, "bevel_disp_vram_budget_mb"), 128, 16384) :
            1024;
  }
  integrator->set_bevel_disp_shot_freeze(bevel_disp_shot_freeze);
  integrator->set_bevel_disp_vram_budget_mb(bevel_disp_vram_budget_mb);
  /* BEVEL: BV-DISP end */

  /* BEVEL: Phase 2B begin */
  integrator->set_bevel_glass_shadow(
      bevel_mode == 0 && RNA_struct_find_property(&cscene, "bevel_glass_shadow") &&
      get_boolean(cscene, "bevel_glass_shadow"));
  integrator->set_bevel_turbo_transport(
      bevel_mode == 0 && RNA_struct_find_property(&cscene, "bevel_turbo_transport") &&
      get_boolean(cscene, "bevel_turbo_transport"));
  integrator->set_bevel_fast_volume_indirect(
      bevel_mode == 0 && RNA_struct_find_property(&cscene, "bevel_fast_volume_indirect") &&
      get_boolean(cscene, "bevel_fast_volume_indirect"));
  /* BEVEL: Phase 2B end */

  /* BEVEL: Phase 2C begin */
  integrator->set_bevel_lt03_glass_shadows(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_lt03_glass_shadows") &&
      get_boolean(cscene, "bevel_lt03_glass_shadows"));
  integrator->set_bevel_mat08_round_edges(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_mat08_round_edges") &&
      get_boolean(cscene, "bevel_mat08_round_edges"));
  /* BEVEL: Phase 2C end */

  /* BEVEL: Phase 4A begin */
  integrator->set_bevel_shadow_direct(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_shadow_direct") &&
      get_boolean(cscene, "bevel_shadow_direct"));
  integrator->set_bevel_perceptual_as(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_perceptual_as") &&
      get_boolean(cscene, "bevel_perceptual_as"));
  integrator->set_bevel_optix_upscale2x_sharpen(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_optix_upscale2x_sharpen") &&
      get_boolean(cscene, "bevel_optix_upscale2x_sharpen"));
  /* BEVEL: Phase 4A end */

  /* BEVEL: BV-MG01 begin */
  integrator->set_bevel_multi_work_steal(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_multi_work_steal") &&
      get_boolean(cscene, "bevel_multi_work_steal"));
  /* BEVEL: BV-MG01 end */

  /* BEVEL: Phase 5A begin */
  integrator->set_bevel_auto_portals(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_auto_portals") &&
      get_boolean(cscene, "bevel_auto_portals"));
  integrator->set_bevel_smart_clamp(
      bevel_mode == 0 && b_bake_target == nullptr &&
      RNA_struct_find_property(&cscene, "bevel_smart_clamp") &&
      get_boolean(cscene, "bevel_smart_clamp"));
  /* BEVEL: Phase 5A end */

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* Strictly viewport-only and Bevel-mode-only: force OFF in Stock Cycles mode, F12 background
   * renders, material previews, and baking. Routes through `ShaderManager` without touching
   * `scene->integrator` so toggling never triggers BVH/mesh/image re-sync. */
  {
    BevelLookdevOverride lookdev_override = BEVEL_LOOKDEV_OFF;
    if (bevel_mode == 0 && !background && !engine_preview && b_bake_target == nullptr &&
        RNA_struct_find_property(&cscene, "bevel_lookdev_override"))
    {
      lookdev_override = static_cast<BevelLookdevOverride>(
          get_enum(cscene, "bevel_lookdev_override", BEVEL_LOOKDEV_NUM, BEVEL_LOOKDEV_OFF));
    }
    if (scene->shader_manager != nullptr) {
      scene->shader_manager->set_bevel_lookdev_override(scene, lookdev_override);
    }
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  if (get_boolean(cscene, "use_fast_gi")) {
    if (preview) {
      integrator->set_ao_bounces(get_int(cscene, "ao_bounces"));
    }
    else {
      integrator->set_ao_bounces(get_int(cscene, "ao_bounces_render"));
    }
  }
  else {
    integrator->set_ao_bounces(0);
  }

#ifdef WITH_CYCLES_DEBUG
  DirectLightSamplingType direct_light_sampling_type = (DirectLightSamplingType)get_enum(
      cscene, "direct_light_sampling_type", DIRECT_LIGHT_SAMPLING_NUM, DIRECT_LIGHT_SAMPLING_MIS);
  integrator->set_direct_light_sampling_type(direct_light_sampling_type);
#endif

  integrator->set_use_guiding(get_boolean(cscene, "use_guiding"));
  integrator->set_use_surface_guiding(get_boolean(cscene, "use_surface_guiding"));
  integrator->set_use_volume_guiding(get_boolean(cscene, "use_volume_guiding"));
  integrator->set_guiding_training_samples(get_int(cscene, "guiding_training_samples"));

  if (use_developer_ui) {
    integrator->set_deterministic_guiding(get_boolean(cscene, "use_deterministic_guiding"));
    integrator->set_surface_guiding_probability(get_float(cscene, "surface_guiding_probability"));
    integrator->set_volume_guiding_probability(get_float(cscene, "volume_guiding_probability"));
    integrator->set_use_guiding_direct_light(get_boolean(cscene, "use_guiding_direct_light"));
    integrator->set_use_guiding_mis_weights(get_boolean(cscene, "use_guiding_mis_weights"));
    const GuidingDistributionType guiding_distribution_type = (GuidingDistributionType)get_enum(
        cscene, "guiding_distribution_type", GUIDING_NUM_TYPES, GUIDING_TYPE_PARALLAX_AWARE_VMM);
    integrator->set_guiding_distribution_type(guiding_distribution_type);
    const GuidingDirectionalSamplingType guiding_directional_sampling_type =
        (GuidingDirectionalSamplingType)get_enum(cscene,
                                                 "guiding_directional_sampling_type",
                                                 GUIDING_DIRECTIONAL_SAMPLING_NUM_TYPES,
                                                 GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
    integrator->set_guiding_directional_sampling_type(guiding_directional_sampling_type);
    integrator->set_guiding_roughness_threshold(get_float(cscene, "guiding_roughness_threshold"));
  }

  DenoiseParams denoise_params = get_denoise_params(
      *b_scene, &b_view_layer, background, denoise_device_info);

  /* No denoising support for vertex color baking, vertices packed into image
   * buffer have no relation to neighbors. */
  if (is_vertex_baking) {
    denoise_params.use = false;
  }

  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE begin */
  /* Disable F12 Smart Upscale during temporal BAKE/REPLAY using `bevel_temporal_stage()` in
   * addition to `bevel_temporal_bake_active()`, because frame 0 hashes denoise params before
   * `bevel_temporal_bake_active()` flips true — mismatching frame 1+ and resetting manifest.json. */
  if ((denoise_params.type == DENOISER_OPTIX ||
       denoise_params.type == DENOISER_OPENIMAGEDENOISE) &&
      (bevel_mode != 0 || engine_preview || b_bake_target != nullptr ||
       bevel_temporal_bake_active() || bevel_temporal_stage() != BEVEL_TEMPORAL_NONE))
  {
    denoise_params.upscale_factor = 1.0f;
  }
  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE end */

  integrator->set_use_denoise(denoise_params.use);

  /* Only update denoiser parameters if the denoiser is actually used. This allows to tweak
   * denoiser parameters before enabling it without render resetting on every change. The downside
   * is that the interface and the integrator are technically out of sync. */
  if (denoise_params.use) {
    integrator->set_denoiser_type(denoise_params.type);
    integrator->set_denoise_use_gpu(denoise_params.use_gpu);
    integrator->set_denoise_start_sample(denoise_params.start_sample);
    integrator->set_denoiser_passes(denoise_params.passes);
    integrator->set_denoiser_prefilter(denoise_params.prefilter);
    integrator->set_denoiser_quality(denoise_params.quality);
    integrator->set_denoiser_upscale_factor(denoise_params.upscale_factor);
  }

  /* BEVEL: BV-B2-1 / BV-VP-1 begin */
  /* OpenImageDenoise final renders and interactive viewport in Bevel mode; material previews,
   * baking, other denoisers and Stock Cycles mode keep the stock denoising guides. */
  {
    BevelDenoiseGuideInputs guide_inputs;
    guide_inputs.bevel_mode = (bevel_mode == 0);
    guide_inputs.background = background;
    guide_inputs.engine_preview = engine_preview;
    guide_inputs.baking = (b_bake_target != nullptr);
    guide_inputs.denoise_use = denoise_params.use;
    guide_inputs.type = denoise_params.type;
    guide_inputs.passes = denoise_params.passes;
    guide_inputs.sw_bump_normal = get_boolean(cscene, "bevel_denoise_bump_normal");
    BevelDenoiseGuideFlags guide_flags = bevel_denoise_guide_flags(guide_inputs);
    if (!background) {
      BevelDenoiseGuideInputs viewport_inputs = guide_inputs;
      viewport_inputs.background = true;
      guide_flags = bevel_denoise_guide_flags(viewport_inputs);
    }
    scene->film->set_bevel_denoise_bump_normal(guide_flags.bump_normal);
  }
  /* BEVEL: BV-B2-1 / BV-VP-1 end */

  float scrambling_distance = get_float(cscene, "scrambling_distance");
  const bool auto_scrambling_distance = get_boolean(cscene, "auto_scrambling_distance");
  if (auto_scrambling_distance) {
    if (samples == 0) {
      /* If samples is 0, then viewport rendering is set to render infinitely. In that case we
       * override the samples value with 4096 so the Automatic Scrambling Distance algorithm
       * picks a Scrambling Distance value with a good balance of performance and correlation
       * artifacts when rendering to high sample counts. */
      samples = 4096;
    }

    if (use_adaptive_sampling) {
      /* If Adaptive Sampling is enabled, use "min_samples" in the Automatic Scrambling Distance
       * algorithm to avoid artifacts common with Adaptive Sampling + Scrambling Distance. */
      const AdaptiveSampling adaptive_sampling = integrator->get_adaptive_sampling();
      samples = min(samples, adaptive_sampling.min_samples);
    }
    scrambling_distance *= 4.0f / sqrtf(samples);
  }

  /* Only use scrambling distance in the viewport if user wants to and they're not using DLSS.
   * DLSS typically accumulates multiple 1spp renders over time.
   * In an ideal world this would converge to a correct result, but in most situations with
   * scrambling, DLSS disregards previous samples since they're so different, ultimately leading to
   * flickering and artifacts. */
  const bool preview_scrambling_distance = get_boolean(cscene, "preview_scrambling_distance");
  if ((preview && !preview_scrambling_distance) ||
      sampling_pattern != SAMPLING_PATTERN_TABULATED_SOBOL ||
      (denoise_params.use &&
       (denoise_params.type == DENOISER_DLSS
        /* BEVEL: BV-DN05 begin */
        || denoise_params.type == DENOISER_METALFX
        /* BEVEL: BV-DN05 end */
        )))
  {
    scrambling_distance = 1.0f;
  }

  if (scrambling_distance != 1.0f) {
    LOG_INFO << "Using scrambling distance: " << scrambling_distance;
  }
  integrator->set_scrambling_distance(scrambling_distance);

  /* UPDATE_NONE as we don't want to tag the integrator as modified (this was done by the
   * set calls above), but we need to make sure that the dependent things are tagged. */
  integrator->tag_update(scene, Integrator::UPDATE_NONE);
}

/* Scene Attributes */

void BlenderSync::sync_scene_attributes()
{
  SceneAttributes *scene_attribute = scene->scene_attribute;

  blender::Scene *scene = b_scene;
  float frame = BKE_scene_frame_get(b_scene);
  float time = FRA2TIME(frame);

  scene_attribute->set_time(time);
  scene_attribute->set_frame(frame);
}

/* Film */

void BlenderSync::sync_film(blender::ViewLayer &b_view_layer,
                            blender::bScreen *b_screen,
                            blender::View3D *b_v3d)
{
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  blender::PointerRNA view_layer_rna_ptr = RNA_pointer_create_id_subdata(
      b_scene->id, blender::RNA_ViewLayer, &b_view_layer);
  blender::PointerRNA crl = RNA_pointer_get(&view_layer_rna_ptr, "cycles");

  Film *film = scene->film;

  if (b_v3d) {
    const BlenderViewportParameters new_viewport_parameters(b_screen, b_v3d, use_developer_ui);
    film->set_display_pass(new_viewport_parameters.display_pass);
    film->set_show_active_pixels(new_viewport_parameters.show_active_pixels);
  }

  film->set_exposure(get_float(cscene, "film_exposure"));
  film->set_filter_type(
      (FilterType)get_enum(cscene, "pixel_filter_type", FILTER_NUM_TYPES, FILTER_BLACKMAN_HARRIS));
  const float filter_width = (film->get_filter_type() == FILTER_BOX) ?
                                 1.0f :
                                 get_float(cscene, "filter_width");
  film->set_filter_width(filter_width);

  if (b_scene->world) {
    film->set_mist_start(b_scene->world->miststa);
    film->set_mist_depth(b_scene->world->mistdist);

    switch (b_scene->world->mistype) {
      case blender::WO_MIST_QUADRATIC:
        film->set_mist_falloff(2.0f);
        break;
      case blender::WO_MIST_LINEAR:
        film->set_mist_falloff(1.0f);
        break;
      case blender::WO_MIST_INVERSE_QUADRATIC:
        film->set_mist_falloff(0.5f);
        break;
    }
  }

  /* Blender viewport does not support proper shadow catcher compositing, so force an approximate
   * mode to improve visual feedback. */
  if (b_v3d) {
    film->set_use_approximate_shadow_catcher(true);
  }
  else {
    film->set_use_approximate_shadow_catcher(!get_boolean(crl, "use_pass_shadow_catcher"));
  }

  /* Denoising passes. */
  film->set_denoising_pass_follow_reflections(
      get_boolean(crl, "denoising_pass_follow_reflections"));
  film->set_denoising_pass_use_albedo_roughness_weighting(
      get_boolean(crl, "denoising_pass_use_albedo_roughness_weighting"));
}

/* Render Layer */

void BlenderSync::sync_view_layer(blender::ViewLayer &b_view_layer)
{
  view_layer.name = b_view_layer.name;

  /* Filter. */
  view_layer.use_background_shader = (b_view_layer.layflag & blender::SCE_LAY_SKY) != 0;
  /* Always enable surfaces for baking, otherwise there is nothing to bake to. */
  view_layer.use_surfaces = (b_view_layer.layflag & blender::SCE_LAY_SOLID) != 0 || b_bake_target;
  view_layer.use_hair = (b_view_layer.layflag & blender::SCE_LAY_STRAND) != 0;
  view_layer.use_volumes = (b_view_layer.layflag & blender::SCE_LAY_VOLUMES) != 0;
  view_layer.use_motion_blur = (b_view_layer.layflag & blender::SCE_LAY_MOTION_BLUR) != 0 &&
                               (b_scene->r.mode & blender::R_MBLUR) != 0;

  /* Material override. */
  view_layer.material_override = b_view_layer.mat_override;
  /* World override. */
  view_layer.world_override = b_view_layer.world_override;

  /* Sample override. */
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  const int use_layer_samples = get_enum(cscene, "use_layer_samples");

  view_layer.bound_samples = (use_layer_samples == 1);
  view_layer.samples = 0;

  if (use_layer_samples != 2) {
    const int samples = b_view_layer.samples;
    view_layer.samples = samples;
  }
}

static blender::RenderData *engine_render_get(blender::RenderEngine *engine)
{
  if (engine->re) {
    return RE_engine_get_render_data(engine->re);
  }
  return nullptr;
}

/* Images */
void BlenderSync::sync_images()
{
  /* Sync is a convention for this API, but currently it frees unused buffers. */

  const bool is_interface_locked = engine_render_get(b_engine) &&
                                   engine_render_get(b_engine)->use_lock_interface;
  if (is_interface_locked == false && BlenderSession::headless == false) {
    /* If interface is not locked, it's possible image is needed for
     * the display.
     */
    return;
  }
  /* Free buffers used by images which are not needed for render. */
  for (blender::Image &b_image : b_data->images) {
    const bool is_builtin = image_is_builtin(b_image, *b_engine);
    if (is_builtin == false) {
      BKE_image_free_buffers_ex(&b_image, true);
    }
    /* TODO(sergey): Free builtin images not used by any shader. */
  }
}

/* Passes */

static bool get_known_pass_type(blender::RenderPass &b_pass, PassType &type, PassMode &mode)
{
  const string name = b_pass.name;
#define MAP_PASS(passname, passtype, noisy) \
  if (name == passname) { \
    type = passtype; \
    mode = (noisy) ? PassMode::NOISY : PassMode::DENOISED; \
    return true; \
  } \
  ((void)0)

  /* NOTE: Keep in sync with defined names from engine.py */

  MAP_PASS("Combined", PASS_COMBINED, false);
  MAP_PASS("Noisy Image", PASS_COMBINED, true);

  MAP_PASS("Depth", PASS_DEPTH, false);
  MAP_PASS("Mist", PASS_MIST, false);
  MAP_PASS("Position", PASS_POSITION, false);
  MAP_PASS("Normal", PASS_NORMAL, false);
  MAP_PASS("Object Index", PASS_OBJECT_ID, false);
  MAP_PASS("UV", PASS_UV, false);
  MAP_PASS("Vector", PASS_MOTION, false);
  MAP_PASS("Material Index", PASS_MATERIAL_ID, false);

  MAP_PASS("Diffuse Direct", PASS_DIFFUSE_DIRECT, false);
  MAP_PASS("Glossy Direct", PASS_GLOSSY_DIRECT, false);
  MAP_PASS("Transmission Direct", PASS_TRANSMISSION_DIRECT, false);
  MAP_PASS("Volume Direct", PASS_VOLUME_DIRECT, false);

  MAP_PASS("Diffuse Indirect", PASS_DIFFUSE_INDIRECT, false);
  MAP_PASS("Glossy Indirect", PASS_GLOSSY_INDIRECT, false);
  MAP_PASS("Transmission Indirect", PASS_TRANSMISSION_INDIRECT, false);
  MAP_PASS("Volume Indirect", PASS_VOLUME_INDIRECT, false);
  MAP_PASS("Volume Scatter", PASS_VOLUME_SCATTER, false);
  MAP_PASS("Volume Transmit", PASS_VOLUME_TRANSMIT, false);
  MAP_PASS("Volume Majorant", PASS_VOLUME_MAJORANT, false);

  MAP_PASS("Diffuse Color", PASS_DIFFUSE_COLOR, false);
  MAP_PASS("Glossy Color", PASS_GLOSSY_COLOR, false);
  MAP_PASS("Transmission Color", PASS_TRANSMISSION_COLOR, false);

  MAP_PASS("Emission", PASS_EMISSION, false);
  MAP_PASS("Environment", PASS_BACKGROUND, false);
  MAP_PASS("Ambient Occlusion", PASS_AO, false);

  MAP_PASS("BakePrimitive", PASS_BAKE_PRIMITIVE, false);
  MAP_PASS("BakeSeed", PASS_BAKE_SEED, false);
  MAP_PASS("BakeDifferential", PASS_BAKE_DIFFERENTIAL, false);

  MAP_PASS("Denoising Albedo", PASS_DENOISING_ALBEDO, true);
  MAP_PASS("Denoising Specular Albedo", PASS_DENOISING_SPECULAR_ALBEDO, true);
  MAP_PASS("Denoising Normal", PASS_DENOISING_NORMAL, true);
  MAP_PASS("Denoising Roughness", PASS_DENOISING_ROUGHNESS, true);
  MAP_PASS("Denoising Depth", PASS_DENOISING_DEPTH, true);
  MAP_PASS("Denoising Backward Motion", PASS_DENOISING_BACKWARD_MOTION, true);
  MAP_PASS("Denoising Specular Motion", PASS_DENOISING_SPECULAR_MOTION, true);

  MAP_PASS("Shadow Catcher", PASS_SHADOW_CATCHER, false);
  MAP_PASS("Noisy Shadow Catcher", PASS_SHADOW_CATCHER, true);

  MAP_PASS("AdaptiveAuxBuffer", PASS_ADAPTIVE_AUX_BUFFER, false);
  MAP_PASS("Debug Sample Count", PASS_SAMPLE_COUNT, false);
  MAP_PASS("Render Time", PASS_RENDER_TIME, false);

  MAP_PASS("Guiding Color", PASS_GUIDING_COLOR, false);
  MAP_PASS("Guiding Probability", PASS_GUIDING_PROBABILITY, false);
  MAP_PASS("Guiding Average Roughness", PASS_GUIDING_AVG_ROUGHNESS, false);

  if (string_startswith(name, cryptomatte_prefix)) {
    type = PASS_CRYPTOMATTE;
    mode = PassMode::DENOISED;
    return true;
  }

#undef MAP_PASS

  return false;
}

static Pass *pass_add(Scene *scene,
                      PassType type,
                      const char *name,
                      PassMode mode = PassMode::DENOISED)
{
  Pass *pass = scene->create_node<Pass>();

  pass->set_type(type);
  pass->set_name(ustring(name));
  pass->set_mode(mode);

  return pass;
}

void BlenderSync::sync_render_passes(blender::RenderLayer &b_rlay,
                                     blender::ViewLayer &b_view_layer)
{
  /* Delete all existing passes. */
  const vector<Pass *> &scene_passes = scene->passes;
  scene->delete_nodes(set<Pass *>(scene_passes.begin(), scene_passes.end()));

  /* Always add combined pass. */
  pass_add(scene, PASS_COMBINED, "Combined");

  /* Cryptomatte stores two ID/weight pairs per RGBA layer.
   * User facing parameter is the number of pairs. */
  const int crypto_depth = divide_up(min(16, b_view_layer.cryptomatte_levels), 2);
  scene->film->set_cryptomatte_depth(crypto_depth);
  CryptomatteType cryptomatte_passes = CRYPT_NONE;
  if ((b_view_layer.cryptomatte_flag & blender::VIEW_LAYER_CRYPTOMATTE_OBJECT) != 0) {
    cryptomatte_passes = (CryptomatteType)(cryptomatte_passes | CRYPT_OBJECT);
  }
  if ((b_view_layer.cryptomatte_flag & blender::VIEW_LAYER_CRYPTOMATTE_MATERIAL) != 0) {
    cryptomatte_passes = (CryptomatteType)(cryptomatte_passes | CRYPT_MATERIAL);
  }
  if ((b_view_layer.cryptomatte_flag & blender::VIEW_LAYER_CRYPTOMATTE_ASSET) != 0) {
    cryptomatte_passes = (CryptomatteType)(cryptomatte_passes | CRYPT_ASSET);
  }
  scene->film->set_cryptomatte_passes(cryptomatte_passes);

  unordered_set<string> expected_passes;

  /* Custom AOV passes. */
  for (blender::ViewLayerAOV &b_aov : b_view_layer.aovs) {
    if ((b_aov.flag & blender::AOV_CONFLICT) != 0) {
      continue;
    }

    const string name = b_aov.name;
    const PassType type = (b_aov.type == blender::AOV_TYPE_COLOR) ? PASS_AOV_COLOR :
                                                                    PASS_AOV_VALUE;

    pass_add(scene, type, name.c_str());
    expected_passes.insert(name);
  }

  /* Light Group passes. */
  for (blender::ViewLayerLightgroup &b_lightgroup : b_view_layer.lightgroups) {
    const string name = string_printf("Combined_%s", b_lightgroup.name);

    Pass *pass = pass_add(scene, PASS_COMBINED, name.c_str(), PassMode::NOISY);
    pass->set_lightgroup(ustring(b_lightgroup.name));
    expected_passes.insert(name);
  }

  /* Sync the passes that were defined in engine.py. */
  for (blender::RenderPass &b_pass : b_rlay.passes) {
    PassType pass_type = PASS_NONE;
    PassMode pass_mode = PassMode::DENOISED;

    if (!get_known_pass_type(b_pass, pass_type, pass_mode)) {
      if (!expected_passes.contains(b_pass.name)) {
        LOG_ERROR << "Unknown pass " << b_pass.name;
      }
      continue;
    }

    if (pass_type == PASS_MOTION && ((b_view_layer.layflag & blender::SCE_LAY_MOTION_BLUR) != 0 &&
                                     (b_scene->r.mode & blender::R_MBLUR) != 0))
    {
      continue;
    }

    pass_add(scene, pass_type, b_pass.name, pass_mode);
  }

  scene->film->set_pass_alpha_threshold(b_view_layer.pass_alpha_threshold);
}

void BlenderSync::free_data_after_sync(blender::Depsgraph &b_depsgraph)
{
  /* When viewport display is not needed during render we can force some
   * caches to be releases from blender side in order to reduce peak memory
   * footprint during synchronization process.
   */

  const bool is_interface_locked = engine_render_get(b_engine) &&
                                   engine_render_get(b_engine)->use_lock_interface;
  const bool is_persistent_data = engine_render_get(b_engine) &&
                                  engine_render_get(b_engine)->mode & blender::R_PERSISTENT_DATA;
  const bool can_free_caches =
      (BlenderSession::headless || is_interface_locked) &&
      /* Baking re-uses the depsgraph multiple times, clearing crashes
       * reading un-evaluated mesh data which isn't aligned with the
       * geometry we're baking, see #71012. */
      !b_bake_target &&
      /* Persistent data must main caches for performance and correctness. */
      !is_persistent_data;

  if (!can_free_caches) {
    return;
  }

  /* TODO(sergey): We can actually remove the whole dependency graph,
   * but that will need some API support first.
   */

  blender::DEGObjectIterSettings deg_iter_settings{};
  deg_iter_settings.depsgraph = &b_depsgraph;
  deg_iter_settings.flags = blender::DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY |
                            blender::DEG_ITER_OBJECT_FLAG_VISIBLE |
                            blender::DEG_ITER_OBJECT_FLAG_LINKED_VIA_SET;
  blender::DEGObjectIterData deg_iter_data{};
  deg_iter_data.settings = &deg_iter_settings;
  deg_iter_data.graph = deg_iter_settings.depsgraph;
  deg_iter_data.flag = deg_iter_settings.flags;

  ITER_BEGIN (blender::DEG_iterator_objects_begin,
              blender::DEG_iterator_objects_next,
              blender::DEG_iterator_objects_end,
              &deg_iter_data,
              blender::Object *,
              b_ob)
  {
    /* Grease pencil render requires all evaluated objects available as-is after Cycles is done
     * with its part. */
    if (b_ob->type == blender::OB_GREASE_PENCIL ||
        (b_ob->runtime->contained_geometry_types &
         (1 << int(blender::bke::GeometryComponent::Type::GreasePencil))))
    {
      continue;
    }
    BKE_object_free_caches(b_ob);
  }
  ITER_END;
}

/* Scene Parameters */

SceneParams BlenderSync::get_scene_params(blender::UserDef &b_preferences,
                                          blender::Main &b_data,
                                          blender::Scene &b_scene,
                                          const bool background,
                                          const bool use_developer_ui)
{
  SceneParams params;
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  const bool shadingsystem = RNA_boolean_get(&cscene, "shading_system");

  if (shadingsystem == 0) {
    params.shadingsystem = SHADINGSYSTEM_SVM;
  }
  else if (shadingsystem == 1) {
    params.shadingsystem = SHADINGSYSTEM_OSL;
  }

  if (background || (use_developer_ui && get_enum(cscene, "debug_bvh_type"))) {
    params.bvh_type = BVH_TYPE_STATIC;
  }
  else {
    params.bvh_type = BVH_TYPE_DYNAMIC;
  }

  params.use_bvh_spatial_split = RNA_boolean_get(&cscene, "debug_use_spatial_splits");
  params.use_bvh_compact_structure = RNA_boolean_get(&cscene, "debug_use_compact_bvh");
  params.use_bvh_unaligned_nodes = RNA_boolean_get(&cscene, "debug_use_hair_bvh");
  params.num_bvh_time_steps = RNA_int_get(&cscene, "debug_bvh_time_steps");

  blender::PointerRNA csscene = RNA_pointer_get(&scene_rna_ptr, "cycles_curves");
  params.hair_subdivisions = get_int(csscene, "subdivisions");
  params.hair_shape = (CurveShapeType)get_enum(
      csscene, "shape", CURVE_NUM_SHAPE_TYPES, CURVE_THICK);

  float texture_resolution;
  int texture_limit;
  if (background) {
    texture_resolution = RNA_float_get(&cscene, "texture_resolution_render");
    texture_limit = RNA_enum_get(&cscene, "texture_limit_render");
  }
  else {
    texture_resolution = RNA_float_get(&cscene, "texture_resolution");
    texture_limit = RNA_enum_get(&cscene, "texture_limit");
  }
  if ((b_scene.r.mode & blender::R_SIMPLIFY) != 0) {
    params.texture_resolution = (texture_resolution < 1.0f) ? texture_resolution : 1.0f;
    params.texture_limit = (texture_limit > 0) ? (1 << (texture_limit + 6)) : 0;
  }
  else {
    params.texture_resolution = 1.0f;
    params.texture_limit = 0;
  }

  params.bvh_layout = DebugFlags().cpu.bvh_layout;

  params.background = background;
  params.use_texture_cache = b_scene.r.scemode & blender::R_USE_TEXTURE_CACHE;
  params.auto_texture_cache = b_scene.r.scemode & blender::R_TEXTURE_CACHE_AUTO_GENERATE;
  params.texture_cache_path = blender_absolute_path(
      b_data, nullptr, b_preferences.texture_cachedir);

  return params;
}

/* Session Parameters */

SessionParams BlenderSync::get_session_params(blender::RenderEngine &b_engine,
                                              blender::UserDef &b_preferences,
                                              blender::Scene &b_scene,
                                              bool background,
                                              float pixelsize)
{
  SessionParams params;

  /* Feature Set */
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  if (background) {
    /* Viewport and preview renders do not require temp directory and do request session
     * parameters more often than the background render.
     * Optimize RNA-C++ usage and memory allocation a bit by saving string access which we know
     * is not needed for viewport render. */
    params.temp_dir = blender::BKE_tempdir_session();
  }

  /* Headless and background rendering. */
  params.headless = BlenderSession::headless;
  params.background = background;

  /* Device */
  params.threads = blender_device_threads(b_scene);
  params.device = blender_device_info(b_preferences,
                                      b_scene,
                                      params.background,
                                      (b_engine.flag & blender::RE_ENGINE_PREVIEW) != 0,
                                      params.denoise_device);

  /* samples */
  const int samples = get_int(cscene, "samples");
  const int preview_samples = get_int(cscene, "preview_samples");
  const bool use_sample_subset = get_boolean(cscene, "use_sample_subset");
  const int sample_subset_offset = get_int(cscene, "sample_offset");
  const int sample_subset_length = get_int(cscene, "sample_subset_length");

  if (background) {
    params.samples = samples;

    params.use_sample_subset = use_sample_subset;
    params.sample_subset_offset = sample_subset_offset;
    params.sample_subset_length = sample_subset_length;
  }
  else {
    params.samples = preview_samples;
    if (params.samples == 0) {
      params.samples = INT_MAX;
    }
    params.use_sample_subset = false;
    params.sample_subset_offset = 0;
    params.sample_subset_length = 0;
  }

  /* Viewport Performance */
  if (b_scene.r.preview_pixel_size == 0) {
    /* Automatic pixel size. */
    params.pixel_size = (pixelsize > 1.5f) ? 2 : 1;
  }
  else {
    /* Specific user chosen pixel size. */
    params.pixel_size = b_scene.r.preview_pixel_size;
  }

  if (background) {
    params.pixel_size = 1;
  }

  /* shading system - scene level needs full refresh */
  const bool shadingsystem = RNA_boolean_get(&cscene, "shading_system");

  if (shadingsystem == 0) {
    params.shadingsystem = SHADINGSYSTEM_SVM;
  }
  else if (shadingsystem == 1) {
    params.shadingsystem = SHADINGSYSTEM_OSL;
  }

  /* Time limit. */
  if (background) {
    params.time_limit = (double)get_float(cscene, "time_limit");
  }
  else {
    /* For the viewport it kind of makes more sense to think in terms of the noise floor, which
     * is usually higher than acceptable level for the final frame. */
    /* TODO: It might be useful to support time limit in the viewport as well, but needs some
     * extra thoughts and input. */
    params.time_limit = 0.0;
  }

  /* Profiling. */
  params.use_profiling = params.device.has_profiling &&
                         (b_engine.flag & blender::RE_ENGINE_PREVIEW) == 0 && background &&
                         BlenderSession::print_render_stats;

  if (background) {
    params.use_auto_tile = true;
    params.tile_size = max(get_int(cscene, "tile_size"), 8);
  }
  else {
    params.use_auto_tile = false;
  }

  /* BEVEL: BV-B5-1 begin */
  /* Final renders in Bevel mode only: off in Stock mode, the viewport and material previews. */
  params.bevel_balanced_tiles = background && (b_engine.flag & blender::RE_ENGINE_PREVIEW) == 0 &&
                                get_enum(cscene, "bevel_mode", 2, 0) == 0 &&
                                get_boolean(cscene, "bevel_balanced_tiles");
  params.bevel_untile_at_default = params.bevel_balanced_tiles && BEVEL_TILES_UNTILE_AT_DEFAULT;
  /* BEVEL: BV-B5-1 end */

  return params;
}

DenoiseParams BlenderSync::get_denoise_params(blender::Scene &b_scene,
                                              blender::ViewLayer *b_view_layer,
                                              bool background,
                                              const DeviceInfo &denoise_device_info)
{
  enum DenoiserInput {
    DENOISER_INPUT_RGB = 1,
    DENOISER_INPUT_RGB_ALBEDO = 2,
    DENOISER_INPUT_RGB_ALBEDO_NORMAL = 3,

    DENOISER_INPUT_NUM,
  };

  enum DenoiserUpscaleQuality {
    DENOISER_UPSCALE_NONE = 0,
    DENOISER_UPSCALE_QUALITY = 1,
    DENOISER_UPSCALE_BALANCED = 2,
    DENOISER_UPSCALE_PERFORMANCE = 3,
    DENOISER_UPSCALE_ULTRA_PERFORMANCE = 4,

    DENOISER_UPSCALE_NUM,
  };

  DenoiseParams denoising;
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  int input_passes = -1;

  if (background) {
    /* Final Render Denoising */
    denoising.use = get_boolean(cscene, "use_denoising");
    denoising.type = (DenoiserType)get_enum(cscene, "denoiser", DENOISER_NUM, DENOISER_NONE);
    denoising.use_gpu = get_boolean(cscene, "denoising_use_gpu");
    denoising.prefilter = (DenoiserPrefilter)get_enum(
        cscene, "denoising_prefilter", DENOISER_PREFILTER_NUM, DENOISER_PREFILTER_NONE);
    denoising.quality = (DenoiserQuality)get_enum(
        cscene, "denoising_quality", DENOISER_QUALITY_NUM, DENOISER_QUALITY_HIGH);

    input_passes = (DenoiserInput)get_enum(
        cscene, "denoising_input_passes", DENOISER_INPUT_NUM, DENOISER_INPUT_RGB_ALBEDO_NORMAL);

    if (b_view_layer) {
      blender::PointerRNA view_layer_rna_ptr = RNA_pointer_create_id_subdata(
          b_scene.id, blender::RNA_ViewLayer, b_view_layer);
      blender::PointerRNA clayer = RNA_pointer_get(&view_layer_rna_ptr, "cycles");
      if (!get_boolean(clayer, "use_denoising")) {
        denoising.use = false;
      }
    }

    /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE begin */
    const int bevel_mode_bg = get_enum(cscene, "bevel_mode", 2, 0);
    if (bevel_mode_bg == 0 && denoising.use && !bevel_temporal_bake_active() &&
        bevel_temporal_stage() == BEVEL_TEMPORAL_NONE)
    {
      enum BevelSmartUpscaleMode {
        BEVEL_SMART_UPSCALE_OFF = 0,
        BEVEL_SMART_UPSCALE_QUALITY = 1,
        BEVEL_SMART_UPSCALE_PERFORMANCE = 2,
        BEVEL_SMART_UPSCALE_OPTIX_2X = 3,
        BEVEL_SMART_UPSCALE_NUM,
      };
      int smart_upscale_mode = BEVEL_SMART_UPSCALE_OFF;
      if (RNA_struct_find_property(&cscene, "bevel_smart_upscale")) {
        smart_upscale_mode = get_enum(
            cscene, "bevel_smart_upscale", BEVEL_SMART_UPSCALE_NUM, BEVEL_SMART_UPSCALE_OFF);
      }
      if (smart_upscale_mode == BEVEL_SMART_UPSCALE_OFF && denoising.type == DENOISER_OPTIX &&
          RNA_struct_find_property(&cscene, "bevel_optix_upscale2x") &&
          get_boolean(cscene, "bevel_optix_upscale2x"))
      {
        smart_upscale_mode = BEVEL_SMART_UPSCALE_OPTIX_2X;
      }

      bool bevel_camera_has_dof = false;
      if (b_scene.camera != nullptr && b_scene.camera->type == blender::OB_CAMERA &&
          b_scene.camera->data != nullptr)
      {
        const auto *b_cam = reinterpret_cast<const blender::Camera *>(b_scene.camera->data);
        bevel_camera_has_dof = (b_cam->dof.flag & blender::CAM_DOF_ENABLED) != 0 &&
                               b_cam->dof.aperture_fstop > 0.0f;
      }

      switch (smart_upscale_mode) {
        case BEVEL_SMART_UPSCALE_QUALITY:
          denoising.type = DENOISER_OPENIMAGEDENOISE;
          denoising.upscale_factor = 1.5f;
          if (input_passes != DENOISER_INPUT_RGB &&
              denoising.prefilter != DENOISER_PREFILTER_ACCURATE)
          {
            denoising.prefilter = DENOISER_PREFILTER_ACCURATE;
          }
          break;
        case BEVEL_SMART_UPSCALE_PERFORMANCE:
          denoising.type = DENOISER_OPENIMAGEDENOISE;
          denoising.upscale_factor = 2.0f;
          if (input_passes != DENOISER_INPUT_RGB &&
              denoising.prefilter != DENOISER_PREFILTER_ACCURATE)
          {
            denoising.prefilter = DENOISER_PREFILTER_ACCURATE;
          }
          break;
        case BEVEL_SMART_UPSCALE_OPTIX_2X:
          if (Denoiser::is_device_supported(DENOISER_OPTIX, denoise_device_info)) {
            denoising.type = DENOISER_OPTIX;
            denoising.upscale_factor = 2.0f;
            if (bevel_camera_has_dof) {
              /* NVIDIA's UPSCALE2X internal albedo demodulation rings into spiderweb artifacts on
               * bright DoF bokeh discs over dark backgrounds; run RGB-only when DoF is enabled. */
              input_passes = DENOISER_INPUT_RGB;
            }
          }
          else {
            LOG_WARNING << "Bevel Smart Upscale (OptiX 2x) is not supported on device '"
                        << denoise_device_info.description
                        << "'; falling back to Smart Upscale Performance (OIDN 2.0x) while "
                           "preserving GPU denoising.";
            if (denoising.type == DENOISER_OPTIX || denoising.type == DENOISER_NONE) {
              denoising.type = DENOISER_OPENIMAGEDENOISE;
            }
            denoising.upscale_factor = (denoising.type == DENOISER_OPENIMAGEDENOISE) ? 2.0f : 1.0f;
            if (denoising.upscale_factor > 1.0f && input_passes != DENOISER_INPUT_RGB &&
                denoising.prefilter != DENOISER_PREFILTER_ACCURATE)
            {
              denoising.prefilter = DENOISER_PREFILTER_ACCURATE;
            }
          }
          break;
        default:
          break;
      }
    }
    /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE end */
  }
  else {
    /* Viewport Denoising */
    denoising.use = get_boolean(cscene, "use_preview_denoising");
    denoising.type = (DenoiserType)get_enum(
        cscene, "preview_denoiser", DENOISER_NUM, DENOISER_NONE);
    denoising.use_gpu = get_boolean(cscene, "preview_denoising_use_gpu");
    denoising.prefilter = (DenoiserPrefilter)get_enum(
        cscene, "preview_denoising_prefilter", DENOISER_PREFILTER_NUM, DENOISER_PREFILTER_FAST);
    denoising.quality = (DenoiserQuality)get_enum(
        cscene, "preview_denoising_quality", DENOISER_QUALITY_NUM, DENOISER_QUALITY_BALANCED);
    denoising.start_sample = get_int(cscene, "preview_denoising_start_sample");

    input_passes = (DenoiserInput)get_enum(
        cscene, "preview_denoising_input_passes", DENOISER_INPUT_NUM, DENOISER_INPUT_RGB_ALBEDO);

    /* Auto select fastest denoiser. */
    if (denoising.type == DENOISER_NONE) {
      denoising.type = Denoiser::automatic_viewport_denoiser_type(denoise_device_info);
      if (denoising.type == DENOISER_NONE) {
        denoising.use = false;
      }
    }

    if (denoising.type == DENOISER_DLSS) {
      /* Disable denoising when DLSS is not supported. */
      if (!Denoiser::is_device_supported(denoising.type, denoise_device_info)) {
        denoising.use = false;
      }

      denoising.start_sample = 0;

      switch ((DenoiserUpscaleQuality)get_enum(cscene,
                                               "preview_denoising_upscale_quality",
                                               DENOISER_UPSCALE_NUM,
                                               DENOISER_UPSCALE_BALANCED))
      {
        case DENOISER_UPSCALE_NONE:
          denoising.quality = DENOISER_QUALITY_HIGH;
          denoising.upscale_factor = 1.0f;
          break;
        case DENOISER_UPSCALE_QUALITY:
          denoising.quality = DENOISER_QUALITY_HIGH;
          denoising.upscale_factor = 1.0f / 0.66666667f;
          break;
        default:
        case DENOISER_UPSCALE_BALANCED:
          denoising.quality = DENOISER_QUALITY_BALANCED;
          denoising.upscale_factor = 1.0f / 0.58f;
          break;
        case DENOISER_UPSCALE_PERFORMANCE:
          denoising.quality = DENOISER_QUALITY_FAST;
          denoising.upscale_factor = 2.0f;
          break;
        case DENOISER_UPSCALE_ULTRA_PERFORMANCE:
          denoising.quality = DENOISER_QUALITY_FAST;
          denoising.upscale_factor = 3.0f;
          break;
      }

      denoising.passes = DENOISER_PASS_ALBEDO | DENOISER_PASS_SPECULAR_ALBEDO |
                         DENOISER_PASS_NORMAL | DENOISER_PASS_ROUGHNESS | DENOISER_PASS_DEPTH |
                         DENOISER_PASS_BACKWARD_MOTION | DENOISER_PASS_SPECULAR_MOTION;
      return denoising;
    }

    /* BEVEL: BV-DN05 begin */
    if (denoising.type == DENOISER_METALFX) {
      const int bevel_mode_vp = get_enum(cscene, "bevel_mode", 2, 0);
      if (bevel_mode_vp != 0) {
        /* Stock Cycles mode: MetalFX is a Bevel feature; fall back cleanly to Stock automatic
         * viewport denoiser selection. */
        denoising.type = Denoiser::automatic_viewport_denoiser_type(denoise_device_info);
        if (denoising.type == DENOISER_NONE) {
          denoising.use = false;
        }
      }
      else {
        /* Disable denoising when MetalFX is not supported on the active device. */
        if (!Denoiser::is_device_supported(denoising.type, denoise_device_info)) {
          denoising.use = false;
        }

        denoising.start_sample = 0;

        const int upscale_quality_enum = get_enum(cscene,
                                                  "preview_denoising_upscale_quality",
                                                  DENOISER_UPSCALE_NUM,
                                                  DENOISER_UPSCALE_BALANCED);
        bevel_metalfx_upscale_from_quality(
            upscale_quality_enum, denoising.quality, denoising.upscale_factor);
        denoising.passes = bevel_metalfx_required_passes();
        return denoising;
      }
    }
    /* BEVEL: BV-DN05 end */
  }

  switch (input_passes) {
    case DENOISER_INPUT_RGB:
      denoising.passes = DENOISER_PASS_NONE;
      break;

    case DENOISER_INPUT_RGB_ALBEDO:
      denoising.passes = DENOISER_PASS_ALBEDO;
      break;

    case DENOISER_INPUT_RGB_ALBEDO_NORMAL:
      denoising.passes = DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL;
      break;

    default:
      LOG_ERROR << "Unhandled input passes enum " << input_passes;
      break;
  }

  /* BEVEL: BV-LT02 begin */
  const int bevel_mode = get_enum(cscene, "bevel_mode", 2, 0);
  denoising.bevel_light_mixer_denoise = false;
  if (bevel_mode == 0 && background &&
      RNA_struct_find_property(&cscene, "bevel_light_mixer_denoise"))
  {
    denoising.bevel_light_mixer_denoise = get_boolean(cscene, "bevel_light_mixer_denoise");
  }
  /* BEVEL: BV-LT02 end */

  return denoising;
}

CCL_NAMESPACE_END
