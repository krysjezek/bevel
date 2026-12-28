/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Fast Cut-Out Shadows: device bake orchestration, UV attribute offset
 * resolution, grid caching, multi-device agreement, and DeviceScene table upload. */

#include "scene/bevel_cutout.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <tuple>
#include <utility>

#include "device/bevel_cutout_bake.h"
#include "device/bevel_cutout_cache.h"
#include "device/device.h"

#include "kernel/geom/bevel_cutout_bake.h"
#include "kernel/geom/bevel_cutout_lookup.h"
#include "kernel/geom/bevel_glass_shadow.h"
#include "kernel/svm/types.h"

#include "scene/attribute.h"
#include "scene/bevel_glass_shadow.h"
#include "scene/devicescene.h"
#include "scene/image.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "util/log.h"
#include "util/map.h"
#include "util/math_base.h"
#include "util/progress.h"
#include "util/set.h"
#include "util/time.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Bounds-checked host counterpart to `find_attribute` (`kernel/geom/attribute.h`): resolves a UV
 * float2 attribute directly from Cycles' built `dscene->attributes_map`, following any object ->
 * geometry chain jump identically to the SVM kernel. */
bool lookup_uv_attribute(const device_vector<AttributeMap> &attributes_map,
                         uint attr_offset,
                         const uint64_t id,
                         int &r_offset,
                         int &r_element)
{
  const size_t map_size = attributes_map.size();
  if (map_size == 0 || attr_offset >= map_size) {
    return false;
  }

  const AttributeMap *map_data = attributes_map.data();
  size_t steps = 0;
  AttributeMap entry = map_data[attr_offset];

  while (entry.id != id) {
    if (++steps > map_size) {
      return false;
    }
    if (entry.id == ATTR_STD_NONE) {
      if (entry.element == 0) {
        return false;
      }
      /* Chain jump from object attribute map to geometry attribute map. */
      attr_offset = uint(entry.offset);
    }
    else {
      attr_offset += ATTR_PRIM_TYPES;
    }
    if (attr_offset >= map_size) {
      return false;
    }
    entry = map_data[attr_offset];
  }

  if (entry.element == ATTR_ELEMENT_NONE || entry.offset == ATTR_STD_NOT_FOUND ||
      entry.offset == BEVEL_CUTOUT_UV_NONE)
  {
    return false;
  }
  if (entry.type != NODE_ATTR_FLOAT2) {
    return false;
  }
  if (entry.element != ATTR_ELEMENT_CORNER &&
      /* BEVEL: Phase 5B begin */
      entry.element != ATTR_ELEMENT_CORNER_UNORM16 &&
      /* BEVEL: Phase 5B end */
      entry.element != ATTR_ELEMENT_VERTEX && entry.element != ATTR_ELEMENT_FACE)
  {
    return false;
  }

  r_offset = entry.offset;
  r_element = int(entry.element);
  return true;
}

struct GridGroupKey {
  int image_texture_id = -1;
  int interpolation = 0;
  int extension = 0;
  bool invert = false;
  bool alpha_one = false;
  bool use_color_luma = false;
  int block_shift = BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;

  bool operator<(const GridGroupKey &other) const
  {
    return std::tie(image_texture_id,
                    interpolation,
                    extension,
                    invert,
                    alpha_one,
                    use_color_luma,
                    block_shift) <
           std::tie(other.image_texture_id,
                    other.interpolation,
                    other.extension,
                    other.invert,
                    other.alpha_one,
                    other.use_color_luma,
                    other.block_shift);
  }
};

struct ShaderBinding {
  uint shader_id = 0;
  uint uv_slot_id = 0;
};

struct GridGroup {
  int image_texture_id = -1;
  uint image_info_id = KERNEL_IMAGE_NONE;
  int width = 0;
  int height = 0;
  int bw = 0;
  int bh = 0;
  int interpolation = 0;
  int extension = 0;
  bool invert = false;
  bool alpha_one = false;
  bool use_color_luma = false;
  int block_shift = BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  bool bakeable = false;
  vector<ShaderBinding> shaders;
};

template<typename T> bool device_vector_matches(device_vector<T> &vec, const vector<T> &data)
{
  return vec.size() == data.size() && vec.device_pointer != 0 &&
         (data.empty() || std::memcmp(vec.data(), data.data(), data.size() * sizeof(T)) == 0);
}

template<typename T> void upload_if_changed(device_vector<T> &vec, const vector<T> &data)
{
  if (device_vector_matches(vec, data)) {
    return;
  }
  T *dst = vec.alloc(data.size());
  if (!data.empty()) {
    std::copy(data.begin(), data.end(), dst);
  }
  vec.copy_to_device();
}

/* Bake one image grid on every leaf render device and intersect conservatively across devices:
 * identical states are kept, known/unknown differences become UNKNOWN, and any TRANSPARENT <->
 * OPAQUE disagreement or verification violation drops the grid safely. */
std::shared_ptr<BevelCutoutGridData> bake_grid_on_devices(Device *device,
                                                          const BevelCutoutBakeImage &job_template,
                                                          size_t &r_scratch_peak,
                                                          bool &r_refused_memory,
                                                          bool &r_verify_dropped,
                                                          uint64_t &r_dropped_violations,
                                                          uint64_t &r_dropped_checked)
{
  auto data = std::make_shared<BevelCutoutGridData>();
  bool first = true;
  bool failed = false;
  bool refused = false;
  uint64_t violations_max = 0;

  device->foreach_device([&](Device *sub) {
    BevelCutoutBakeImage job = job_template;
    const bool ok = sub->bevel_cutout_bake(job);
    r_scratch_peak = std::max(r_scratch_peak, job.scratch_bytes);

    const int bw = (job.width > 0) ? bevel_cutout_grid_dim(job.width, job.block_shift) : 0;
    const int bh = (job.height > 0) ? bevel_cutout_grid_dim(job.height, job.block_shift) : 0;
    const uint expected_words = (bw > 0 && bh > 0) ? bevel_cutout_grid_words(bw, bh) : 0u;

    if (!ok || job.width <= 0 || job.height <= 0 || bw <= 0 || bh <= 0 || bw > 0xFFFF ||
        bh > 0xFFFF || job.words.size() != size_t(expected_words) ||
        job.interpolation != job_template.interpolation ||
        job.extension != job_template.extension || job.alpha_one != job_template.alpha_one)
    {
      if (job.refused_memory) {
        refused = true;
      }
      else {
        LOG_WARNING << "Bevel cut-out bake: device " << sub->info.description
                    << " cannot bake image " << job_template.image_texture_id
                    << "; its blocks stay unknown";
      }
      failed = true;
      return;
    }

    if (job_template.verify) {
      LOG_INFO << "Bevel cut-out verify (" << job.device << "): image "
               << job_template.image_texture_id << " " << job.width << "x" << job.height
               << ", interpolation " << job.interpolation << ", extension " << job.extension
               << (job.use_color_luma ? ", color luma" : "")
               << (job.alpha_one ? ", no alpha channel" : "") << ", B" << (1 << job.block_shift)
               << (job.invert ? ", inverted" : "") << ": " << job.violations << " violations of "
               << job.checked << " points";
      data->violations += job.violations;
      data->checked += job.checked;
      violations_max = std::max(violations_max, job.violations);
    }

    if (first) {
      data->width = job.width;
      data->height = job.height;
      data->bw = bw;
      data->bh = bh;
      data->block_shift = job.block_shift;
      data->total_blocks = uint64_t(bw) * uint64_t(bh);
      data->words = std::move(job.words);
      first = false;
      return;
    }

    if (job.width != data->width || job.height != data->height ||
        job.words.size() != data->words.size())
    {
      LOG_WARNING << "Bevel cut-out bake: device " << sub->info.description
                  << " produced mismatched dimensions for image " << job_template.image_texture_id
                  << "; grid dropped";
      failed = true;
      return;
    }

    /* Multi-device conservative intersection: keep identical states, demote any mismatch to
     * UNKNOWN, and record TRANSPARENT <-> OPAQUE conflicts. */
    for (size_t wi = 0; wi < data->words.size(); wi++) {
      const uint x = data->words[wi];
      const uint y = job.words[wi];
      if (x == y) {
        continue;
      }
      uint merged = 0;
      const uint64_t base_block = uint64_t(wi) * 16u;
      for (uint k = 0; k < 16u; k++) {
        const uint sx = (x >> (2u * k)) & 3u;
        const uint sy = (y >> (2u * k)) & 3u;
        if (base_block + k >= data->total_blocks) {
          merged |= BEVEL_CUTOUT_UNKNOWN << (2u * k);
          continue;
        }
        if (sx == sy) {
          merged |= sx << (2u * k);
          continue;
        }
        merged |= BEVEL_CUTOUT_UNKNOWN << (2u * k);
        if (sx != BEVEL_CUTOUT_UNKNOWN && sy != BEVEL_CUTOUT_UNKNOWN) {
          data->device_opaque_transparent_conflicts++;
        }
        else {
          data->device_known_unknown_diffs++;
        }
      }
      data->words[wi] = merged;
    }
  });

  if (failed || first) {
    r_refused_memory = refused;
    return nullptr;
  }

  if (data->device_opaque_transparent_conflicts > 0) {
    LOG_WARNING << "Bevel cut-out bake: render devices disagree TRANSPARENT/OPAQUE on "
                << data->device_opaque_transparent_conflicts << " block(s) for image "
                << job_template.image_texture_id << "; grid dropped";
    return nullptr;
  }

  if (job_template.verify && violations_max > 0) {
    LOG_ERROR << "Bevel cut-out verify: image " << job_template.image_texture_id << " has "
              << data->violations << " violations; grid dropped";
    r_verify_dropped = true;
    r_dropped_violations = data->violations;
    r_dropped_checked = data->checked;
    return nullptr;
  }

  data->known_blocks = bevel_cutout_count_known_blocks(data->words, data->bw, data->bh);
  return data;
}

}  // namespace

void BevelCutoutManager::device_free(Device * /*device*/, DeviceScene *dscene)
{
  if (dscene != nullptr) {
    if (dscene->bevel_cutout_shader.size() > 0) {
      dscene->bevel_cutout_shader.free();
    }
    if (dscene->bevel_cutout_object.size() > 0) {
      dscene->bevel_cutout_object.free();
    }
    if (dscene->bevel_cutout_grid.size() > 0) {
      dscene->bevel_cutout_grid.free();
    }
    if (dscene->bevel_cutout_states.size() > 0) {
      dscene->bevel_cutout_states.free();
    }
    dscene->data.kernel_features &= ~(KERNEL_FEATURE_BEVEL_CUTOUT |
                                      KERNEL_FEATURE_BEVEL_GLASS_SHADOW);
  }
  stats_.resident_bytes = 0;
  /* BEVEL: Phase 5B #2C begin */
  device_valid_ = false;
  device_cached_has_cutout_grids_ = false;
  device_cached_has_glass_shaders_ = false;
  /* BEVEL: Phase 5B #2C end */
}

size_t BevelCutoutManager::park_free(Device *device, DeviceScene *dscene)
{
  size_t device_bytes = 0;
  if (dscene != nullptr) {
    device_bytes = dscene->bevel_cutout_shader.memory_size() +
                   dscene->bevel_cutout_object.memory_size() +
                   dscene->bevel_cutout_grid.memory_size() +
                   dscene->bevel_cutout_states.memory_size();
  }
  const size_t freed = std::max(stats_.resident_bytes, device_bytes) + cache.resident_bytes();
  device_free(device, dscene);
  cache.clear();
  stats_.resident_bytes = 0;
  stats_.scratch_bytes = 0;
  /* BEVEL: Phase 5B #2C begin */
  policy_valid_ = false;
  device_valid_ = false;
  /* BEVEL: Phase 5B #2C end */
  return freed;
}

void BevelCutoutManager::device_update(Device *device,
                                       DeviceScene *dscene,
                                       Scene *scene,
                                       Progress &progress)
{
  if (device == nullptr || dscene == nullptr || scene == nullptr) {
    return;
  }

  const bool cutout_requested = kernel_feature_active();
  const bool glass_requested = glass_shadow_active();

  /* BEVEL: Phase 5B #2C begin */
  /* Fast path for camera-only persistent-data frames: skip redundant device rescan/upload when
   * scene geometry/shaders/objects/images and cutout settings are unchanged and the prior device
   * tables remain resident on the device. */
  {
    const int eff_block_shift_early = clamp(
        block_shift, BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT);
    const size_t byte_cap_early = inputs.has_byte_cap ? inputs.byte_cap :
                                  has_session_cap     ? session_byte_cap :
                                                        BEVEL_CUTOUT_MAX_BYTES;
    const uint64_t dev_fp_early = bevel_cutout_device_fingerprint(device->info);
    const bool cap_compatible =
        (byte_cap_early == device_cached_byte_cap_) ||
        (stats_.skipped_grids == 0 && byte_cap_early >= stats_.resident_bytes);
    const bool tables_resident =
        (!device_cached_has_cutout_grids_ ||
         (dscene->bevel_cutout_shader.device_pointer != 0 &&
          dscene->bevel_cutout_object.device_pointer != 0 &&
          dscene->bevel_cutout_grid.device_pointer != 0 &&
          dscene->bevel_cutout_states.device_pointer != 0)) &&
        (!device_cached_has_glass_shaders_ || dscene->bevel_cutout_shader.device_pointer != 0);
    if (!scene_dirty_ && device_valid_ && device_cached_features_ == kernel_features &&
        device_cached_fp_ == dev_fp_early && device_cached_block_shift_ == eff_block_shift_early &&
        device_cached_debug_mode_ == debug_mode && device_cached_verify_ == verify_bake &&
        cap_compatible && tables_resident && !progress.get_cancel() && !device->have_error())
    {
      if (device_cached_has_cutout_grids_) {
        dscene->data.kernel_features |= KERNEL_FEATURE_BEVEL_CUTOUT;
      }
      else {
        dscene->data.kernel_features &= ~KERNEL_FEATURE_BEVEL_CUTOUT;
      }
      if (device_cached_has_glass_shaders_) {
        dscene->data.kernel_features |= KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
      }
      else {
        dscene->data.kernel_features &= ~KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
      }
      /* Publish updated persistent-data cache hit telemetry (0 baked, all resident grids reused). */
      BevelCutoutD1Stats cached_stats = stats_;
      cached_stats.cached_grids += cached_stats.baked_grids;
      cached_stats.baked_grids = 0;
      cached_stats.bake_ms = 0.0;
      cached_stats.scratch_bytes = 0;
      set_device_stats(cached_stats);
      return;
    }
  }
  /* BEVEL: Phase 5B #2C end */

  if (!cutout_requested && !glass_requested) {
    device_free(device, dscene);
    if (cache.size() > 0) {
      cache.clear();
    }
    BevelCutoutD1Stats inactive_stats;
    inactive_stats.valid = false;
    inactive_stats.block_size = 1 << clamp(
                                    block_shift, BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT);
    inactive_stats.eligible_shaders = scan.eligible_shaders;
    inactive_stats.eligible_objects = scan.objects.size();
    inactive_stats.eligible_triangles = scan.eligible_triangles;
    set_device_stats(inactive_stats);
    /* BEVEL: Phase 5B #2C begin */
    device_valid_ = true;
    device_cached_features_ = kernel_features;
    device_cached_fp_ = bevel_cutout_device_fingerprint(device->info);
    device_cached_block_shift_ = clamp(
        block_shift, BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT);
    device_cached_debug_mode_ = debug_mode;
    device_cached_verify_ = verify_bake;
    device_cached_byte_cap_ = inputs.has_byte_cap ? inputs.byte_cap :
                              has_session_cap     ? session_byte_cap :
                                                    BEVEL_CUTOUT_MAX_BYTES;
    device_cached_has_cutout_grids_ = false;
    device_cached_has_glass_shaders_ = false;
    /* BEVEL: Phase 5B #2C end */
    return;
  }

  if (progress.get_cancel() || device->have_error()) {
    device_free(device, dscene);
    stats_.scratch_bytes = 0;
    return;
  }

  const double t0 = time_dt();
  const int eff_block_shift = clamp(
      block_shift, BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT);

  const size_t num_shaders = std::max(dscene->shaders.size(), size_t(1));
  const size_t num_objects = std::max(dscene->objects.size(), size_t(1));
  const size_t byte_cap = inputs.has_byte_cap ? inputs.byte_cap :
                          has_session_cap     ? session_byte_cap :
                                                BEVEL_CUTOUT_MAX_BYTES;
  const bool probe_opaque = (debug_mode == BEVEL_CUTOUT_MODE_PROBE_OPAQUE);
  const bool probe_invert = (debug_mode == BEVEL_CUTOUT_MODE_PROBE_INVERT);

  BevelCutoutD1Stats stats;
  stats.block_size = 1 << eff_block_shift;

  vector<uint4> shader_table(num_shaders, make_uint4(BEVEL_CUTOUT_GRID_NONE, 0u, 0u, 0u));
  vector<int4> object_table;
  vector<uint4> grid_table;
  vector<uint> states_table;
  size_t scratch_peak = 0;
  uint64_t total_known_unknown_diffs = 0;

  if (cutout_requested) {
    progress.set_status("Updating Cut-Out Shadows");
    cache.reset_counters();

    /* Fresh scan after shaders (SVM image handles), procedurals, geometry attributes, and images
     * have all been finalized on the device. */
    BevelCutoutScan fresh_scan = bevel_cutout_scan(scene);

    stats.eligible_shaders = fresh_scan.eligible_shaders;
    stats.eligible_objects = fresh_scan.objects.size();
    stats.eligible_triangles = fresh_scan.eligible_triangles;

    /* Assign deterministic UV slot ids: 0 = default render UV (`ATTR_STD_UV`), 1..N = sorted named
     * UV maps across all eligible shaders. */
    vector<ustring> named_uvs;
    for (const auto &kv : fresh_scan.shaders) {
      if (kv.second.reject == BEVEL_CUTOUT_SHADER_OK && !kv.second.uv_map.empty()) {
        named_uvs.push_back(kv.second.uv_map);
      }
    }
    std::sort(named_uvs.begin(), named_uvs.end(), [](const ustring &a, const ustring &b) {
      return a.string() < b.string();
    });
    named_uvs.erase(std::unique(named_uvs.begin(), named_uvs.end()), named_uvs.end());

    map<ustring, uint> uv_slot_of;
    uv_slot_of[ustring()] = 0u;
    for (size_t i = 0; i < named_uvs.size(); i++) {
      uv_slot_of[named_uvs[i]] = uint(i + 1);
    }

    /* Resolve per-object UV attribute offsets directly from `dscene->attributes_map`. */
    object_table.assign(num_objects, make_int4(BEVEL_CUTOUT_UV_NONE, 0, 0, 0));
    set<const Shader *> active_shaders;

    for (const BevelCutoutObjectEntry &entry : fresh_scan.objects) {
      if (entry.object == nullptr || entry.mesh == nullptr) {
        continue;
      }
      const int obj_id = entry.object->index;
      if (obj_id < 0 || size_t(obj_id) >= dscene->objects.size()) {
        continue;
      }

      /* `BevelCutoutScan` already selected the majority UV map (`entry.uv_map`) for this mesh.
       * Cut-out shaders on the mesh that use a different UV map fall back cleanly to stock via
       * `obj.z != int(sh.z)` in `bevel_cutout_state.h`. */
      const auto entry_slot_it = uv_slot_of.find(entry.uv_map);
      if (entry_slot_it == uv_slot_of.end()) {
        continue;
      }
      const uint uv_slot = entry_slot_it->second;

      const uint64_t attr_id = entry.uv_map.empty() ?
                                   scene->shader_manager->get_attribute_id(ATTR_STD_UV) :
                                   scene->shader_manager->get_attribute_id(entry.uv_map);
      const uint attr_map_offset = dscene->objects[obj_id].attribute_map_offset;
      int uv_offset = BEVEL_CUTOUT_UV_NONE;
      int uv_element = 0;
      if (!lookup_uv_attribute(
              dscene->attributes_map, attr_map_offset, attr_id, uv_offset, uv_element))
      {
        continue;
      }

      object_table[obj_id] = make_int4(uv_offset, uv_element, int(uv_slot), 0);
      for (Node *node : entry.mesh->get_used_shaders()) {
        const Shader *sh = static_cast<const Shader *>(node);
        const auto it = fresh_scan.shaders.find(sh);
        if (it == fresh_scan.shaders.end() || it->second.reject != BEVEL_CUTOUT_SHADER_OK) {
          continue;
        }
        if (it->second.uv_map == entry.uv_map) {
          active_shaders.insert(sh);
        }
      }
    }

    /* Group unique eligible images by `(image_texture_id, interpolation, extension, invert,
     * alpha_one, block_shift)` across shaders referenced by resolved objects. */
    vector<GridGroup> groups;
    map<GridGroupKey, size_t> group_of;

    for (const Shader *shader : scene->shaders) {
      if (shader == nullptr || size_t(shader->id) >= dscene->shaders.size() ||
          active_shaders.find(shader) == active_shaders.end())
      {
        continue;
      }
      auto scan_it = fresh_scan.shaders.find(shader);
      if (scan_it == fresh_scan.shaders.end() || scan_it->second.reject != BEVEL_CUTOUT_SHADER_OK)
      {
        continue;
      }
      BevelCutoutShaderAlpha &alpha = scan_it->second;
      const auto slot_it = uv_slot_of.find(alpha.uv_map);
      if (slot_it == uv_slot_of.end()) {
        continue;
      }

      int img_id = alpha.image_texture_id;
      if (img_id < 0 && !alpha.handle.empty()) {
        img_id = alpha.handle.kernel_id();
      }
      if (img_id < 0 || img_id == KERNEL_IMAGE_NONE ||
          size_t(img_id) >= dscene->image_textures.size())
      {
        stats.unbakeable_grids++;
        continue;
      }

      const KernelImageTexture &tex = dscene->image_textures[img_id];
      const ImageMetaData meta = alpha.handle.metadata(progress);
      const bool valid_type = (meta.type != IMAGE_DATA_NUM_TYPES && !is_nanovdb_type(meta.type));
      const bool alpha_one = (!alpha.use_color_luma && valid_type) ?
                                 bevel_cutout_alpha_is_one(uint(meta.type)) :
                                 false;

      GridGroupKey gkey;
      gkey.image_texture_id = img_id;
      gkey.interpolation = int(tex.interpolation);
      gkey.extension = int(tex.extension);
      gkey.invert = alpha.invert;
      gkey.alpha_one = alpha_one;
      gkey.use_color_luma = alpha.use_color_luma;
      gkey.block_shift = eff_block_shift;

      auto git = group_of.find(gkey);
      if (git == group_of.end()) {
        GridGroup g;
        g.image_texture_id = img_id;
        g.image_info_id = tex.image_info_id;
        int img_w = tex.width;
        int img_h = tex.height;
        if (tex.tile_descriptor_offset == KERNEL_TILE_LOAD_NONE &&
            tex.image_info_id != KERNEL_IMAGE_NONE)
        {
          int scaled_w = 0;
          int scaled_h = 0;
          if (scene->image_manager->bevel_full_image_dims(tex.image_info_id, scaled_w, scaled_h) &&
              scaled_w > 0 && scaled_h > 0)
          {
            img_w = scaled_w;
            img_h = scaled_h;
          }
        }
        g.width = img_w;
        g.height = img_h;
        g.interpolation = gkey.interpolation;
        g.extension = gkey.extension;
        g.invert = gkey.invert;
        g.alpha_one = gkey.alpha_one;
        g.use_color_luma = gkey.use_color_luma;
        g.block_shift = eff_block_shift;

        const bool is_full_image = (tex.tile_descriptor_offset == KERNEL_TILE_LOAD_NONE &&
                                    tex.image_info_id != KERNEL_IMAGE_NONE && valid_type &&
                                    img_w > 0 && img_h > 0);
        if (is_full_image) {
          const uint64_t texels = uint64_t(img_w) * uint64_t(img_h);
          const int bw = bevel_cutout_grid_dim(img_w, eff_block_shift);
          const int bh = bevel_cutout_grid_dim(img_h, eff_block_shift);
          if (texels < uint64_t(BEVEL_CUTOUT_MAX_TEXELS) && bw > 0 && bh > 0 && bw <= 0xFFFF &&
              bh <= 0xFFFF)
          {
            g.bw = bw;
            g.bh = bh;
            g.bakeable = true;
          }
        }

        if (!g.bakeable) {
          stats.unbakeable_grids++;
          LOG_INFO << "Bevel cut-out bake: image " << img_id
                   << " is tiled, unloaded, or out of grid limits; its shaders stay stock";
        }

        git = group_of.insert({gkey, groups.size()}).first;
        groups.push_back(std::move(g));
      }

      groups[git->second].shaders.push_back({shader->id, slot_it->second});
    }

    /* VRAM budget and bake scratch cap: keep previous resident tables accounted for while baking
     * scratch, and cap new resident tables (`shader` + `object` + `grid` + `states`) at `byte_cap`. */
    const size_t prev_resident = stats_.resident_bytes;
    const size_t scratch_cap = (byte_cap > prev_resident) ? (byte_cap - prev_resident) : 0;

    const size_t base_table_bytes = num_shaders * sizeof(uint4) + num_objects * sizeof(int4);
    size_t accumulated_bytes = base_table_bytes;

    const uint64_t device_fp = bevel_cutout_device_fingerprint(device->info);

    for (const GridGroup &g : groups) {
      if (!g.bakeable) {
        continue;
      }
      if (progress.get_cancel() || device->have_error()) {
        break;
      }

      const size_t est_words = std::max(size_t(bevel_cutout_grid_words(g.bw, g.bh)), size_t(1));
      const size_t est_grid_bytes = sizeof(uint4) + est_words * sizeof(uint);
      if (accumulated_bytes + est_grid_bytes > byte_cap) {
        stats.skipped_grids++;
        LOG_INFO << "Bevel cut-out bake: skipping image " << g.image_texture_id
                 << " (resident cap " << (byte_cap >> 20) << " MiB)";
        continue;
      }

      const uint64_t load_gen = scene->image_manager->bevel_load_generation(g.image_texture_id);

      bool baked_this = false;
      bool refused_memory = false;
      bool verify_dropped = false;
      uint64_t dropped_violations = 0;
      uint64_t dropped_checked = 0;

      auto run_bake = [&]() -> std::shared_ptr<BevelCutoutGridData> {
        baked_this = true;
        BevelCutoutBakeImage job;
        job.image_texture_id = g.image_texture_id;
        job.image_info_id = g.image_info_id;
        job.width = g.width;
        job.height = g.height;
        job.interpolation = g.interpolation;
        job.extension = g.extension;
        job.invert = g.invert;
        job.alpha_one = g.alpha_one;
        job.use_color_luma = g.use_color_luma;
        job.block_shift = g.block_shift;
        job.verify = verify_bake;
        job.scratch_bytes_cap = scratch_cap;
        return bake_grid_on_devices(device,
                                    job,
                                    scratch_peak,
                                    refused_memory,
                                    verify_dropped,
                                    dropped_violations,
                                    dropped_checked);
      };

      std::shared_ptr<BevelCutoutGridData> data;
      if (load_gen != 0) {
        BevelCutoutGridKey cache_key;
        cache_key.image_load_generation = load_gen;
        cache_key.width = g.width;
        cache_key.height = g.height;
        cache_key.interpolation = g.interpolation;
        cache_key.extension = g.extension;
        cache_key.invert = g.invert;
        cache_key.alpha_one = g.alpha_one;
        cache_key.use_color_luma = g.use_color_luma;
        cache_key.block_shift = g.block_shift;
        cache_key.verify = verify_bake;
        cache_key.device_fingerprint = device_fp;
        data = cache.acquire(cache_key, run_bake);
      }
      else {
        data = run_bake();
      }

      if (verify_dropped || (data && data->verify_dropped)) {
        stats.verify_dropped_grids++;
        stats.verify_violations += verify_dropped ? dropped_violations : data->violations;
        stats.verify_checked += verify_dropped ? dropped_checked : data->checked;
        continue;
      }

      if (!data || data->bw <= 0 || data->bh <= 0 || data->bw > 0xFFFF || data->bh > 0xFFFF) {
        if (refused_memory) {
          stats.skipped_grids++;
        }
        else {
          stats.unbakeable_grids++;
        }
        continue;
      }

      /* Prune low-coverage grids (< 10% known blocks, e.g. continuous soft alpha masks): without
       * enough TRANSPARENT/OPAQUE blocks, shadow-ray UV + grid lookups mostly fall through to
       * stock shader evaluation. Leave their shader slots `BEVEL_CUTOUT_GRID_NONE` for immediate
       * exit. */
      if (!probe_opaque && !probe_invert &&
          (data->known_blocks == 0 || data->known_blocks * 10 < data->total_blocks))
      {
        LOG_INFO << "Bevel cut-out bake: pruning low-coverage image " << g.image_texture_id << " ("
                 << data->known_blocks << "/" << data->total_blocks << " known blocks)";
        continue;
      }

      const size_t words_to_add = std::max(data->words.size(), size_t(1));
      const size_t actual_grid_bytes = sizeof(uint4) + words_to_add * sizeof(uint);
      if (accumulated_bytes + actual_grid_bytes > byte_cap ||
          states_table.size() + words_to_add > size_t(INT_MAX))
      {
        stats.skipped_grids++;
        continue;
      }

      const uint grid_id = uint(grid_table.size());
      const uint word_offset = uint(states_table.size());
      grid_table.push_back(make_uint4(uint(data->width),
                                      uint(data->height),
                                      bevel_cutout_pack_grid_dims(data->bw, data->bh),
                                      word_offset));
      if (data->words.empty()) {
        states_table.push_back(0xFFFFFFFFu);
      }
      else {
        states_table.insert(states_table.end(), data->words.begin(), data->words.end());
      }
      accumulated_bytes += actual_grid_bytes;

      if (baked_this) {
        stats.baked_grids++;
      }
      else {
        stats.cached_grids++;
      }
      stats.known_blocks += data->known_blocks;
      stats.total_blocks += data->total_blocks;
      stats.verify_violations += data->violations;
      stats.verify_checked += data->checked;
      total_known_unknown_diffs += data->device_known_unknown_diffs;

      const uint packed_flags = bevel_cutout_pack_shader_flags(
          g.invert, g.extension, g.alpha_one, g.interpolation, probe_opaque, probe_invert);
      for (const ShaderBinding &binding : g.shaders) {
        shader_table[binding.shader_id] = make_uint4(
            grid_id, packed_flags, binding.uv_slot_id, uint(eff_block_shift));
      }
    }

    cache.end_scene_update();
  }
  else if (cache.size() > 0) {
    cache.clear();
  }

  if (progress.get_cancel() || device->have_error()) {
    device_free(device, dscene);
    stats_.scratch_bytes = 0;
    return;
  }

  /* BEVEL: BV-GLASS-SHADOW begin */
  /* Populate glass-shadow sentinels into `shader_table` for every used transparent-shadow shader
   * that did not already receive a D1 texture cut-out grid. */
  if (glass_requested && num_shaders * sizeof(uint4) <= byte_cap) {
    for (const Shader *shader : scene->shaders) {
      if (shader == nullptr || !shader->reference_count() || size_t(shader->id) >= num_shaders) {
        continue;
      }
      if (shader_table[shader->id].x != BEVEL_CUTOUT_GRID_NONE) {
        /* D1 cut-out grid already owns this shader slot. */
        continue;
      }
      if (!shader->has_surface_shadow_transparency()) {
        continue;
      }
      /* BEVEL: BV-LT03 begin */
      /* Pure glass shaders forced transparent for BV-LT03 must NOT be intercepted by Phase 2B's
       * constant-tint glass-shadow shortcut; BV-LT03 handles them via smooth Fresnel slab
       * transmittance in `bsdf_microfacet.h` / `svm/closure.h`. */
      if (shader->bevel_forced_transparent) {
        continue;
      }
      /* BEVEL: BV-LT03 end */
      const BevelGlassShadowResult res = bevel_glass_shadow_analyze_shader(
          *shader, scene->shader_manager.get());
      if (res.eligible()) {
        shader_table[shader->id] = bevel_glass_shadow_pack(res);
        stats.glass_shadow_shaders++;
      }
    }
  }
  /* BEVEL: BV-GLASS-SHADOW end */

  stats.scratch_bytes = scratch_peak;
  stats.bake_ms = (time_dt() - t0) * 1000.0;
  stats.valid = true;

  const bool has_cutout_grids = cutout_requested &&
                                (stats.baked_grids + stats.cached_grids > 0) &&
                                !grid_table.empty();
  const bool has_glass_shaders = glass_requested && (stats.glass_shadow_shaders > 0);

  const bool all_skipped_for_vram = (stats.skipped_grids > 0 && stats.unbakeable_grids == 0 &&
                                     stats.verify_dropped_grids == 0);
  const BevelCutoutReason off_reason = all_skipped_for_vram ? BEVEL_CUTOUT_OFF_VRAM :
                                                              BEVEL_CUTOUT_OFF_NO_CUTOUTS;

  if (!has_cutout_grids && !has_glass_shaders) {
    device_free(device, dscene);
    stats.resident_bytes = 0;
    if (cutout_requested) {
      LOG_INFO << "Bevel cut-out grids: none active (skipped VRAM " << stats.skipped_grids
               << ", unbakeable " << stats.unbakeable_grids << ", verify dropped "
               << stats.verify_dropped_grids << "), " << stats.bake_ms << " ms";
    }
    set_device_stats(stats, cutout_requested ? off_reason : BEVEL_CUTOUT_ON);
    /* BEVEL: Phase 5B #2C begin */
    device_valid_ = true;
    device_cached_features_ = kernel_features;
    device_cached_fp_ = bevel_cutout_device_fingerprint(device->info);
    device_cached_block_shift_ = eff_block_shift;
    device_cached_debug_mode_ = debug_mode;
    device_cached_verify_ = verify_bake;
    device_cached_byte_cap_ = byte_cap;
    device_cached_has_cutout_grids_ = false;
    device_cached_has_glass_shaders_ = false;
    /* BEVEL: Phase 5B #2C end */
    return;
  }

  upload_if_changed(dscene->bevel_cutout_shader, shader_table);

  if (has_cutout_grids) {
    if (probe_opaque) {
      LOG_WARNING << "Bevel cut-out tables: debug probe opaque, every eligible hit opaque";
    }
    else if (probe_invert) {
      LOG_WARNING << "Bevel cut-out tables: debug probe inverted, TRANSPARENT and OPAQUE swapped";
    }
    upload_if_changed(dscene->bevel_cutout_object, object_table);
    upload_if_changed(dscene->bevel_cutout_grid, grid_table);
    upload_if_changed(dscene->bevel_cutout_states, states_table);
    dscene->data.kernel_features |= KERNEL_FEATURE_BEVEL_CUTOUT;
  }
  else {
    if (dscene->bevel_cutout_object.size() > 0) {
      dscene->bevel_cutout_object.free();
    }
    if (dscene->bevel_cutout_grid.size() > 0) {
      dscene->bevel_cutout_grid.free();
    }
    if (dscene->bevel_cutout_states.size() > 0) {
      dscene->bevel_cutout_states.free();
    }
    dscene->data.kernel_features &= ~KERNEL_FEATURE_BEVEL_CUTOUT;
    if (cutout_requested) {
      LOG_INFO << "Bevel cut-out grids: none active (skipped VRAM " << stats.skipped_grids
               << ", unbakeable " << stats.unbakeable_grids << ", verify dropped "
               << stats.verify_dropped_grids << "), " << stats.bake_ms << " ms";
    }
  }

  if (has_glass_shaders) {
    dscene->data.kernel_features |= KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
    LOG_INFO << "Bevel glass-shadow shortcut: " << stats.glass_shadow_shaders << " shader(s), "
             << dscene->bevel_cutout_shader.memory_size() << " shader table bytes";
  }
  else {
    dscene->data.kernel_features &= ~KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
  }

  stats.resident_bytes = dscene->bevel_cutout_shader.memory_size() +
                         dscene->bevel_cutout_object.memory_size() +
                         dscene->bevel_cutout_grid.memory_size() +
                         dscene->bevel_cutout_states.memory_size();

  if (has_cutout_grids) {
    const double known_pct = (stats.total_blocks > 0) ?
                                 100.0 * double(stats.known_blocks) / double(stats.total_blocks) :
                                 0.0;
    LOG_INFO << "Bevel cut-out grids: B" << stats.block_size << ", " << grid_table.size()
             << " grid(s) (baked " << stats.baked_grids << " / cached " << stats.cached_grids
             << "), known " << known_pct << " % (" << stats.known_blocks << "/"
             << stats.total_blocks << "), " << stats.resident_bytes << " resident bytes, "
             << stats.scratch_bytes << " scratch bytes, skipped " << stats.skipped_grids
             << ", unbakeable " << stats.unbakeable_grids << ", verify dropped "
             << stats.verify_dropped_grids << ", " << stats.bake_ms << " ms";
    if (verify_bake) {
      LOG_INFO << "Bevel cut-out verify: " << stats.verify_violations << " violations of "
               << stats.verify_checked << " points";
    }
    if (total_known_unknown_diffs > 0) {
      LOG_INFO << "Bevel cut-out bake devices differ: " << total_known_unknown_diffs
               << " known/unknown block(s) demoted to UNKNOWN";
    }
  }

  set_device_stats(stats, (cutout_requested && !has_cutout_grids) ? off_reason : BEVEL_CUTOUT_ON);
  /* BEVEL: Phase 5B #2C begin */
  device_valid_ = true;
  device_cached_features_ = kernel_features;
  device_cached_fp_ = bevel_cutout_device_fingerprint(device->info);
  device_cached_block_shift_ = eff_block_shift;
  device_cached_debug_mode_ = debug_mode;
  device_cached_verify_ = verify_bake;
  device_cached_byte_cap_ = byte_cap;
  device_cached_has_cutout_grids_ = has_cutout_grids;
  device_cached_has_glass_shaders_ = has_glass_shaders;
  /* BEVEL: Phase 5B #2C end */
}

CCL_NAMESPACE_END
