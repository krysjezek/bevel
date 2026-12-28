/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-EMISSIVE-PRUNE -- Host-only texture-space zero-emission mesh-light pruning and
 * LightTree luminance weighting.
 *
 * Conservative: anything not provably bounded by a multiplicative factor of a single plain-UV
 * flat-projected non-animated single-still ImageTextureNode is rejected cleanly. Pruning runs
 * during `LightManager::device_update()` after `ImageManager::device_update()` has loaded full
 * host image buffers, strictly gated on `scene->integrator->get_bevel_enabled()` and
 * `!bevel_emissive_prune_env_disabled()`. */

#pragma once

#include "scene/attribute.h"
#include "scene/image.h"

#include "util/param.h"
#include "util/string.h"
#include "util/types.h"
#include "util/types_image.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;
class ImageManager;
class Mesh;
class Scene;
class Shader;

/* Environment kill-switch (`BEVEL_DISABLE_EMISSIVE_PRUNE=1`) for debugging / bisection. */
bool bevel_emissive_prune_env_disabled();

enum BevelEmissiveReject {
  BEVEL_EMISSIVE_OK = 0,
  BEVEL_EMISSIVE_REJ_NO_GRAPH,
  BEVEL_EMISSIVE_REJ_NO_EMISSION,
  BEVEL_EMISSIVE_REJ_UNSUPPORTED_ROOT,
  BEVEL_EMISSIVE_REJ_EXTRA_EMISSION,
  BEVEL_EMISSIVE_REJ_NOT_IMAGE,
  BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP,
  BEVEL_EMISSIVE_REJ_UV_PATH,
  BEVEL_EMISSIVE_REJ_PROJECTION,
  BEVEL_EMISSIVE_REJ_IMAGE_KIND,
  BEVEL_EMISSIVE_REJ_LIGHT_PATH,
  BEVEL_EMISSIVE_REJ_OSL,
  BEVEL_EMISSIVE_REJECT_NUM,
};

const char *bevel_emissive_reject_text(BevelEmissiveReject r);

enum BevelEmissiveChannelMode {
  BEVEL_EMISSIVE_CHANNEL_RGB = 0,  /* ImageTexture.Color RGB (max across RGB, Rec.709 luma) */
  BEVEL_EMISSIVE_CHANNEL_LUMA,     /* ImageTexture.Color converted to scalar via RGBToBW / C->F */
  BEVEL_EMISSIVE_CHANNEL_ALPHA,    /* ImageTexture.Alpha */
};

struct BevelEmissiveShaderInfo {
  BevelEmissiveReject reject = BEVEL_EMISSIVE_REJ_NO_EMISSION;
  /* `ImageHandle::kernel_id()` of the driving image texture (-1 if unresolved). */
  int image_texture_id = -1;
  /* Temporary reference during analysis; callers should clear once `image_texture_id` is read. */
  ImageHandle handle;
  int interpolation = INTERPOLATION_LINEAR;
  int extension = EXTENSION_REPEAT;
  ustring uv_map; /* empty = default render UV (`ATTR_STD_UV`) */
  BevelEmissiveChannelMode channel_mode = BEVEL_EMISSIVE_CHANNEL_RGB;
  /* True when MixClosure puts EmissionNode in Closure1 (emission weight = 1 - saturate(fac)). */
  bool invert_fac = false;
  /* True for standalone EmissionNode where `svm_node_closure_emission` unconditionally sets
   * `SR_EMISSION` even when weight == (0,0,0), requiring a sentinel emitter if 0 tris survive. */
  bool needs_sentinel = false;
};

/* Conservative shader graph analysis on a finalised `shader.graph`. */
BevelEmissiveShaderInfo bevel_emissive_analyze_shader(const Shader &shader,
                                                      const ImageManager *images = nullptr);

/* Resolve a non-motion `TypeFloat2` UV attribute on `mesh` (`uv_map.empty()` -> `ATTR_STD_UV`). */
const Attribute *bevel_emissive_find_uv_attribute(const Mesh &mesh, const ustring &uv_map);

/* 16x16 texel block grid for fast conservative UV-bbox zero-emission queries & avg-luma weights. */
static constexpr int BEVEL_EMISSIVE_BLOCK_SHIFT = 4;
static constexpr int BEVEL_EMISSIVE_BLOCK_SIZE = 1 << BEVEL_EMISSIVE_BLOCK_SHIFT;

struct BevelEmissiveBlock {
  float max_val = 0.0f;
  float min_val = 0.0f;
  float avg_luma = 0.0f;
  uint8_t has_nonfinite = 0;
};

struct BevelEmissiveQueryResult {
  bool prune = false;
  float energy_scale = 1.0f;
  float max_val = 0.0f;
  float min_val = 0.0f;
};

class BevelEmissiveGrid {
 public:
  int width = 0;
  int height = 0;
  int bw = 0;
  int bh = 0;
  BevelEmissiveChannelMode channel_mode = BEVEL_EMISSIVE_CHANNEL_RGB;
  bool alpha_always_one = false;
  bool valid = false;

  BevelEmissiveBlock global_summary;
  vector<BevelEmissiveBlock> blocks;

  /* Build a 16x16 conservative block grid from a full host image view. */
  bool build(const ImageManager::BevelFullHostImageView &view, BevelEmissiveChannelMode mode);

  /* Query a triangle's UV bounding box `[u_min, u_max] x [v_min, v_max]` under the given
   * interpolation, extension, and invert_fac settings. Accounts for +-1 (Closest/Linear) or +-2
   * (Cubic/Smart) filter-support bleed and all 4 ExtensionType modes. */
  BevelEmissiveQueryResult query_uv_bbox(float u_min,
                                         float u_max,
                                         float v_min,
                                         float v_max,
                                         int interpolation,
                                         int extension,
                                         bool invert_fac) const;
};

/* Precomputed per-mesh pruning and LightTree luminance-weighting table. */
struct BevelEmissiveMeshPrune {
  /* Per-triangle active flag (1 = active emitter, 0 = pruned zero-emission triangle). */
  vector<uint8_t> tri_active;
  /* Per-triangle LightTree energy scale (conservative avg_luma for surviving triangles). */
  vector<float> tri_energy_scale;
  /* Counts for this unique mesh. */
  size_t total_emissive_tris = 0;
  size_t pruned_tris = 0;
  size_t surviving_tris = 0;
  size_t weighted_tris = 0;
  /* Mesh-local prim_id of the first surviving emissive triangle (-1 if none survive). */
  int first_surviving_tri = -1;
  /* True if any pruned triangle came from a `needs_sentinel` shader (e.g. EmissionNode). */
  bool needs_sentinel = false;
  /* True if at least one triangle on this mesh was pruned or luminance-weighted. */
  bool has_pruning_or_weighting = false;
};

/* Scene-level precomputed pruning/weighting table passed to LightDistribution and LightTree. */
struct BevelEmissivePruneData {
  /* Per-object flag (`size() == scene->objects.size()`): 1 if object's mesh has pruning/weighting.
   */
  vector<uint8_t> object_has_pruning;
  /* Per-object index into `meshes` (`-1` if none). Instanced objects share one mesh entry. */
  vector<int> object_mesh_index;
  /* Unique per-mesh records. */
  vector<BevelEmissiveMeshPrune> meshes;

  /* Aggregate counts across emissive mesh objects in `scene->objects`. */
  size_t total_emissive_tris = 0;
  size_t pruned_tris = 0;
  size_t weighted_tris = 0;
  size_t eligible_shaders = 0;

  bool empty() const
  {
    return meshes.empty();
  }

  const BevelEmissiveMeshPrune *for_object(const int object_id) const
  {
    if (object_id < 0 || size_t(object_id) >= object_mesh_index.size()) {
      return nullptr;
    }
    const int idx = object_mesh_index[object_id];
    return (idx >= 0 && size_t(idx) < meshes.size()) ? &meshes[idx] : nullptr;
  }
};

/* Build scene-wide pruning & LightTree luminance-weighting data once per
 * `LightManager::device_update()` after `ImageManager::device_update()`. */
void bevel_emissive_build_prune_data(const Scene *scene,
                                     const DeviceScene *dscene,
                                     BevelEmissivePruneData &out);

CCL_NAMESPACE_END
