/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstddef>
#include <cstdint>

#include "scene/shader.h"
#include "subd/bevel_split_parallel.h"
#include "util/map.h"
#include "util/types.h"
#include "util/types_float3.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Camera;
class Geometry;
class Mesh;
class Scene;
class Shader;
struct SubdParams;

/* Maximum number of logarithmic distance LOD buckets for instanced displaced meshes. */
static constexpr int BEVEL_DISP_MAX_LOD_BUCKETS = 4;

/* Instance bounding sphere/diagonal info in world space for LOD & behind-camera culling. */
struct BevelDispInstanceBounds {
  float3 world_center = zero_float3();
  float world_bbox_diag = 1.0f;
};

/* Lightweight camera pose used for union-of-cameras frustum and LOD distance evaluation. */
struct BevelDispCameraPose {
  float3 origin = zero_float3();
  float3 forward = make_float3(0.0f, 0.0f, 1.0f);
  /* Approximate angular size of one pixel in radians (e.g. 2 * tan(fov/2) / max_res). */
  float pixel_angular_size = 0.001f;
};

/* Result of logarithmic distance bucketing across all instances and union cameras. */
struct BevelDispLodBucket {
  int bucket_index = 0;          /* Clamped to [0 .. BEVEL_DISP_MAX_LOD_BUCKETS - 1]. */
  float effective_distance = 0.0f; /* Floored at 0.25f * world_bbox_diag. */
  float dicing_rate_scale = 1.0f;  /* >= 1.0f coarsening multiplier. */
  int max_level_offset = 0;        /* Levels subtracted from max_subdivisions for far buckets. */
  bool all_behind_camera = false;  /* True only if EVERY instance is behind EVERY camera. */
};

/* Inputs for bounded VRAM displacement cap estimation. */
struct BevelDispBudgetInput {
  size_t num_base_faces = 0;
  float avg_edge_length = 1.0f;
  float dicing_rate = 1.0f;
  int max_level = 10;
  /* Realistic GPU memory footprint per displaced triangle (~17 B mesh buffers + BVH/attributes). */
  size_t bytes_per_displaced_tri = 64;
  /* Realistic front-hemisphere & frustum-clipped visibility factor in (0, 1].
   * Object-space dicing (and direct unit tests) default to 1.0f; perspective pixel-space dicing
   * accounts for front-hemisphere and frustum clipping (~0.35-0.45f on-screen, lower offscreen). */
  float visibility_factor = 1.0f;
  /* Optional effective screen-projected bounding-box coverage in pixels^2 (0 = unused).
   * When > 0 for pixel-space dicing, caps the realistic triangle estimate so closed or partially
   * offscreen meshes do not assume every face covers the near plane at max dicing rate. */
  float screen_projected_area_px2 = 0.0f;
};

/* Result of VRAM budget enforcement. */
struct BevelDispBudgetResult {
  float adjusted_dicing_rate = 1.0f;
  int adjusted_max_level = 10;
  size_t estimated_triangles = 0;
  size_t estimated_bytes = 0;
  bool was_clamped = false;
};

/* Result of scene-wide proportional VRAM budget enforcement across all displaced meshes.
 * Uses ONE uniform global dicing scale factor (`global_dicing_scale >= 1.0f`) whenever the sum
 * of realistic estimates exceeds `vram_budget_bytes`, guaranteeing near/far LOD monotonicity. */
struct BevelDispSceneBudgetResult {
  float global_dicing_scale = 1.0f;
  size_t total_estimated_triangles = 0;
  size_t total_estimated_bytes = 0;
  bool was_clamped = false;
  vector<BevelDispBudgetResult> per_mesh;
};

/* Prepared per-mesh subdivision parameters produced by the scene-wide VRAM budget pre-pass. */
struct BevelDispPreparedMeshSubd {
  float dicing_rate = 1.0f;
  int max_level = 10;
  bool use_camera = true;
  BevelDispSplitConfig split_cfg;
};

/* BV-DISP: One-Switch, Shot-Frozen, Crack-Free Displacement.
 *
 * Returns true if `shader` should drive true adaptive displacement under Bevel 1.0.
 * Preserves legacy `.blend` safety: materials with `displacement_method == DISPLACE_BUMP`
 * are NEVER promoted when `bevel_disp_linked == false`. */
bool bevel_disp_shader_wants_true_disp(const Shader *shader, bool bevel_enabled);

/* Returns the effective DisplacementMethod for `shader` under Bevel vs Stock mode.
 * When `bevel_enabled` is false, always returns `shader->get_displacement_method()`.
 * When `bevel_enabled` is true and `bevel_disp_shader_wants_true_disp(shader, true)` is true,
 * returns `shader->get_bevel_disp_residual_bump() ? DISPLACE_BOTH : DISPLACE_TRUE`. */
DisplacementMethod bevel_disp_effective_method(const Shader *shader, bool bevel_enabled);

/* Returns true if `shader` should perform true vertex displacement during GeometryManager
 * evaluation (stock `DISPLACE_TRUE`/`DISPLACE_BOTH` OR Bevel-promoted linked displacement). */
bool bevel_disp_shader_has_true_displacement(const Shader *shader, bool bevel_enabled);

/* Returns true if any shader used by `geom` has effective true displacement under `bevel_enabled`. */
bool bevel_disp_geometry_has_true_displacement(const Geometry *geom, bool bevel_enabled);

/* Thread-safe tracking of whether a `Shader` currently has Bevel one-switch true displacement
 * active (updated in `Shader::tag_update` and `ShaderManager::device_update_pre` so zero-arg
 * `Geometry::has_true_displacement()` stays 100% identical to Stock Cycles in STOCK mode). */
void bevel_disp_set_shader_active(const Shader *shader, bool active);
bool bevel_disp_is_shader_active(const Shader *shader);

/* Returns true if any shader referenced by `mesh` requests Bevel one-switch displacement. */
bool bevel_disp_mesh_wants_auto_subd(const Mesh *mesh, bool bevel_enabled);

/* Configure Bevel adaptive subdivision & shot-frozen dicing parameters on `mesh`.
 * Must be called after `mesh` has its `used_shaders` populated. */
void bevel_disp_sync_mesh(Mesh *mesh, const Scene *scene);

/* Select logarithmic distance-bucketed LOD (`K <= 4` buckets) across all instances of a mesh
 * against a union of camera poses:
 *  - Ignores behind-camera instances unless ALL instances are behind ALL cameras.
 *  - Floors distance at `0.25f * world_bbox_diag` so near-camera geometry never explodes.
 *  - Maps distance into `K <= 4` logarithmic buckets (`dicing_rate_scale = 2^bucket`). */
BevelDispLodBucket bevel_disp_select_lod_bucket(
    const vector<BevelDispInstanceBounds> &instances,
    const vector<BevelDispCameraPose> &cameras,
    int max_buckets = BEVEL_DISP_MAX_LOD_BUCKETS);

/* Deterministic 64-bit shot-freeze cache hash.
 * When `shot_frozen == true`, the hash is strictly invariant to camera orbit/pose changes so
 * multi-frame animations reuse identical tessellation parameters with zero geometry shimmer. */
uint64_t bevel_disp_shot_freeze_hash(size_t num_base_verts,
                                     size_t num_base_faces,
                                     const float3 &bbox_min,
                                     const float3 &bbox_max,
                                     float base_dicing_rate,
                                     int max_subdivisions,
                                     float world_scale,
                                     bool shot_frozen,
                                     const BevelDispCameraPose *unfrozen_camera = nullptr);

/* Enforce bounded VRAM budget (`bevel_disp_vram_budget_mb`) by proportionally coarsening
 * `dicing_rate` and clamping `max_level` whenever estimated displaced geometry exceeds budget. */
BevelDispBudgetResult bevel_disp_enforce_vram_budget(const BevelDispBudgetInput &input,
                                                     size_t vram_budget_bytes);

/* Enforce bounded VRAM budget across all displaced meshes in a scene using ONE uniform global
 * dicing scale factor `s >= 1.0f`. Only coarsens when the sum of realistic estimates exceeds
 * `vram_budget_bytes`, guaranteeing a near hero mesh never gets a coarser dicing_rate than a far
 * mesh with the same base material dicing_rate. */
BevelDispSceneBudgetResult bevel_disp_enforce_scene_vram_budget(
    const vector<BevelDispBudgetInput> &inputs,
    size_t vram_budget_bytes);

/* Compute crack-free weld-averaged vertex normals across split UV/seam vertices sharing identical
 * pre-displacement positions (within `weld_eps`). Optionally outputs per-vertex weld group IDs
 * and whether any weld group contains > 1 vertex. */
bool bevel_disp_compute_weld_normals(const packed_float3 *positions,
                                     size_t num_verts,
                                     const int *triangles,
                                     size_t num_triangles,
                                     vector<float3> &out_weld_normals,
                                     vector<int> *out_weld_groups = nullptr,
                                     float weld_eps = 1e-5f);

/* Average displacement offsets across split vertices sharing the same weld group so hard UV
 * seams and split edges displace cohesively with zero geometric cracking. */
void bevel_disp_weld_offsets(const vector<int> &weld_groups,
                             const vector<bool> &vert_displaced,
                             vector<float3> &io_offsets);

/* Configure `SubdParams` and `BevelDispSplitConfig` for `mesh` during
 * `GeometryManager::device_update()` when `bevel_enabled` is true. Applies shot-frozen
 * union-of-cameras dicing, logarithmic distance-bucketed LOD, distance floor, and VRAM cap. */
void bevel_disp_prepare_subd_params(Mesh *mesh,
                                    const Scene *scene,
                                    const Camera *dicing_camera,
                                    size_t mesh_vram_budget_bytes,
                                    SubdParams &io_params,
                                    BevelDispSplitConfig &out_split_cfg);

/* Scene-wide pre-pass that computes realistic frustum/screen-area estimates for every modified
 * displaced mesh in `scene` and enforces `scene_vram_budget_bytes` proportionally with ONE
 * uniform global dicing scale factor before parallel tessellation begins. */
void bevel_disp_prepare_scene_subd_params(
    Scene *scene,
    const Camera *dicing_camera,
    size_t scene_vram_budget_bytes,
    unordered_map<const Mesh *, BevelDispPreparedMeshSubd> &out_prepared);

/* Thread-safe scoped registration of per-mesh `BevelDispSplitConfig` between
 * `GeometryManager::device_update()` and `Mesh::tessellate()` (avoids touching `SubdParams`). */
void bevel_disp_register_mesh_split_config(const Mesh *mesh, const BevelDispSplitConfig &cfg);
bool bevel_disp_get_mesh_split_config(const Mesh *mesh, BevelDispSplitConfig &out_cfg);
void bevel_disp_unregister_mesh_split_config(const Mesh *mesh);

/* Clear shot-freeze cache entries (used by unit tests and full scene resets). */
void bevel_disp_clear_shot_freeze_cache();

CCL_NAMESPACE_END
