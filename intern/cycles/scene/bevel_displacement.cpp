/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/bevel_displacement.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "subd/dice.h"

#include "util/boundbox.h"
#include "util/log.h"
#include "util/map.h"
#include "util/math_base.h"
#include "util/math_float3.h"
#include "util/projection.h"
#include "util/set.h"
#include "util/tbb.h"
#include "util/thread.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

struct BevelDispWeldKey {
  int64_t x;
  int64_t y;
  int64_t z;

  bool operator==(const BevelDispWeldKey &other) const
  {
    return x == other.x && y == other.y && z == other.z;
  }

  bool operator<(const BevelDispWeldKey &other) const
  {
    if (x != other.x) {
      return x < other.x;
    }
    if (y != other.y) {
      return y < other.y;
    }
    return z < other.z;
  }
};

constexpr size_t kParallelWeldThreshold = 4096;

struct BevelDispWeldKeyHash {
  size_t operator()(const BevelDispWeldKey &k) const
  {
    uint64_t h = static_cast<uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL + (h << 6) +
         (h >> 2);
    h ^= static_cast<uint64_t>(k.z) * 0x94D049BB133111EBULL + 0x9E3779B97F4A7C15ULL + (h << 6) +
         (h >> 2);
    return static_cast<size_t>(h);
  }
};

struct BevelDispShotFreezeEntry {
  float object_space_dicing_rate = 1.0f;
  int max_level = 10;
};

constexpr size_t kMaxShotFreezeEntries = 4096;

thread_mutex g_bevel_disp_cache_mutex;
unordered_map<uint64_t, BevelDispShotFreezeEntry> g_bevel_disp_shot_freeze_cache;

thread_mutex g_bevel_disp_split_cfg_mutex;
unordered_map<const Mesh *, BevelDispSplitConfig> g_bevel_disp_split_cfgs;

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v)
{
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

inline uint64_t fnv1a_mix_quantized_float(uint64_t h, const float v, const float scale)
{
  const float safe_v = std::isfinite(v) ? v : 0.0f;
  const int64_t q = static_cast<int64_t>(std::llround(static_cast<double>(safe_v) * scale));
  return fnv1a_mix_u64(h, static_cast<uint64_t>(q));
}

inline uint64_t fnv1a_mix_string(uint64_t h, const char *str)
{
  if (str == nullptr) {
    return fnv1a_mix_u64(h, 0ULL);
  }
  for (const unsigned char *p = reinterpret_cast<const unsigned char *>(str); *p != '\0'; ++p) {
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(*p));
  }
  return fnv1a_mix_u64(h, 0xFFULL);
}

inline uint64_t splitmix64_finalize(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x;
}

inline float transform_max_axis_scale(const Transform &tfm)
{
  const float sx = len(make_float3(tfm.x.x, tfm.y.x, tfm.z.x));
  const float sy = len(make_float3(tfm.x.y, tfm.y.y, tfm.z.y));
  const float sz = len(make_float3(tfm.x.z, tfm.y.z, tfm.z.z));
  return max(max(sx, sy), max(sz, 1e-4f));
}

inline BevelDispCameraPose camera_pose_from_transform(const Transform &cameratoworld,
                                                      const float pixel_angular_size)
{
  BevelDispCameraPose pose;
  pose.origin = transform_point(&cameratoworld, zero_float3());
  /* Cycles camera space looks along +Z. */
  pose.forward = safe_normalize(transform_direction(&cameratoworld, make_float3(0.0f, 0.0f, 1.0f)));
  pose.pixel_angular_size = max(pixel_angular_size, 1e-6f);
  return pose;
}

inline float compute_camera_pixel_angular_size(const Camera *cam)
{
  if (cam == nullptr) {
    return 0.001f;
  }
  const int max_dim = max(max(cam->get_full_width(), cam->get_full_height()), 1);
  if (cam->get_camera_type() == CAMERA_ORTHOGRAPHIC) {
    const float span_x = fabsf(cam->viewplane.right - cam->viewplane.left);
    const float span_y = fabsf(cam->viewplane.top - cam->viewplane.bottom);
    const float span = max(max(span_x, span_y), 1e-3f);
    return span / static_cast<float>(max_dim);
  }
  const float fov = clamp(cam->get_fov(), 0.01f, M_PI_F * 0.99f);
  return (2.0f * tanf(0.5f * fov)) / static_cast<float>(max_dim);
}

/* Estimate realistic post-subd triangles for a single mesh at a global scale factor `scale >= 1.0`.
 * Monotonically non-increasing in `scale` and strictly respects both `visibility_factor` and
 * optional `screen_projected_area_px2` so near hero meshes are never starved by worst-case
 * all-faces-at-near-plane estimates. */
double estimate_mesh_tris_at_scale(const BevelDispBudgetInput &input,
                                   const double scale,
                                   float &out_adj_rate,
                                   int &out_adj_level)
{
  const int base_level = clamp(input.max_level, 1, 12);
  const float safe_rate = max(input.dicing_rate, 1e-6f);
  const float safe_edge = max(input.avg_edge_length, 1e-6f);
  const double safe_scale = max(scale, 1.0);

  out_adj_rate = static_cast<float>(static_cast<double>(safe_rate) * safe_scale);
  const int level_drop = (safe_scale > 1.0) ?
                             max(0, static_cast<int>(std::floor(std::log2(safe_scale)))) :
                             0;
  out_adj_level = clamp(base_level - level_drop, 1, 12);

  if (input.num_base_faces == 0) {
    return 0.0;
  }

  const double min_tris = static_cast<double>(input.num_base_faces) * 2.0;
  const double max_segs = static_cast<double>(1 << out_adj_level);
  const double segs = std::clamp(
      static_cast<double>(safe_edge) / max(static_cast<double>(out_adj_rate), 1e-6),
      1.0,
      max_segs);
  const double vis = std::clamp(static_cast<double>(input.visibility_factor), 0.05, 1.0);
  double est_tris = max(
      min_tris,
      static_cast<double>(input.num_base_faces) * 2.0 * segs * segs * vis);

  if (input.screen_projected_area_px2 > 0.0f) {
    /* 3D front-hemisphere + oblique/back-depth diced area scales proportionally to projected
     * screen bounding-box area (~4x projected area = ~8 tris per `rate^2` pixel^2). */
    const double rate_d = max(static_cast<double>(out_adj_rate), 1e-6);
    const double screen_tris = max(
        min_tris,
        (8.0 * static_cast<double>(input.screen_projected_area_px2)) / (rate_d * rate_d));
    est_tris = min(est_tris, screen_tris);
  }

  return est_tris;
}

/* Estimate front-hemisphere visibility factor (~0.35-0.45 on-screen, damped when clipped or
 * offscreen) and effective screen-projected bounding-box area (in pixels^2) across all world-space
 * bounding boxes referencing a mesh. */
void estimate_mesh_screen_visibility(const vector<BoundBox> &world_bboxes,
                                     const Camera *dicing_camera,
                                     const float pixel_angular_size,
                                     float &out_visibility_factor,
                                     float &out_screen_area_px2)
{
  constexpr float kFrontHemisphereFactor = 0.40f;
  out_visibility_factor = kFrontHemisphereFactor;
  out_screen_area_px2 = 0.0f;

  if (dicing_camera == nullptr || world_bboxes.empty()) {
    return;
  }

  const float full_w = max(static_cast<float>(dicing_camera->get_full_width()), 1.0f);
  const float full_h = max(static_cast<float>(dicing_camera->get_full_height()), 1.0f);
  const float screen_pixels = full_w * full_h;
  const float offscreen_scale = max(dicing_camera->get_offscreen_dicing_scale(), 1.0f);
  const float offscreen_weight = min(1.0f / (offscreen_scale * offscreen_scale), 0.25f);

  const CameraType cam_type = dicing_camera->get_camera_type();
  const ProjectionTransform &wt = dicing_camera->worldtoraster;
  const bool has_valid_raster_proj =
      (cam_type == CAMERA_PERSPECTIVE || cam_type == CAMERA_ORTHOGRAPHIC) &&
      (fabsf(wt.x.w) > 1e-4f || fabsf(wt.y.w) > 1e-4f || fabsf(wt.w.z) > 1e-4f);

  float best_vis = 0.0f;
  float best_area = 0.0f;

  static constexpr int kBoxEdges[12][2] = {
      {0, 1}, {2, 3}, {4, 5}, {6, 7},
      {0, 2}, {1, 3}, {4, 6}, {5, 7},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };

  for (const BoundBox &bb : world_bboxes) {
    if (!bb.valid()) {
      continue;
    }

    if (has_valid_raster_proj) {
      float3 corners_w[8];
      float3 corners_c[8];
      for (int i = 0; i < 8; ++i) {
        corners_w[i] = make_float3((i & 1) ? bb.max.x : bb.min.x,
                                   (i & 2) ? bb.max.y : bb.min.y,
                                   (i & 4) ? bb.max.z : bb.min.z);
        corners_c[i] = transform_point(&dicing_camera->worldtocamera, corners_w[i]);
      }

      const float z_near = (cam_type == CAMERA_PERSPECTIVE) ?
                               max(dicing_camera->get_nearclip(), 1e-3f) :
                               -std::numeric_limits<float>::max();

      float min_x = std::numeric_limits<float>::max();
      float min_y = std::numeric_limits<float>::max();
      float max_x = -std::numeric_limits<float>::max();
      float max_y = -std::numeric_limits<float>::max();
      int num_proj = 0;

      auto accum_proj = [&](const float3 &pw) {
        const float3 pr = transform_perspective(&wt, pw);
        if (std::isfinite(pr.x) && std::isfinite(pr.y)) {
          min_x = min(min_x, pr.x);
          min_y = min(min_y, pr.y);
          max_x = max(max_x, pr.x);
          max_y = max(max_y, pr.y);
          ++num_proj;
        }
      };

      for (int i = 0; i < 8; ++i) {
        if (corners_c[i].z >= z_near) {
          accum_proj(corners_w[i]);
        }
      }
      if (cam_type == CAMERA_PERSPECTIVE) {
        for (int e = 0; e < 12; ++e) {
          const int a = kBoxEdges[e][0];
          const int b = kBoxEdges[e][1];
          const bool in_a = corners_c[a].z >= z_near;
          const bool in_b = corners_c[b].z >= z_near;
          if (in_a != in_b) {
            const float denom = corners_c[b].z - corners_c[a].z;
            if (fabsf(denom) > 1e-7f) {
              const float t = clamp((z_near - corners_c[a].z) / denom, 0.0f, 1.0f);
              accum_proj(corners_w[a] + (corners_w[b] - corners_w[a]) * t);
            }
          }
        }
      }

      if (num_proj == 0) {
        /* Entire instance is behind the camera near plane. */
        best_vis = max(best_vis, clamp(kFrontHemisphereFactor * offscreen_weight, 0.05f, 0.15f));
        continue;
      }

      const float clip_w = max(0.0f, min(max_x, full_w) - max(min_x, 0.0f));
      const float clip_h = max(0.0f, min(max_y, full_h) - max(min_y, 0.0f));
      const float onscreen_area = clip_w * clip_h;

      const float raw_w = min(max(max_x - min_x, 0.0f), 2.0f * full_w);
      const float raw_h = min(max(max_y - min_y, 0.0f), 2.0f * full_h);
      const float total_proj_area = min(raw_w * raw_h, 4.0f * screen_pixels);

      float frustum_factor = offscreen_weight;
      float inst_area = total_proj_area * offscreen_weight;
      if (onscreen_area > 0.0f) {
        const float onscreen_frac = clamp(
            onscreen_area / max(total_proj_area, 1.0f), 0.0f, 1.0f);
        frustum_factor = onscreen_frac + (1.0f - onscreen_frac) * offscreen_weight;
        inst_area = onscreen_area + max(total_proj_area - onscreen_area, 0.0f) * offscreen_weight;
      }

      const float inst_vis = clamp(kFrontHemisphereFactor * frustum_factor, 0.05f, 0.50f);
      best_vis = max(best_vis, inst_vis);
      best_area = max(best_area, inst_area);
    }
    else {
      /* Panoramic or synthetic camera fallback: solid-angle sphere projection. */
      const float diag = max(len(bb.max - bb.min), 1e-4f);
      const float radius = 0.5f * diag;
      const float3 cam_origin = transform_point(&dicing_camera->cameratoworld, zero_float3());
      const float dist = max(len(bb.center() - cam_origin), 0.25f * diag);
      const float radius_px = (cam_type == CAMERA_ORTHOGRAPHIC) ?
                                  (radius / max(pixel_angular_size, 1e-6f)) :
                                  ((radius / dist) / max(pixel_angular_size, 1e-6f));
      const float inst_area = min(M_PI_F * radius_px * radius_px, screen_pixels);
      best_vis = max(best_vis, kFrontHemisphereFactor);
      best_area = max(best_area, inst_area);
    }
  }

  out_visibility_factor = (best_vis > 0.0f) ? best_vis : kFrontHemisphereFactor;
  out_screen_area_px2 = best_area;
}

struct BevelDispUnclampedMeshPlan {
  Mesh *mesh = nullptr;
  float effective_dicing_rate = 1.0f;
  int effective_max_level = 10;
  bool use_object_space_dicing = false;
  bool shot_freeze = false;
  BevelDispBudgetInput budget_input;
};

BevelDispUnclampedMeshPlan build_unclamped_mesh_plan(Mesh *mesh,
                                                     const Scene *scene,
                                                     const Camera *dicing_camera,
                                                     const float initial_dicing_rate,
                                                     const int initial_max_level,
                                                     const bool initial_use_camera)
{
  BevelDispUnclampedMeshPlan plan;
  plan.mesh = mesh;
  plan.shot_freeze = scene->integrator->get_bevel_disp_shot_freeze();

  const size_t num_base_faces = mesh->get_num_subd_faces();
  const size_t num_base_verts = mesh->get_num_subd_base_verts();

  /* Compute base mesh object-space bounding box and average edge length from subd positions. */
  BoundBox local_bounds = BoundBox::empty;
  const Attribute *subd_attr_P = mesh->subd_attributes.find(ATTR_STD_POSITION);
  const packed_float3 *verts = (subd_attr_P != nullptr) ? subd_attr_P->data<packed_float3>() :
                                                          mesh->get_position();
  if (verts != nullptr && num_base_verts > 0) {
    for (size_t v = 0; v < num_base_verts; ++v) {
      local_bounds.grow(float3(verts[v]));
    }
  }
  if (!local_bounds.valid()) {
    local_bounds.min = make_float3(-0.5f, -0.5f, -0.5f);
    local_bounds.max = make_float3(0.5f, 0.5f, 0.5f);
  }
  const float local_diag = max(len(local_bounds.max - local_bounds.min), 1e-4f);

  /* Estimate average base face edge length in object space. */
  float avg_local_edge = local_diag /
                         max(std::sqrt(static_cast<float>(max<size_t>(num_base_faces, 1))), 1.0f);
  if (verts != nullptr && num_base_faces > 0 && !mesh->get_subd_face_corners().empty()) {
    const int *corners = mesh->get_subd_face_corners().data();
    const size_t sample_faces = min<size_t>(num_base_faces, 256);
    const size_t stride = max<size_t>(1, num_base_faces / sample_faces);
    double edge_sum = 0.0;
    size_t edge_cnt = 0;
    for (size_t f = 0; f < num_base_faces; f += stride) {
      const Mesh::SubdFace face = mesh->get_subd_face(f);
      if (face.num_corners < 2) {
        continue;
      }
      for (int c = 0; c < face.num_corners; ++c) {
        const int v0 = corners[face.start_corner + c];
        const int v1 = corners[face.start_corner + ((c + 1) % face.num_corners)];
        if (v0 >= 0 && v1 >= 0 && static_cast<size_t>(v0) < num_base_verts &&
            static_cast<size_t>(v1) < num_base_verts)
        {
          edge_sum += static_cast<double>(len(float3(verts[v1]) - float3(verts[v0])));
          ++edge_cnt;
        }
      }
    }
    if (edge_cnt > 0 && edge_sum > 1e-8) {
      avg_local_edge = static_cast<float>(edge_sum / static_cast<double>(edge_cnt));
    }
  }

  /* Gather all scene instances referencing `mesh` for LOD distance bucketing & frustum bounds. */
  vector<BevelDispInstanceBounds> instances;
  vector<BoundBox> world_bboxes;
  float max_world_scale = 1.0f;
  for (const Object *ob : scene->objects) {
    if (ob == nullptr || ob->get_geometry() != mesh) {
      continue;
    }
    const Transform &tfm = ob->get_tfm();
    const BoundBox world_bb = local_bounds.transformed(&tfm);
    BevelDispInstanceBounds ib;
    ib.world_center = world_bb.center();
    ib.world_bbox_diag = max(len(world_bb.max - world_bb.min), 1e-4f);
    instances.push_back(ib);
    world_bboxes.push_back(world_bb);
    max_world_scale = max(max_world_scale, transform_max_axis_scale(tfm));
  }
  if (instances.empty()) {
    const Transform tfm = mesh->get_subd_objecttoworld();
    const BoundBox world_bb = local_bounds.transformed(&tfm);
    BevelDispInstanceBounds ib;
    ib.world_center = world_bb.center();
    ib.world_bbox_diag = max(len(world_bb.max - world_bb.min), 1e-4f);
    instances.push_back(ib);
    world_bboxes.push_back(world_bb);
    max_world_scale = transform_max_axis_scale(tfm);
  }

  /* Gather union-of-cameras poses (center + motion steps if present). */
  vector<BevelDispCameraPose> cameras;
  const float pixel_angular_size = compute_camera_pixel_angular_size(dicing_camera);
  if (dicing_camera != nullptr) {
    cameras.push_back(camera_pose_from_transform(dicing_camera->cameratoworld, pixel_angular_size));
    const array<Transform> &cam_motion = dicing_camera->get_motion();
    for (size_t m = 0; m < cam_motion.size(); ++m) {
      cameras.push_back(camera_pose_from_transform(cam_motion[m], pixel_angular_size));
    }
  }

  const BevelDispLodBucket lod = bevel_disp_select_lod_bucket(
      instances, cameras, BEVEL_DISP_MAX_LOD_BUCKETS);

  const int base_max_level = clamp(initial_max_level, 1, 12);
  const float base_dicing_rate = max(initial_dicing_rate, 0.1f);
  int effective_max_level = clamp(base_max_level - lod.max_level_offset, 1, 12);
  float effective_dicing_rate = base_dicing_rate * lod.dicing_rate_scale;
  bool use_object_space_dicing = !initial_use_camera;

  /* When shot-freeze is enabled on a pixel-space dicing mesh, convert to deterministic
   * object-space edge length cached by geometry/material fingerprint so orbiting cameras produce
   * zero shimmer and bit-identical displaced topology across animation frames. */
  if (plan.shot_freeze && dicing_camera != nullptr &&
      mesh->get_subd_adaptive_space() == Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL)
  {
    uint64_t freeze_key = bevel_disp_shot_freeze_hash(num_base_verts,
                                                      num_base_faces,
                                                      local_bounds.min,
                                                      local_bounds.max,
                                                      base_dicing_rate,
                                                      base_max_level,
                                                      max_world_scale,
                                                      true,
                                                      nullptr);
    /* Mix shot-invariant scene, mesh identity, topology, and camera resolution/type fingerprints
     * so different meshes or .blend scenes never collide across renders while staying strictly
     * invariant to camera orbit/pose changes. */
    freeze_key = fnv1a_mix_quantized_float(freeze_key, avg_local_edge, 1000.0f);
    freeze_key = fnv1a_mix_string(freeze_key, mesh->name.c_str());
    freeze_key = fnv1a_mix_string(freeze_key, scene->name.c_str());
    freeze_key = fnv1a_mix_u64(freeze_key, static_cast<uint64_t>(dicing_camera->get_full_width()));
    freeze_key = fnv1a_mix_u64(freeze_key,
                               static_cast<uint64_t>(dicing_camera->get_full_height()));
    freeze_key = fnv1a_mix_u64(freeze_key,
                               static_cast<uint64_t>(dicing_camera->get_camera_type()));
    if (verts != nullptr && num_base_verts > 0) {
      const size_t sample_count = min<size_t>(num_base_verts, 8);
      for (size_t s = 0; s < sample_count; ++s) {
        const size_t idx = (sample_count == 1) ?
                               0 :
                               (s * (num_base_verts - 1)) / (sample_count - 1);
        const float3 pv = float3(verts[idx]);
        freeze_key = fnv1a_mix_quantized_float(freeze_key, pv.x, 1000.0f);
        freeze_key = fnv1a_mix_quantized_float(freeze_key, pv.y, 1000.0f);
        freeze_key = fnv1a_mix_quantized_float(freeze_key, pv.z, 1000.0f);
      }
    }
    freeze_key = splitmix64_finalize(freeze_key);

    bool cache_hit = false;
    BevelDispShotFreezeEntry entry;
    {
      const thread_scoped_lock lock(g_bevel_disp_cache_mutex);
      const auto it = g_bevel_disp_shot_freeze_cache.find(freeze_key);
      if (it != g_bevel_disp_shot_freeze_cache.end()) {
        entry = it->second;
        cache_hit = true;
      }
    }

    if (!cache_hit) {
      const float world_pixel_size =
          (dicing_camera->get_camera_type() == CAMERA_ORTHOGRAPHIC) ?
              pixel_angular_size :
              (lod.effective_distance * pixel_angular_size);
      const float target_world_edge = max(world_pixel_size * effective_dicing_rate, 1e-5f);
      entry.object_space_dicing_rate = max(target_world_edge / max(max_world_scale, 1e-4f), 1e-5f);
      entry.max_level = effective_max_level;

      const thread_scoped_lock lock(g_bevel_disp_cache_mutex);
      if (g_bevel_disp_shot_freeze_cache.size() >= kMaxShotFreezeEntries) {
        g_bevel_disp_shot_freeze_cache.clear();
      }
      g_bevel_disp_shot_freeze_cache.emplace(freeze_key, entry);
    }

    effective_dicing_rate = entry.object_space_dicing_rate;
    effective_max_level = entry.max_level;
    use_object_space_dicing = true;
  }

  plan.effective_dicing_rate = max(effective_dicing_rate, 1e-5f);
  plan.effective_max_level = clamp(effective_max_level, 1, 12);
  plan.use_object_space_dicing = use_object_space_dicing;

  plan.budget_input.num_base_faces = num_base_faces;
  plan.budget_input.max_level = plan.effective_max_level;
  plan.budget_input.dicing_rate = plan.effective_dicing_rate;
  plan.budget_input.bytes_per_displaced_tri = 64;

  if (use_object_space_dicing) {
    plan.budget_input.avg_edge_length = avg_local_edge;
    plan.budget_input.visibility_factor = 1.0f;
    plan.budget_input.screen_projected_area_px2 = 0.0f;
  }
  else {
    /* Convert object-space edge to approximate screen pixels at `lod.effective_distance`, and
     * estimate realistic front-hemisphere / frustum visibility & screen-projected bbox area. */
    const float world_edge = avg_local_edge * max_world_scale;
    const float world_pixel =
        (dicing_camera != nullptr && dicing_camera->get_camera_type() == CAMERA_ORTHOGRAPHIC) ?
            max(pixel_angular_size, 1e-5f) :
            max(lod.effective_distance * pixel_angular_size, 1e-5f);
    plan.budget_input.avg_edge_length = world_edge / world_pixel;

    float vis_factor = 0.40f;
    float screen_area_px2 = 0.0f;
    estimate_mesh_screen_visibility(
        world_bboxes, dicing_camera, pixel_angular_size, vis_factor, screen_area_px2);
    plan.budget_input.visibility_factor = vis_factor;
    plan.budget_input.screen_projected_area_px2 = screen_area_px2;
  }

  return plan;
}

}  // namespace

bool bevel_disp_shader_wants_true_disp(const Shader *shader, const bool bevel_enabled)
{
  if (!bevel_enabled || shader == nullptr || !shader->has_displacement) {
    return false;
  }
  const bool method_is_true = (shader->get_displacement_method() != DISPLACE_BUMP);
  if (method_is_true) {
    return shader->get_bevel_disp_one_switch() || shader->get_bevel_disp_linked();
  }
  /* Legacy `.blend` safety: NEVER auto-subdivide `DISPLACE_BUMP`-only materials unless BOTH
   * `bevel_disp_one_switch` and `bevel_disp_linked` are explicitly enabled. */
  return shader->get_bevel_disp_one_switch() && shader->get_bevel_disp_linked();
}

DisplacementMethod bevel_disp_effective_method(const Shader *shader, const bool bevel_enabled)
{
  if (!bevel_enabled || shader == nullptr) {
    return (shader != nullptr) ? shader->get_displacement_method() : DISPLACE_BUMP;
  }
  if (bevel_disp_shader_wants_true_disp(shader, true)) {
    return shader->get_bevel_disp_residual_bump() ? DISPLACE_BOTH : DISPLACE_TRUE;
  }
  return shader->get_displacement_method();
}

bool bevel_disp_shader_has_true_displacement(const Shader *shader, const bool bevel_enabled)
{
  if (shader == nullptr || !shader->has_displacement) {
    return false;
  }
  return bevel_disp_effective_method(shader, bevel_enabled) != DISPLACE_BUMP;
}

bool bevel_disp_geometry_has_true_displacement(const Geometry *geom, const bool bevel_enabled)
{
  if (geom == nullptr) {
    return false;
  }
  for (const Node *node : geom->get_used_shaders()) {
    const Shader *shader = static_cast<const Shader *>(node);
    if (bevel_disp_shader_has_true_displacement(shader, bevel_enabled)) {
      return true;
    }
  }
  return false;
}

void bevel_disp_set_shader_active(const Shader *shader, const bool active)
{
  if (shader == nullptr) {
    return;
  }
  shader->bevel_disp_active = active;
}

bool bevel_disp_is_shader_active(const Shader *shader)
{
  return (shader != nullptr) && shader->bevel_disp_active;
}

bool bevel_disp_mesh_wants_auto_subd(const Mesh *mesh, const bool bevel_enabled)
{
  if (!bevel_enabled || mesh == nullptr) {
    return false;
  }
  for (const Node *node : mesh->get_used_shaders()) {
    const Shader *shader = static_cast<const Shader *>(node);
    if (bevel_disp_shader_wants_true_disp(shader, bevel_enabled)) {
      return true;
    }
  }
  return false;
}

void bevel_disp_sync_mesh(Mesh *mesh, const Scene *scene)
{
  if (mesh == nullptr || scene == nullptr || scene->integrator == nullptr) {
    return;
  }
  const bool bevel_enabled = scene->integrator->get_bevel_enabled();
  if (!bevel_disp_mesh_wants_auto_subd(mesh, bevel_enabled)) {
    return;
  }

  int max_subdiv = 0;
  float finest_dicing_rate = std::numeric_limits<float>::max();
  bool found = false;

  for (const Node *node : mesh->get_used_shaders()) {
    const Shader *shader = static_cast<const Shader *>(node);
    if (!bevel_disp_shader_wants_true_disp(shader, bevel_enabled)) {
      continue;
    }
    const int s_max = clamp(shader->get_bevel_disp_max_subdivisions(), 1, 12);
    const float s_rate = clamp(shader->get_bevel_disp_dicing_rate(), 0.1f, 16.0f);
    max_subdiv = found ? max(max_subdiv, s_max) : s_max;
    finest_dicing_rate = found ? min(finest_dicing_rate, s_rate) : s_rate;
    found = true;
  }

  if (!found) {
    return;
  }

  mesh->set_subd_max_level(clamp(max_subdiv, 1, 12));
  mesh->set_subd_dicing_rate(clamp(finest_dicing_rate, 0.1f, 16.0f));
  if (mesh->get_subd_adaptive_space() != Mesh::SUBDIVISION_ADAPTIVE_SPACE_OBJECT) {
    mesh->set_subd_adaptive_space(Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL);
  }
}

BevelDispLodBucket bevel_disp_select_lod_bucket(const vector<BevelDispInstanceBounds> &instances,
                                                const vector<BevelDispCameraPose> &cameras,
                                                const int max_buckets)
{
  BevelDispLodBucket out;
  const int k = clamp(max_buckets, 1, BEVEL_DISP_MAX_LOD_BUCKETS);

  if (instances.empty() || cameras.empty()) {
    out.bucket_index = 0;
    out.effective_distance = 1.0f;
    out.dicing_rate_scale = 1.0f;
    out.max_level_offset = 0;
    out.all_behind_camera = false;
    return out;
  }

  bool any_in_front = false;
  float min_front_dist = std::numeric_limits<float>::max();
  float front_ref_diag = 1.0f;

  float min_any_dist = std::numeric_limits<float>::max();
  float any_ref_diag = 1.0f;

  for (const BevelDispInstanceBounds &inst : instances) {
    const float diag = max(inst.world_bbox_diag, 1e-4f);
    const float radius = 0.5f * diag;

    for (const BevelDispCameraPose &cam : cameras) {
      const float3 to_inst = inst.world_center - cam.origin;
      const float dist = len(to_inst);
      const float3 fwd = safe_normalize(cam.forward);
      const float signed_depth = dot(to_inst, fwd);
      const bool in_front = (signed_depth + radius) >= 0.0f;

      if (dist < min_any_dist) {
        min_any_dist = dist;
        any_ref_diag = diag;
      }
      if (in_front) {
        any_in_front = true;
        if (dist < min_front_dist) {
          min_front_dist = dist;
          front_ref_diag = diag;
        }
      }
    }
  }

  const float chosen_dist = any_in_front ? min_front_dist : min_any_dist;
  const float ref_diag = any_in_front ? front_ref_diag : any_ref_diag;

  /* Mandatory near-camera distance floor: prevents triangle explosion on close-ups. */
  const float floor_dist = 0.25f * max(ref_diag, 1e-4f);
  const float effective_dist = max(chosen_dist, floor_dist);

  /* Logarithmic bucketing into K <= 4 buckets (each bucket covers a 4x distance band). */
  const float ratio = max(effective_dist / max(floor_dist, 1e-6f), 1.0f);
  const int raw_bucket = static_cast<int>(std::floor(std::log2(ratio) * 0.5f));
  const int bucket_idx = clamp(raw_bucket, 0, k - 1);

  out.bucket_index = bucket_idx;
  out.effective_distance = effective_dist;
  out.all_behind_camera = !any_in_front;
  out.dicing_rate_scale = static_cast<float>(1 << bucket_idx) * (out.all_behind_camera ? 2.0f : 1.0f);
  out.max_level_offset = bucket_idx + (out.all_behind_camera ? 1 : 0);
  return out;
}

uint64_t bevel_disp_shot_freeze_hash(const size_t num_base_verts,
                                     const size_t num_base_faces,
                                     const float3 &bbox_min,
                                     const float3 &bbox_max,
                                     const float base_dicing_rate,
                                     const int max_subdivisions,
                                     const float world_scale,
                                     const bool shot_frozen,
                                     const BevelDispCameraPose *unfrozen_camera)
{
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_mix_u64(h, static_cast<uint64_t>(num_base_verts));
  h = fnv1a_mix_u64(h, static_cast<uint64_t>(num_base_faces));
  h = fnv1a_mix_quantized_float(h, bbox_min.x, 1000.0f);
  h = fnv1a_mix_quantized_float(h, bbox_min.y, 1000.0f);
  h = fnv1a_mix_quantized_float(h, bbox_min.z, 1000.0f);
  h = fnv1a_mix_quantized_float(h, bbox_max.x, 1000.0f);
  h = fnv1a_mix_quantized_float(h, bbox_max.y, 1000.0f);
  h = fnv1a_mix_quantized_float(h, bbox_max.z, 1000.0f);
  h = fnv1a_mix_quantized_float(h, base_dicing_rate, 1000.0f);
  h = fnv1a_mix_u64(h, static_cast<uint64_t>(clamp(max_subdivisions, 1, 12)));
  h = fnv1a_mix_quantized_float(h, world_scale, 1000.0f);
  h = fnv1a_mix_u64(h, shot_frozen ? 1ULL : 0ULL);

  /* Only mix per-frame camera pose when NOT shot-frozen! */
  if (!shot_frozen && unfrozen_camera != nullptr) {
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->origin.x, 100.0f);
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->origin.y, 100.0f);
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->origin.z, 100.0f);
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->forward.x, 1000.0f);
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->forward.y, 1000.0f);
    h = fnv1a_mix_quantized_float(h, unfrozen_camera->forward.z, 1000.0f);
  }

  return splitmix64_finalize(h);
}

BevelDispSceneBudgetResult bevel_disp_enforce_scene_vram_budget(
    const vector<BevelDispBudgetInput> &inputs,
    const size_t vram_budget_bytes)
{
  BevelDispSceneBudgetResult out;
  out.global_dicing_scale = 1.0f;
  out.total_estimated_triangles = 0;
  out.total_estimated_bytes = 0;
  out.was_clamped = false;

  const size_t num_meshes = inputs.size();
  out.per_mesh.resize(num_meshes);
  if (num_meshes == 0) {
    return out;
  }

  constexpr size_t kMaxSafeSizeT = std::numeric_limits<size_t>::max() / 2;

  auto eval_all_at_scale = [&](const double scale,
                               vector<BevelDispBudgetResult> &per_mesh_out,
                               size_t &total_tris_out,
                               size_t &total_bytes_out,
                               const bool mark_clamped) {
    total_tris_out = 0;
    total_bytes_out = 0;
    for (size_t i = 0; i < num_meshes; ++i) {
      const BevelDispBudgetInput &in = inputs[i];
      const size_t bytes_per_tri = max<size_t>(in.bytes_per_displaced_tri, 1);

      float adj_rate = max(in.dicing_rate, 1e-6f);
      int adj_level = clamp(in.max_level, 1, 12);
      const double est_tris_d = estimate_mesh_tris_at_scale(in, scale, adj_rate, adj_level);
      const double clamped_tris_d = min(std::ceil(est_tris_d), static_cast<double>(kMaxSafeSizeT));
      const size_t est_tris = static_cast<size_t>(clamped_tris_d);
      const double est_bytes_d = min(
          static_cast<double>(est_tris) * static_cast<double>(bytes_per_tri),
          static_cast<double>(kMaxSafeSizeT));
      const size_t est_bytes = static_cast<size_t>(est_bytes_d);

      BevelDispBudgetResult &r = per_mesh_out[i];
      r.adjusted_dicing_rate = adj_rate;
      r.adjusted_max_level = adj_level;
      r.estimated_triangles = est_tris;
      r.estimated_bytes = est_bytes;
      r.was_clamped = mark_clamped && (in.num_base_faces > 0);

      total_tris_out = (total_tris_out > kMaxSafeSizeT - est_tris) ?
                           kMaxSafeSizeT :
                           (total_tris_out + est_tris);
      total_bytes_out = (total_bytes_out > kMaxSafeSizeT - est_bytes) ?
                            kMaxSafeSizeT :
                            (total_bytes_out + est_bytes);
    }
  };

  eval_all_at_scale(
      1.0, out.per_mesh, out.total_estimated_triangles, out.total_estimated_bytes, false);

  if (vram_budget_bytes == 0 || out.total_estimated_bytes <= vram_budget_bytes) {
    return out;
  }

  /* Compute the base-face floor memory (1 segment per base edge on every mesh). */
  double total_min_bytes_d = 0.0;
  double max_floor_scale = 1.0;
  for (size_t i = 0; i < num_meshes; ++i) {
    const BevelDispBudgetInput &in = inputs[i];
    if (in.num_base_faces == 0) {
      continue;
    }
    const double min_tris = static_cast<double>(in.num_base_faces) * 2.0;
    const size_t bytes_per_tri = max<size_t>(in.bytes_per_displaced_tri, 1);
    total_min_bytes_d += min_tris * static_cast<double>(bytes_per_tri);

    const double safe_rate = max(static_cast<double>(in.dicing_rate), 1e-6);
    const double safe_edge = max(static_cast<double>(in.avg_edge_length), 1e-6);
    max_floor_scale = max(max_floor_scale, safe_edge / safe_rate);
    if (in.screen_projected_area_px2 > 0.0f) {
      const double screen_floor_s =
          std::sqrt((8.0 * static_cast<double>(in.screen_projected_area_px2)) / max(min_tris, 1.0)) /
          safe_rate;
      max_floor_scale = max(max_floor_scale, screen_floor_s);
    }
  }

  double chosen_scale = 1.0;
  vector<BevelDispBudgetResult> tmp_per_mesh(num_meshes);
  size_t tmp_tris = 0;
  size_t tmp_bytes = 0;

  if (total_min_bytes_d >= static_cast<double>(vram_budget_bytes)) {
    chosen_scale = max(1.0, max_floor_scale);
  }
  else {
    double s_lo = 1.0;
    double s_hi = max(
        2.0,
        std::sqrt(static_cast<double>(out.total_estimated_bytes) /
                  max(static_cast<double>(vram_budget_bytes), 1.0)));

    while (s_hi < 1e6) {
      eval_all_at_scale(s_hi, tmp_per_mesh, tmp_tris, tmp_bytes, true);
      if (tmp_bytes <= vram_budget_bytes) {
        break;
      }
      s_lo = s_hi;
      s_hi *= 2.0;
    }

    for (int iter = 0; iter < 40; ++iter) {
      const double s_mid = 0.5 * (s_lo + s_hi);
      eval_all_at_scale(s_mid, tmp_per_mesh, tmp_tris, tmp_bytes, true);
      if (tmp_bytes <= vram_budget_bytes) {
        s_hi = s_mid;
      }
      else {
        s_lo = s_mid;
      }
    }
    chosen_scale = s_hi;
  }

  out.global_dicing_scale = static_cast<float>(chosen_scale);
  out.was_clamped = true;
  eval_all_at_scale(
      chosen_scale, out.per_mesh, out.total_estimated_triangles, out.total_estimated_bytes, true);
  return out;
}

BevelDispBudgetResult bevel_disp_enforce_vram_budget(const BevelDispBudgetInput &input,
                                                     const size_t vram_budget_bytes)
{
  vector<BevelDispBudgetInput> single_input(1, input);
  const BevelDispSceneBudgetResult scene_res = bevel_disp_enforce_scene_vram_budget(
      single_input, vram_budget_bytes);
  return scene_res.per_mesh[0];
}

namespace {

/* Core spatial seam welder shared by `bevel_disp_compute_weld_normals` and
 * `bevel_disp_compute_weld_groups`.
 *
 * Uses a single triangle pass to compute per-vertex angle-weighted normals for a normal-agreement
 * gate (`dot(nA, nB) > 0.25`, ~75.5 deg) so double-sided zero-thickness sheets (`dot == -1`) and
 * 90-degree Edge Split creases (`dot == 0`) are never erroneously welded, while probing the full
 * 27-cell neighborhood (`-1..+1` on x,y,z) with exact Euclidean distance `<= weld_eps` so UV-seam
 * vertices straddling a spatial cell boundary never crack apart. */
bool bevel_disp_compute_weld_impl(const packed_float3 *positions,
                                  const size_t num_verts,
                                  const int *triangles,
                                  const size_t num_triangles,
                                  vector<float3> *out_weld_normals,
                                  vector<int> *out_weld_groups,
                                  const float weld_eps)
{
  if (out_weld_normals != nullptr) {
    out_weld_normals->assign(num_verts, zero_float3());
  }
  if (out_weld_groups != nullptr) {
    out_weld_groups->assign(num_verts, -1);
  }
  if (positions == nullptr || triangles == nullptr || num_verts == 0 || num_triangles == 0) {
    return false;
  }

  /* Step 1: Compute per-unwelded-vertex corner-angle-weighted normal sums once. */
  vector<float3> raw_vN_sum(num_verts, zero_float3());
  if (num_triangles < kParallelWeldThreshold) {
    for (size_t t = 0; t < num_triangles; ++t) {
      const int i0 = triangles[t * 3 + 0];
      const int i1 = triangles[t * 3 + 1];
      const int i2 = triangles[t * 3 + 2];
      if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= num_verts ||
          static_cast<size_t>(i1) >= num_verts || static_cast<size_t>(i2) >= num_verts)
      {
        continue;
      }
      const float3 p0 = float3(positions[i0]);
      const float3 p1 = float3(positions[i1]);
      const float3 p2 = float3(positions[i2]);
      const float3 e01 = p1 - p0;
      const float3 e02 = p2 - p0;
      const float3 cross_n = cross(e01, e02);
      const float cross_len = len(cross_n);
      if (cross_len > 1e-12f) {
        const float3 n_unit = cross_n / cross_len;
        const float3 e12 = p2 - p1;
        const float a0 = acosf(clamp(dot(safe_normalize(e01), safe_normalize(e02)), -1.0f, 1.0f));
        const float a1 = acosf(
            clamp(dot(safe_normalize(-e01), safe_normalize(e12)), -1.0f, 1.0f));
        const float a2 = acosf(
            clamp(dot(safe_normalize(-e02), safe_normalize(-e12)), -1.0f, 1.0f));
        raw_vN_sum[i0] += n_unit * a0;
        raw_vN_sum[i1] += n_unit * a1;
        raw_vN_sum[i2] += n_unit * a2;
      }
    }
  }
  else {
    /* Chunked parallel corner-angle normal evaluation + deterministic ordered accumulation. */
    constexpr size_t kTriChunk = 65536;
    vector<float3> chunk_wn(min(num_triangles, kTriChunk) * 3);

    for (size_t t_base = 0; t_base < num_triangles; t_base += kTriChunk) {
      const size_t chunk_len = min(kTriChunk, num_triangles - t_base);
      parallel_for(blocked_range<size_t>(0, chunk_len, 1024),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t local_t = r.begin(); local_t < r.end(); ++local_t) {
                       const size_t t = t_base + local_t;
                       const int i0 = triangles[t * 3 + 0];
                       const int i1 = triangles[t * 3 + 1];
                       const int i2 = triangles[t * 3 + 2];
                       if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= num_verts ||
                           static_cast<size_t>(i1) >= num_verts ||
                           static_cast<size_t>(i2) >= num_verts)
                       {
                         chunk_wn[local_t * 3 + 0] = zero_float3();
                         chunk_wn[local_t * 3 + 1] = zero_float3();
                         chunk_wn[local_t * 3 + 2] = zero_float3();
                         continue;
                       }
                       const float3 p0 = float3(positions[i0]);
                       const float3 p1 = float3(positions[i1]);
                       const float3 p2 = float3(positions[i2]);
                       const float3 e01 = p1 - p0;
                       const float3 e02 = p2 - p0;
                       const float3 cross_n = cross(e01, e02);
                       const float cross_len = len(cross_n);
                       if (cross_len > 1e-12f) {
                         const float3 n_unit = cross_n / cross_len;
                         const float3 e12 = p2 - p1;
                         const float a0 = acosf(
                             clamp(dot(safe_normalize(e01), safe_normalize(e02)), -1.0f, 1.0f));
                         const float a1 = acosf(
                             clamp(dot(safe_normalize(-e01), safe_normalize(e12)), -1.0f, 1.0f));
                         const float a2 = acosf(
                             clamp(dot(safe_normalize(-e02), safe_normalize(-e12)), -1.0f, 1.0f));
                         chunk_wn[local_t * 3 + 0] = n_unit * a0;
                         chunk_wn[local_t * 3 + 1] = n_unit * a1;
                         chunk_wn[local_t * 3 + 2] = n_unit * a2;
                       }
                       else {
                         chunk_wn[local_t * 3 + 0] = zero_float3();
                         chunk_wn[local_t * 3 + 1] = zero_float3();
                         chunk_wn[local_t * 3 + 2] = zero_float3();
                       }
                     }
                   });

      for (size_t local_t = 0; local_t < chunk_len; ++local_t) {
        const size_t t = t_base + local_t;
        const int i0 = triangles[t * 3 + 0];
        const int i1 = triangles[t * 3 + 1];
        const int i2 = triangles[t * 3 + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= num_verts ||
            static_cast<size_t>(i1) >= num_verts || static_cast<size_t>(i2) >= num_verts)
        {
          continue;
        }
        raw_vN_sum[i0] += chunk_wn[local_t * 3 + 0];
        raw_vN_sum[i1] += chunk_wn[local_t * 3 + 1];
        raw_vN_sum[i2] += chunk_wn[local_t * 3 + 2];
      }
    }
  }

  vector<float3> raw_vN(num_verts);
  if (num_verts < kParallelWeldThreshold) {
    for (size_t v = 0; v < num_verts; ++v) {
      raw_vN[v] = safe_normalize(raw_vN_sum[v]);
    }
  }
  else {
    parallel_for(blocked_range<size_t>(0, num_verts, 4096), [&](const blocked_range<size_t> &r) {
      for (size_t v = r.begin(); v < r.end(); ++v) {
        raw_vN[v] = safe_normalize(raw_vN_sum[v]);
      }
    });
  }

  /* Step 2: Deterministic 27-cell spatial hash welding with Euclidean distance <= weld_eps
   * and normal-agreement gate (`dot(nA, nB) > 0.25`, ~75.5 deg). Uses an intrusive linked list
   * per cell to avoid per-bucket vector heap allocations. */
  constexpr float kWeldNormalCosThreshold = 0.25f;
  const float safe_eps = max(weld_eps, 1e-7f);
  const float eps_sq = safe_eps * safe_eps;
  const double inv_cell = 1.0 / static_cast<double>(safe_eps);

  vector<int> groups(num_verts, 0);
  vector<float3> group_pos;
  vector<float3> group_n;
  vector<int> group_next;
  group_pos.reserve(num_verts);
  group_n.reserve(num_verts);
  group_next.reserve(num_verts);

  unordered_map<BevelDispWeldKey, int, BevelDispWeldKeyHash> cell_head;
  cell_head.reserve(num_verts);

  auto normals_agree = [](const float3 &na, const float3 &nb) -> bool {
    const bool a_zero = len_squared(na) <= 1e-12f;
    const bool b_zero = len_squared(nb) <= 1e-12f;
    if (a_zero || b_zero) {
      return true;
    }
    return dot(na, nb) > kWeldNormalCosThreshold;
  };

  bool has_welded_seams = false;
  for (size_t v = 0; v < num_verts; ++v) {
    const float3 p = float3(positions[v]);
    const float3 n_v = raw_vN[v];

    if (!isfinite_safe(p) || fabsf(p.x) > 1e9f || fabsf(p.y) > 1e9f || fabsf(p.z) > 1e9f) {
      const int gid = static_cast<int>(group_pos.size());
      group_pos.push_back(isfinite_safe(p) ? p : zero_float3());
      group_n.push_back(n_v);
      group_next.push_back(-1);
      groups[v] = gid;
      continue;
    }

    const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(p.x) * inv_cell));
    const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(p.y) * inv_cell));
    const int64_t cz = static_cast<int64_t>(std::floor(static_cast<double>(p.z) * inv_cell));

    int best_gid = -1;
    float best_dist_sq = eps_sq + 1.0f;

    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = cell_head.find(BevelDispWeldKey{cx + dx, cy + dy, cz + dz});
          if (it == cell_head.end()) {
            continue;
          }
          for (int gid = it->second; gid >= 0; gid = group_next[gid]) {
            const float d2 = len_squared(p - group_pos[gid]);
            if (d2 <= eps_sq && normals_agree(n_v, group_n[gid])) {
              if (best_gid < 0 || d2 < best_dist_sq ||
                  (d2 == best_dist_sq && gid < best_gid))
              {
                best_gid = gid;
                best_dist_sq = d2;
              }
            }
          }
        }
      }
    }

    if (best_gid >= 0) {
      groups[v] = best_gid;
      if (len_squared(group_n[best_gid]) <= 1e-12f && len_squared(n_v) > 1e-12f) {
        group_n[best_gid] = n_v;
      }
      has_welded_seams = true;
    }
    else {
      const int gid = static_cast<int>(group_pos.size());
      group_pos.push_back(p);
      group_n.push_back(n_v);
      const BevelDispWeldKey home{cx, cy, cz};
      auto [it, inserted] = cell_head.emplace(home, gid);
      if (inserted) {
        group_next.push_back(-1);
      }
      else {
        group_next.push_back(it->second);
        it->second = gid;
      }
      groups[v] = gid;
    }
  }

  /* Step 3: Only compute welded group normals when requested by the caller (O(num_verts) sum of
   * precomputed `raw_vN_sum`, avoiding any second triangle pass). */
  if (out_weld_normals != nullptr) {
    const size_t num_groups = group_pos.size();
    vector<float3> group_normals(num_groups, zero_float3());
    for (size_t v = 0; v < num_verts; ++v) {
      group_normals[groups[v]] += raw_vN_sum[v];
    }
    if (num_groups < kParallelWeldThreshold) {
      for (float3 &n : group_normals) {
        n = safe_normalize(n);
      }
      for (size_t v = 0; v < num_verts; ++v) {
        (*out_weld_normals)[v] = group_normals[groups[v]];
      }
    }
    else {
      parallel_for(blocked_range<size_t>(0, num_groups, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t g = r.begin(); g < r.end(); ++g) {
                       group_normals[g] = safe_normalize(group_normals[g]);
                     }
                   });
      parallel_for(blocked_range<size_t>(0, num_verts, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t v = r.begin(); v < r.end(); ++v) {
                       (*out_weld_normals)[v] = group_normals[groups[v]];
                     }
                   });
    }
  }

  if (out_weld_groups != nullptr) {
    *out_weld_groups = std::move(groups);
  }
  return has_welded_seams;
}

}  // namespace

bool bevel_disp_compute_weld_groups(const packed_float3 *positions,
                                    const size_t num_verts,
                                    const int *triangles,
                                    const size_t num_triangles,
                                    vector<int> &out_weld_groups,
                                    const float weld_eps)
{
  return bevel_disp_compute_weld_impl(
      positions, num_verts, triangles, num_triangles, nullptr, &out_weld_groups, weld_eps);
}

bool bevel_disp_compute_weld_normals(const packed_float3 *positions,
                                     const size_t num_verts,
                                     const int *triangles,
                                     const size_t num_triangles,
                                     vector<float3> &out_weld_normals,
                                     vector<int> *out_weld_groups,
                                     const float weld_eps)
{
  return bevel_disp_compute_weld_impl(
      positions, num_verts, triangles, num_triangles, &out_weld_normals, out_weld_groups, weld_eps);
}

void bevel_disp_weld_offsets(const vector<int> &weld_groups,
                             const vector<bool> &vert_displaced,
                             vector<float3> &io_offsets)
{
  const size_t num_verts = io_offsets.size();
  if (num_verts == 0 || weld_groups.size() != num_verts || vert_displaced.size() != num_verts) {
    return;
  }

  if (num_verts < kParallelWeldThreshold) {
    int max_group = -1;
    for (const int g : weld_groups) {
      if (g > max_group) {
        max_group = g;
      }
    }
    if (max_group < 0) {
      return;
    }

    const size_t num_groups = static_cast<size_t>(max_group + 1);
    vector<float3> group_sum(num_groups, zero_float3());
    vector<int> group_count(num_groups, 0);

    for (size_t v = 0; v < num_verts; ++v) {
      if (!vert_displaced[v]) {
        continue;
      }
      const int g = weld_groups[v];
      if (g >= 0) {
        group_sum[g] += ensure_finite(io_offsets[v]);
        ++group_count[g];
      }
    }

    for (size_t v = 0; v < num_verts; ++v) {
      if (!vert_displaced[v]) {
        continue;
      }
      const int g = weld_groups[v];
      if (g >= 0 && group_count[g] > 1) {
        io_offsets[v] = group_sum[g] / static_cast<float>(group_count[g]);
      }
    }
    return;
  }

  /* Deterministic parallel seam-group offset welding:
   * 1. Count displaced vertices per group in parallel.
   * 2. Build CSR only for multi-vertex seam groups (`count > 1`).
   * 3. Average and write back per seam group in parallel with sorted vertex indices for
   *    bit-identical floating-point summation order. */
  const int max_group = parallel_reduce(
      blocked_range<size_t>(0, num_verts, 4096),
      -1,
      [&](const blocked_range<size_t> &r, int acc) {
        for (size_t v = r.begin(); v < r.end(); ++v) {
          if (weld_groups[v] > acc) {
            acc = weld_groups[v];
          }
        }
        return acc;
      },
      [](const int a, const int b) { return max(a, b); });
  if (max_group < 0) {
    return;
  }

  const size_t num_groups = static_cast<size_t>(max_group + 1);
  std::unique_ptr<std::atomic<uint32_t>[]> group_counts(new std::atomic<uint32_t>[num_groups]);
  parallel_for(blocked_range<size_t>(0, num_groups, 4096), [&](const blocked_range<size_t> &r) {
    for (size_t g = r.begin(); g < r.end(); ++g) {
      group_counts[g].store(0u, std::memory_order_relaxed);
    }
  });

  parallel_for(blocked_range<size_t>(0, num_verts, 4096), [&](const blocked_range<size_t> &r) {
    for (size_t v = r.begin(); v < r.end(); ++v) {
      if (!vert_displaced[v]) {
        continue;
      }
      const int g = weld_groups[v];
      if (g >= 0) {
        group_counts[static_cast<size_t>(g)].fetch_add(1u, std::memory_order_relaxed);
      }
    }
  });

  vector<int> group_to_seam(num_groups, -1);
  vector<size_t> seam_offsets;
  size_t total_seam_verts = 0;
  for (size_t g = 0; g < num_groups; ++g) {
    const uint32_t cnt = group_counts[g].load(std::memory_order_relaxed);
    if (cnt > 1u) {
      group_to_seam[g] = static_cast<int>(seam_offsets.size());
      seam_offsets.push_back(total_seam_verts);
      total_seam_verts += static_cast<size_t>(cnt);
    }
  }
  const size_t num_seam_groups = seam_offsets.size();
  if (num_seam_groups == 0) {
    return;
  }
  seam_offsets.push_back(total_seam_verts);

  vector<size_t> seam_verts(total_seam_verts);
  std::unique_ptr<std::atomic<size_t>[]> seam_cursors(new std::atomic<size_t>[num_seam_groups]);
  parallel_for(blocked_range<size_t>(0, num_seam_groups, 1024),
               [&](const blocked_range<size_t> &r) {
                 for (size_t s = r.begin(); s < r.end(); ++s) {
                   seam_cursors[s].store(seam_offsets[s], std::memory_order_relaxed);
                 }
               });

  parallel_for(blocked_range<size_t>(0, num_verts, 4096), [&](const blocked_range<size_t> &r) {
    for (size_t v = r.begin(); v < r.end(); ++v) {
      if (!vert_displaced[v]) {
        continue;
      }
      const int g = weld_groups[v];
      if (g >= 0) {
        const int s = group_to_seam[static_cast<size_t>(g)];
        if (s >= 0) {
          const size_t slot = seam_cursors[static_cast<size_t>(s)].fetch_add(
              1, std::memory_order_relaxed);
          seam_verts[slot] = v;
        }
      }
    }
  });

  parallel_for(blocked_range<size_t>(0, num_seam_groups, 256),
               [&](const blocked_range<size_t> &r) {
                 for (size_t s = r.begin(); s < r.end(); ++s) {
                   const size_t begin = seam_offsets[s];
                   const size_t end = seam_offsets[s + 1];
                   const size_t count = end - begin;
                   if (count <= 1) {
                     continue;
                   }
                   std::sort(seam_verts.begin() + static_cast<ptrdiff_t>(begin),
                             seam_verts.begin() + static_cast<ptrdiff_t>(end));
                   float3 sum = zero_float3();
                   for (size_t idx = begin; idx < end; ++idx) {
                     sum += ensure_finite(io_offsets[seam_verts[idx]]);
                   }
                   const float3 avg = sum / static_cast<float>(count);
                   for (size_t idx = begin; idx < end; ++idx) {
                     io_offsets[seam_verts[idx]] = avg;
                   }
                 }
               });
}

void bevel_disp_prepare_subd_params(Mesh *mesh,
                                    const Scene *scene,
                                    const Camera *dicing_camera,
                                    const size_t mesh_vram_budget_bytes,
                                    SubdParams &io_params,
                                    BevelDispSplitConfig &out_split_cfg)
{
  out_split_cfg = BevelDispSplitConfig{};
  if (mesh == nullptr || scene == nullptr || scene->integrator == nullptr ||
      !scene->integrator->get_bevel_enabled())
  {
    out_split_cfg.parallel_enabled = false;
    return;
  }

  const BevelDispUnclampedMeshPlan plan = build_unclamped_mesh_plan(
      mesh, scene, dicing_camera, io_params.dicing_rate, io_params.max_level, io_params.camera != nullptr);

  float effective_dicing_rate = plan.effective_dicing_rate;
  int effective_max_level = plan.effective_max_level;
  if (plan.use_object_space_dicing) {
    io_params.camera = nullptr;
  }

  /* Enforce bounded VRAM cap (`bevel_disp_vram_budget_mb`). */
  if (mesh_vram_budget_bytes > 0 && plan.budget_input.num_base_faces > 0) {
    const BevelDispBudgetResult budget_res = bevel_disp_enforce_vram_budget(
        plan.budget_input, mesh_vram_budget_bytes);
    if (budget_res.was_clamped) {
      LOG_INFO << "Bevel BV-DISP: Clamped mesh '" << mesh->name
               << "' to VRAM budget: dicing_rate " << effective_dicing_rate << " -> "
               << budget_res.adjusted_dicing_rate << ", max_level " << effective_max_level
               << " -> " << budget_res.adjusted_max_level;
      effective_dicing_rate = budget_res.adjusted_dicing_rate;
      effective_max_level = budget_res.adjusted_max_level;
    }
  }

  io_params.dicing_rate = max(effective_dicing_rate, 1e-5f);
  io_params.max_level = clamp(effective_max_level, 1, 12);

  out_split_cfg.parallel_enabled = true;
  out_split_cfg.shot_frozen = plan.shot_freeze;
  out_split_cfg.max_subdivisions = io_params.max_level;
  out_split_cfg.dicing_rate = io_params.dicing_rate;
  out_split_cfg.preserve_flat_detail = bevel_disp_geometry_has_true_displacement(mesh, true) ||
                                       bevel_disp_mesh_wants_auto_subd(mesh, true);
}

void bevel_disp_prepare_scene_subd_params(
    Scene *scene,
    const Camera *dicing_camera,
    const size_t scene_vram_budget_bytes,
    unordered_map<const Mesh *, BevelDispPreparedMeshSubd> &out_prepared)
{
  out_prepared.clear();
  if (scene == nullptr || scene->integrator == nullptr || !scene->integrator->get_bevel_enabled())
  {
    return;
  }

  vector<BevelDispUnclampedMeshPlan> plans;
  vector<BevelDispBudgetInput> budget_inputs;

  for (Geometry *geom : scene->geometry) {
    if (geom == nullptr || !geom->is_modified() || !geom->is_mesh()) {
      continue;
    }
    Mesh *mesh = static_cast<Mesh *>(geom);
    if (!mesh->need_tessellation() || !bevel_disp_mesh_wants_auto_subd(mesh, true)) {
      continue;
    }

    const bool initial_use_camera =
        (mesh->get_subd_adaptive_space() == Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL) &&
        (dicing_camera != nullptr);
    BevelDispUnclampedMeshPlan plan = build_unclamped_mesh_plan(
        mesh,
        scene,
        dicing_camera,
        mesh->get_subd_dicing_rate(),
        mesh->get_subd_max_level(),
        initial_use_camera);
    budget_inputs.push_back(plan.budget_input);
    plans.push_back(std::move(plan));
  }

  if (plans.empty()) {
    return;
  }

  const BevelDispSceneBudgetResult scene_budget = bevel_disp_enforce_scene_vram_budget(
      budget_inputs, scene_vram_budget_bytes);

  if (scene_budget.was_clamped) {
    const double budget_mb = static_cast<double>(scene_vram_budget_bytes) / (1024.0 * 1024.0);
    const double est_mb = static_cast<double>(scene_budget.total_estimated_bytes) /
                          (1024.0 * 1024.0);
    LOG_INFO << "Bevel BV-DISP: Uniform global VRAM budget scale "
             << scene_budget.global_dicing_scale << "x across " << plans.size()
             << " displaced meshes (est " << est_mb << " MB / budget " << budget_mb << " MB)";
  }

  out_prepared.reserve(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    const BevelDispUnclampedMeshPlan &plan = plans[i];
    const BevelDispBudgetResult &br = scene_budget.per_mesh[i];

    BevelDispPreparedMeshSubd prepared;
    prepared.dicing_rate = max(br.adjusted_dicing_rate, 1e-5f);
    prepared.max_level = clamp(br.adjusted_max_level, 1, 12);
    prepared.use_camera = !plan.use_object_space_dicing;
    prepared.split_cfg.parallel_enabled = true;
    prepared.split_cfg.shot_frozen = plan.shot_freeze;
    prepared.split_cfg.max_subdivisions = prepared.max_level;
    prepared.split_cfg.dicing_rate = prepared.dicing_rate;
    prepared.split_cfg.preserve_flat_detail =
        bevel_disp_geometry_has_true_displacement(plan.mesh, true) ||
        bevel_disp_mesh_wants_auto_subd(plan.mesh, true);

    out_prepared.emplace(plan.mesh, prepared);
  }
}

void bevel_disp_register_mesh_split_config(const Mesh *mesh, const BevelDispSplitConfig &cfg)
{
  if (mesh == nullptr) {
    return;
  }
  const thread_scoped_lock lock(g_bevel_disp_split_cfg_mutex);
  g_bevel_disp_split_cfgs[mesh] = cfg;
}

bool bevel_disp_get_mesh_split_config(const Mesh *mesh, BevelDispSplitConfig &out_cfg)
{
  if (mesh == nullptr) {
    return false;
  }
  const thread_scoped_lock lock(g_bevel_disp_split_cfg_mutex);
  const auto it = g_bevel_disp_split_cfgs.find(mesh);
  if (it == g_bevel_disp_split_cfgs.end()) {
    return false;
  }
  out_cfg = it->second;
  return true;
}

void bevel_disp_unregister_mesh_split_config(const Mesh *mesh)
{
  if (mesh == nullptr) {
    return;
  }
  const thread_scoped_lock lock(g_bevel_disp_split_cfg_mutex);
  g_bevel_disp_split_cfgs.erase(mesh);
}

void bevel_disp_clear_shot_freeze_cache()
{
  const thread_scoped_lock lock(g_bevel_disp_cache_mutex);
  g_bevel_disp_shot_freeze_cache.clear();
}

CCL_NAMESPACE_END
