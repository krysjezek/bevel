/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-AUTO-PORTALS -- 100% host-only automatic unbiased sky portals on architectural glass. */

#include "scene/bevel_auto_portals.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "scene/background.h"
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/log.h"
#include "util/math.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Minimum physical portal dimensions and quality thresholds. */
constexpr float kMinEdgeLen = 0.1f;
constexpr float kMinPortalArea = 0.05f;
constexpr float kMinThicknessAbs = 0.15f;
constexpr float kMaxThicknessRatio = 0.08f;
constexpr float kMinNormalAlignment = 0.85f;
constexpr float kMinFillRatio = 0.40f;

/* Coplanar merge tolerances. */
constexpr float kCoplanarNormalCosMin = 0.99f;
constexpr float kCoplanarPlaneDistMax = 0.05f;
constexpr float kCoplanarMergeMaxAreaRatio = 1.25f;

/* Orientation threshold (meters from window plane) to consider a side unambiguous. */
constexpr float kSideClearanceMeters = 0.25f;

/* Cap raw pre-merge candidates to bound O(N^2) coplanar merging on dense curtain walls. */
constexpr size_t kMaxRawCandidatesBeforeMerge = 256;

struct WorldTri {
  float3 p0;
  float3 p1;
  float3 p2;
  float3 normal;
  float area;
  int v0;
  int v1;
  int v2;
};

struct Vec2d {
  double x;
  double y;
};

struct QuantizedPosKey {
  int64_t x;
  int64_t y;
  int64_t z;

  bool operator==(const QuantizedPosKey &other) const
  {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct QuantizedPosKeyHash {
  size_t operator()(const QuantizedPosKey &k) const
  {
    uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL;
    h ^= static_cast<uint64_t>(k.y) * 19349663ULL;
    h ^= static_cast<uint64_t>(k.z) * 83492791ULL;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return static_cast<size_t>(h);
  }
};

struct DisjointSet {
  vector<int> parent;
  vector<int> rank;

  explicit DisjointSet(const size_t n) : parent(n), rank(n, 0)
  {
    for (size_t i = 0; i < n; ++i) {
      parent[i] = static_cast<int>(i);
    }
  }

  int find(int x)
  {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  void unite(int a, int b)
  {
    a = find(a);
    b = find(b);
    if (a == b) {
      return;
    }
    if (rank[a] < rank[b]) {
      std::swap(a, b);
    }
    parent[b] = a;
    if (rank[a] == rank[b]) {
      rank[a]++;
    }
  }
};

inline bool float3_is_finite(const float3 v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool bevel_shader_has_emission(const Shader *shader)
{
  if (!shader) {
    return false;
  }
  if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
    return true;
  }
  if (reduce_max(fabs(shader->emission_estimate)) > 1e-6f) {
    return true;
  }
  if (shader->graph) {
    for (ShaderNode *node : shader->graph->nodes) {
      if (node && node->has_surface_emission()) {
        return true;
      }
    }
  }
  return false;
}

bool bevel_shader_is_arch_glass(const Shader *shader)
{
  if (!shader) {
    return false;
  }
  if (bevel_shader_has_emission(shader)) {
    return false;
  }
  if (shader->bevel_is_arch_glass) {
    return true;
  }
  if (!shader->graph || !shader->get_use_transparent_shadow()) {
    return false;
  }
  for (ShaderNode *node : shader->graph->nodes) {
    if (!node) {
      continue;
    }
    if (node->type == GlassBsdfNode::get_node_type() ||
        node->type == RefractionBsdfNode::get_node_type())
    {
      return true;
    }
    if (node->type == PrincipledBsdfNode::get_node_type()) {
      const PrincipledBsdfNode *principled = static_cast<const PrincipledBsdfNode *>(node);
      const ShaderInput *tw_in = node->input("Transmission Weight");
      if (principled->get_transmission_weight() > 0.0f || (tw_in && tw_in->link != nullptr)) {
        return true;
      }
    }
  }
  return false;
}

constexpr uint8_t kShaderHasEmission = 1u;
constexpr uint8_t kShaderIsArchGlass = 2u;

bool bevel_background_shader_has_active_sky(const Scene *scene)
{
  if (!scene || !scene->background) {
    return false;
  }
  if (!scene->background->get_use_shader()) {
    return false;
  }
  const uint bg_vis = scene->background->get_visibility();
  const uint shading_vis = PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY |
                           PATH_RAY_VISIBILITY_TRANSMIT | PATH_RAY_VISIBILITY_VOLUME_SCATTER;
  if ((bg_vis & shading_vis) == 0u) {
    return false;
  }

  Shader *bg_shader = scene->background->get_shader(scene);
  if (!bg_shader || !bg_shader->has_surface) {
    return false;
  }
  if (bg_shader->graph && bg_shader->graph->nodes.size() <= 1) {
    /* Only an OutputNode with nothing connected (matches `Background::device_update`). */
    return false;
  }

  /* Active emission check: guarantees black worlds (e.g., `classroom/main.blend` with Color=(0,0,0),
   * Strength=0) produce 0 auto-portals. */
  if (reduce_max(fabs(bg_shader->emission_estimate)) <= 1e-6f) {
    return false;
  }

  return true;
}

bool bevel_background_has_active_sky(const Scene *scene)
{
  /* Check background shader FIRST in O(1) before scanning `scene->objects` for lights/portals. */
  if (!bevel_background_shader_has_active_sky(scene)) {
    return false;
  }

  /* Verify at least one BackgroundLight exists with non-zero strength, and zero manual portals. */
  bool has_contributing_bg_light = false;
  for (const Object *object : scene->objects) {
    if (!object || !object->get_geometry() || !object->get_geometry()->is_light()) {
      continue;
    }
    const Light *light = static_cast<const Light *>(object->get_geometry());
    if (light->is_portal_light()) {
      /* Never override or duplicate user-placed portals. */
      return false;
    }
    if (light->is_background_light()) {
      if (reduce_max(fabs(light->get_strength())) > 1e-6f) {
        has_contributing_bg_light = true;
      }
    }
  }
  return has_contributing_bg_light;
}

bool bevel_auto_portals_scene_eligible(const Scene *scene)
{
  if (!scene || !scene->integrator) {
    return false;
  }
  if (!scene->integrator->get_bevel_enabled() || !scene->integrator->get_bevel_auto_portals()) {
    return false;
  }
  return bevel_background_has_active_sky(scene);
}

/* Dominant eigenvector of a symmetric 3x3 positive semi-definite matrix via Jacobi rotations. */
float3 dominant_eigenvector_sym3(const double m[3][3])
{
  double a[3][3] = {
      {m[0][0], m[0][1], m[0][2]},
      {m[1][0], m[1][1], m[1][2]},
      {m[2][0], m[2][1], m[2][2]},
  };
  double v[3][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };

  for (int iter = 0; iter < 24; ++iter) {
    int p = 0;
    int q = 1;
    double max_off = std::fabs(a[0][1]);
    if (std::fabs(a[0][2]) > max_off) {
      max_off = std::fabs(a[0][2]);
      p = 0;
      q = 2;
    }
    if (std::fabs(a[1][2]) > max_off) {
      max_off = std::fabs(a[1][2]);
      p = 1;
      q = 2;
    }
    if (max_off < 1e-12) {
      break;
    }

    const double app = a[p][p];
    const double aqq = a[q][q];
    const double apq = a[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau))) :
                                    (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;

    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        const double arp = a[r][p];
        const double arq = a[r][q];
        a[r][p] = a[p][r] = c * arp - s * arq;
        a[r][q] = a[q][r] = s * arp + c * arq;
      }
      const double vrp = v[r][p];
      const double vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  int best = 0;
  if (a[1][1] > a[best][best]) {
    best = 1;
  }
  if (a[2][2] > a[best][best]) {
    best = 2;
  }

  return safe_normalize(make_float3(
      static_cast<float>(v[0][best]), static_cast<float>(v[1][best]), static_cast<float>(v[2][best])));
}

/* Construct a canonical architectural orthonormal tangent basis `(t1, t2)` for unit `normal`,
 * such that `cross(t1, t2) == normal`. For vertical/tilted walls, `t1` is horizontal. */
void make_canonical_plane_basis(const float3 normal,
                                const float3 *preferred_u,
                                float3 &t1,
                                float3 &t2)
{
  if (preferred_u != nullptr) {
    const float3 proj = *preferred_u - normal * dot(*preferred_u, normal);
    if (len_squared(proj) > 1e-6f) {
      t1 = normalize(proj);
      t2 = normalize(cross(normal, t1));
      return;
    }
  }

  if (std::fabs(normal.z) < 0.99f) {
    t1 = normalize(cross(make_float3(0.0f, 0.0f, 1.0f), normal));
  }
  else {
    t1 = normalize(cross(make_float3(0.0f, 1.0f, 0.0f), normal));
  }
  t2 = normalize(cross(normal, t1));
}

inline double cross_2d(const Vec2d &o, const Vec2d &a, const Vec2d &b)
{
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/* Andrew's monotone chain 2D convex hull (CCW). */
vector<Vec2d> convex_hull_2d(vector<Vec2d> pts)
{
  const size_t n = pts.size();
  if (n <= 2) {
    return pts;
  }

  std::sort(pts.begin(), pts.end(), [](const Vec2d &a, const Vec2d &b) {
    if (a.x != b.x) {
      return a.x < b.x;
    }
    return a.y < b.y;
  });

  /* Deduplicate near-identical points. */
  vector<Vec2d> uniq;
  uniq.reserve(n);
  for (const Vec2d &p : pts) {
    if (uniq.empty() || std::fabs(p.x - uniq.back().x) > 1e-7 ||
        std::fabs(p.y - uniq.back().y) > 1e-7)
    {
      uniq.push_back(p);
    }
  }
  if (uniq.size() <= 2) {
    return uniq;
  }

  vector<Vec2d> hull(2 * uniq.size());
  size_t k = 0;

  for (size_t i = 0; i < uniq.size(); ++i) {
    while (k >= 2 && cross_2d(hull[k - 2], hull[k - 1], uniq[i]) <= 1e-11) {
      --k;
    }
    hull[k++] = uniq[i];
  }

  const size_t lower_size = k + 1;
  for (size_t i = uniq.size() - 1; i > 0; --i) {
    const Vec2d &p = uniq[i - 1];
    while (k >= lower_size && cross_2d(hull[k - 2], hull[k - 1], p) <= 1e-11) {
      --k;
    }
    hull[k++] = p;
  }

  hull.resize(k > 1 ? k - 1 : k);
  return hull;
}

/* Fit the minimum-area 2D OBB to a set of 3D points projected onto `plane_n`.
 * Prefers the canonical basis `(t1, t2)` whenever no hull edge improves area by > 0.5%. */
bool fit_planar_obb(const vector<float3> &points,
                    const float3 plane_n,
                    const float3 *preferred_u,
                    BevelAutoPortalRect &out_rect,
                    float &out_thickness)
{
  if (points.size() < 3) {
    return false;
  }

  float3 t1, t2;
  make_canonical_plane_basis(plane_n, preferred_u, t1, t2);

  /* Compute 2D centroid in double precision to avoid cancellation far from origin. */
  double cx = 0.0;
  double cy = 0.0;
  double min_n = std::numeric_limits<double>::max();
  double max_n = -std::numeric_limits<double>::max();
  for (const float3 &p : points) {
    const double u = static_cast<double>(dot(p, t1));
    const double v = static_cast<double>(dot(p, t2));
    const double d = static_cast<double>(dot(p, plane_n));
    cx += u;
    cy += v;
    min_n = std::min(min_n, d);
    max_n = std::max(max_n, d);
  }
  const double inv_count = 1.0 / static_cast<double>(points.size());
  cx *= inv_count;
  cy *= inv_count;

  vector<Vec2d> pts2d;
  pts2d.reserve(points.size());
  for (const float3 &p : points) {
    pts2d.push_back({static_cast<double>(dot(p, t1)) - cx, static_cast<double>(dot(p, t2)) - cy});
  }

  const vector<Vec2d> hull = convex_hull_2d(std::move(pts2d));
  if (hull.size() < 3) {
    return false;
  }

  auto eval_angle = [&](const double ux,
                        const double uy,
                        double &out_min_u,
                        double &out_max_u,
                        double &out_min_v,
                        double &out_max_v) -> double {
    const double vx = -uy;
    const double vy = ux;
    double u_lo = std::numeric_limits<double>::max();
    double u_hi = -std::numeric_limits<double>::max();
    double v_lo = std::numeric_limits<double>::max();
    double v_hi = -std::numeric_limits<double>::max();
    for (const Vec2d &h : hull) {
      const double pu = h.x * ux + h.y * uy;
      const double pv = h.x * vx + h.y * vy;
      u_lo = std::min(u_lo, pu);
      u_hi = std::max(u_hi, pu);
      v_lo = std::min(v_lo, pv);
      v_hi = std::max(v_hi, pv);
    }
    out_min_u = u_lo;
    out_max_u = u_hi;
    out_min_v = v_lo;
    out_max_v = v_hi;
    return (u_hi - u_lo) * (v_hi - v_lo);
  };

  /* Evaluate canonical horizontal/vertical basis first. */
  double best_ux = 1.0;
  double best_uy = 0.0;
  double best_min_u = 0.0, best_max_u = 0.0, best_min_v = 0.0, best_max_v = 0.0;
  double best_area = eval_angle(1.0, 0.0, best_min_u, best_max_u, best_min_v, best_max_v);
  const double canonical_threshold = best_area * 0.995;

  /* Test every convex hull edge direction (exact minimum-area OBB theorem). */
  for (size_t i = 0; i < hull.size(); ++i) {
    const Vec2d &a = hull[i];
    const Vec2d &b = hull[(i + 1) % hull.size()];
    const double ex = b.x - a.x;
    const double ey = b.y - a.y;
    const double elen = std::hypot(ex, ey);
    if (elen <= 1e-9) {
      continue;
    }
    const double ux = ex / elen;
    const double uy = ey / elen;
    double u_lo, u_hi, v_lo, v_hi;
    const double area = eval_angle(ux, uy, u_lo, u_hi, v_lo, v_hi);
    if (area < best_area && (best_ux != 1.0 || best_uy != 0.0 || area < canonical_threshold)) {
      best_area = area;
      best_ux = ux;
      best_uy = uy;
      best_min_u = u_lo;
      best_max_u = u_hi;
      best_min_v = v_lo;
      best_max_v = v_hi;
    }
  }

  const double len_u_d = best_max_u - best_min_u;
  const double len_v_d = best_max_v - best_min_v;
  if (len_u_d <= 1e-6 || len_v_d <= 1e-6) {
    return false;
  }

  const float3 axis_u = safe_normalize(t1 * static_cast<float>(best_ux) +
                                       t2 * static_cast<float>(best_uy));
  const float3 axis_v = safe_normalize(cross(plane_n, axis_u));
  if (len_squared(axis_u) < 0.5f || len_squared(axis_v) < 0.5f) {
    return false;
  }

  const double mid_u = 0.5 * (best_min_u + best_max_u);
  const double mid_v = 0.5 * (best_min_v + best_max_v);
  const double mid_t1 = cx + mid_u * best_ux - mid_v * best_uy;
  const double mid_t2 = cy + mid_u * best_uy + mid_v * best_ux;
  const double mid_n = 0.5 * (min_n + max_n);

  const float3 center = t1 * static_cast<float>(mid_t1) + t2 * static_cast<float>(mid_t2) +
                        plane_n * static_cast<float>(mid_n);

  if (!float3_is_finite(center) || !float3_is_finite(axis_u) || !float3_is_finite(axis_v) ||
      !float3_is_finite(plane_n))
  {
    return false;
  }

  out_rect.center = center;
  out_rect.normal = plane_n;
  out_rect.axis_u = axis_u;
  out_rect.len_u = static_cast<float>(len_u_d);
  out_rect.axis_v = axis_v;
  out_rect.len_v = static_cast<float>(len_v_d);
  out_rect.area = out_rect.len_u * out_rect.len_v;
  out_thickness = static_cast<float>(max_n - min_n);
  return true;
}

/* Extract candidate portal rectangles from a single connected component of arch-glass triangles. */
bool fit_component_portal(const vector<WorldTri> &tris,
                          const vector<size_t> &indices,
                          BevelAutoPortalRect &out_rect)
{
  if (indices.size() < 2) {
    return false;
  }

  /* Area-weighted normal scatter matrix M = sum(area * n * n^T) (sign-invariant across front/back
   * faces of flat glass slabs). */
  double m[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  double total_tri_area = 0.0;
  for (const size_t idx : indices) {
    const WorldTri &tri = tris[idx];
    const double a = static_cast<double>(tri.area);
    const double nx = static_cast<double>(tri.normal.x);
    const double ny = static_cast<double>(tri.normal.y);
    const double nz = static_cast<double>(tri.normal.z);
    m[0][0] += a * nx * nx;
    m[0][1] += a * nx * ny;
    m[0][2] += a * nx * nz;
    m[1][1] += a * ny * ny;
    m[1][2] += a * ny * nz;
    m[2][2] += a * nz * nz;
    total_tri_area += a;
  }
  if (total_tri_area < static_cast<double>(kMinPortalArea)) {
    return false;
  }
  m[1][0] = m[0][1];
  m[2][0] = m[0][2];
  m[2][1] = m[1][2];

  const float3 plane_n = dominant_eigenvector_sym3(m);
  if (len_squared(plane_n) < 0.5f || !float3_is_finite(plane_n)) {
    return false;
  }

  /* Normal alignment check (rejects spheres, cylinders, wine glasses, cubes, L-corners) and
   * single-side projected area (avoids double-counting front+back faces of solid glass slabs). */
  double aligned_area_sum = 0.0;
  double pos_proj_area = 0.0;
  double neg_proj_area = 0.0;
  vector<float3> pts;
  pts.reserve(indices.size() * 3);

  for (const size_t idx : indices) {
    const WorldTri &tri = tris[idx];
    const double d = static_cast<double>(dot(tri.normal, plane_n));
    const double abs_d = std::fabs(d);
    aligned_area_sum += static_cast<double>(tri.area) * abs_d;
    if (d >= 0.0) {
      pos_proj_area += static_cast<double>(tri.area) * abs_d;
    }
    else {
      neg_proj_area += static_cast<double>(tri.area) * abs_d;
    }
    pts.push_back(tri.p0);
    pts.push_back(tri.p1);
    pts.push_back(tri.p2);
  }

  const float normal_alignment = static_cast<float>(aligned_area_sum / total_tri_area);
  if (normal_alignment < kMinNormalAlignment) {
    return false;
  }

  BevelAutoPortalRect rect;
  float thickness = 0.0f;
  if (!fit_planar_obb(pts, plane_n, nullptr, rect, thickness)) {
    return false;
  }

  /* Physical size and thin-slab thickness guards. */
  if (rect.len_u < kMinEdgeLen || rect.len_v < kMinEdgeLen || rect.area < kMinPortalArea) {
    return false;
  }
  const float max_thickness = std::max(kMinThicknessAbs,
                                       kMaxThicknessRatio * std::max(rect.len_u, rect.len_v));
  if (thickness > max_thickness) {
    return false;
  }

  /* Single-side fill ratio guard (rejects sparse / hollow frames / scattered geometry). */
  const float effective_proj_area = static_cast<float>(std::max(pos_proj_area, neg_proj_area));
  const float fill_ratio = effective_proj_area / rect.area;
  if (fill_ratio < kMinFillRatio) {
    return false;
  }

  out_rect = rect;
  return true;
}

/* Extract all valid flat architectural glass portal rectangles from one pre-filtered mesh object. */
void extract_object_candidates(const Scene *scene,
                               const DeviceScene *dscene,
                               const Object *object,
                               const Mesh *mesh,
                               const vector<bool> &slot_is_glass,
                               const bool stop_on_first,
                               vector<BevelAutoPortalRect> &out_candidates,
                               bool &out_object_contributed)
{
  out_object_contributed = false;

  /* Reject non-architectural / dynamic / special objects. */
  if (object->get_is_shadow_catcher() || object->get_use_holdout() ||
      object->get_is_caustics_caster() || object->use_motion() || object->usable_as_light())
  {
    return;
  }

  const uint vis = object->get_visibility();
  if ((vis & PATH_RAY_VISIBILITY_CAMERA) == 0u || (vis & PATH_RAY_VISIBILITY_DIFFUSE) == 0u) {
    return;
  }

  /* Check object_flag when DeviceScene is available. */
  const bool have_dscene_flags = (dscene != nullptr && object->index >= 0 &&
                                  static_cast<size_t>(object->index) < dscene->object_flag.size() &&
                                  dscene->object_flag.data() != nullptr);
  if (have_dscene_flags) {
    const uint obj_flag = dscene->object_flag.data()[object->index];
    if ((obj_flag & (SD_OBJECT_MOTION | SD_OBJECT_HAS_VERTEX_MOTION | SD_OBJECT_HOLDOUT_MASK |
                     SD_OBJECT_SHADOW_CATCHER | SD_OBJECT_CAUSTICS_CASTER)) != 0u)
    {
      return;
    }
    if (scene->integrator->get_bevel_lt03_glass_shadows() &&
        (obj_flag & SD_OBJECT_BEVEL_ARCH_GLASS) == 0u)
    {
      /* Respect ObjectManager::device_update_flags arch-glass classification (rejects smooth
       * curved glass & non-glass objects cleanly). */
      return;
    }
  }

  const size_t num_tris = mesh->num_triangles();
  const size_t num_verts = mesh->num_verts();
  const packed_float3 *verts = mesh->get_position();
  const array<int> &triangles = mesh->get_triangles();

  const array<int> &tri_shaders = mesh->get_shader();
  const bool has_per_tri_shader = (tri_shaders.size() >= num_tris);
  const bool transform_applied = mesh->transform_applied;
  const Transform tfm = object->get_tfm();

  vector<WorldTri> glass_tris;
  glass_tris.reserve(num_tris);

  for (size_t ti = 0; ti < num_tris; ++ti) {
    const int shader_idx = has_per_tri_shader ? tri_shaders[ti] : 0;
    if (shader_idx < 0 || static_cast<size_t>(shader_idx) >= slot_is_glass.size() ||
        !slot_is_glass[shader_idx])
    {
      continue;
    }

    const int i0 = triangles[ti * 3 + 0];
    const int i1 = triangles[ti * 3 + 1];
    const int i2 = triangles[ti * 3 + 2];
    if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= num_verts ||
        static_cast<size_t>(i1) >= num_verts || static_cast<size_t>(i2) >= num_verts)
    {
      continue;
    }

    float3 p0 = make_float3(verts[i0].x, verts[i0].y, verts[i0].z);
    float3 p1 = make_float3(verts[i1].x, verts[i1].y, verts[i1].z);
    float3 p2 = make_float3(verts[i2].x, verts[i2].y, verts[i2].z);
    if (!transform_applied) {
      p0 = transform_point(&tfm, p0);
      p1 = transform_point(&tfm, p1);
      p2 = transform_point(&tfm, p2);
    }
    if (!float3_is_finite(p0) || !float3_is_finite(p1) || !float3_is_finite(p2)) {
      continue;
    }

    const float3 cr = cross(p1 - p0, p2 - p0);
    const float cr_len = len(cr);
    if (cr_len <= 1e-10f || !std::isfinite(cr_len)) {
      continue;
    }

    WorldTri wt;
    wt.p0 = p0;
    wt.p1 = p1;
    wt.p2 = p2;
    wt.normal = cr / cr_len;
    wt.area = 0.5f * cr_len;
    wt.v0 = i0;
    wt.v1 = i1;
    wt.v2 = i2;
    glass_tris.push_back(wt);
  }

  if (glass_tris.size() < 2) {
    return;
  }

  /* Group triangles into connected components via shared vertex indices + 1mm spatial welding
   * (handles both multi-window merged meshes and split-edge/unwelded window panes cleanly). */
  DisjointSet dsu(num_verts);
  std::unordered_map<QuantizedPosKey, int, QuantizedPosKeyHash> weld_map;
  weld_map.reserve(glass_tris.size() * 2);

  auto weld_vertex = [&](const int vid, const float3 p) {
    const QuantizedPosKey key{
        static_cast<int64_t>(std::llround(static_cast<double>(p.x) * 1000.0)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.y) * 1000.0)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.z) * 1000.0)),
    };
    auto it = weld_map.find(key);
    if (it == weld_map.end()) {
      weld_map.emplace(key, vid);
    }
    else {
      dsu.unite(vid, it->second);
    }
  };

  for (const WorldTri &wt : glass_tris) {
    dsu.unite(wt.v0, wt.v1);
    dsu.unite(wt.v1, wt.v2);
    weld_vertex(wt.v0, wt.p0);
    weld_vertex(wt.v1, wt.p1);
    weld_vertex(wt.v2, wt.p2);
  }

  std::unordered_map<int, vector<size_t>> components;
  for (size_t i = 0; i < glass_tris.size(); ++i) {
    const int root = dsu.find(glass_tris[i].v0);
    components[root].push_back(i);
  }

  for (const auto &kv : components) {
    BevelAutoPortalRect rect;
    if (fit_component_portal(glass_tris, kv.second, rect)) {
      out_candidates.push_back(rect);
      out_object_contributed = true;
      if (stop_on_first) {
        return;
      }
    }
  }
}

void rect_corners(const BevelAutoPortalRect &r, float3 out_corners[4])
{
  const float3 hu = r.axis_u * (0.5f * r.len_u);
  const float3 hv = r.axis_v * (0.5f * r.len_v);
  out_corners[0] = r.center - hu - hv;
  out_corners[1] = r.center + hu - hv;
  out_corners[2] = r.center + hu + hv;
  out_corners[3] = r.center - hu + hv;
}

/* Try merging two coplanar portals subject to the gap-ratio guard:
 * merged_area <= 1.25f * (a.area + b.area). */
bool try_merge_coplanar(const BevelAutoPortalRect &a,
                        const BevelAutoPortalRect &b,
                        BevelAutoPortalRect &out_merged)
{
  const float ndot = dot(a.normal, b.normal);
  if (std::fabs(ndot) <= kCoplanarNormalCosMin) {
    return false;
  }

  const float3 nb = (ndot >= 0.0f) ? b.normal : -b.normal;
  const float3 n_merged = safe_normalize(a.normal * a.area + nb * b.area);
  if (len_squared(n_merged) < 0.5f) {
    return false;
  }

  const float da = dot(a.center, n_merged);
  const float db = dot(b.center, n_merged);
  if (std::fabs(da - db) >= kCoplanarPlaneDistMax) {
    return false;
  }

  float3 ca[4], cb[4];
  rect_corners(a, ca);
  rect_corners(b, cb);

  vector<float3> pts;
  pts.reserve(8);
  for (int i = 0; i < 4; ++i) {
    pts.push_back(ca[i]);
    pts.push_back(cb[i]);
  }

  BevelAutoPortalRect merged;
  float thickness = 0.0f;
  const float3 &pref_u = (a.area >= b.area) ? a.axis_u : b.axis_u;
  if (!fit_planar_obb(pts, n_merged, &pref_u, merged, thickness)) {
    return false;
  }

  if (merged.area > kCoplanarMergeMaxAreaRatio * (a.area + b.area)) {
    return false;
  }

  out_merged = merged;
  return true;
}

void merge_coplanar_portals(vector<BevelAutoPortalRect> &rects)
{
  if (rects.size() <= 1) {
    return;
  }

  /* Deterministic pre-sort by area descending and bound raw count for worst-case scenes. */
  std::sort(rects.begin(),
            rects.end(),
            [](const BevelAutoPortalRect &a, const BevelAutoPortalRect &b) {
              if (a.area != b.area) {
                return a.area > b.area;
              }
              if (a.center.x != b.center.x) {
                return a.center.x < b.center.x;
              }
              if (a.center.y != b.center.y) {
                return a.center.y < b.center.y;
              }
              return a.center.z < b.center.z;
            });
  if (rects.size() > kMaxRawCandidatesBeforeMerge) {
    rects.resize(kMaxRawCandidatesBeforeMerge);
  }

  /* Iteratively merge the best (lowest gap-ratio) coplanar pair until fixed point. */
  bool merged_any = true;
  while (merged_any && rects.size() > 1) {
    merged_any = false;
    size_t best_i = 0;
    size_t best_j = 0;
    float best_ratio = FLT_MAX;
    BevelAutoPortalRect best_merged;

    for (size_t i = 0; i < rects.size(); ++i) {
      for (size_t j = i + 1; j < rects.size(); ++j) {
        BevelAutoPortalRect cand;
        if (try_merge_coplanar(rects[i], rects[j], cand)) {
          const float denom = std::max(rects[i].area + rects[j].area, 1e-6f);
          const float ratio = cand.area / denom;
          if (ratio < best_ratio) {
            best_ratio = ratio;
            best_i = i;
            best_j = j;
            best_merged = cand;
            merged_any = true;
          }
        }
      }
    }

    if (merged_any) {
      rects[best_i] = best_merged;
      rects.erase(rects.begin() + static_cast<ptrdiff_t>(best_j));
    }
  }
}

/* Compute world-space centroid of opaque non-light, non-arch-glass mesh objects for interior
 * orientation fallback/cross-checking. */
bool compute_opaque_scene_centroid(const Scene *scene,
                                   const std::unordered_set<const Mesh *> &any_glass_meshes,
                                   float3 &out_centroid)
{
  double sx = 0.0;
  double sy = 0.0;
  double sz = 0.0;
  int count = 0;

  for (const Object *object : scene->objects) {
    if (!object || !object->get_geometry() || !object->get_geometry()->is_mesh()) {
      continue;
    }
    const Mesh *mesh = static_cast<const Mesh *>(object->get_geometry());
    if (mesh->num_verts() == 0 || mesh->num_triangles() == 0) {
      continue;
    }
    if (any_glass_meshes.count(mesh) != 0) {
      continue;
    }

    float3 c = zero_float3();
    if (object->bounds.valid()) {
      c = object->bounds.center();
    }
    else {
      const packed_float3 *verts = mesh->get_position();
      if (!verts) {
        continue;
      }
      BoundBox bb = BoundBox::empty;
      const bool transform_applied = mesh->transform_applied;
      const Transform tfm = object->get_tfm();
      const size_t nverts = mesh->num_verts();
      for (size_t i = 0; i < nverts; ++i) {
        float3 p = make_float3(verts[i].x, verts[i].y, verts[i].z);
        if (!transform_applied) {
          p = transform_point(&tfm, p);
        }
        if (float3_is_finite(p)) {
          bb.grow(p);
        }
      }
      if (!bb.valid()) {
        continue;
      }
      c = bb.center();
    }

    if (float3_is_finite(c)) {
      sx += static_cast<double>(c.x);
      sy += static_cast<double>(c.y);
      sz += static_cast<double>(c.z);
      count++;
    }
  }

  if (count == 0) {
    return false;
  }
  const double inv = 1.0 / static_cast<double>(count);
  out_centroid = make_float3(
      static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv));
  return true;
}

inline void flip_portal_normal(BevelAutoPortalRect &r)
{
  r.normal = -r.normal;
  /* Flip axis_v to preserve right-handed frame `cross(axis_u, axis_v) == normal`. */
  r.axis_v = -r.axis_v;
}

bool extract_internal(const Scene *scene,
                      const DeviceScene *dscene,
                      vector<BevelAutoPortalRect> &out_portals,
                      const bool emit_log,
                      const bool stop_on_first,
                      size_t *out_num_glass_objects)
{
  out_portals.clear();
  if (out_num_glass_objects != nullptr) {
    *out_num_glass_objects = 0;
  }

  /* Fast O(1) eligibility checks before touching shaders, geometry, or objects. */
  if (!scene || !scene->integrator || !scene->integrator->get_bevel_enabled() ||
      !scene->integrator->get_bevel_auto_portals())
  {
    return false;
  }
  if (!bevel_background_shader_has_active_sky(scene)) {
    return false;
  }

  /* O(|shaders|) pre-pass: classify every shader once (emission + arch-glass).
   * If zero arch-glass shaders exist, return immediately with 0 geometry & 0 object iterations. */
  std::unordered_map<const Shader *, uint8_t> shader_flags;
  shader_flags.reserve(scene->shaders.size());
  bool any_arch_glass_shader = false;
  for (const Shader *shader : scene->shaders) {
    if (!shader) {
      continue;
    }
    uint8_t flags = 0u;
    if (bevel_shader_has_emission(shader)) {
      flags |= kShaderHasEmission;
    }
    else if (bevel_shader_is_arch_glass(shader)) {
      flags |= kShaderIsArchGlass;
      any_arch_glass_shader = true;
    }
    shader_flags.emplace(shader, flags);
  }
  if (!any_arch_glass_shader) {
    return false;
  }

  auto lookup_shader_flags = [&](const Shader *shader) -> uint8_t {
    if (!shader) {
      return 0u;
    }
    const auto it = shader_flags.find(shader);
    if (it != shader_flags.end()) {
      return it->second;
    }
    uint8_t flags = 0u;
    if (bevel_shader_has_emission(shader)) {
      flags |= kShaderHasEmission;
    }
    else if (bevel_shader_is_arch_glass(shader)) {
      flags |= kShaderIsArchGlass;
    }
    shader_flags.emplace(shader, flags);
    return flags;
  };

  /* O(|geometry|) pre-pass: filter unique meshes once so instanced objects skip in O(1). */
  std::unordered_map<const Mesh *, vector<bool>> eligible_meshes;
  std::unordered_set<const Mesh *> any_glass_meshes;
  for (const Geometry *geom : scene->geometry) {
    if (!geom || !geom->is_mesh()) {
      continue;
    }
    const Mesh *mesh = static_cast<const Mesh *>(geom);
    const array<Node *> &used_shaders = mesh->get_used_shaders();
    if (used_shaders.empty()) {
      continue;
    }

    vector<bool> slot_is_glass(used_shaders.size(), false);
    bool has_emissive_slot = false;
    bool has_any_glass_slot = false;
    for (size_t s = 0; s < used_shaders.size(); ++s) {
      const uint8_t flags = lookup_shader_flags(static_cast<const Shader *>(used_shaders[s]));
      if ((flags & kShaderHasEmission) != 0u) {
        has_emissive_slot = true;
      }
      if ((flags & kShaderIsArchGlass) != 0u) {
        slot_is_glass[s] = true;
        has_any_glass_slot = true;
      }
    }
    if (!has_any_glass_slot) {
      continue;
    }

    any_glass_meshes.insert(mesh);
    if (has_emissive_slot) {
      continue;
    }

    const size_t num_tris = mesh->num_triangles();
    const size_t num_verts = mesh->num_verts();
    if (num_tris < 2 || num_verts < 3) {
      continue;
    }
    if (mesh->has_motion_blur()) {
      continue;
    }
    const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
    if (attr_P && attr_P->has_motion()) {
      continue;
    }
    const packed_float3 *verts = mesh->get_position();
    const array<int> &triangles = mesh->get_triangles();
    if (!verts || triangles.size() < num_tris * 3) {
      continue;
    }

    eligible_meshes.emplace(mesh, std::move(slot_is_glass));
  }

  if (eligible_meshes.empty()) {
    return false;
  }

  /* Verify contributing BackgroundLight and absence of manual user portals. */
  if (!bevel_auto_portals_scene_eligible(scene)) {
    return false;
  }

  vector<BevelAutoPortalRect> candidates;
  size_t num_glass_objects = 0;

  for (const Object *object : scene->objects) {
    if (!object || !object->get_geometry() || !object->get_geometry()->is_mesh()) {
      continue;
    }
    const Mesh *mesh = static_cast<const Mesh *>(object->get_geometry());
    const auto it = eligible_meshes.find(mesh);
    if (it == eligible_meshes.end()) {
      continue;
    }

    bool contributed = false;
    extract_object_candidates(
        scene, dscene, object, mesh, it->second, stop_on_first, candidates, contributed);
    if (contributed) {
      num_glass_objects++;
      if (stop_on_first) {
        if (out_num_glass_objects != nullptr) {
          *out_num_glass_objects = num_glass_objects;
        }
        return true;
      }
    }
  }

  if (candidates.empty()) {
    return false;
  }

  merge_coplanar_portals(candidates);

  /* Sort deterministically by area descending. */
  std::sort(candidates.begin(),
            candidates.end(),
            [](const BevelAutoPortalRect &a, const BevelAutoPortalRect &b) {
              if (a.area != b.area) {
                return a.area > b.area;
              }
              if (a.center.x != b.center.x) {
                return a.center.x < b.center.x;
              }
              if (a.center.y != b.center.y) {
                return a.center.y < b.center.y;
              }
              return a.center.z < b.center.z;
            });

  /* Cap primary portals to kMaxBevelAutoPortals. */
  if (candidates.size() > static_cast<size_t>(kMaxBevelAutoPortals)) {
    candidates.resize(static_cast<size_t>(kMaxBevelAutoPortals));
  }

  const bool has_camera = (scene->camera != nullptr);
  float3 cam_pos = zero_float3();
  if (has_camera) {
    const Transform cam_tfm = scene->camera->get_matrix();
    cam_pos = transform_get_translation(&cam_tfm);
  }

  float3 scene_centroid = zero_float3();
  const bool has_scene_centroid = compute_opaque_scene_centroid(
      scene, any_glass_meshes, scene_centroid);

  vector<BevelAutoPortalRect> secondary_pairs;
  out_portals.reserve(candidates.size());

  for (BevelAutoPortalRect rect : candidates) {
    const float cam_d = has_camera ? dot(cam_pos - rect.center, rect.normal) : 0.0f;
    const float scene_d = has_scene_centroid ? dot(scene_centroid - rect.center, rect.normal) :
                                               0.0f;
    const bool cam_clear = has_camera && (std::fabs(cam_d) > kSideClearanceMeters);
    const bool scene_clear = has_scene_centroid && (std::fabs(scene_d) > kSideClearanceMeters);

    bool emit_paired = false;
    if (cam_clear) {
      if (!scene_clear || (cam_d * scene_d > 0.0f)) {
        /* Camera is clearly on one side and agrees with (or has no conflicting) interior geometry. */
        if (cam_d < 0.0f) {
          flip_portal_normal(rect);
        }
      }
      else {
        /* Camera and opaque scene centroid are on opposite sides (e.g., exterior camera looking
         * into a room, or interior glass partition). Prioritize interior side and emit a paired
         * opposite-facing portal if within the 16-portal cap. */
        if (scene_d < 0.0f) {
          flip_portal_normal(rect);
        }
        emit_paired = true;
      }
    }
    else if (scene_clear) {
      /* Camera sits near the window plane or is absent, but opaque interior geometry is clearly
       * on one side: orient inward toward the scene centroid. */
      if (scene_d < 0.0f) {
        flip_portal_normal(rect);
      }
    }
    else {
      /* Ambiguous orientation (no clear camera or scene centroid side): emit paired double-sided
       * portals so shading points on either side sample the window cleanly. */
      emit_paired = true;
    }

    out_portals.push_back(rect);
    if (emit_paired) {
      BevelAutoPortalRect flipped = rect;
      flip_portal_normal(flipped);
      secondary_pairs.push_back(flipped);
    }
  }

  /* Append secondary opposite-facing pairs (largest windows first) within the 16-portal cap. */
  for (const BevelAutoPortalRect &pair_rect : secondary_pairs) {
    if (out_portals.size() >= static_cast<size_t>(kMaxBevelAutoPortals)) {
      break;
    }
    out_portals.push_back(pair_rect);
  }

  if (out_num_glass_objects != nullptr) {
    *out_num_glass_objects = num_glass_objects;
  }

  if (emit_log && !out_portals.empty()) {
    LOG_INFO << "Bevel Auto-Portals: placed " << out_portals.size()
             << " unbiased sky portal(s) from " << num_glass_objects
             << " architectural glass object(s).";
  }

  return !out_portals.empty();
}

}  // namespace

bool bevel_auto_portals_has_candidates(const Scene *scene)
{
  vector<BevelAutoPortalRect> portals;
  return extract_internal(scene, nullptr, portals, false, true, nullptr);
}

bool bevel_auto_portals_extract(const Scene *scene,
                                const DeviceScene *dscene,
                                vector<BevelAutoPortalRect> &out_portals,
                                const bool emit_log,
                                size_t *out_num_glass_objects)
{
  return extract_internal(scene, dscene, out_portals, emit_log, false, out_num_glass_objects);
}

void bevel_auto_portals_fill_kernel_light(const BevelAutoPortalRect &rect, KernelLight &klight)
{
  std::memset(&klight, 0, sizeof(klight));

  klight.type = LIGHT_AREA;
  klight.co = rect.center;
  klight.shader_id = SHADER_NONE;
  klight.object_id = OBJECT_NONE;
  klight.max_bounces = 0.0f;
  klight.strength[0] = 1.0f;
  klight.strength[1] = 1.0f;
  klight.strength[2] = 1.0f;
  klight.use_caustics = 0;
  klight.pad = 0;

  klight.area.axis_u = rect.axis_u;
  klight.area.len_u = rect.len_u;
  klight.area.axis_v = rect.axis_v;
  klight.area.len_v = rect.len_v;
  klight.area.dir = rect.normal;
  const float area = rect.len_u * rect.len_v;
  klight.area.invarea = (area > 0.0f) ? (1.0f / area) : 0.0f;
  klight.area.tan_half_spread = FLT_MAX;
  klight.area.normalize_spread = 0.0f;
}

CCL_NAMESPACE_END
