/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/bevel_mesh_curvature.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "scene/attribute.h"
#include "scene/mesh.h"
#include "scene/shader.h"

#include "util/map.h"
#include "util/math.h"
#include "util/param.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr float kWeldEps = 1e-6f;
constexpr float kWeldEpsSq = kWeldEps * kWeldEps;
constexpr double kWeldCellInv = 1e5; /* Cell width = 1e-5, 10x larger than weld epsilon. */
constexpr float kMinDoubleArea = 1e-12f;
constexpr float kMinEdgeLen = 1e-12f;
constexpr float kCurvedEdgeEpsRad = 1e-4f;
constexpr size_t kMaxNonManifoldEdgeFaces = 8;

std::atomic<uint64_t> g_bevel_curvature_compute_count{0};

struct CellKey {
  int64_t x;
  int64_t y;
  int64_t z;

  bool operator==(const CellKey &other) const
  {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct CellKeyHash {
  size_t operator()(const CellKey &k) const
  {
    uint64_t h = uint64_t(k.x) * 0x9e3779b97f4a7c15ULL;
    h ^= uint64_t(k.y) * 0xbf58476d1ce4e5b9ULL;
    h ^= uint64_t(k.z) * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return size_t(h);
  }
};

struct EdgeRef {
  uint64_t edge_key;
  int tri;
  int orig_v0;
  int orig_v1;
  uint8_t local_edge;

  bool operator<(const EdgeRef &other) const
  {
    if (edge_key != other.edge_key) {
      return edge_key < other.edge_key;
    }
    if (tri != other.tri) {
      return tri < other.tri;
    }
    return local_edge < other.local_edge;
  }
};

inline uint64_t fnv1a_mix_u64(uint64_t h, const uint64_t v)
{
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

inline uint32_t float_canonical_bits(const float f)
{
  const float normalized = (f == 0.0f) ? 0.0f : f;
  uint32_t bits = 0;
  std::memcpy(&bits, &normalized, sizeof(uint32_t));
  return bits;
}

inline float4 pack_hash_to_float4(const uint64_t h)
{
  return make_float4(float(h & 0xffffULL),
                     float((h >> 16) & 0xffffULL),
                     float((h >> 32) & 0xffffULL),
                     float((h >> 48) & 0xffffULL));
}

inline bool float4_exact_equal(const float4 a, const float4 b)
{
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

uint64_t compute_mesh_geometry_hash(const packed_float3 *verts,
                                    const size_t num_verts,
                                    const int *triangles,
                                    const size_t num_tris,
                                    const bool *tri_smooth,
                                    const packed_normal *corner_normals,
                                    const bool flip_normals)
{
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_mix_u64(h, uint64_t(num_verts));
  h = fnv1a_mix_u64(h, uint64_t(num_tris));
  h = fnv1a_mix_u64(h, flip_normals ? 1ULL : 0ULL);
  h = fnv1a_mix_u64(h, tri_smooth != nullptr ? 1ULL : 0ULL);
  h = fnv1a_mix_u64(h, corner_normals != nullptr ? 1ULL : 0ULL);

  for (size_t i = 0; i < num_verts; i++) {
    const float3 p = float3(verts[i]);
    const uint64_t xy = (uint64_t(float_canonical_bits(p.x)) << 32) |
                        uint64_t(float_canonical_bits(p.y));
    h = fnv1a_mix_u64(h, xy);
    h = fnv1a_mix_u64(h, uint64_t(float_canonical_bits(p.z)));
  }

  const size_t num_corners = num_tris * 3;
  for (size_t i = 0; i < num_corners; i++) {
    h = fnv1a_mix_u64(h, uint64_t(uint32_t(triangles[i])));
  }

  if (tri_smooth != nullptr) {
    uint64_t pack = 0;
    int bit = 0;
    for (size_t i = 0; i < num_tris; i++) {
      if (tri_smooth[i]) {
        pack |= (1ULL << bit);
      }
      bit++;
      if (bit == 64) {
        h = fnv1a_mix_u64(h, pack);
        pack = 0;
        bit = 0;
      }
    }
    if (bit > 0) {
      h = fnv1a_mix_u64(h, pack);
    }
  }

  if (corner_normals != nullptr) {
    for (size_t i = 0; i < num_corners; i++) {
      h = fnv1a_mix_u64(h, uint64_t(corner_normals[i].value));
    }
  }

  return h;
}

void compute_curvature_arrays_impl(const packed_float3 *verts,
                                   const size_t num_verts,
                                   const int *triangles,
                                   const size_t num_tris,
                                   const bool *tri_smooth,
                                   const packed_normal *corner_normals,
                                   const bool flip_normals,
                                   float3 *out_round_normals,
                                   float4 *out_edge_data,
                                   float *out_corner_cavity,
                                   float3 *out_edge_normals);

void compute_mesh_curvature_internal(Mesh *mesh, const bool flip_normals)
{
  if (mesh == nullptr) {
    return;
  }

  const size_t num_verts = mesh->num_verts();
  const size_t num_tris = mesh->num_triangles();
  const size_t num_corners = num_tris * 3;
  const packed_float3 *verts = mesh->get_position();
  const int *triangles = mesh->get_triangles().data();

  if (num_tris == 0 || num_verts == 0 || verts == nullptr || triangles == nullptr) {
    return;
  }

  const bool *tri_smooth = (mesh->get_smooth().size() == num_tris) ? mesh->get_smooth().data() :
                                                                     nullptr;
  const Attribute *attr_cn = mesh->attributes.find(ATTR_STD_CORNER_NORMAL);
  const packed_normal *corner_normals =
      (attr_cn != nullptr && attr_cn->element == ATTR_ELEMENT_CORNER_NORMAL &&
       size_t(attr_cn->size) == num_corners) ?
          attr_cn->data<packed_normal>() :
          nullptr;

  const ustring name_round_n("__bevel_round_n");
  const ustring name_edge_n("__bevel_edge_n");
  const ustring name_edge_data("__bevel_edge_data");
  const ustring name_edge_hash("__bevel_edge_hash");

  const uint64_t geom_hash = compute_mesh_geometry_hash(
      verts, num_verts, triangles, num_tris, tri_smooth, corner_normals, flip_normals);
  const float4 packed_hash = pack_hash_to_float4(geom_hash);

  /* Persistent-Data cache check: skip full recomputation when cached attributes and
   * geometry hash already match. */
  const Attribute *existing_round_n = mesh->attributes.find(name_round_n);
  const Attribute *existing_edge_n = mesh->attributes.find(name_edge_n);
  const Attribute *existing_edge_data = mesh->attributes.find(name_edge_data);
  const Attribute *existing_hash = mesh->attributes.find(name_edge_hash);

  if (existing_round_n != nullptr && existing_edge_n != nullptr &&
      existing_edge_data != nullptr && existing_hash != nullptr &&
      existing_round_n->element == ATTR_ELEMENT_CORNER_NORMAL &&
      existing_edge_n->element == ATTR_ELEMENT_CORNER_NORMAL &&
      existing_edge_data->element == ATTR_ELEMENT_CORNER &&
      existing_edge_data->type == TypeFloat4 && existing_hash->element == ATTR_ELEMENT_MESH &&
      existing_hash->type == TypeFloat4 && size_t(existing_round_n->size) == num_corners &&
      size_t(existing_edge_n->size) == num_corners &&
      size_t(existing_edge_data->size) == num_corners && existing_hash->size == 1 &&
      float4_exact_equal(existing_hash->data<float4>()[0], packed_hash))
  {
    return;
  }

  Attribute *attr_round_n = mesh->attributes.add(
      name_round_n, TypeNormal, ATTR_ELEMENT_CORNER_NORMAL);
  Attribute *attr_edge_n = mesh->attributes.add(
      name_edge_n, TypeNormal, ATTR_ELEMENT_CORNER_NORMAL);
  Attribute *attr_edge_data = mesh->attributes.add(
      name_edge_data, TypeFloat4, ATTR_ELEMENT_CORNER);
  Attribute *attr_hash = mesh->attributes.add(name_edge_hash, TypeFloat4, ATTR_ELEMENT_MESH);

  if (size_t(attr_round_n->size) != num_corners) {
    attr_round_n->resize(mesh, ATTR_PRIM_GEOMETRY);
  }
  if (size_t(attr_edge_n->size) != num_corners) {
    attr_edge_n->resize(mesh, ATTR_PRIM_GEOMETRY);
  }
  if (size_t(attr_edge_data->size) != num_corners) {
    attr_edge_data->resize(mesh, ATTR_PRIM_GEOMETRY);
  }
  if (attr_hash->size != 1) {
    attr_hash->resize(mesh, ATTR_PRIM_GEOMETRY);
  }

  vector<float3> round_normals(num_corners, make_float3(0.0f, 0.0f, 1.0f));
  vector<float3> edge_normals(num_corners, make_float3(0.0f, 0.0f, 1.0f));
  float4 *edge_data_dst = attr_edge_data->data_for_write<float4>();

  compute_curvature_arrays_impl(verts,
                                num_verts,
                                triangles,
                                num_tris,
                                tri_smooth,
                                corner_normals,
                                flip_normals,
                                round_normals.data(),
                                edge_data_dst,
                                nullptr,
                                edge_normals.data());

  packed_normal *round_n_dst = attr_round_n->data_for_write<packed_normal>();
  packed_normal *edge_n_dst = attr_edge_n->data_for_write<packed_normal>();
  for (size_t i = 0; i < num_corners; i++) {
    round_n_dst[i] = packed_normal(round_normals[i]);
    edge_n_dst[i] = packed_normal(edge_normals[i]);
  }

  attr_hash->data_for_write<float4>()[0] = packed_hash;

  attr_round_n->modified = true;
  attr_edge_n->modified = true;
  attr_edge_data->modified = true;
  attr_hash->modified = true;

  g_bevel_curvature_compute_count.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

BevelDihedralEdgeMetrics bevel_compute_dihedral_edge_metrics(const float3 n_a,
                                                             const float3 n_b,
                                                             const float3 centroid_a,
                                                             const float3 centroid_b,
                                                             const float altitude_a,
                                                             const float altitude_b,
                                                             const float sharp_angle_rad)
{
  BevelDihedralEdgeMetrics out;
  out.dihedral_angle = 0.0f;
  out.signed_curvature = 0.0f;
  out.cavity = 0.0f;
  out.is_sharp = false;

  if (!isfinite_safe(n_a) || !isfinite_safe(n_b) || !isfinite_safe(centroid_a) ||
      !isfinite_safe(centroid_b))
  {
    return out;
  }

  const float3 na = safe_normalize(n_a);
  const float3 nb = safe_normalize(n_b);
  if (is_zero(na) || is_zero(nb)) {
    return out;
  }

  const float cos_theta = clamp(dot(na, nb), -1.0f, 1.0f);
  const float theta = acosf(cos_theta);
  if (!isfinite(theta) || theta <= 0.0f) {
    return out;
  }

  out.dihedral_angle = theta;
  out.is_sharp = (theta > sharp_angle_rad);

  /* Symmetric convexity test:
   * On a convex ridge, `centroid_b - centroid_a` points behind `n_a`, so `s_dot < 0`.
   * On a concave valley, `centroid_b - centroid_a` points in front of `n_a`, so `s_dot > 0`. */
  const float s_dot = dot(na, centroid_b - centroid_a) + dot(nb, centroid_a - centroid_b);
  const float sign = (s_dot <= 0.0f) ? 1.0f : -1.0f;

  /* Analytical curvature: `2 * sin(theta / 2) / d_perp`.
   * On a regular cylinder of radius R with N sides, `d_perp = 0.5 * (h_a + h_b) = 2 * R * sin(theta/2)`,
   * yielding `signed_curvature == +1 / R` exactly. */
  const float avg_alt = 0.5f * (max(altitude_a, 0.0f) + max(altitude_b, 0.0f));
  const float denom = max(avg_alt, 1e-6f);
  const float kappa = sign * (2.0f * sinf(0.5f * theta)) / denom;
  out.signed_curvature = isfinite(kappa) ? kappa : 0.0f;

  /* Short-range ambient cavity in [0, 1]: 0 on convex/flat edges, theta / pi in concave creases. */
  out.cavity = (sign < 0.0f) ? saturatef(theta * M_1_PI_F) : 0.0f;
  return out;
}

void bevel_compute_triangle_edge_data(const float3 p0,
                                      const float3 p1,
                                      const float3 p2,
                                      const bool edge_sharp[3],
                                      const float corner_curvature[3],
                                      float4 out_edge_data[3])
{
  const float c0 = isfinite(corner_curvature[0]) ? corner_curvature[0] : 0.0f;
  const float c1 = isfinite(corner_curvature[1]) ? corner_curvature[1] : 0.0f;
  const float c2 = isfinite(corner_curvature[2]) ? corner_curvature[2] : 0.0f;

  if (!isfinite_safe(p0) || !isfinite_safe(p1) || !isfinite_safe(p2)) {
    out_edge_data[0] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c0);
    out_edge_data[1] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c1);
    out_edge_data[2] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c2);
    return;
  }

  const float double_area = len(cross(p1 - p0, p2 - p0));
  if (!isfinite(double_area) || double_area <= kMinDoubleArea) {
    out_edge_data[0] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c0);
    out_edge_data[1] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c1);
    out_edge_data[2] = make_float4(
        BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, c2);
    return;
  }

  const float l0 = len(p2 - p1); /* Edge opposite corner 0. */
  const float l1 = len(p0 - p2); /* Edge opposite corner 1. */
  const float l2 = len(p1 - p0); /* Edge opposite corner 2. */

  const bool s0 = edge_sharp[0] && (l0 > kMinEdgeLen);
  const bool s1 = edge_sharp[1] && (l1 > kMinEdgeLen);
  const bool s2 = edge_sharp[2] && (l2 > kMinEdgeLen);

  const float h0 = s0 ? (double_area / l0) : BEVEL_EDGE_DIST_NONE;
  const float h1 = s1 ? (double_area / l1) : BEVEL_EDGE_DIST_NONE;
  const float h2 = s2 ? (double_area / l2) : BEVEL_EDGE_DIST_NONE;

  /* When an edge k is sharp, corner k receives altitude h_k and the two corners on edge k
   * receive 0.0f so linear barycentric interpolation yields exact perpendicular distance b_k * h_k.
   * When edge k is NOT sharp, all three corners receive BEVEL_EDGE_DIST_NONE so interpolation
   * stays constant at BEVEL_EDGE_DIST_NONE everywhere (including along the non-sharp edge). */
  out_edge_data[0] = make_float4(
      s0 ? h0 : BEVEL_EDGE_DIST_NONE,
      s1 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      s2 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      c0);
  out_edge_data[1] = make_float4(
      s0 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      s1 ? h1 : BEVEL_EDGE_DIST_NONE,
      s2 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      c1);
  out_edge_data[2] = make_float4(
      s0 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      s1 ? 0.0f : BEVEL_EDGE_DIST_NONE,
      s2 ? h2 : BEVEL_EDGE_DIST_NONE,
      c2);
}

namespace {

void compute_curvature_arrays_impl(const packed_float3 *verts,
                                   const size_t num_verts,
                                   const int *triangles,
                                   const size_t num_tris,
                                   const bool *tri_smooth,
                                   const packed_normal *corner_normals,
                                   const bool flip_normals,
                                   float3 *out_round_normals,
                                   float4 *out_edge_data,
                                   float *out_corner_cavity,
                                   float3 *out_edge_normals)
{
  const size_t num_corners = num_tris * 3;
  if (num_tris == 0 || out_round_normals == nullptr || out_edge_data == nullptr) {
    return;
  }

  if (num_verts == 0 || verts == nullptr || triangles == nullptr) {
    for (size_t i = 0; i < num_corners; i++) {
      out_round_normals[i] = make_float3(0.0f, 0.0f, 1.0f);
      if (out_edge_normals != nullptr) {
        out_edge_normals[i] = make_float3(0.0f, 0.0f, 1.0f);
      }
      out_edge_data[i] = make_float4(
          BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, 0.0f);
      if (out_corner_cavity != nullptr) {
        out_corner_cavity[i] = 0.0f;
      }
    }
    return;
  }

  /* Step 1: Deterministic spatial vertex welding within kWeldEps (1e-6) so split-normal
   * hard edges and UV seams are detected as shared dihedral edges. */
  vector<int> weld_id(num_verts, -1);
  vector<float3> weld_pos;
  weld_pos.reserve(num_verts);

  unordered_map<CellKey, vector<int>, CellKeyHash> spatial_grid;
  spatial_grid.reserve(num_verts);

  for (size_t v = 0; v < num_verts; v++) {
    const float3 p = float3(verts[v]);
    if (!isfinite_safe(p) || fabsf(p.x) > 1e9f || fabsf(p.y) > 1e9f || fabsf(p.z) > 1e9f) {
      const int id = int(weld_pos.size());
      weld_pos.push_back(isfinite_safe(p) ? p : zero_float3());
      weld_id[v] = id;
      continue;
    }

    const double sx = double(p.x) * kWeldCellInv;
    const double sy = double(p.y) * kWeldCellInv;
    const double sz = double(p.z) * kWeldCellInv;
    const int64_t ix = int64_t(std::floor(sx));
    const int64_t iy = int64_t(std::floor(sy));
    const int64_t iz = int64_t(std::floor(sz));

    const double fx = sx - double(ix);
    const double fy = sy - double(iy);
    const double fz = sz - double(iz);

    const int dx_min = (fx < 0.11) ? -1 : 0;
    const int dx_max = (fx > 0.89) ? 1 : 0;
    const int dy_min = (fy < 0.11) ? -1 : 0;
    const int dy_max = (fy > 0.89) ? 1 : 0;
    const int dz_min = (fz < 0.11) ? -1 : 0;
    const int dz_max = (fz > 0.89) ? 1 : 0;

    int found = -1;
    for (int dx = dx_min; dx <= dx_max && found < 0; dx++) {
      for (int dy = dy_min; dy <= dy_max && found < 0; dy++) {
        for (int dz = dz_min; dz <= dz_max && found < 0; dz++) {
          const auto it = spatial_grid.find(CellKey{ix + dx, iy + dy, iz + dz});
          if (it == spatial_grid.end()) {
            continue;
          }
          for (const int cand : it->second) {
            if (len_squared(p - weld_pos[cand]) <= kWeldEpsSq) {
              found = cand;
              break;
            }
          }
        }
      }
    }

    if (found >= 0) {
      weld_id[v] = found;
    }
    else {
      const int id = int(weld_pos.size());
      weld_pos.push_back(p);
      weld_id[v] = id;
      spatial_grid[CellKey{ix, iy, iz}].push_back(id);
    }
  }

  const size_t num_welded = weld_pos.size();

  /* Step 2: Per-triangle safe geometric normals, areas, centroids, and angle-weighted
   * welded vertex normals (triangulation-diagonal independent on quads/cubes). */
  vector<uint8_t> tri_valid(num_tris, 0);
  vector<float3> tri_normal(num_tris, make_float3(0.0f, 0.0f, 1.0f));
  vector<float> tri_area(num_tris, 0.0f);
  vector<float3> tri_centroid(num_tris, zero_float3());
  vector<float3> weld_normal_sum(num_welded, zero_float3());

  vector<EdgeRef> edge_refs;
  edge_refs.reserve(num_corners);

  for (size_t t = 0; t < num_tris; t++) {
    const int v0 = triangles[t * 3 + 0];
    const int v1 = triangles[t * 3 + 1];
    const int v2 = triangles[t * 3 + 2];

    if (v0 < 0 || v1 < 0 || v2 < 0 || size_t(v0) >= num_verts || size_t(v1) >= num_verts ||
        size_t(v2) >= num_verts)
    {
      continue;
    }

    const float3 p0 = float3(verts[v0]);
    const float3 p1 = float3(verts[v1]);
    const float3 p2 = float3(verts[v2]);
    if (!isfinite_safe(p0) || !isfinite_safe(p1) || !isfinite_safe(p2)) {
      continue;
    }

    float3 raw_n = cross(p1 - p0, p2 - p0);
    if (flip_normals) {
      raw_n = -raw_n;
    }
    const float double_area = len(raw_n);
    if (!isfinite(double_area) || double_area <= kMinDoubleArea) {
      continue;
    }

    const float3 fN = raw_n / double_area;
    tri_valid[t] = 1;
    tri_normal[t] = fN;
    tri_area[t] = 0.5f * double_area;
    tri_centroid[t] = (p0 + p1 + p2) * (1.0f / 3.0f);

    /* Corner angles for triangulation-invariant angle-weighted vertex normals. */
    const float3 d01 = safe_normalize(p1 - p0);
    const float3 d02 = safe_normalize(p2 - p0);
    const float3 d12 = safe_normalize(p2 - p1);
    const float ang0 = acosf(clamp(dot(d01, d02), -1.0f, 1.0f));
    const float ang1 = acosf(clamp(dot(d12, -d01), -1.0f, 1.0f));
    const float ang2 = max(0.0f, M_PI_F - ang0 - ang1);

    const int w0 = weld_id[v0];
    const int w1 = weld_id[v1];
    const int w2 = weld_id[v2];
    weld_normal_sum[w0] += fN * ang0;
    weld_normal_sum[w1] += fN * ang1;
    weld_normal_sum[w2] += fN * ang2;

    /* Record the 3 edges opposite corners 0, 1, 2 using canonical welded keys. */
    const int orig_a[3] = {v1, v2, v0};
    const int orig_b[3] = {v2, v0, v1};
    const int weld_a[3] = {w1, w2, w0};
    const int weld_b[3] = {w2, w0, w1};

    for (int e = 0; e < 3; e++) {
      if (weld_a[e] == weld_b[e]) {
        continue;
      }
      const uint32_t wa = uint32_t(min(weld_a[e], weld_b[e]));
      const uint32_t wb = uint32_t(max(weld_a[e], weld_b[e]));
      const uint64_t key = (uint64_t(wa) << 32) | uint64_t(wb);
      edge_refs.push_back(EdgeRef{key, int(t), orig_a[e], orig_b[e], uint8_t(e)});
    }
  }

  /* Step 3: Sort canonical welded edges and analyze all interior dihedral creases. */
  std::sort(edge_refs.begin(), edge_refs.end());

  vector<uint8_t> tri_edge_sharp(num_corners, 0);
  vector<float3> tri_edge_adj_n_sum(out_edge_normals != nullptr ? num_corners : 0, zero_float3());
  vector<float> weld_curv_sum(num_welded, 0.0f);
  vector<float> weld_curv_weight(num_welded, 0.0f);
  vector<float> weld_cavity_max(num_welded, 0.0f);

  const size_t num_edge_refs = edge_refs.size();
  size_t run_start = 0;
  while (run_start < num_edge_refs) {
    const uint64_t key = edge_refs[run_start].edge_key;
    size_t run_end = run_start + 1;
    while (run_end < num_edge_refs && edge_refs[run_end].edge_key == key) {
      run_end++;
    }

    const size_t count = run_end - run_start;
    if (count >= 2) {
      const int wa = int(key >> 32);
      const int wb = int(key & 0xffffffffULL);
      const float edge_len = len(weld_pos[wb] - weld_pos[wa]);

      if (isfinite(edge_len) && edge_len > kMinEdgeLen) {
        const size_t pair_end = min(run_end, run_start + kMaxNonManifoldEdgeFaces);
        for (size_t i = run_start; i < pair_end; i++) {
          const EdgeRef &ref_a = edge_refs[i];
          const int ta = ref_a.tri;
          const float h_a = (2.0f * tri_area[ta]) / edge_len;

          for (size_t j = i + 1; j < pair_end; j++) {
            const EdgeRef &ref_b = edge_refs[j];
            const int tb = ref_b.tri;
            if (ta == tb) {
              continue;
            }

            const float h_b = (2.0f * tri_area[tb]) / edge_len;

            /* Detect whether adjacent faces share unwelded vertices and continuous corner normals
             * (smooth continuous edge) or are split along a hard/Auto-Smooth/UV-split normal seam. */
            const bool shared_unwelded =
                (ref_a.orig_v0 == ref_b.orig_v0 && ref_a.orig_v1 == ref_b.orig_v1) ||
                (ref_a.orig_v0 == ref_b.orig_v1 && ref_a.orig_v1 == ref_b.orig_v0);
            bool corner_normals_continuous = true;
            if (corner_normals != nullptr) {
              const int a_c0 = (int(ref_a.local_edge) + 1) % 3;
              const int a_c1 = (int(ref_a.local_edge) + 2) % 3;
              const int b_c0 = (int(ref_b.local_edge) + 1) % 3;
              const int b_c1 = (int(ref_b.local_edge) + 2) % 3;
              const bool same_order = (weld_id[ref_a.orig_v0] == weld_id[ref_b.orig_v0]);
              const int b_match0 = same_order ? b_c0 : b_c1;
              const int b_match1 = same_order ? b_c1 : b_c0;
              const float3 na0 = safe_normalize(corner_normals[size_t(ta) * 3 + a_c0].decode());
              const float3 nb0 = safe_normalize(
                  corner_normals[size_t(tb) * 3 + b_match0].decode());
              const float3 na1 = safe_normalize(corner_normals[size_t(ta) * 3 + a_c1].decode());
              const float3 nb1 = safe_normalize(
                  corner_normals[size_t(tb) * 3 + b_match1].decode());
              const float kCornerNormalSmoothCos = cosf(BEVEL_SHARP_DIHEDRAL_RAD);
              if (dot(na0, nb0) < kCornerNormalSmoothCos ||
                  dot(na1, nb1) < kCornerNormalSmoothCos)
              {
                corner_normals_continuous = false;
              }
            }
            const bool both_smooth = (tri_smooth != nullptr) && tri_smooth[ta] && tri_smooth[tb] &&
                                     shared_unwelded && corner_normals_continuous;
            const float sharp_thresh = both_smooth ? BEVEL_SMOOTH_SHARP_DIHEDRAL_RAD :
                                                     BEVEL_SHARP_DIHEDRAL_RAD;

            const BevelDihedralEdgeMetrics metrics = bevel_compute_dihedral_edge_metrics(
                tri_normal[ta],
                tri_normal[tb],
                tri_centroid[ta],
                tri_centroid[tb],
                h_a,
                h_b,
                sharp_thresh);

            if (metrics.is_sharp) {
              const size_t edge_a = size_t(ta) * 3 + ref_a.local_edge;
              const size_t edge_b = size_t(tb) * 3 + ref_b.local_edge;
              tri_edge_sharp[edge_a] = 1;
              tri_edge_sharp[edge_b] = 1;
              if (out_edge_normals != nullptr) {
                tri_edge_adj_n_sum[edge_a] += tri_normal[tb];
                tri_edge_adj_n_sum[edge_b] += tri_normal[ta];
              }
            }

            if (metrics.dihedral_angle > kCurvedEdgeEpsRad) {
              weld_curv_sum[wa] += metrics.signed_curvature * edge_len;
              weld_curv_weight[wa] += edge_len;
              weld_curv_sum[wb] += metrics.signed_curvature * edge_len;
              weld_curv_weight[wb] += edge_len;

              if (metrics.cavity > weld_cavity_max[wa]) {
                weld_cavity_max[wa] = metrics.cavity;
              }
              if (metrics.cavity > weld_cavity_max[wb]) {
                weld_cavity_max[wb] = metrics.cavity;
              }
            }
          }
        }
      }
    }

    run_start = run_end;
  }

  vector<float> weld_curvature(num_welded, 0.0f);
  for (size_t w = 0; w < num_welded; w++) {
    if (weld_curv_weight[w] > kMinEdgeLen) {
      const float k = weld_curv_sum[w] / weld_curv_weight[w];
      weld_curvature[w] = isfinite(k) ? k : 0.0f;
    }
  }

  /* Step 4: Populate per-corner rounded normals, per-edge dihedral normals, edge distances,
   * curvature, and cavity. */
  for (size_t t = 0; t < num_tris; t++) {
    const size_t base = t * 3;
    if (!tri_valid[t]) {
      for (int c = 0; c < 3; c++) {
        out_round_normals[base + c] = make_float3(0.0f, 0.0f, 1.0f);
        if (out_edge_normals != nullptr) {
          out_edge_normals[base + c] = make_float3(0.0f, 0.0f, 1.0f);
        }
        out_edge_data[base + c] = make_float4(
            BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, BEVEL_EDGE_DIST_NONE, 0.0f);
        if (out_corner_cavity != nullptr) {
          out_corner_cavity[base + c] = 0.0f;
        }
      }
      continue;
    }

    const int v0 = triangles[base + 0];
    const int v1 = triangles[base + 1];
    const int v2 = triangles[base + 2];
    const int w[3] = {weld_id[v0], weld_id[v1], weld_id[v2]};
    const float3 fN = tri_normal[t];

    float corner_curv[3];
    for (int c = 0; c < 3; c++) {
      float3 rn = safe_normalize_fallback(weld_normal_sum[w[c]], fN);
      /* Guard against 180-degree folded / inverted non-manifold seams flipping hemispheres. */
      if (dot(rn, fN) < 0.1f) {
        rn = safe_normalize_fallback(rn + fN, fN);
      }
      out_round_normals[base + c] = rn;
      corner_curv[c] = weld_curvature[w[c]];
      if (out_corner_cavity != nullptr) {
        out_corner_cavity[base + c] = saturatef(weld_cavity_max[w[c]]);
      }

      if (out_edge_normals != nullptr) {
        if (tri_edge_sharp[base + c] != 0) {
          const float3 adj_n = safe_normalize_fallback(tri_edge_adj_n_sum[base + c], fN);
          float3 en = safe_normalize_fallback(fN + adj_n, fN);
          if (dot(en, fN) < 0.1f) {
            en = safe_normalize_fallback(en + fN, fN);
          }
          out_edge_normals[base + c] = en;
        }
        else {
          out_edge_normals[base + c] = fN;
        }
      }
    }

    const bool edge_sharp[3] = {tri_edge_sharp[base + 0] != 0,
                                tri_edge_sharp[base + 1] != 0,
                                tri_edge_sharp[base + 2] != 0};
    bevel_compute_triangle_edge_data(
        float3(verts[v0]), float3(verts[v1]), float3(verts[v2]), edge_sharp, corner_curv, &out_edge_data[base]);
  }
}

}  // namespace

void bevel_mesh_curvature_compute_arrays(const packed_float3 *verts,
                                         const size_t num_verts,
                                         const int *triangles,
                                         const size_t num_tris,
                                         const bool *tri_smooth,
                                         const bool flip_normals,
                                         float3 *out_round_normals,
                                         float4 *out_edge_data,
                                         float *out_corner_cavity,
                                         float3 *out_edge_normals)
{
  compute_curvature_arrays_impl(verts,
                                num_verts,
                                triangles,
                                num_tris,
                                tri_smooth,
                                nullptr,
                                flip_normals,
                                out_round_normals,
                                out_edge_data,
                                out_corner_cavity,
                                out_edge_normals);
}

bool bevel_mesh_curvature_shader_needs(const Shader *shader, const bool bevel_enabled)
{
  if (!bevel_enabled || shader == nullptr) {
    return false;
  }
  if (shader->get_bevel_round_edges_cache()) {
    return true;
  }
  return shader->attributes.find(ustring("__bevel_round_n")) ||
         shader->attributes.find(ustring("__bevel_edge_n")) ||
         shader->attributes.find(ustring("__bevel_edge_data"));
}

bool bevel_mesh_curvature_mesh_needs(const Mesh *mesh, const bool bevel_enabled)
{
  if (!bevel_enabled || mesh == nullptr) {
    return false;
  }
  for (const Node *node : mesh->get_used_shaders()) {
    const Shader *shader = static_cast<const Shader *>(node);
    if (bevel_mesh_curvature_shader_needs(shader, bevel_enabled)) {
      return true;
    }
  }
  return false;
}

void bevel_mesh_curvature_compute(Mesh *mesh)
{
  if (mesh == nullptr) {
    return;
  }
  compute_mesh_curvature_internal(mesh, mesh->transform_negative_scaled);
}

void bevel_mesh_curvature_recompute_if_present(Mesh *mesh, const bool flip_normals)
{
  if (mesh == nullptr) {
    return;
  }
  if (mesh->attributes.find(ustring("__bevel_round_n")) == nullptr &&
      mesh->attributes.find(ustring("__bevel_edge_n")) == nullptr &&
      mesh->attributes.find(ustring("__bevel_edge_data")) == nullptr)
  {
    return;
  }
  compute_mesh_curvature_internal(mesh, flip_normals);
}

uint64_t bevel_mesh_curvature_compute_count()
{
  return g_bevel_curvature_compute_count.load(std::memory_order_relaxed);
}

CCL_NAMESPACE_END
