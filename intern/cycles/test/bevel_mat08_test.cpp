/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "kernel/device/cpu/globals.h"
#include "kernel/features.h"
#include "kernel/svm/bevel_round_edges.h"
#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"
#include "scene/attribute.h"
#include "scene/bevel_mesh_curvature.h"
#include "scene/mesh.h"
#include "scene/shader_nodes.h"
#include "test/bevel_test_util.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Build a cube of side length `side` centered at the origin using 24 split vertices
 * (4 unique vertices per face, 12 triangles) to exercise welded split-normal detection. */
void build_split_vertex_cube(const float side,
                             std::vector<packed_float3> &verts,
                             std::vector<int> &tris)
{
  const float h = 0.5f * side;
  const float3 face_quads[6][4] = {
      /* +Z */
      {make_float3(-h, -h, h),
       make_float3(h, -h, h),
       make_float3(h, h, h),
       make_float3(-h, h, h)},
      /* -Z */
      {make_float3(-h, h, -h),
       make_float3(h, h, -h),
       make_float3(h, -h, -h),
       make_float3(-h, -h, -h)},
      /* +X */
      {make_float3(h, -h, -h),
       make_float3(h, h, -h),
       make_float3(h, h, h),
       make_float3(h, -h, h)},
      /* -X */
      {make_float3(-h, h, -h),
       make_float3(-h, -h, -h),
       make_float3(-h, -h, h),
       make_float3(-h, h, h)},
      /* +Y */
      {make_float3(h, h, -h),
       make_float3(-h, h, -h),
       make_float3(-h, h, h),
       make_float3(h, h, h)},
      /* -Y */
      {make_float3(-h, -h, -h),
       make_float3(h, -h, -h),
       make_float3(h, -h, h),
       make_float3(-h, -h, h)},
  };

  verts.clear();
  tris.clear();
  for (int f = 0; f < 6; f++) {
    const int base = int(verts.size());
    for (int k = 0; k < 4; k++) {
      verts.push_back(packed_float3(face_quads[f][k]));
    }
    tris.push_back(base + 0);
    tris.push_back(base + 1);
    tris.push_back(base + 2);

    tris.push_back(base + 0);
    tris.push_back(base + 2);
    tris.push_back(base + 3);
  }
}

/* Build an open cylinder of radius `radius`, height `height`, and `segments` radial sides. */
void build_open_cylinder(const float radius,
                         const float height,
                         const int segments,
                         std::vector<packed_float3> &verts,
                         std::vector<int> &tris)
{
  verts.clear();
  tris.clear();
  const float z0 = -0.5f * height;
  const float z1 = 0.5f * height;

  for (int i = 0; i < segments; i++) {
    const float a = M_2PI_F * float(i) / float(segments);
    const float x = radius * cosf(a);
    const float y = radius * sinf(a);
    verts.push_back(packed_float3(make_float3(x, y, z0)));
    verts.push_back(packed_float3(make_float3(x, y, z1)));
  }

  for (int i = 0; i < segments; i++) {
    const int next = (i + 1) % segments;
    const int b0 = i * 2 + 0;
    const int t0 = i * 2 + 1;
    const int b1 = next * 2 + 0;
    const int t1 = next * 2 + 1;

    tris.push_back(b0);
    tris.push_back(b1);
    tris.push_back(t1);

    tris.push_back(b0);
    tris.push_back(t1);
    tris.push_back(t0);
  }
}

/* Minimal CPU kernel fixture for testing `bevel_round_edges_eval` & `bevel_svm_node_round_edges`. */
struct RoundEdgesKernelFixture {
  std::vector<KernelObject> objects;
  std::vector<AttributeMap> attr_map;
  std::vector<packed_normal> attr_normals;
  std::vector<float4> attr_float4s;
  KernelGlobalsCPU base_kg;
  Profiler profiler;
  unique_ptr<ThreadKernelGlobalsCPU> tkg;

  explicit RoundEdgesKernelFixture(const bool mat08_active) : objects(1)
  {
    std::memset(objects.data(), 0, sizeof(KernelObject) * objects.size());
    objects[0].tfm = transform_identity();
    objects[0].itfm = transform_identity();
    objects[0].attribute_map_offset = 0;

    base_kg.data.kernel_features = mat08_active ? KERNEL_FEATURE_BEVEL_MAT08 : 0ULL;
  }

  void finalize()
  {
    base_kg.objects.data = objects.data();
    base_kg.objects.width = int(objects.size());
    base_kg.attributes_map.data = attr_map.data();
    base_kg.attributes_map.width = int(attr_map.size());
    base_kg.attributes_normal.data = attr_normals.data();
    base_kg.attributes_normal.width = int(attr_normals.size());
    base_kg.attributes_float4.data = attr_float4s.data();
    base_kg.attributes_float4.width = int(attr_float4s.size());

    tkg = make_unique<ThreadKernelGlobalsCPU>(base_kg, nullptr, profiler, 0);
  }

  KernelGlobals kg() const
  {
    return tkg.get();
  }
};

}  // namespace

TEST(bevel_mat08, PlumbingAndActiveFlag)
{
  EXPECT_FALSE(bevel_mesh_curvature_shader_needs(nullptr, true));
  EXPECT_FALSE(bevel_mesh_curvature_mesh_needs(nullptr, true));

  /* Stock `SVMNodeBevel` must remain 100% untouched (8 bytes). */
  EXPECT_EQ(sizeof(SVMNodeBevel), 8u);
  EXPECT_EQ(sizeof(SVMNodeBevel) % sizeof(uint), 0u);

  /* Dedicated `SVMNodeBevelRoundEdges` must be exactly 20 bytes (5 `uint`s) and occupy
   * the repurposed `NODE_PAD1` slot (`NODE_NONE + 1`) with zero shift to stock opcodes. */
  EXPECT_EQ(sizeof(SVMNodeBevelRoundEdges), 20u);
  EXPECT_LE(alignof(SVMNodeBevelRoundEdges), alignof(uint));
  EXPECT_EQ(uint(NODE_BEVEL_ROUND_EDGES), uint(NODE_NONE) + 1u);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_MAT08, (1ULL << 53ULL));
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_MAT08, 0ULL);

  /* Non-raytrace invariant: ray-free `BevelNode` must request `KERNEL_FEATURE_BEVEL_MAT08` and
   * NEVER `KERNEL_FEATURE_NODE_RAYTRACE` (keeping shaders off `SD_HAS_RAYTRACE` /
   * `SHADE_SURFACE_RAYTRACE`). Stock `BevelNode` keeps `KERNEL_FEATURE_NODE_RAYTRACE`. */
  BevelNode node;
  EXPECT_FALSE(node.get_bevel_ray_free());
  EXPECT_TRUE(node.get_bevel_same_object_only());
  EXPECT_EQ(node.get_feature(), KERNEL_FEATURE_NODE_RAYTRACE);
  EXPECT_FALSE(node.has_attribute_dependency());

  node.set_bevel_ray_free(true);
  EXPECT_EQ(node.get_feature(), KERNEL_FEATURE_BEVEL_MAT08);
  EXPECT_EQ(node.get_feature() & KERNEL_FEATURE_NODE_RAYTRACE, 0ULL);
  EXPECT_TRUE(node.has_attribute_dependency());

  RoundEdgesKernelFixture off_fix(false);
  off_fix.finalize();
  EXPECT_FALSE(bevel_round_edges_is_active(off_fix.kg(), BEVEL_NODE_FLAG_RAY_FREE));

  RoundEdgesKernelFixture on_fix(true);
  on_fix.finalize();
  EXPECT_FALSE(bevel_round_edges_is_active(on_fix.kg(), BEVEL_NODE_FLAG_NONE));
  EXPECT_TRUE(bevel_round_edges_is_active(on_fix.kg(), BEVEL_NODE_FLAG_RAY_FREE));
}

TEST(bevel_mat08, AnalyticalCubeCurvatureAndEdgeDistance)
{
  const float side = 2.0f;
  std::vector<packed_float3> verts;
  std::vector<int> tris;
  build_split_vertex_cube(side, verts, tris);

  const size_t num_tris = tris.size() / 3;
  const size_t num_corners = tris.size();
  std::vector<float3> round_n(num_corners);
  std::vector<float4> edge_data(num_corners);
  std::vector<float> cavity(num_corners);

  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      num_tris,
                                      nullptr,
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      cavity.data());

  const float expected_curv = sqrtf(2.0f) / side;
  for (size_t c = 0; c < num_corners; c++) {
    ASSERT_TRUE(bevel_is_finite(round_n[c]));
    EXPECT_NEAR(len(round_n[c]), 1.0f, 1e-4f);

    /* Every corner on the cube must point symmetrically along (+-1, +-1, +-1)/sqrt(3),
     * proving split-vertex welding AND triangulation-diagonal-invariant angle weighting. */
    const float3 p = float3(verts[tris[c]]);
    const float3 expected_n = normalize(p);
    EXPECT_NEAR(dot(round_n[c], expected_n), 1.0f, 1e-4f);

    EXPECT_NEAR(edge_data[c].w, expected_curv, 1e-4f);
    EXPECT_NEAR(cavity[c], 0.0f, 1e-6f);
  }

  /* Verify exact barycentric edge distance on +Z face triangle 0:
   * v0=(-1,-1,1), v1=(+1,-1,1), v2=(+1,+1,1).
   * Edge 0 (v1-v2, +X): sharp, h0 = 2.0.
   * Edge 1 (v2-v0, diagonal): NOT sharp, 1e6 at all 3 corners.
   * Edge 2 (v0-v1, -Y): sharp, h2 = 2.0. */
  const float4 f0 = edge_data[0];
  const float4 f1 = edge_data[1];
  const float4 f2 = edge_data[2];

  /* Midpoint of the diagonal: u=0, v=0.5 -> P = (0, 0, 1). Distance to +X and -Y is 1.0. */
  {
    const float u = 0.0f;
    const float v = 0.5f;
    const float4 d = (1.0f - u - v) * f0 + u * f1 + v * f2;
    const float min_d = fminf(d.x, fminf(d.y, d.z));
    EXPECT_GT(d.y, 1e5f);
    EXPECT_NEAR(min_d, 1.0f, 1e-5f);
  }

  /* Point 0.03 from +X edge, y=0: P = (0.97, 0, 1) -> b0=0.015, b1=0.485, b2=0.5. */
  {
    const float u = 0.485f;
    const float v = 0.5f;
    const float4 d = (1.0f - u - v) * f0 + u * f1 + v * f2;
    const float min_d = fminf(d.x, fminf(d.y, d.z));
    EXPECT_NEAR(min_d, 0.03f, 1e-5f);
  }

  /* Point near (+1,-1,1) corner: 0.02 from +X edge, 0.05 from -Y edge -> b0=0.01, b2=0.025. */
  {
    const float u = 1.0f - 0.01f - 0.025f;
    const float v = 0.025f;
    const float4 d = (1.0f - u - v) * f0 + u * f1 + v * f2;
    const float min_d = fminf(d.x, fminf(d.y, d.z));
    EXPECT_NEAR(min_d, 0.02f, 1e-5f);
  }
}

TEST(bevel_mat08, AnalyticalCylinderCurvature)
{
  const float radius = 2.5f;
  const float height = 3.0f;
  const int segments = 32;

  std::vector<packed_float3> verts;
  std::vector<int> tris;
  build_open_cylinder(radius, height, segments, verts, tris);

  const size_t num_tris = tris.size() / 3;
  const size_t num_corners = tris.size();
  std::vector<float3> round_n(num_corners);
  std::vector<float4> edge_data(num_corners);
  std::vector<float> cavity(num_corners);

  /* Flat-shaded cylinder: 11.25 deg side seams are sharp creases, analytical curvature == +1/R. */
  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      num_tris,
                                      nullptr,
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      cavity.data());

  const float expected_curv = 1.0f / radius;
  int sharp_edge_count = 0;
  for (size_t c = 0; c < num_corners; c++) {
    ASSERT_TRUE(bevel_is_finite(round_n[c]));
    EXPECT_NEAR(len(round_n[c]), 1.0f, 1e-4f);
    EXPECT_NEAR(edge_data[c].w, expected_curv, 1e-4f);
    EXPECT_NEAR(cavity[c], 0.0f, 1e-6f);
    if (edge_data[c].x < 1e5f || edge_data[c].y < 1e5f || edge_data[c].z < 1e5f) {
      sharp_edge_count++;
    }
  }
  EXPECT_GT(sharp_edge_count, 0);

  /* Smooth-shaded 32-segment cylinder: side walls (11.25 deg < 20 deg) do not trigger false
   * bevel facet lines, while curvature still evaluates to exact +1/R. */
  std::vector<bool> smooth_vec(num_tris, true);
  std::unique_ptr<bool[]> smooth_arr(new bool[num_tris]);
  for (size_t t = 0; t < num_tris; t++) {
    smooth_arr[t] = smooth_vec[t];
  }
  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      num_tris,
                                      smooth_arr.get(),
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      cavity.data());

  for (size_t c = 0; c < num_corners; c++) {
    EXPECT_NEAR(edge_data[c].w, expected_curv, 1e-4f);
    EXPECT_GT(edge_data[c].x, 1e5f);
    EXPECT_GT(edge_data[c].y, 1e5f);
    EXPECT_GT(edge_data[c].z, 1e5f);
  }
}

TEST(bevel_mat08, ConcaveVsConvexDihedralSignAndCavity)
{
  /* Convex 90-degree outer ridge (top +Z face meeting right +X face along x=1, z=1). */
  const BevelDihedralEdgeMetrics convex = bevel_compute_dihedral_edge_metrics(
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(1.0f, 0.0f, 0.0f),
      make_float3(0.5f, 0.5f, 1.0f),
      make_float3(1.0f, 0.5f, 0.5f),
      1.0f,
      1.0f,
      BEVEL_SHARP_DIHEDRAL_RAD);

  EXPECT_TRUE(convex.is_sharp);
  EXPECT_NEAR(convex.dihedral_angle, M_PI_2_F, 1e-5f);
  EXPECT_NEAR(convex.signed_curvature, sqrtf(2.0f), 1e-4f);
  EXPECT_NEAR(convex.cavity, 0.0f, 1e-6f);

  /* Concave 90-degree L-bracket valley (floor z=0, x>0 meeting wall x=0, z>0). */
  const BevelDihedralEdgeMetrics concave = bevel_compute_dihedral_edge_metrics(
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(1.0f, 0.0f, 0.0f),
      make_float3(0.5f, 0.5f, 0.0f),
      make_float3(0.0f, 0.5f, 0.5f),
      1.0f,
      1.0f,
      BEVEL_SHARP_DIHEDRAL_RAD);

  EXPECT_TRUE(concave.is_sharp);
  EXPECT_NEAR(concave.dihedral_angle, M_PI_2_F, 1e-5f);
  EXPECT_NEAR(concave.signed_curvature, -sqrtf(2.0f), 1e-4f);
  EXPECT_NEAR(concave.cavity, 0.5f, 1e-5f);

  /* Flat coplanar faces. */
  const BevelDihedralEdgeMetrics flat = bevel_compute_dihedral_edge_metrics(
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(0.5f, 0.5f, 0.0f),
      make_float3(1.5f, 0.5f, 0.0f),
      1.0f,
      1.0f,
      BEVEL_SHARP_DIHEDRAL_RAD);

  EXPECT_FALSE(flat.is_sharp);
  EXPECT_NEAR(flat.signed_curvature, 0.0f, 1e-6f);
  EXPECT_NEAR(flat.cavity, 0.0f, 1e-6f);

  /* End-to-end 2-triangle concave L-valley continuity check. */
  const std::vector<packed_float3> verts = {
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)), /* 0: valley start */
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)), /* 1: valley end */
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)), /* 2: floor +X */
      packed_float3(make_float3(0.0f, 0.0f, 1.0f)), /* 3: wall +Z */
  };
  /* Tri 0 (floor, normal +Z): (0, 2, 1); Tri 1 (wall, normal +X): (0, 1, 3). */
  const std::vector<int> tris = {0, 2, 1, 0, 1, 3};
  std::vector<float3> round_n(6);
  std::vector<float4> edge_data(6);
  std::vector<float> cavity(6);

  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      2,
                                      nullptr,
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      cavity.data());

  const float3 bisector = normalize(make_float3(1.0f, 0.0f, 1.0f));
  /* Both triangles must share the exact same 45-degree bisector along the valley edge. */
  EXPECT_NEAR(dot(round_n[0], bisector), 1.0f, 1e-4f);
  EXPECT_NEAR(dot(round_n[3], bisector), 1.0f, 1e-4f);
  /* Concave curvature is strictly negative and cavity is ~0.5 along valley vertices. */
  EXPECT_LT(edge_data[0].w, -0.5f);
  EXPECT_NEAR(cavity[0], 0.5f, 1e-4f);
}

TEST(bevel_mat08, ZeroAreaDegenerateAndNonManifoldStability)
{
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  const std::vector<packed_float3> verts = {
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)), /* 0 */
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)), /* 1 */
      packed_float3(make_float3(0.5f, 0.0f, 0.0f)), /* 2: collinear */
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)), /* 3 */
      packed_float3(make_float3(0.0f, 0.0f, 1.0f)), /* 4 */
      packed_float3(make_float3(0.0f, -1.0f, 0.0f)), /* 5 */
      packed_float3(make_float3(qnan, 0.0f, inf)),   /* 6: non-finite */
  };

  /* Tri 0: collinear zero-area.
   * Tri 1: collapsed identical vertex.
   * Tri 2: non-finite vertex.
   * Tri 3..6: 4-face non-manifold edge fan (including 180-degree opposite faces). */
  const std::vector<int> tris = {
      0, 1, 2,
      0, 0, 1,
      0, 1, 6,
      0, 1, 3,
      0, 3, 1, /* 180-degree back-to-back fold */
      0, 1, 4,
      0, 1, 5,
  };

  const size_t num_tris = tris.size() / 3;
  const size_t num_corners = tris.size();
  std::vector<float3> round_n(num_corners);
  std::vector<float4> edge_data(num_corners);
  std::vector<float> cavity(num_corners);

  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      num_tris,
                                      nullptr,
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      cavity.data());

  for (size_t c = 0; c < num_corners; c++) {
    ASSERT_TRUE(bevel_is_finite(round_n[c])) << "Non-finite round_n at corner " << c;
    EXPECT_NEAR(len(round_n[c]), 1.0f, 1e-4f);
    EXPECT_TRUE(isfinite_safe(edge_data[c].x));
    EXPECT_TRUE(isfinite_safe(edge_data[c].y));
    EXPECT_TRUE(isfinite_safe(edge_data[c].z));
    EXPECT_TRUE(isfinite_safe(edge_data[c].w));
    EXPECT_GE(edge_data[c].x, 0.0f);
    EXPECT_GE(edge_data[c].y, 0.0f);
    EXPECT_GE(edge_data[c].z, 0.0f);
    EXPECT_GE(cavity[c], 0.0f);
    EXPECT_LE(cavity[c], 1.0f);
  }
}

TEST(bevel_mat08, PersistentDataHashCacheAndApplyTransform)
{
  std::vector<packed_float3> verts;
  std::vector<int> tris;
  build_split_vertex_cube(1.0f, verts, tris);

  Mesh mesh;
  mesh.resize_mesh(int(verts.size()), int(tris.size() / 3));
  packed_float3 *pos = mesh.get_position_for_write();
  std::memcpy(pos, verts.data(), verts.size() * sizeof(packed_float3));
  array<int> tri_arr;
  tri_arr.resize(tris.size());
  std::memcpy(tri_arr.data(), tris.data(), tris.size() * sizeof(int));
  mesh.set_triangles(tri_arr);

  const uint64_t count_before = bevel_mesh_curvature_compute_count();
  bevel_mesh_curvature_compute(&mesh);
  const uint64_t count_after_first = bevel_mesh_curvature_compute_count();
  EXPECT_EQ(count_after_first, count_before + 1);

  /* Second call on unchanged mesh must hit the geometry hash cache without recomputing. */
  bevel_mesh_curvature_compute(&mesh);
  EXPECT_EQ(bevel_mesh_curvature_compute_count(), count_after_first);

  const Attribute *attr_edge = mesh.attributes.find(ustring("__bevel_edge_data"));
  ASSERT_NE(attr_edge, nullptr);
  EXPECT_NEAR(attr_edge->data<float4>()[0].x, 1.0f, 1e-5f);

  /* Scaling the mesh by 2x via apply_transform must invalidate the cache and update altitudes. */
  mesh.apply_transform(transform_scale(2.0f, 2.0f, 2.0f), false);
  EXPECT_EQ(bevel_mesh_curvature_compute_count(), count_after_first + 1);
  attr_edge = mesh.attributes.find(ustring("__bevel_edge_data"));
  ASSERT_NE(attr_edge, nullptr);
  EXPECT_NEAR(attr_edge->data<float4>()[0].x, 2.0f, 1e-5f);

  /* Negative scale mirror must keep outward rounded normals aligned with mirrored vertex direction. */
  mesh.apply_transform(transform_scale(-1.0f, 1.0f, 1.0f), false);
  const Attribute *attr_rn = mesh.attributes.find(ustring("__bevel_round_n"));
  ASSERT_NE(attr_rn, nullptr);
  const packed_float3 *mirrored_pos = mesh.get_position();
  const float3 rn0 = attr_rn->data<packed_normal>()[0].decode();
  const float3 expected_dir = normalize(float3(mirrored_pos[mesh.get_triangles()[0]]));
  EXPECT_NEAR(dot(rn0, expected_dir), 1.0f, 1e-3f);
}

TEST(bevel_mat08, KernelEvalAndAttributeMapLookup)
{
  /* Pure-math blend profile verification. */
  const float3 base_n = make_float3(0.0f, 0.0f, 1.0f);
  const float3 round_n = normalize(make_float3(1.0f, 0.0f, 1.0f));
  EXPECT_NEAR(dot(bevel_round_edges_blend_normal(round_n, base_n, 0.0f, 0.05f), round_n),
              1.0f,
              1e-5f);
  EXPECT_NEAR(dot(bevel_round_edges_blend_normal(round_n, base_n, 0.05f, 0.05f), base_n),
              1.0f,
              1e-5f);
  EXPECT_NEAR(dot(bevel_round_edges_blend_normal(round_n, base_n, 0.025f, 0.05f),
                  normalize(0.125f * round_n + 0.875f * base_n)),
              1.0f,
              1e-5f);
  EXPECT_NEAR(dot(bevel_round_edges_blend_normal(round_n, base_n, 0.01f, 0.0f), base_n),
              1.0f,
              1e-5f);

  /* Full kernel exact attribute-ID lookup and evaluation on a +Z cube triangle. */
  RoundEdgesKernelFixture fix(true);

  const uint kCustomNormalAttrId = uint(ATTR_STD_NUM) + 10u;
  const uint kCustomFloat4AttrId = uint(ATTR_STD_NUM) + 11u;
  const uint kRoundNAttrId = uint(ATTR_STD_NUM) + 20u;
  const uint kEdgeDataAttrId = uint(ATTR_STD_NUM) + 21u;
  const uint kMissingAttrId = uint(ATTR_STD_NUM) + 99u;

  /* 6 corner normals: slots 0..2 belong to an unrelated custom CORNER_NORMAL attribute pointing
   * downward (-Z), slots 3..5 belong to `__bevel_round_n`. */
  fix.attr_normals = {
      packed_normal(make_float3(0.0f, 0.0f, -1.0f)),
      packed_normal(make_float3(0.0f, 0.0f, -1.0f)),
      packed_normal(make_float3(0.0f, 0.0f, -1.0f)),
      packed_normal(normalize(make_float3(-1.0f, -1.0f, 1.0f))),
      packed_normal(normalize(make_float3(1.0f, -1.0f, 1.0f))),
      packed_normal(normalize(make_float3(1.0f, 1.0f, 1.0f))),
  };

  /* 6 corner float4s: slots 0..2 belong to an unrelated custom corner Float4 attribute (e.g.
   * vertex color / custom data with zeros that would force min_dist=0 everywhere if hijacked);
   * slots 3..5 belong to `__bevel_edge_data`: edge 0 (+X, h=2) sharp, edge 1 (diagonal)
   * non-sharp, edge 2 (-Y, h=2) sharp. */
  fix.attr_float4s = {
      make_float4(0.0f, 0.0f, 0.0f, 999.0f),
      make_float4(0.0f, 0.0f, 0.0f, 999.0f),
      make_float4(0.0f, 0.0f, 0.0f, 999.0f),
      make_float4(2.0f, BEVEL_EDGE_DIST_NONE, 0.0f, 0.707f),
      make_float4(0.0f, BEVEL_EDGE_DIST_NONE, 0.0f, 0.707f),
      make_float4(0.0f, BEVEL_EDGE_DIST_NONE, 2.0f, 0.707f),
  };

  /* AttributeMap entries spaced by ATTR_PRIM_TYPES, terminated by ATTR_STD_NONE.
   * Place unrelated custom attributes BEFORE `__bevel_round_n` and `__bevel_edge_data` to
   * verify exact ID lookup never hijacks custom `Float4` or `CORNER_NORMAL` attributes. */
  fix.attr_map.resize(5 * ATTR_PRIM_TYPES);
  std::memset(fix.attr_map.data(), 0, sizeof(AttributeMap) * fix.attr_map.size());

  fix.attr_map[0 * ATTR_PRIM_TYPES].id = uint64_t(kCustomNormalAttrId);
  fix.attr_map[0 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER_NORMAL);
  fix.attr_map[0 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT3);
  fix.attr_map[0 * ATTR_PRIM_TYPES].offset = 0;

  fix.attr_map[1 * ATTR_PRIM_TYPES].id = uint64_t(kCustomFloat4AttrId);
  fix.attr_map[1 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER);
  fix.attr_map[1 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT4);
  fix.attr_map[1 * ATTR_PRIM_TYPES].offset = 0;

  fix.attr_map[2 * ATTR_PRIM_TYPES].id = uint64_t(kRoundNAttrId);
  fix.attr_map[2 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER_NORMAL);
  fix.attr_map[2 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT3);
  fix.attr_map[2 * ATTR_PRIM_TYPES].offset = 3;

  fix.attr_map[3 * ATTR_PRIM_TYPES].id = uint64_t(kEdgeDataAttrId);
  fix.attr_map[3 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER);
  fix.attr_map[3 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT4);
  fix.attr_map[3 * ATTR_PRIM_TYPES].offset = 3;

  fix.attr_map[4 * ATTR_PRIM_TYPES].id = ATTR_STD_NONE;
  fix.attr_map[4 * ATTR_PRIM_TYPES].element = 0;
  fix.finalize();

  ShaderData sd;
  std::memset(&sd, 0, sizeof(ShaderData));
  sd.object = 0;
  sd.prim = 0;
  sd.type = PRIMITIVE_TRIANGLE;
  sd.object_flag = SD_OBJECT_TRANSFORM_APPLIED;
  sd.N = base_n;

  /* Right on +X edge midpoint: b0=0, b1=0.5, b2=0.5 -> u=0.5, v=0.5 -> min_dist=0. */
  sd.u = 0.5f;
  sd.v = 0.5f;
  const float3 n_edge = bevel_round_edges_eval(
      fix.kg(), &sd, 0.08f, base_n, BEVEL_NODE_FLAG_RAY_FREE, kRoundNAttrId, kEdgeDataAttrId);
  EXPECT_NEAR(dot(n_edge, round_n), 1.0f, 1e-3f);

  /* Direct `bevel_svm_node_round_edges` SVM dispatch check (no raytracing, stack load/store). */
  float stack[SVM_STACK_SIZE] = {};
  const SVMNodeBevelRoundEdges svm_node{
      .radius = SVMInputFloat{__float_as_uint(0.08f)},
      .flags = BEVEL_NODE_FLAG_RAY_FREE,
      .normal_offset = SVM_STACK_INVALID,
      .out_offset = 0,
      ._pad = {0},
      .round_n_attr_id = kRoundNAttrId,
      .edge_data_attr_id = kEdgeDataAttrId,
      .edge_n_attr_id = uint(ATTR_STD_NONE),
  };
  bevel_svm_node_round_edges(fix.kg(), &sd, stack, svm_node);
  const float3 n_svm = stack_load_float3(stack, 0);
  EXPECT_NEAR(dot(n_svm, round_n), 1.0f, 1e-3f);

  /* Far interior on diagonal midpoint: u=0, v=0.5 -> min_dist=1.0 >= 0.08 -> exact base_n.
   * If unrelated custom Float4 at slot 1 were hijacked, min_dist would be 0.0 and return
   * a blended normal instead of base_n. */
  sd.u = 0.0f;
  sd.v = 0.5f;
  const float3 n_mid = bevel_round_edges_eval(
      fix.kg(), &sd, 0.08f, base_n, BEVEL_NODE_FLAG_RAY_FREE, kRoundNAttrId, kEdgeDataAttrId);
  EXPECT_NEAR(dot(n_mid, base_n), 1.0f, 1e-6f);

  /* Regression: missing/non-matching attribute IDs must NEVER fall back to or hijack unrelated
   * custom Float4 / CORNER_NORMAL attributes on the mesh. */
  sd.u = 0.5f;
  sd.v = 0.5f;
  const float3 n_missing_edge = bevel_round_edges_eval(
      fix.kg(), &sd, 0.08f, base_n, BEVEL_NODE_FLAG_RAY_FREE, kRoundNAttrId, kMissingAttrId);
  EXPECT_NEAR(dot(n_missing_edge, base_n), 1.0f, 1e-6f);
  const float3 n_none_id = bevel_round_edges_eval(fix.kg(),
                                                  &sd,
                                                  0.08f,
                                                  base_n,
                                                  BEVEL_NODE_FLAG_RAY_FREE,
                                                  uint(ATTR_STD_NONE),
                                                  uint(ATTR_STD_NONE));
  EXPECT_NEAR(dot(n_none_id, base_n), 1.0f, 1e-6f);

  /* Backfacing point on +X edge: must align with flipped base normal (-base_n). */
  sd.u = 0.5f;
  sd.v = 0.5f;
  sd.runtime_flag = SR_BACKFACING;
  sd.N = -base_n;
  const float3 n_back = bevel_round_edges_eval(
      fix.kg(), &sd, 0.08f, sd.N, BEVEL_NODE_FLAG_RAY_FREE, kRoundNAttrId, kEdgeDataAttrId);
  EXPECT_NEAR(dot(n_back, -round_n), 1.0f, 1e-3f);
}

TEST(bevel_mat08, LongBoxUniformEdgeNormalsNoTilt)
{
  /* Build a 10 x 1 x 1 hard-edged box (x in [-5, 5], y in [-0.5, 0.5], z in [-0.5, 0.5])
   * with 24 split vertices (4 per face, 12 triangles). */
  const float hx = 5.0f, hy = 0.5f, hz = 0.5f;
  const float3 face_quads[6][4] = {
      /* +Z: tri 0=(0,1,2) has +X,-Y sharp; tri 1=(0,2,3) has +Y,-X sharp */
      {make_float3(-hx, -hy, hz),
       make_float3(hx, -hy, hz),
       make_float3(hx, hy, hz),
       make_float3(-hx, hy, hz)},
      /* -Z */
      {make_float3(-hx, hy, -hz),
       make_float3(hx, hy, -hz),
       make_float3(hx, -hy, -hz),
       make_float3(-hx, -hy, -hz)},
      /* +X */
      {make_float3(hx, -hy, -hz),
       make_float3(hx, hy, -hz),
       make_float3(hx, hy, hz),
       make_float3(hx, -hy, hz)},
      /* -X */
      {make_float3(-hx, hy, -hz),
       make_float3(-hx, -hy, -hz),
       make_float3(-hx, -hy, hz),
       make_float3(-hx, hy, hz)},
      /* +Y */
      {make_float3(hx, hy, -hz),
       make_float3(-hx, hy, -hz),
       make_float3(-hx, hy, hz),
       make_float3(hx, hy, hz)},
      /* -Y */
      {make_float3(-hx, -hy, -hz),
       make_float3(hx, -hy, -hz),
       make_float3(hx, -hy, hz),
       make_float3(-hx, -hy, hz)},
  };

  std::vector<packed_float3> verts;
  std::vector<int> tris;
  for (int f = 0; f < 6; f++) {
    const int base = int(verts.size());
    for (int k = 0; k < 4; k++) {
      verts.push_back(packed_float3(face_quads[f][k]));
    }
    tris.push_back(base + 0);
    tris.push_back(base + 1);
    tris.push_back(base + 2);
    tris.push_back(base + 0);
    tris.push_back(base + 2);
    tris.push_back(base + 3);
  }

  const size_t num_tris = tris.size() / 3;
  const size_t num_corners = tris.size();
  std::vector<float3> round_n(num_corners);
  std::vector<float3> edge_n(num_corners);
  std::vector<float4> edge_data(num_corners);

  bevel_mesh_curvature_compute_arrays(verts.data(),
                                      verts.size(),
                                      tris.data(),
                                      num_tris,
                                      nullptr,
                                      false,
                                      round_n.data(),
                                      edge_data.data(),
                                      nullptr,
                                      edge_n.data());

  /* Tri 1 of +Z face is (v0=(-5,-0.5,0.5), v1=(+5,+0.5,0.5), v2=(-5,+0.5,0.5)).
   * Edge 0 (v1-v2, +Y long edge) must have exact 45-deg bisector (0, 0.7071, 0.7071). */
  const float3 expected_edge_y = normalize(make_float3(0.0f, 1.0f, 1.0f));
  EXPECT_NEAR(dot(edge_n[3 + 0], expected_edge_y), 1.0f, 1e-4f);
  EXPECT_NEAR(fabsf(edge_n[3 + 0].x), 0.0f, 1e-5f);

  /* Build full kernel fixture including tri_vindex & tri_verts for world-space corner blend. */
  RoundEdgesKernelFixture fix(true);
  const uint kRoundNAttrId = uint(ATTR_STD_NUM) + 20u;
  const uint kEdgeNAttrId = uint(ATTR_STD_NUM) + 21u;
  const uint kEdgeDataAttrId = uint(ATTR_STD_NUM) + 22u;

  fix.attr_normals.resize(num_corners * 2);
  for (size_t i = 0; i < num_corners; i++) {
    fix.attr_normals[i] = packed_normal(round_n[i]);
    fix.attr_normals[num_corners + i] = packed_normal(edge_n[i]);
  }
  fix.attr_float4s = edge_data;

  std::vector<packed_uint3> tri_vindex(num_tris);
  for (size_t t = 0; t < num_tris; t++) {
    tri_vindex[t] = packed_uint3(uint(tris[t * 3 + 0]), uint(tris[t * 3 + 1]), uint(tris[t * 3 + 2]));
  }
  fix.base_kg.tri_vindex.data = tri_vindex.data();
  fix.base_kg.tri_vindex.width = int(tri_vindex.size());
  fix.base_kg.tri_verts.data = verts.data();
  fix.base_kg.tri_verts.width = int(verts.size());

  fix.attr_map.resize(4 * ATTR_PRIM_TYPES);
  std::memset(fix.attr_map.data(), 0, sizeof(AttributeMap) * fix.attr_map.size());
  fix.attr_map[0 * ATTR_PRIM_TYPES].id = uint64_t(kRoundNAttrId);
  fix.attr_map[0 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER_NORMAL);
  fix.attr_map[0 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT3);
  fix.attr_map[0 * ATTR_PRIM_TYPES].offset = 0;

  fix.attr_map[1 * ATTR_PRIM_TYPES].id = uint64_t(kEdgeNAttrId);
  fix.attr_map[1 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER_NORMAL);
  fix.attr_map[1 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT3);
  fix.attr_map[1 * ATTR_PRIM_TYPES].offset = int(num_corners);

  fix.attr_map[2 * ATTR_PRIM_TYPES].id = uint64_t(kEdgeDataAttrId);
  fix.attr_map[2 * ATTR_PRIM_TYPES].element = uint16_t(ATTR_ELEMENT_CORNER);
  fix.attr_map[2 * ATTR_PRIM_TYPES].type = uint8_t(NODE_ATTR_FLOAT4);
  fix.attr_map[2 * ATTR_PRIM_TYPES].offset = 0;

  fix.attr_map[3 * ATTR_PRIM_TYPES].id = ATTR_STD_NONE;
  fix.finalize();

  const float radius = 0.05f;
  const float3 base_n = make_float3(0.0f, 0.0f, 1.0f);
  ShaderData sd;
  std::memset(&sd, 0, sizeof(ShaderData));
  sd.object = 0;
  sd.prim = 1; /* Tri 1 of +Z face: v0=(-5,-0.5,0.5), v1=(+5,+0.5,0.5), v2=(-5,+0.5,0.5) */
  sd.type = PRIMITIVE_TRIANGLE;
  sd.object_flag = SD_OBJECT_TRANSFORM_APPLIED;
  sd.N = base_n;

  /* Sample points at 0.01 inside the +Y edge (y = 0.49) across x = 0.0, -4.5, -2.0, +2.0, +4.5.
   * For Tri 1: x = -5 + 10*u, y = -0.5 + u + v  =>  u = (x + 5)/10, v = (y + 0.5) - u. */
  float3 n_mid = zero_float3();
  for (const float x_pos : {0.0f, -4.5f, -2.0f, 2.0f, 4.5f}) {
    const float y_pos = 0.49f;
    sd.u = (x_pos + 5.0f) / 10.0f;
    sd.v = (y_pos + 0.5f) - sd.u;
    const float3 n_eval = bevel_round_edges_eval(fix.kg(),
                                                 &sd,
                                                 radius,
                                                 base_n,
                                                 BEVEL_NODE_FLAG_RAY_FREE,
                                                 kRoundNAttrId,
                                                 kEdgeDataAttrId,
                                                 kEdgeNAttrId);
    /* Zero X-axis shading tilt along the entire 10-unit edge! */
    EXPECT_NEAR(n_eval.x, 0.0f, 1e-4f) << "Unexpected X tilt at x=" << x_pos;
    EXPECT_GT(n_eval.y, 0.25f) << "Expected strong +Y rounding at x=" << x_pos;
    if (x_pos == 0.0f) {
      n_mid = n_eval;
    }
    else {
      EXPECT_NEAR(dot(n_eval, n_mid), 1.0f, 1e-5f) << "Non-uniform edge normal at x=" << x_pos;
    }
  }

  /* Verify welded corner normal at (+5, +0.5, +0.5) is (1,1,1)/sqrt(3). */
  EXPECT_NEAR(dot(round_n[3 + 1], normalize(make_float3(1.0f, 1.0f, 1.0f))), 1.0f, 1e-4f)
      << "round_n[4]=(" << round_n[4].x << "," << round_n[4].y << "," << round_n[4].z << ")";

  /* Exactly at the (+5, +0.5, +0.5) corner (u = 1, v = 0), normal converges smoothly to the
   * 3-face corner normal (1, 1, 1) / sqrt(3). */
  sd.u = 1.0f;
  sd.v = 0.0f;
  const float3 n_corner = bevel_round_edges_eval(fix.kg(),
                                                 &sd,
                                                 radius,
                                                 base_n,
                                                 BEVEL_NODE_FLAG_RAY_FREE,
                                                 kRoundNAttrId,
                                                 kEdgeDataAttrId,
                                                 kEdgeNAttrId);
  EXPECT_NEAR(dot(n_corner, normalize(make_float3(1.0f, 1.0f, 1.0f))), 1.0f, 1e-3f)
      << "n_corner=(" << n_corner.x << "," << n_corner.y << "," << n_corner.z << ")";
}

CCL_NAMESPACE_END
