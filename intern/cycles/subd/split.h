/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* DiagSplit: Parallel, Crack-free, Adaptive Tessellation for Micro-polygon Rendering
 * Splits up patches and determines edge tessellation factors for dicing. Patch
 * evaluation at arbitrary points is required for this to work. See the paper
 * for more details. */

#include "scene/mesh.h"

#include "subd/dice.h"
#include "subd/subpatch.h"

#include "util/set.h"
#include "util/types.h"
#include "util/vector.h"
/* BEVEL: BV-DISP begin */
#include <atomic>
#include "subd/bevel_split_parallel.h"
#include "util/thread.h"
/* BEVEL: BV-DISP end */

CCL_NAMESPACE_BEGIN

class Mesh;
class Patch;
class SubdAttributeInterpolation;

class DiagSplit {
 private:
  SubdParams params;
  vector<SubPatch> subpatches;
  vector<bool> owned_verts;
  unordered_set<SubEdge, SubEdge::Hash, SubEdge::Equal> edges;
  int num_verts = 0;
  int num_triangles = 0;
  /* BEVEL: BV-DISP begin */
  BevelDispSplitConfig bevel_cfg;
  vector<unordered_set<SubEdge, SubEdge::Hash, SubEdge::Equal>> bevel_face_edges;

  struct ParallelFaceContext {
    vector<SubPatch> subpatches;
    unordered_set<SubEdge, SubEdge::Hash, SubEdge::Equal> *local_edges = nullptr;
  };

  void split_patches_parallel(const Patch *patches, const size_t patches_byte_stride);
  SubEdge *alloc_edge_in_set(unordered_set<SubEdge, SubEdge::Hash, SubEdge::Equal> &edge_set,
                             const int v0,
                             const int v1,
                             const int depth,
                             bool &was_missing);
  void resolve_edge_factors_parallel(const SubPatch &sub,
                                     const uint8_t boundary_mask,
                                     thread_mutex &boundary_mtx,
                                     std::atomic<int> &vert_counter);
  float2 split_edge_parallel(const Patch *patch,
                             SubPatch::Edge *subedge,
                             const bool is_boundary,
                             SubPatch::Edge *subedge_a,
                             SubPatch::Edge *subedge_b,
                             float2 uv_start,
                             float2 uv_end,
                             ParallelFaceContext &ctx,
                             thread_mutex &boundary_mtx,
                             std::atomic<int> &vert_counter);
  void split_quad_parallel(SubPatch &&sub,
                           const uint8_t boundary_mask,
                           ParallelFaceContext &ctx,
                           thread_mutex &boundary_mtx,
                           std::atomic<int> &vert_counter);
  void split_quad_into_triangles_parallel(SubPatch &&sub,
                                          const uint8_t boundary_mask,
                                          ParallelFaceContext &ctx,
                                          thread_mutex &boundary_mtx,
                                          std::atomic<int> &vert_counter);
  void split_triangle_parallel(SubPatch &&sub,
                               const uint8_t boundary_mask,
                               ParallelFaceContext &ctx,
                               thread_mutex &boundary_mtx,
                               std::atomic<int> &vert_counter);
  /* BEVEL: BV-DISP end */

  /* Allocate vertices, edges and subpatches. */
  int alloc_verts(const int num);
  SubEdge *alloc_edge(const int v0, const int v1, const int depth, bool &was_missing);
  void alloc_edge(SubPatch::Edge *sub_edge,
                  const int v0,
                  const int v1,
                  const int depth,
                  const bool want_to_own_edge,
                  const bool want_to_own_vertex);
  void alloc_subpatch(SubPatch &&sub);

  /* Compute edge factors. */
  float3 to_world(const Patch *patch, const float2 uv);
  std::pair<int, float> T(const Patch *patch,
                          const float2 uv_start,
                          const float2 uv_end,
                          const int depth,
                          const bool recursive_resolve = false);
  int limit_edge_factor(const Patch *patch,
                        const float2 uv_start,
                        const float2 uv_end,
                        const int T);
  void assign_edge_factor(SubEdge *edge,
                          const Patch *patch,
                          const float2 uv_start,
                          const float2 uv_end,
                          const bool recursive_resolve = false);
  void resolve_edge_factors(const SubPatch &sub);

  /* Split edge, subpatch, quad and n-gon. */
  float2 split_edge(const Patch *patch,
                    SubPatch::Edge *subedge,
                    SubPatch::Edge *subedge_a,
                    SubPatch::Edge *subedge_b,
                    float2 uv_start,
                    float2 uv_end);
  void split_quad(SubPatch &&sub);
  void split_triangle(SubPatch &&sub);
  void split_quad_into_triangles(SubPatch &&sub);
  void split_quad(const Mesh::SubdFace &face, const int face_index, const Patch *patch);
  void split_ngon(const Mesh::SubdFace &face,
                  const int face_index,
                  const Patch *patches,
                  const size_t patches_byte_stride);

 public:
  explicit DiagSplit(const SubdParams &params);

  /* BEVEL: BV-DISP begin */
  void set_bevel_config(const BevelDispSplitConfig &cfg)
  {
    bevel_cfg = cfg;
  }
  /* BEVEL: BV-DISP end */

  void split_patches(const Patch *patches, const size_t patches_byte_stride);

  size_t get_num_subpatches() const
  {
    return subpatches.size();
  }

  const SubPatch &get_subpatch(const size_t i) const
  {
    return subpatches[i];
  }

  int get_num_verts() const
  {
    return num_verts;
  }

  int get_num_triangles() const
  {
    return num_triangles;
  }
};

CCL_NAMESPACE_END
