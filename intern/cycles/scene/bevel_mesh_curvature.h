/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/types.h"

CCL_NAMESPACE_BEGIN

class Mesh;
class Shader;

/* BV-MAT08: Ray-Free Round Edges & Cached Curvature/Cavity. */

inline constexpr float BEVEL_EDGE_DIST_NONE = 1e6f;
inline constexpr float BEVEL_SHARP_DIHEDRAL_RAD = 0.017453292519943295f; /* 1 degree */
inline constexpr float BEVEL_SMOOTH_SHARP_DIHEDRAL_RAD = 0.3490658503988659f; /* 20 degrees */

struct BevelDihedralEdgeMetrics {
  float dihedral_angle;   /* Angle between adjacent face normals in [0, pi]. */
  float signed_curvature; /* > 0 convex ridge, < 0 concave crease, 0 flat. */
  float cavity;           /* Short-range ambient cavity in [0, 1]. */
  bool is_sharp;          /* True if dihedral_angle exceeds sharp threshold. */
};

/* Analytical dihedral curvature & cavity metrics between two adjacent triangles sharing an edge.
 * `altitude_a` and `altitude_b` are the perpendicular altitudes of the two triangles onto the
 * shared edge (`2 * Area / edge_len`). */
BevelDihedralEdgeMetrics bevel_compute_dihedral_edge_metrics(const float3 n_a,
                                                             const float3 n_b,
                                                             const float3 centroid_a,
                                                             const float3 centroid_b,
                                                             const float altitude_a,
                                                             const float altitude_b,
                                                             const float sharp_angle_rad);

/* Compute per-corner `__bevel_edge_data` float4 values for a single triangle `(p0, p1, p2)`.
 * For corner `c in {0, 1, 2}`:
 * - `.x, .y, .z`: exact barycentric altitudes to edges opposite corners 0, 1, 2 respectively
 *   (0 at the two corners on a sharp edge, `h_k = 2 * Area / len(edge_k)` at corner `k`;
 *    `BEVEL_EDGE_DIST_NONE` at ALL 3 corners if edge `k` is not sharp so linear interpolation
 *    never dips to 0 on non-sharp diagonals).
 * - `.w`: signed local curvature at corner `c`. */
void bevel_compute_triangle_edge_data(const float3 p0,
                                      const float3 p1,
                                      const float3 p2,
                                      const bool edge_sharp[3],
                                      const float corner_curvature[3],
                                      float4 out_edge_data[3]);

/* Pure-math precomputation of per-corner rounded normals, edge distances, signed curvature,
 * optional per-edge dihedral normals, and optional short-range cavity on indexed triangle meshes.
 * Handles welded vertices within 1e-6 (split-normal hard edges), zero-area degenerate triangles,
 * non-finite vertices, and non-manifold edges safely with zero NaNs/Infs. */
void bevel_mesh_curvature_compute_arrays(const packed_float3 *verts,
                                         size_t num_verts,
                                         const int *triangles,
                                         size_t num_tris,
                                         const bool *tri_smooth,
                                         bool flip_normals,
                                         float3 *out_round_normals,
                                         float4 *out_edge_data,
                                         float *out_corner_cavity = nullptr,
                                         float3 *out_edge_normals = nullptr);

/* Returns true if `shader` requires precomputed edge/curvature attributes
 * (`__bevel_round_n`, `__bevel_edge_n`, `__bevel_edge_data`) when Bevel is enabled. */
bool bevel_mesh_curvature_shader_needs(const Shader *shader, bool bevel_enabled);

/* Returns true if any shader referenced by `mesh` requires BV-MAT08 curvature attributes. */
bool bevel_mesh_curvature_mesh_needs(const Mesh *mesh, bool bevel_enabled);

/* Compute and cache per-corner rounded normal, per-edge dihedral normal, and edge curvature
 * attributes on `mesh` (`__bevel_round_n`, `__bevel_edge_n`, `__bevel_edge_data`). Skips
 * recomputation when the mesh's deterministic geometry hash matches cached attributes. */
void bevel_mesh_curvature_compute(Mesh *mesh);

/* Recompute cached curvature attributes if already present on `mesh` (e.g. after
 * `Mesh::apply_transform`), using `flip_normals` to preserve outward orientation. */
void bevel_mesh_curvature_recompute_if_present(Mesh *mesh, bool flip_normals);

/* Monotonic counter of full curvature recomputations (for cache-hit verification in tests). */
uint64_t bevel_mesh_curvature_compute_count();

CCL_NAMESPACE_END
