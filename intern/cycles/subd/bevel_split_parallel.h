/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstddef>

#include "util/types.h"
#include "util/types_float3.h"

CCL_NAMESPACE_BEGIN

/* BV-DISP: Parallel DiagSplit & silhouette/curvature-weighted edge dicing. */
struct BevelDispSplitConfig {
  bool parallel_enabled = true;
  bool shot_frozen = false;
  int max_subdivisions = 10;
  float dicing_rate = 1.0f;
  /* When true (e.g., displaced meshes), flat base quads keep full dicing density so height maps
   * never starve for micro-triangles. */
  bool preserve_flat_detail = true;
};

/* Returns true when patch splitting should dispatch across worker threads. */
bool bevel_split_should_parallelize(size_t num_faces, const BevelDispSplitConfig &cfg);

/* Compute a curvature/silhouette dicing weight multiplier in [0.5, 1.0] for a patch given its
 * four corner normals and optional unit view direction (nullptr when shot-frozen).
 * When `preserve_flat_detail` is true, always returns 1.0f so flat displaced quads keep full
 * tessellation resolution. */
float bevel_split_compute_curvature_weight(const float3 &n00,
                                           const float3 &n10,
                                           const float3 &n01,
                                           const float3 &n11,
                                           const float3 *view_dir,
                                           bool preserve_flat_detail);

CCL_NAMESPACE_END
