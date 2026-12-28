/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "subd/bevel_split_parallel.h"

#include "util/math_base.h"
#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

bool bevel_split_should_parallelize(const size_t num_faces, const BevelDispSplitConfig &cfg)
{
  return cfg.parallel_enabled && num_faces >= 64;
}

float bevel_split_compute_curvature_weight(const float3 &n00,
                                           const float3 &n10,
                                           const float3 &n01,
                                           const float3 &n11,
                                           const float3 *view_dir,
                                           const bool preserve_flat_detail)
{
  if (preserve_flat_detail) {
    return 1.0f;
  }

  const float3 u00 = safe_normalize(n00);
  const float3 u10 = safe_normalize(n10);
  const float3 u01 = safe_normalize(n01);
  const float3 u11 = safe_normalize(n11);

  const float min_dot = min(min(dot(u00, u10), dot(u00, u01)),
                            min(dot(u11, u10), min(dot(u11, u01), dot(u00, u11))));
  const float curvature = clamp(1.0f - min_dot, 0.0f, 1.0f);

  float silhouette = 0.0f;
  if (view_dir != nullptr) {
    const float3 n_avg = safe_normalize(u00 + u10 + u01 + u11);
    silhouette = 1.0f - fabsf(dot(n_avg, *view_dir));
  }

  /* Flat non-silhouette patches relax gently; curved or silhouette patches retain 1.0. */
  const float detail_importance = max(curvature * 8.0f, silhouette * silhouette);
  return clamp(0.5f + 0.5f * detail_importance, 0.5f, 1.0f);
}

CCL_NAMESPACE_END
