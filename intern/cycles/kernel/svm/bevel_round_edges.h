/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/geom/attribute.h"
#include "kernel/geom/object.h"
#include "kernel/geom/triangle.h"

#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"
#include "kernel/svm/util.h"
#include "kernel/types.h"

#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  ifndef KERNEL_FEATURE_BEVEL_MAT08
#    define KERNEL_FEATURE_BEVEL_MAT08 (1ULL << 53ULL)
#  endif
#endif

/* On GPU (`__KERNEL_BEVEL_VARIANT__` only), keep the SVM node entrypoint out-of-line via
 * `ccl_device_noinline` so `svm_eval_nodes` stays lean. On CPU, force `ccl_never_inline` so
 * `svm_eval_nodes` emits an explicit call to Bevel code for `bevel_cpu_kernel_identity.py`. */
#ifdef __KERNEL_GPU__
#  define bevel_round_edges_node_func ccl_device_noinline
#else
#  define bevel_round_edges_node_func ccl_attr_maybe_unused static ccl_never_inline
#endif

CCL_NAMESPACE_BEGIN

/* BV-MAT08: Ray-Free Round Edges & Cached Curvature/Cavity runtime evaluation. */

#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)

ccl_device_inline bool bevel_round_edges_is_active(KernelGlobals kg, const uint8_t node_flags)
{
  return ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_MAT08) != 0ULL) &&
         ((node_flags & BEVEL_NODE_FLAG_RAY_FREE) != 0u);
}

/* Pure-math Hermite rounded-edge normal blend shared by GPU/CPU kernels and unit tests. */
ccl_device_inline float3 bevel_round_edges_blend_normal(const float3 round_n,
                                                        const float3 base_normal,
                                                        const float min_edge_dist,
                                                        const float radius)
{
  if (!isfinite_safe(radius) || !isfinite_safe(min_edge_dist) || radius <= 0.0f ||
      min_edge_dist >= radius)
  {
    return base_normal;
  }

  const float t = saturatef(fmaxf(min_edge_dist, 0.0f) / fmaxf(radius, 1e-6f));
  /* Cubic falloff `1 - (1 - t)^3` matches Cycles' cubic bevel disk kernel (`(1 - r/R)^3`)
   * with C2-smooth tangent landing into `base_normal` at `t = 1`. */
  const float one_minus_t = 1.0f - t;
  const float s = 1.0f - one_minus_t * one_minus_t * one_minus_t;
  const float3 safe_round = (dot(round_n, base_normal) < 0.0f) ?
                                safe_normalize_fallback(round_n + base_normal, base_normal) :
                                round_n;
  return safe_normalize_fallback(mix(safe_round, base_normal, s), base_normal);
}

ccl_device_inline float bevel_round_edges_edge_weight(const float dist, const float radius)
{
  if (dist >= radius) {
    return 0.0f;
  }
  const float t = saturatef(fmaxf(dist, 0.0f) / fmaxf(radius, 1e-6f));
  const float one_minus_t = 1.0f - t;
  return one_minus_t * one_minus_t * one_minus_t;
}

ccl_device_inline float3 bevel_round_edges_eval(KernelGlobals kg,
                                                ccl_private ShaderData *sd,
                                                const float radius,
                                                const float3 base_normal,
                                                const uint8_t node_flags,
                                                const uint round_n_attr_id,
                                                const uint edge_data_attr_id,
                                                const uint edge_n_attr_id = uint(ATTR_STD_NONE))
{
  (void)node_flags;

  if (!isfinite_safe(radius) || radius <= 0.0f || sd->object == OBJECT_NONE ||
      sd->prim == PRIM_NONE || !(sd->type & PRIMITIVE_TRIANGLE) ||
      round_n_attr_id == uint(ATTR_STD_NONE) || edge_data_attr_id == uint(ATTR_STD_NONE))
  {
    return base_normal;
  }

  /* Exact SVM attribute ID lookup for `__bevel_round_n` (`ATTR_ELEMENT_CORNER_NORMAL`,
   * `NODE_ATTR_FLOAT3`) and `__bevel_edge_data` (`ATTR_ELEMENT_CORNER`, `NODE_ATTR_FLOAT4`). */
  const AttributeDescriptor round_n_desc = find_attribute(kg, sd, (uint64_t)round_n_attr_id);
  const AttributeDescriptor edge_data_desc = find_attribute(kg, sd, (uint64_t)edge_data_attr_id);

  if (round_n_desc.offset == ATTR_STD_NOT_FOUND || edge_data_desc.offset == ATTR_STD_NOT_FOUND ||
      round_n_desc.element != ATTR_ELEMENT_CORNER_NORMAL ||
      round_n_desc.type != NODE_ATTR_FLOAT3 || edge_data_desc.element != ATTR_ELEMENT_CORNER ||
      edge_data_desc.type != NODE_ATTR_FLOAT4)
  {
    return base_normal;
  }

  const float4 edge_data = triangle_attribute<float4>(kg, sd, edge_data_desc);
  float d0 = edge_data.x;
  float d1 = edge_data.y;
  float d2 = edge_data.z;
  float min_dist = fminf(d0, fminf(d1, d2));
  if (!isfinite_safe(min_dist)) {
    return base_normal;
  }

  /* Sentinel for non-sharp edges (`BEVEL_EDGE_DIST_NONE = 1e6f`). */
  const float kNonSharpEdgeThreshold = 5e5f;
  const bool edge0_sharp = (d0 < kNonSharpEdgeThreshold);
  const bool edge1_sharp = (d1 < kNonSharpEdgeThreshold);
  const bool edge2_sharp = (d2 < kNonSharpEdgeThreshold);
  if (!edge0_sharp && !edge1_sharp && !edge2_sharp) {
    return base_normal;
  }

  const bool transform_applied = (sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED) != 0;
  Transform tfm;
  bool have_tfm = false;
  float3 verts[3];
  bool have_verts = false;

  if (!(sd->type & PRIMITIVE_MOTION)
#ifndef __KERNEL_GPU__
      && kg->tri_vindex.data != nullptr && kg->tri_verts.data != nullptr
#endif
  )
  {
    triangle_vertices(kg, sd->object, sd->prim, verts);
    have_verts = true;
  }

  if (!transform_applied) {
    /* Convert object-space perpendicular edge distances into world space using exact per-edge
     * directional altitude scaling `(area_w / area_obj) * (|e_obj| / |e_w|)` for non-uniformly
     * scaled or sheared instances, BEFORE taking `min(d0, d1, d2)`. */
    tfm = object_get_transform(kg, sd);
    have_tfm = true;
    bool used_directional_scale = false;
    if (have_verts) {
      const float3 e2_obj = verts[1] - verts[0];
      const float3 e1_obj = verts[0] - verts[2];
      const float3 e0_obj = verts[2] - verts[1];
      const float double_area_obj = len(cross(e2_obj, verts[2] - verts[0]));
      const float3 e2_w = transform_direction(&tfm, e2_obj);
      const float3 e1_w = transform_direction(&tfm, e1_obj);
      const float3 e0_w = transform_direction(&tfm, e0_obj);
      const float double_area_w = len(cross(e2_w, transform_direction(&tfm, verts[2] - verts[0])));

      if (double_area_obj > 1e-12f && double_area_w > 1e-12f) {
        const float area_ratio = double_area_w / double_area_obj;
        if (edge0_sharp) {
          const float l_obj = len(e0_obj);
          const float l_w = len(e0_w);
          const float scale0 = (l_w > 1e-12f) ? (area_ratio * (l_obj / l_w)) : 1.0f;
          d0 = fmaxf(d0, 0.0f) * fmaxf(scale0, 1e-6f);
        }
        if (edge1_sharp) {
          const float l_obj = len(e1_obj);
          const float l_w = len(e1_w);
          const float scale1 = (l_w > 1e-12f) ? (area_ratio * (l_obj / l_w)) : 1.0f;
          d1 = fmaxf(d1, 0.0f) * fmaxf(scale1, 1e-6f);
        }
        if (edge2_sharp) {
          const float l_obj = len(e2_obj);
          const float l_w = len(e2_w);
          const float scale2 = (l_w > 1e-12f) ? (area_ratio * (l_obj / l_w)) : 1.0f;
          d2 = fmaxf(d2, 0.0f) * fmaxf(scale2, 1e-6f);
        }
        min_dist = fminf(d0, fminf(d1, d2));
        used_directional_scale = true;
      }
    }

    if (!used_directional_scale) {
      const float sx = len(make_float3(tfm.x.x, tfm.y.x, tfm.z.x));
      const float sy = len(make_float3(tfm.x.y, tfm.y.y, tfm.z.y));
      const float sz = len(make_float3(tfm.x.z, tfm.y.z, tfm.z.z));
      const float obj_scale = (sx + sy + sz) * (1.0f / 3.0f);
      const float safe_scale = fmaxf(obj_scale, 1e-6f);
      if (edge0_sharp) {
        d0 = fmaxf(d0, 0.0f) * safe_scale;
      }
      if (edge1_sharp) {
        d1 = fmaxf(d1, 0.0f) * safe_scale;
      }
      if (edge2_sharp) {
        d2 = fmaxf(d2, 0.0f) * safe_scale;
      }
      min_dist = fminf(d0, fminf(d1, d2));
    }
  }
  min_dist = fmaxf(min_dist, 0.0f);

  /* Fast early-out on flat interior regions beyond the bevel radius. */
  if (min_dist >= radius) {
    return base_normal;
  }

  /* Prefer per-edge dihedral normals (`__bevel_edge_n`) weighted by each active edge's cubic
   * falloff so long hard edges have uniform, un-tilted rounded normals along their entire length,
   * transitioning smoothly into the 3-face corner normal only within `radius` of a sharp corner. */
  const AttributeDescriptor edge_n_desc = (edge_n_attr_id != uint(ATTR_STD_NONE)) ?
                                              find_attribute(kg, sd, (uint64_t)edge_n_attr_id) :
                                              attribute_not_found();

  float3 round_n;
  if (edge_n_desc.offset != ATTR_STD_NOT_FOUND &&
      edge_n_desc.element == ATTR_ELEMENT_CORNER_NORMAL && edge_n_desc.type == NODE_ATTR_FLOAT3)
  {
    const int tri = sd->prim * 3;
    float3 en[3];
    attribute_data_fetch_normals(kg, edge_n_desc.offset, tri + 0, tri + 1, tri + 2, en);

    const float w0 = edge0_sharp ? bevel_round_edges_edge_weight(d0, radius) : 0.0f;
    const float w1 = edge1_sharp ? bevel_round_edges_edge_weight(d1, radius) : 0.0f;
    const float w2 = edge2_sharp ? bevel_round_edges_edge_weight(d2, radius) : 0.0f;
    const float3 edge_sum = en[0] * w0 + en[1] * w1 + en[2] * w2;
    round_n = safe_normalize_fallback(edge_sum, base_normal);

    if (have_verts) {
      const float3 v0_w = have_tfm ? transform_point(&tfm, verts[0]) : verts[0];
      const float3 v1_w = have_tfm ? transform_point(&tfm, verts[1]) : verts[1];
      const float3 v2_w = have_tfm ? transform_point(&tfm, verts[2]) : verts[2];
      const float b0 = 1.0f - sd->u - sd->v;
      const float3 p_w = b0 * v0_w + sd->u * v1_w + sd->v * v2_w;

      /* Only corners incident to at least one sharp edge of this triangle participate in
       * corner blending (vertex k lies on the two edges other than edge k). */
      const float kFar = radius + 1.0f;
      const float rv0 = (edge1_sharp || edge2_sharp) ? len(p_w - v0_w) : kFar;
      const float rv1 = (edge0_sharp || edge2_sharp) ? len(p_w - v1_w) : kFar;
      const float rv2 = (edge0_sharp || edge1_sharp) ? len(p_w - v2_w) : kFar;

      int k_min = 0;
      float r_min = rv0;
      if (rv1 < r_min) {
        r_min = rv1;
        k_min = 1;
      }
      if (rv2 < r_min) {
        r_min = rv2;
        k_min = 2;
      }

      if (r_min < radius) {
        const float3 cn_k = attribute_data_fetch_normal(kg, round_n_desc.offset + tri + k_min);
        const float tc = saturatef(r_min / fmaxf(radius, 1e-6f));
        const float corner_w = (1.0f - tc) * (1.0f - tc) * (1.0f + 2.0f * tc);
        round_n = safe_normalize_fallback(mix(round_n, cn_k, corner_w), round_n);
      }
    }
  }
  else {
    round_n = safe_normalize_fallback(
        triangle_attribute<float3>(kg, sd, round_n_desc), base_normal);
  }

  if (!transform_applied) {
    object_normal_transform(kg, sd, &round_n);
  }

  if (sd->runtime_flag & SR_BACKFACING) {
    round_n = -round_n;
  }

  if (!isfinite_safe(round_n)) {
    return base_normal;
  }

  return bevel_round_edges_blend_normal(round_n, base_normal, min_dist, radius);
}

/* Dedicated non-raytrace SVM node handler for `NODE_BEVEL_ROUND_EDGES`. */
bevel_round_edges_node_func void bevel_svm_node_round_edges(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    ccl_private float *ccl_restrict stack,
    const ccl_global SVMNodeBevelRoundEdges &ccl_restrict node)
{
  float3 bevel_N = sd->N;

  if (bevel_round_edges_is_active(kg, node.flags)) {
    const float radius = stack_load(stack, node.radius);
    bevel_N = bevel_round_edges_eval(kg,
                                     sd,
                                     radius,
                                     sd->N,
                                     node.flags,
                                     node.round_n_attr_id,
                                     node.edge_data_attr_id,
                                     node.edge_n_attr_id);

    if (stack_valid(node.normal_offset)) {
      /* Preserve input normal. */
      const float3 ref_N = stack_load_float3(stack, node.normal_offset);
      bevel_N = safe_normalize_fallback(ref_N + (bevel_N - sd->N), ref_N);
    }
  }
  else if (stack_valid(node.normal_offset)) {
    bevel_N = stack_load_float3(stack, node.normal_offset);
  }

  stack_store_float3(stack, node.out_offset, bevel_N);
}

#endif /* !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__) */

CCL_NAMESPACE_END
