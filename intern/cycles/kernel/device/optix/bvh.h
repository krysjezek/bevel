/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* OptiX implementation of ray-scene intersection.
 *
 * Note on the payload registers.
 * Intersection and filtering functions might be sharing the same registers, even if it is not
 * very obvious from the trace/traverse call. The registers that have special meaning and are to
 * be kept "locked" to their meaning:
 *   uint p4 = visibility;
 *   uint p6 = pointer_pack_to_uint_0(ray);
 *   uint p7 = pointer_pack_to_uint_1(ray); */

#pragma once

#include "kernel/bvh/types.h"
#include "kernel/bvh/util.h"
#ifdef __KERNEL_BEVEL_VARIANT__
/* BEVEL: BV-OPTIX-HW-TRACE begin */
#  include "device/optix/bevel_optix_hw_trace.h"
/* BEVEL: BV-OPTIX-HW-TRACE end */
#endif

#define OPTIX_DEFINE_ABI_VERSION_ONLY
#include <optix_function_table.h>

#ifdef __KERNEL_BEVEL_VARIANT__
/* BEVEL: P15-B3b begin */
#  if OPTIX_ABI_VERSION >= 55
#    define BEVEL_OPTIX_USE_PAYLOAD_TYPES 1
#    define BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST OPTIX_PAYLOAD_TYPE_ID_0
#    define BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL OPTIX_PAYLOAD_TYPE_ID_1
#    define BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL OPTIX_PAYLOAD_TYPE_ID_2
#  else
#    define BEVEL_OPTIX_USE_PAYLOAD_TYPES 0
#  endif
/* BEVEL: P15-B3b end */
#endif

CCL_NAMESPACE_BEGIN

/* Utilities. */

enum CustomPrimitiveHitKind {
  CUSTOM_PRIMITIVE_HIT_KIND_CURVE,
  CUSTOM_PRIMITIVE_HIT_KIND_POINT,
};

template<typename T> ccl_device_forceinline T *get_payload_ptr_0()
{
  return pointer_unpack_from_uint<T>(optixGetPayload_0(), optixGetPayload_1());
}
template<typename T> ccl_device_forceinline T *get_payload_ptr_2()
{
  return pointer_unpack_from_uint<T>(optixGetPayload_2(), optixGetPayload_3());
}

template<typename T> ccl_device_forceinline T *get_payload_ptr_6()
{
  return (T *)(((uint64_t)optixGetPayload_7() << 32) | optixGetPayload_6());
}

ccl_device_forceinline int get_object_id()
{
#ifdef __OBJECT_MOTION__
  /* Always get the instance ID from the TLAS
   * There might be a motion transform node between TLAS and BLAS which does not have one. */
  return optixGetInstanceIdFromHandle(optixGetTransformListHandle(0));
#else
  return optixGetInstanceId();
#endif
}

ccl_device_forceinline Intersection get_intersection()
{
  Intersection isect;

  isect.t = optixGetRayTmax();
  isect.prim = optixGetPrimitiveIndex();
  isect.object = get_object_id();

  if (optixIsTriangleHit()) {
    /* Triangle. */
    const float2 barycentrics = optixGetTriangleBarycentrics();
    isect.u = barycentrics.x;
    isect.v = barycentrics.y;
    isect.type = kernel_data_fetch(objects, isect.object).primitive_type;
  }
#ifdef __HAIR__
  else if (optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
    /* Curve. */
    isect.u = __uint_as_float(optixGetAttribute_0());
    isect.v = __uint_as_float(optixGetAttribute_1());

    const KernelCurveSegment segment = kernel_data_fetch(curve_segments, isect.prim);
    isect.type = segment.type;
    isect.prim = segment.prim;
  }
#endif
  else {
    /* Point. */
    kernel_assert(optixGetHitKind() == CUSTOM_PRIMITIVE_HIT_KIND_POINT);
    isect.u = 0.0f;
    isect.v = 0.0f;
    isect.type = kernel_data_fetch(objects, isect.object).primitive_type;
  }

  return isect;
}

#ifdef __KERNEL_BEVEL_VARIANT__
/* BEVEL: BV-OPTIX-HW-TRACE begin */
/* Workaround for NVIDIA OptiX SDK 9.0.0 bug: `optixHitObjectGetTriangleBarycentrics()` and
 * `optixHitObjectGetCurveParameter()` omit `volatile` on their inline PTX asm, allowing nvcc
 * LICM to hoist them before `optixTraverse()` out of loops. Use `asm volatile` so hit-object
 * queries always execute on the current outgoing hit object after `optixHitObjectIsHit()`. */
ccl_device_forceinline float2 bevel_optix_hit_object_get_triangle_barycentrics()
{
  float f0;
  float f1;
  asm volatile("call (%0, %1), _optix_hitobject_get_triangle_barycentrics, ();"
               : "=f"(f0), "=f"(f1)
               :);
  return make_float2(f0, f1);
}

ccl_device_forceinline float bevel_optix_hit_object_get_curve_parameter()
{
  float f0;
  asm volatile("call (%0), _optix_hitobject_get_curve_parameter, ();" : "=f"(f0) :);
  return f0;
}

ccl_device_forceinline int bevel_optix_hit_object_get_object_id()
{
#  ifdef __OBJECT_MOTION__
  /* Always get the instance ID from the TLAS (a motion transform node may sit between TLAS and
   * BLAS). `optixHitObjectGetTransformListHandle` is `asm volatile` in OptiX SDK 9.0.0. */
  return (int)optixGetInstanceIdFromHandle(optixHitObjectGetTransformListHandle(0));
#  else
  return (int)optixHitObjectGetInstanceId();
#  endif
}
/* BEVEL: BV-OPTIX-HW-TRACE end */
#endif

/* Hit/miss functions. */

extern "C" __global__ void __miss__kernel_optix_miss()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST);
  /* BEVEL: P15-B3b end */
#endif
  /* 'kernel_path_lamp_emission' checks intersection distance, so need to set it even on a miss. */
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_5(PRIMITIVE_NONE);
}

extern "C" __global__ void __anyhit__kernel_optix_ignore()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST | BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL);
  /* BEVEL: P15-B3b end */
#endif
  return optixIgnoreIntersection();
}

extern "C" __global__ void __closesthit__kernel_optix_ignore()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST | BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL);
  /* BEVEL: P15-B3b end */
#endif
}

extern "C" __global__ void __anyhit__kernel_optix_local_hit()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL);
  /* BEVEL: P15-B3b end */
#endif
#if defined(__HAIR__) || defined(__POINTCLOUD__)
  if (!optixIsTriangleHit()) {
    /* Ignore curves and points. */
    return optixIgnoreIntersection();
  }
#endif

#ifdef __BVH_LOCAL__
#  ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST begin */
  const uint raw_p4 = optixGetPayload_4();
  const uint raw_p5 = optixGetPayload_5();
  const bool single_hit = bevel_optix_is_local_single_hit(raw_p5);
  const bool direct_blas = (raw_p4 != (uint)OBJECT_NONE) &&
                           bevel_optix_is_local_direct_blas(raw_p4);
  const int local_object = direct_blas ? (int)bevel_optix_unpack_local_object(raw_p4) :
                                         (int)raw_p4;
  /* Direct single-GAS traversal has no instance transform node so `get_object_id()` is undefined;
   * carry the target object ID in `p4` and skip the TLAS instance check. */
  const int object = direct_blas ? local_object : get_object_id();
  if (!direct_blas && object != local_object) {
    /* Only intersect with matching object. */
    return optixIgnoreIntersection();
  }
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST end */
#  else
  const int object = get_object_id();
  if (object != optixGetPayload_4() /* local_object */) {
    /* Only intersect with matching object. */
    return optixIgnoreIntersection();
  }
#  endif

  const int prim = optixGetPrimitiveIndex();
  ccl_private Ray *const ray = get_payload_ptr_6<Ray>();
  if (intersection_skip_self_local(ray->self, prim)) {
    return optixIgnoreIntersection();
  }

#  ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST begin */
  if (single_hit) {
    /* Closest-single-hit mode (Bounce-0 Direct BLAS or Tier A TLAS): record candidate hit without
     * computing dead `Ng` (unused by `subsurface_random_walk`), and accept the intersection
     * (do NOT call optixIgnoreIntersection) so RT cores shrink ray.tmax automatically. */
    LocalIntersection *const local_isect = get_payload_ptr_2<LocalIntersection>();
    Intersection *const isect = &local_isect->hits[0];
    isect->t = optixGetRayTmax();
    isect->prim = prim;
    isect->object = object;
    isect->type = kernel_data_fetch(objects, object).primitive_type;

    const float2 barycentrics = optixGetTriangleBarycentrics();
    isect->u = barycentrics.x;
    isect->v = barycentrics.y;
    local_isect->num_hits = 1;
    return;
  }
  const uint max_hits = bevel_optix_unpack_local_max_hits(raw_p5);
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST end */
#  else
  const uint max_hits = optixGetPayload_5();
#  endif
  if (max_hits == 0) {
    /* Special case for when no hit information is requested, just report that something was hit */
    optixSetPayload_5(true);
    return optixTerminateRay();
  }

  const float isect_t = optixGetRayTmax();
  uint *const lcg_state = get_payload_ptr_0<uint>();
  LocalIntersection *const local_isect = get_payload_ptr_2<LocalIntersection>();

  const int hit_index = local_intersect_get_record_index(
      local_isect, isect_t, lcg_state, max_hits);
  if (hit_index == -1) {
    return optixIgnoreIntersection();
  }

  Intersection *isect = &local_isect->hits[hit_index];
  isect->t = isect_t;
  isect->prim = prim;
#  ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  isect->object = object;
  /* BEVEL: BV-OPTIX-HW-TRACE end */
#  else
  isect->object = get_object_id();
#  endif
  isect->type = kernel_data_fetch(objects, isect->object).primitive_type;

  const float2 barycentrics = optixGetTriangleBarycentrics();
  isect->u = barycentrics.x;
  isect->v = barycentrics.y;

  /* Record geometric normal. */
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  const packed_uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
  const float3 tri_a = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 tri_b = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 tri_c = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);

  local_isect->Ng[hit_index] = normalize(cross(tri_b - tri_a, tri_c - tri_a));

  /* Continue tracing (without this the trace call would return after the first hit). */
  optixIgnoreIntersection();
#endif
}

extern "C" __global__ void __anyhit__kernel_optix_shadow_all_hit()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL);
  /* BEVEL: P15-B3b end */
#endif
#ifdef __TRANSPARENT_SHADOWS__
  KernelGlobals kg = nullptr;

  ccl_private BVHShadowAllPayload *payload = get_payload_ptr_0<BVHShadowAllPayload>();
  const uint ray_visibility = optixGetPayload_4();
#  if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  /* Compact 5-word `BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL` packs `ray` in `(p2, p3)` while
   * keeping `p4 = ray_visibility` aligned with custom curve/point intersection programs. */
  ccl_private Ray *const ray = get_payload_ptr_2<Ray>();
  /* BEVEL: P15-B3b end */
#  else
  ccl_private Ray *const ray = get_payload_ptr_6<Ray>();
#  endif

#  ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: P15-B3a begin */
  /* Per-object opaque triangle fast-path: skip `get_intersection()`, barycentrics,
   * `objects[object].primitive_type`, `tri_shader[prim]`, and `shaders[s].flags` when every shader
   * on the hit mesh lacks `SD_HAS_TRANSPARENT_SHADOW`. Preserves visibility, shadow-linking, and
   * self-shadow filtering 100% identically to `bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>`. */
  if (optixIsTriangleHit()) {
    const int object = get_object_id();
    if ((kernel_data_fetch(object_flag, object) & SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW) == 0u) {
#    ifdef __VISIBILITY_FLAG__
      if (((kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK) != 0u ||
           (ray_visibility & ~0xFFu) != 0u) &&
          (kernel_data_fetch(objects, object).visibility & ray_visibility) == 0)
      {
        optixIgnoreIntersection();
        return;
      }
#    endif
#    ifdef __SHADOW_LINKING__
      if (intersection_skip_shadow_link(kg, ray->self, object)) {
        optixIgnoreIntersection();
        return;
      }
#    endif
      const int prim = optixGetPrimitiveIndex();
      if (intersection_skip_self_shadow(ray->self, object, prim)) {
        optixIgnoreIntersection();
        return;
      }
      payload->throughput = zero_float3();
      optixTerminateRay();
      return;
    }
  }
  /* BEVEL: P15-B3a end */
#  endif

  Intersection isect = get_intersection();
  if (!bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>(
          kg, payload->state, *payload, ray->self, ray_visibility, isect))
  {
    optixTerminateRay();
    return;
  }

  /* The idea here is to accept the hit, so that traversal won't consider any more hits beyond the
   * distance of the current hit anymore.
   *
   * We could accept the hit which is furthest away from the ones that are already recorded (for
   * this `>` needs to be replaced with `>=`). However, doing so has a performance impact in the
   * pabellon benchmark scene. The hypothesis here is that allowing to traverse one extra hit after
   * the array is filled allows to hit an opaque surface and do early exit from the shadow shading.
   *
   * Similar to this logic (allowing an extra hit) was in the original OptiX integration, so we
   * just keep following it to avoid performance regression. There is no the correct solution here,
   * as it depends on the scene. For example, if there are many transparent surfaces with no opaque
   * hit then it is faster to start accepting hits as soon as possible. However, if there are many
   * transparent surfaces, followed up with an opaque surface, it is faster to not accept any hit
   * and allow the opaque optimization to lead to an early output from the intersect-shade loop. */
#  if defined(__BEVEL_CUTOUT__) || defined(__BEVEL_GLASS_SHADOW__)
  /* BEVEL: BV-B10-3 / BV-GLASS-SHADOW begin */
  /* Keep OptiX traversing the entire shadow ray in Round 1 when cut-out or glass-shadow
   * shortcuts are active: skipped transparent hits are counted and accumulated in the filter
   * without entering the recorded hit array, so pruning beyond `max_record_isect_t` in Round 1
   * would drop their counts and tint attenuation. On Round 2+ (`PATH_RAY_BEVEL_SHADOW_ACCUM_DONE`
   * set), all shortcut hits have already been accumulated so normal pruning resumes. */
  if ((kernel_data.kernel_features &
       (KERNEL_FEATURE_BEVEL_CUTOUT | KERNEL_FEATURE_BEVEL_GLASS_SHADOW)) &&
      !(INTEGRATOR_STATE(payload->state, shadow_path, flag) & PATH_RAY_BEVEL_SHADOW_ACCUM_DONE))
  {
    optixIgnoreIntersection();
    return;
  }
  /* BEVEL: BV-B10-3 / BV-GLASS-SHADOW end */
#  endif
  if (isect.t > payload->max_record_isect_t) {
    return;
  }

  optixIgnoreIntersection();
#endif
}

extern "C" __global__ void __anyhit__kernel_optix_volume_test()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST);
  /* BEVEL: P15-B3b end */
#endif
#if defined(__HAIR__) || defined(__POINTCLOUD__)
  if (!optixIsTriangleHit()) {
    /* Ignore curves. */
    return optixIgnoreIntersection();
  }
#endif

  KernelGlobals kg = nullptr;

  const int object = get_object_id();
  const int prim = optixGetPrimitiveIndex();
  ccl_private Ray *const ray = get_payload_ptr_6<Ray>();
  const uint ray_visibility = optixGetPayload_4();

  if (bvh_volume_anyhit_triangle_filter(kg, object, prim, ray->self, ray_visibility)) {
    return optixIgnoreIntersection();
  }
}

extern "C" __global__ void __anyhit__kernel_optix_visibility_test()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST);
  /* BEVEL: P15-B3b end */
#endif
  const uint object = get_object_id();
  const uint visibility = optixGetPayload_4();
#ifdef __VISIBILITY_FLAG__
  if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
    return optixIgnoreIntersection();
  }
#endif

  int prim = optixGetPrimitiveIndex();
  if (optixIsTriangleHit()) {
    /* Triangle. */
  }
#ifdef __HAIR__
  else if (optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
    /* Curve. */
    prim = kernel_data_fetch(curve_segments, prim).prim;
  }
#endif

  ccl_private Ray *const ray = get_payload_ptr_6<Ray>();

  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
#ifdef __SHADOW_LINKING__
    if (intersection_skip_shadow_link(nullptr, ray->self, object)) {
      return optixIgnoreIntersection();
    }
#endif

    if (intersection_skip_self_shadow(ray->self, object, prim)) {
      return optixIgnoreIntersection();
    }
    else {
      /* Shadow ray early termination. */
      return optixTerminateRay();
    }
  }
  else {
    if (intersection_skip_self(ray->self, object, prim)) {
      return optixIgnoreIntersection();
    }
  }
}

extern "C" __global__ void __closesthit__kernel_optix_hit()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST);
  /* BEVEL: P15-B3b end */
#endif
  const int object = get_object_id();
  const int prim = optixGetPrimitiveIndex();

  optixSetPayload_0(__float_as_uint(optixGetRayTmax())); /* Intersection distance */
  optixSetPayload_4(object);

  if (optixIsTriangleHit()) {
    const float2 barycentrics = optixGetTriangleBarycentrics();
    optixSetPayload_1(__float_as_uint(barycentrics.x));
    optixSetPayload_2(__float_as_uint(barycentrics.y));
    optixSetPayload_3(prim);
    optixSetPayload_5(kernel_data_fetch(objects, object).primitive_type);
  }
  else if (optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
    const KernelCurveSegment segment = kernel_data_fetch(curve_segments, prim);
    optixSetPayload_1(optixGetAttribute_0()); /* Same as 'optixGetCurveParameter()' */
    optixSetPayload_2(optixGetAttribute_1());
    optixSetPayload_3(segment.prim);
    optixSetPayload_5(segment.type);
  }
  else {
    kernel_assert(optixGetHitKind() == CUSTOM_PRIMITIVE_HIT_KIND_POINT);
    optixSetPayload_1(0);
    optixSetPayload_2(0);
    optixSetPayload_3(prim);
    optixSetPayload_5(kernel_data_fetch(objects, object).primitive_type);
  }
}

/* Custom primitive intersection functions. */

#ifdef __HAIR__
ccl_device_inline void optix_intersection_curve(const int prim, const int type)
{
  const int object = get_object_id();

#  ifdef __VISIBILITY_FLAG__
  const uint visibility = optixGetPayload_4();
  if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
    return;
  }
#  endif

  const float3 ray_P = optixGetObjectRayOrigin();
  const float3 ray_D = optixGetObjectRayDirection();
  const float ray_tmin = optixGetRayTmin();

#  ifdef __OBJECT_MOTION__
  const float time = optixGetRayTime();
#  else
  const float time = 0.0f;
#  endif

  Intersection isect;
  isect.t = optixGetRayTmax();

  if (curve_intersect(nullptr, &isect, ray_P, ray_D, ray_tmin, isect.t, object, prim, time, type))
  {
    optixReportIntersection(isect.t,
                            CUSTOM_PRIMITIVE_HIT_KIND_CURVE,
                            __float_as_int(isect.u),  /* Attribute_0 */
                            __float_as_int(isect.v)); /* Attribute_1 */
  }
}

extern "C" __global__ void __intersection__curve_ribbon()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST | BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL);
  /* BEVEL: P15-B3b end */
#endif
  const KernelCurveSegment segment = kernel_data_fetch(curve_segments, optixGetPrimitiveIndex());
  const int prim = segment.prim;
  const int type = segment.type;
  if ((type & PRIMITIVE_CURVE) == PRIMITIVE_CURVE_RIBBON) {
    optix_intersection_curve(prim, type);
  }
}
#endif

#ifdef __POINTCLOUD__
extern "C" __global__ void __intersection__point()
{
#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixSetPayloadTypes(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST | BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL);
  /* BEVEL: P15-B3b end */
#endif
  const int prim = optixGetPrimitiveIndex();
  const int object = get_object_id();
  const int type = kernel_data_fetch(objects, object).primitive_type;

#  ifdef __VISIBILITY_FLAG__
  const uint visibility = optixGetPayload_4();
  if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
    return;
  }
#  endif

  const float3 ray_P = optixGetObjectRayOrigin();
  const float3 ray_D = optixGetObjectRayDirection();
  const float ray_tmin = optixGetRayTmin();

#  ifdef __OBJECT_MOTION__
  const float time = optixGetRayTime();
#  else
  const float time = 0.0f;
#  endif

  Intersection isect;
  isect.t = optixGetRayTmax();

  if (point_or_gsplat_intersect(
          nullptr, &isect, ray_P, ray_D, ray_tmin, isect.t, object, prim, time, type))
  {
    optixReportIntersection(isect.t, CUSTOM_PRIMITIVE_HIT_KIND_POINT);
  }
}
#endif

/* Scene intersection. */

ccl_device_intersect bool scene_intersect(KernelGlobals kg,
                                          const ccl_private Ray *ray,
                                          const uint visibility,
                                          ccl_private Intersection *isect)
{
  /* Note: some registers have hardcoded meaning.
   * Be careful when changing the values here. See the note at the top of this file for more
   * details. */
  uint p0 = 0;
  uint p1 = 0;
  uint p2 = 0;
  uint p3 = 0;
  uint p4 = visibility;
  uint p5 = PRIMITIVE_NONE;
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

  uint ray_mask = visibility & 0xFF;
  uint ray_flags = OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
#ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  const bool can_disable_anyhit =
      (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) ?
          bevel_optix_can_disable_anyhit_shadow(ray->self.object,
                                                ray->self.light_object,
                                                ray_mask,
                                                visibility,
                                                kernel_params.bevel_optix_flags,
                                                kernel_data.kernel_features) :
          bevel_optix_can_disable_anyhit_closest(ray->self.object,
                                                 ray_mask,
                                                 visibility,
                                                 kernel_params.bevel_optix_flags,
                                                 kernel_data.kernel_features);
  if (can_disable_anyhit) {
    ray_flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT;
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */
#endif
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }
  else if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
    ray_flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  }

#ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: P14-D1 / P15-B3b begin */
  if ((kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_HW_TRACE_DISABLED) == 0u) {
    const OptixTraversableHandle handle = intersection_ray_valid(ray) ? kernel_data.device_bvh : 0;
    if (can_disable_anyhit) {
      if ((kernel_data.kernel_features &
           (KERNEL_FEATURE_HAIR_RIBBON | KERNEL_FEATURE_POINTCLOUD)) == 0ULL)
      {
        /* Pure hardware traversal (100% of primary rays on triangle/thick-hair scenes): zero
         * live payload inputs/outputs, zero CH/MS SBT dispatch. */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
        uint u0 = optixUndefinedValue();
        uint u1 = optixUndefinedValue();
        uint u2 = optixUndefinedValue();
        uint u3 = optixUndefinedValue();
        uint u4 = optixUndefinedValue();
        uint u5 = optixUndefinedValue();
        uint u6 = optixUndefinedValue();
        uint u7 = optixUndefinedValue();
        optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
                      handle,
                      ray->P,
                      ray->D,
                      ray->tmin,
                      ray->tmax,
                      ray->time,
                      ray_mask,
                      ray_flags,
                      0, /* SBT offset for PG_HITD */
                      0,
                      0,
                      u0,
                      u1,
                      u2,
                      u3,
                      u4,
                      u5,
                      u6,
                      u7);
#  else
        optixTraverse(handle,
                      ray->P,
                      ray->D,
                      ray->tmin,
                      ray->tmax,
                      ray->time,
                      ray_mask,
                      ray_flags,
                      0, /* SBT offset for PG_HITD */
                      0,
                      0);
#  endif
      }
      else {
        /* Custom intersection programs (`__intersection__curve_ribbon` / `__intersection__point`)
         * still execute with `DISABLE_ANYHIT` and read `p4 = visibility`. */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
        uint u0 = optixUndefinedValue();
        uint u1 = optixUndefinedValue();
        uint u2 = optixUndefinedValue();
        uint u3 = optixUndefinedValue();
        uint u5 = optixUndefinedValue();
        uint u6 = optixUndefinedValue();
        uint u7 = optixUndefinedValue();
        optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
                      handle,
                      ray->P,
                      ray->D,
                      ray->tmin,
                      ray->tmax,
                      ray->time,
                      ray_mask,
                      ray_flags,
                      0, /* SBT offset for PG_HITD */
                      0,
                      0,
                      u0,
                      u1,
                      u2,
                      u3,
                      p4,
                      u5,
                      u6,
                      u7);
#  else
        optixTraverse(handle,
                      ray->P,
                      ray->D,
                      ray->tmin,
                      ray->tmax,
                      ray->time,
                      ray_mask,
                      ray_flags,
                      0, /* SBT offset for PG_HITD */
                      0,
                      0,
                      p0,
                      p1,
                      p2,
                      p3,
                      p4);
#  endif
      }
    }
    else {
      /* Any-hit enabled (`__anyhit__kernel_optix_visibility_test` reads `p4 = visibility` and
       * `p6/p7 = ray`): traverse inline and read hit object directly without CH/MS invocation. */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
      uint u0 = optixUndefinedValue();
      uint u1 = optixUndefinedValue();
      uint u2 = optixUndefinedValue();
      uint u3 = optixUndefinedValue();
      uint u5 = optixUndefinedValue();
      optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
                    handle,
                    ray->P,
                    ray->D,
                    ray->tmin,
                    ray->tmax,
                    ray->time,
                    ray_mask,
                    ray_flags,
                    0, /* SBT offset for PG_HITD */
                    0,
                    0,
                    u0,
                    u1,
                    u2,
                    u3,
                    p4,
                    u5,
                    p6,
                    p7);
#  else
      optixTraverse(handle,
                    ray->P,
                    ray->D,
                    ray->tmin,
                    ray->tmax,
                    ray->time,
                    ray_mask,
                    ray_flags,
                    0, /* SBT offset for PG_HITD */
                    0,
                    0,
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7);
#  endif
    }

    if (!optixHitObjectIsHit()) {
      isect->t = ray->tmax;
      isect->u = 0.0f;
      isect->v = 0.0f;
      isect->prim = 0;
      isect->object = OBJECT_NONE;
      isect->type = PRIMITIVE_NONE;
      return false;
    }

    const int object = bevel_optix_hit_object_get_object_id();
    const int prim = (int)optixHitObjectGetPrimitiveIndex();
    const uint hit_kind = optixHitObjectGetHitKind();

    isect->t = optixHitObjectGetRayTmax();
    isect->object = object;

    if (hit_kind == OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE ||
        hit_kind == OPTIX_HIT_KIND_TRIANGLE_BACK_FACE)
    {
      const float2 barycentrics = bevel_optix_hit_object_get_triangle_barycentrics();
      isect->u = barycentrics.x;
      isect->v = barycentrics.y;
      isect->prim = prim;
      isect->type = kernel_data_fetch(objects, object).primitive_type;
    }
#  ifdef __HAIR__
    else if (hit_kind != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
      const KernelCurveSegment segment = kernel_data_fetch(curve_segments, prim);
      if (hit_kind == CUSTOM_PRIMITIVE_HIT_KIND_CURVE) {
        isect->u = __uint_as_float(optixHitObjectGetAttribute_0());
        isect->v = __uint_as_float(optixHitObjectGetAttribute_1());
      }
      else {
        isect->u = bevel_optix_hit_object_get_curve_parameter();
        isect->v = 0.0f;
      }
      isect->prim = segment.prim;
      isect->type = segment.type;
    }
#  endif
    else {
      kernel_assert(hit_kind == CUSTOM_PRIMITIVE_HIT_KIND_POINT);
      isect->u = 0.0f;
      isect->v = 0.0f;
      isect->prim = prim;
      isect->type = kernel_data_fetch(objects, object).primitive_type;
    }

    return true;
  }
  /* BEVEL: P14-D1 end */
#endif

#if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixTrace(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
             intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
             ray->P,
             ray->D,
             ray->tmin,
             ray->tmax,
             ray->time,
             ray_mask,
             ray_flags,
             0, /* SBT offset for PG_HITD */
             0,
             0,
             p0,
             p1,
             p2,
             p3,
             p4,
             p5,
             p6,
             p7);

  isect->t = __uint_as_float(p0);
  isect->type = p5;
  if (p5 == PRIMITIVE_NONE) {
    isect->u = 0.0f;
    isect->v = 0.0f;
    isect->prim = 0;
    isect->object = OBJECT_NONE;
    return false;
  }
  isect->u = __uint_as_float(p1);
  isect->v = __uint_as_float(p2);
  isect->prim = p3;
  isect->object = p4;
  return true;
  /* BEVEL: P15-B3b end */
#else
  optixTrace(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
             ray->P,
             ray->D,
             ray->tmin,
             ray->tmax,
             ray->time,
             ray_mask,
             ray_flags,
             0, /* SBT offset for PG_HITD */
             0,
             0,
             p0,
             p1,
             p2,
             p3,
             p4,
             p5,
             p6,
             p7);

  isect->t = __uint_as_float(p0);
  isect->u = __uint_as_float(p1);
  isect->v = __uint_as_float(p2);
  isect->prim = p3;
  isect->object = p4;
  isect->type = p5;

  return p5 != PRIMITIVE_NONE;
#endif
}

ccl_device_intersect bool scene_intersect_shadow(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility)
{
  /* Note: some registers have hardcoded meaning.
   * Be careful when changing the values here. See the note at the top of this file for more
   * details. */
  uint p0 = 0;
  uint p1 = 0;
  uint p2 = 0;
  uint p3 = 0;
  uint p4 = visibility;
  uint p5 = PRIMITIVE_NONE;
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

  uint ray_mask = visibility & 0xFF;
  uint ray_flags = OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
#ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  const bool can_disable_anyhit = bevel_optix_can_disable_anyhit_shadow(
      ray->self.object,
      ray->self.light_object,
      ray_mask,
      visibility,
      kernel_params.bevel_optix_flags,
      kernel_data.kernel_features);
  if (can_disable_anyhit) {
    ray_flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT;
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */
#endif
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }
  else if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
    ray_flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  }

#ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: P14-D1 / P15-B3b begin */
  if (can_disable_anyhit &&
      (kernel_data.kernel_features &
       (KERNEL_FEATURE_HAIR_RIBBON | KERNEL_FEATURE_POINTCLOUD)) == 0ULL)
  {
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
    uint u0 = optixUndefinedValue();
    uint u1 = optixUndefinedValue();
    uint u2 = optixUndefinedValue();
    uint u3 = optixUndefinedValue();
    uint u4 = optixUndefinedValue();
    uint u5 = optixUndefinedValue();
    uint u6 = optixUndefinedValue();
    uint u7 = optixUndefinedValue();
    optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
                  intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                  ray->P,
                  ray->D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  ray_mask,
                  ray_flags,
                  0, /* SBT offset for PG_HITD */
                  0,
                  0,
                  u0,
                  u1,
                  u2,
                  u3,
                  u4,
                  u5,
                  u6,
                  u7);
#  else
    optixTraverse(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                  ray->P,
                  ray->D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  ray_mask,
                  ray_flags,
                  0, /* SBT offset for PG_HITD */
                  0,
                  0);
#  endif
    return optixHitObjectIsHit();
  }
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
  uint u0 = optixUndefinedValue();
  uint u1 = optixUndefinedValue();
  uint u2 = optixUndefinedValue();
  uint u3 = optixUndefinedValue();
  uint u5 = optixUndefinedValue();
  optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                ray_flags,
                0, /* SBT offset for PG_HITD */
                0,
                0,
                u0,
                u1,
                u2,
                u3,
                p4,
                u5,
                p6,
                p7);

  return optixHitObjectIsHit();
#  endif
  /* BEVEL: P14-D1 / P15-B3b end */
#endif

  optixTraverse(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                ray_flags,
                0, /* SBT offset for PG_HITD */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);

  return optixHitObjectIsHit();
}

#ifdef __BVH_LOCAL__
#  ifdef __KERNEL_BEVEL_VARIANT__
/* BEVEL: BV-SSS-WALK-FAST begin */
/* Fast single-hit local intersection for random-walk SSS using loop-hoisted per-object
 * direct-BLAS handle, inverse transform, and primitive type:
 * - Bounce >= 1 (`ray->self.prim == PRIM_NONE`) with direct BLAS: pure hardware RT traversal
 *   (`OPTIX_RAY_FLAG_DISABLE_ANYHIT`, zero TLAS, zero any-hit calls).
 * - Bounce == 0 (`ray->self.prim != PRIM_NONE`) with direct BLAS: single-GAS direct BLAS
 *   traversal (`OPTIX_RAY_FLAG_ENFORCE_ANYHIT`, `PG_HITL` SBT offset 2, `p4` tagged with
 *   `BEVEL_OPTIX_LOCAL_DIRECT_BLAS_BIT` so `__anyhit__kernel_optix_local_hit` skips
 *   `get_object_id()` and only filters `intersection_skip_self_local`).
 * - Fallback (`blas_handle == 0`): Tier A single-hit TLAS traversal.
 * - Skips dead `local_isect->Ng[0]` calculation (`subsurface_random_walk` never reads `Ng`). */
ccl_device_intersect void bevel_scene_intersect_local_single_cached(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    ccl_private LocalIntersection *local_isect,
    const int local_object,
    const OptixTraversableHandle blas_handle,
    const bool has_itfm,
    const ccl_private Transform *itfm,
    const int obj_prim_type)
{
  local_isect->num_hits = 0;
  if (local_object < 0) {
    return;
  }

  if (blas_handle != 0) {
    float3 ray_P = ray->P;
    float3 ray_D = ray->D;
    if (has_itfm) {
      ray_P = transform_point(itfm, ray->P);
      ray_D = transform_direction(itfm, ray->D);
    }

    if (ray->self.prim == PRIM_NONE) {
      /* Tier B: Direct BLAS hardware traversal on bounce >= 1 (`DISABLE_ANYHIT`). */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
      uint u0 = optixUndefinedValue();
      uint u1 = optixUndefinedValue();
      uint u2 = optixUndefinedValue();
      uint u3 = optixUndefinedValue();
      uint u4 = optixUndefinedValue();
      uint u5 = optixUndefinedValue();
      uint u6 = optixUndefinedValue();
      uint u7 = optixUndefinedValue();
      optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL,
                    intersection_ray_valid(ray) ? blas_handle : 0,
                    ray_P,
                    ray_D,
                    ray->tmin,
                    ray->tmax,
                    ray->time,
                    0xFF,
                    OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                    0,
                    0,
                    0,
                    u0,
                    u1,
                    u2,
                    u3,
                    u4,
                    u5,
                    u6,
                    u7);
#  else
      optixTraverse(intersection_ray_valid(ray) ? blas_handle : 0,
                    ray_P,
                    ray_D,
                    ray->tmin,
                    ray->tmax,
                    ray->time,
                    0xFF,
                    OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                    0,
                    0,
                    0);
#  endif

      if (optixHitObjectIsHit()) {
        const int prim = (int)optixHitObjectGetPrimitiveIndex();
        const float2 barycentrics = bevel_optix_hit_object_get_triangle_barycentrics();

        ccl_private Intersection *const isect = &local_isect->hits[0];
        isect->t = optixHitObjectGetRayTmax();
        isect->prim = prim;
        isect->object = local_object;
        isect->type = obj_prim_type;
        isect->u = barycentrics.x;
        isect->v = barycentrics.y;
        local_isect->num_hits = 1;
      }
      return;
    }

    /* Tier B0: Bounce == 0 direct BLAS with self-prim any-hit filter (bypasses TLAS). */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
    uint p0 = optixUndefinedValue();
    uint p1 = optixUndefinedValue();
#  else
    uint p0 = 0;
    uint p1 = 0;
#  endif
    uint p2 = pointer_pack_to_uint_0(local_isect);
    uint p3 = pointer_pack_to_uint_1(local_isect);
    uint p4 = bevel_optix_pack_local_object((uint)local_object, true);
    uint p5 = bevel_optix_pack_local_max_hits(1u, true);
    uint p6 = pointer_pack_to_uint_0(ray);
    uint p7 = pointer_pack_to_uint_1(ray);

#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
    optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL,
                  intersection_ray_valid(ray) ? blas_handle : 0,
                  ray_P,
                  ray_D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  0xFF,
                  OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                  2, /* SBT offset for PG_HITL */
                  0,
                  0,
                  p0,
                  p1,
                  p2,
                  p3,
                  p4,
                  p5,
                  p6,
                  p7);
#  else
    optixTraverse(intersection_ray_valid(ray) ? blas_handle : 0,
                  ray_P,
                  ray_D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  0xFF,
                  OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                  2, /* SBT offset for PG_HITL */
                  0,
                  0,
                  p0,
                  p1,
                  p2,
                  p3,
                  p4,
                  p5,
                  p6,
                  p7);
#  endif
    return;
  }

  /* Inside the dedicated single-GAS subsurface BLAS pipeline (`ALLOW_SINGLE_GAS`), every
   * traceable mesh has `blas_handle != 0`. Any remaining `blas_handle == 0` object is a
   * non-mesh (hair/pointcloud/volume), for which `__anyhit__kernel_optix_local_hit` always
   * returns 0 hits; never trace TLAS IAS inside a single-GAS pipeline. */
  if ((kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS) != 0u) {
    return;
  }

  /* Tier A: Single-hit TLAS fallback (motion-blurred objects or direct BLAS disabled). */
#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
  uint p0 = optixUndefinedValue();
  uint p1 = optixUndefinedValue();
#  else
  uint p0 = 0;
  uint p1 = 0;
#  endif
  uint p2 = pointer_pack_to_uint_0(local_isect);
  uint p3 = pointer_pack_to_uint_1(local_isect);
  uint p4 = bevel_optix_pack_local_object((uint)local_object, false);
  uint p5 = bevel_optix_pack_local_max_hits(1u, true);
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

#  if BEVEL_OPTIX_USE_PAYLOAD_TYPES
  optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                0xFF,
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                2, /* SBT offset for PG_HITL */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);
#  else
  optixTraverse(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                0xFF,
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                2, /* SBT offset for PG_HITL */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);
#  endif
}
/* BEVEL: BV-SSS-WALK-FAST end */
#  endif

template<bool single_hit = false>
ccl_device_intersect bool scene_intersect_local(KernelGlobals kg,
                                                const ccl_private Ray *ray,
                                                ccl_private LocalIntersection *local_isect,
                                                const int local_object,
                                                ccl_private uint *lcg_state,
                                                const int max_hits)
{
#  ifdef __KERNEL_BEVEL_VARIANT__
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST begin */
  if constexpr (single_hit) {
    if (max_hits == 1 && lcg_state == nullptr && local_isect != nullptr) {
      OptixTraversableHandle blas_handle = 0;
      if (local_object >= 0 &&
          (kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED) != 0u &&
          kernel_params.bevel_object_blas_handle != nullptr)
      {
        blas_handle = (OptixTraversableHandle)kernel_params.bevel_object_blas_handle[local_object];
      }
      const bool has_itfm = (blas_handle != 0) &&
                            !(kernel_data_fetch(object_flag, local_object) &
                              SD_OBJECT_TRANSFORM_APPLIED);
      Transform itfm ccl_optional_struct_init;
      if (has_itfm) {
        itfm = object_fetch_transform(kg, local_object, OBJECT_INVERSE_TRANSFORM);
      }
      const int obj_prim_type = (blas_handle != 0) ?
                                    kernel_data_fetch(objects, local_object).primitive_type :
                                    0;
      bevel_scene_intersect_local_single_cached(
          kg, ray, local_isect, local_object, blas_handle, has_itfm, &itfm, obj_prim_type);
      return false;
    }
  }
  /* BEVEL: BV-OPTIX-HW-TRACE / BV-SSS-WALK-FAST end */
#  endif

  /* Note: some registers have hardcoded meaning.
   * Be careful when changing the values here. See the note at the top of this file for more
   * details. */
  uint p0 = pointer_pack_to_uint_0(lcg_state);
  uint p1 = pointer_pack_to_uint_1(lcg_state);
  uint p2 = pointer_pack_to_uint_0(local_isect);
  uint p3 = pointer_pack_to_uint_1(local_isect);
  uint p4 = local_object;
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

  /* Is set to zero on miss or if ray is aborted, so can be used as return value. */
  uint p5 = max_hits;

  if (local_isect) {
    local_isect->num_hits = 0; /* Initialize hit count to zero. */
  }
#  if defined(__KERNEL_BEVEL_VARIANT__) && defined(__BEVEL_OPTIX_SUBSURFACE_DIRECT_BLAS__)
  /* BEVEL: BV-OPTIX-HW-TRACE / P14-C begin */
  /* In `kernel_optix_bevel.ptx` (`__BEVEL_OPTIX_SUBSURFACE_DIRECT_BLAS__` defined in
   * `kernel_bevel.cu`, NOT in `kernel_shader_raytrace_bevel.cu`), the sole caller of multi-hit
   * `scene_intersect_local<false>` is `subsurface_disk` (Burley SSS) inside `INTERSECT_SUBSURFACE`.
   * Route directly to the object's single-GAS BLAS whenever `SUBSURFACE_SINGLE_GAS` is active so
   * Burley disk SSS stays 100% single-GAS legal inside `bevel_subsurface_blas_pipeline_`. */
  if ((kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS) != 0u) {
    OptixTraversableHandle blas_handle = 0;
    if (local_object >= 0 &&
        (kernel_params.bevel_optix_flags & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED) != 0u &&
        kernel_params.bevel_object_blas_handle != nullptr)
    {
      blas_handle = (OptixTraversableHandle)kernel_params.bevel_object_blas_handle[local_object];
    }
    if (blas_handle == 0) {
      return false;
    }
    float3 ray_P = ray->P;
    float3 ray_D = ray->D;
    if (!(kernel_data_fetch(object_flag, local_object) & SD_OBJECT_TRANSFORM_APPLIED)) {
      const Transform itfm = object_fetch_transform(kg, local_object, OBJECT_INVERSE_TRANSFORM);
      ray_P = transform_point(&itfm, ray->P);
      ray_D = transform_direction(&itfm, ray->D);
    }
    p4 = bevel_optix_pack_local_object((uint)local_object, true);
#    if BEVEL_OPTIX_USE_PAYLOAD_TYPES
    optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL,
                  intersection_ray_valid(ray) ? blas_handle : 0,
                  ray_P,
                  ray_D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  0xFF,
                  OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                  2, /* SBT offset for PG_HITL */
                  0,
                  0,
                  p0,
                  p1,
                  p2,
                  p3,
                  p4,
                  p5,
                  p6,
                  p7);
#    else
    optixTraverse(intersection_ray_valid(ray) ? blas_handle : 0,
                  ray_P,
                  ray_D,
                  ray->tmin,
                  ray->tmax,
                  ray->time,
                  0xFF,
                  OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                  2, /* SBT offset for PG_HITL */
                  0,
                  0,
                  p0,
                  p1,
                  p2,
                  p3,
                  p4,
                  p5,
                  p6,
                  p7);
#    endif
    return p5;
  }
  /* BEVEL: BV-OPTIX-HW-TRACE / P14-C end */
#  endif
#  if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                0xFF,
                /* Need to always call into __anyhit__kernel_optix_local_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                2, /* SBT offset for PG_HITL */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);
  /* BEVEL: P15-B3b end */
#  else
  optixTraverse(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                0xFF,
                /* Need to always call into __anyhit__kernel_optix_local_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                2, /* SBT offset for PG_HITL */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);
#  endif

  return p5;
}
#endif

#ifdef __TRANSPARENT_SHADOWS__
ccl_device_intersect void scene_intersect_shadow_all_optix(
    const ccl_private Ray *ccl_restrict ray,
    const uint ray_visibility,
    ccl_private BVHShadowAllPayload &ccl_restrict payload)
{
#  if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  uint ray_mask = ray_visibility & 0xFF;
  if (0 == ray_mask && (ray_visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  /* Compact 5-word read-only payload (`BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL`):
   *   p0/p1 = &payload, p2/p3 = ray, p4 = ray_visibility (shared with custom IS programs). */
  uint p0 = pointer_pack_to_uint_0(&payload);
  uint p1 = pointer_pack_to_uint_1(&payload);
  uint p2 = pointer_pack_to_uint_0(ray);
  uint p3 = pointer_pack_to_uint_1(ray);
  uint p4 = ray_visibility;

  optixTraverse(BEVEL_OPTIX_PAYLOAD_TYPE_SHADOW_ALL,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                /* Need to always call into __anyhit__kernel_optix_shadow_all_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                1, /* SBT offset for PG_HITS */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4);
  /* BEVEL: P15-B3b end */
#  else
  /* Note: some registers have hardcoded meaning.
   * Be careful when changing the values here. See the note at the top of this file for more
   * details. */
  uint p0 = pointer_pack_to_uint_0(&payload);
  uint p1 = pointer_pack_to_uint_1(&payload);
  uint p2 = 0;
  uint p3 = 0;
  uint p4 = ray_visibility;
  uint p5 = 0;
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

  uint ray_mask = ray_visibility & 0xFF;
  if (0 == ray_mask && (ray_visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  optixTraverse(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                /* Need to always call into __anyhit__kernel_optix_shadow_all_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                1, /* SBT offset for PG_HITS */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7);
#  endif
}
#endif

#ifdef __VOLUME__
ccl_device_intersect bool scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint visibility)
{
  /* Note: some registers have hardcoded meaning.
   * Be careful when changing the values here. See the note at the top of this file for more
   * details. */
  uint p0 = 0;
  uint p1 = 0;
  uint p2 = 0;
  uint p3 = 0;
  uint p4 = visibility;
  uint p5 = PRIMITIVE_NONE;
  uint p6 = pointer_pack_to_uint_0(ray);
  uint p7 = pointer_pack_to_uint_1(ray);

  uint ray_mask = visibility & 0xFF;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

#  if defined(__KERNEL_BEVEL_VARIANT__) && BEVEL_OPTIX_USE_PAYLOAD_TYPES
  /* BEVEL: P15-B3b begin */
  optixTrace(BEVEL_OPTIX_PAYLOAD_TYPE_CLOSEST,
             intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
             ray->P,
             ray->D,
             ray->tmin,
             ray->tmax,
             ray->time,
             ray_mask,
             /* Need to always call into __anyhit__kernel_optix_volume_test. */
             OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
             3, /* SBT offset for PG_HITV */
             0,
             0,
             p0,
             p1,
             p2,
             p3,
             p4,
             p5,
             p6,
             p7);

  isect->t = __uint_as_float(p0);
  isect->type = p5;
  if (p5 == PRIMITIVE_NONE) {
    isect->u = 0.0f;
    isect->v = 0.0f;
    isect->prim = 0;
    isect->object = OBJECT_NONE;
    return false;
  }
  isect->u = __uint_as_float(p1);
  isect->v = __uint_as_float(p2);
  isect->prim = p3;
  isect->object = p4;
  return true;
  /* BEVEL: P15-B3b end */
#  else
  optixTrace(intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
             ray->P,
             ray->D,
             ray->tmin,
             ray->tmax,
             ray->time,
             ray_mask,
             /* Need to always call into __anyhit__kernel_optix_volume_test. */
             OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
             3, /* SBT offset for PG_HITV */
             0,
             0,
             p0,
             p1,
             p2,
             p3,
             p4,
             p5,
             p6,
             p7);

  isect->t = __uint_as_float(p0);
  isect->u = __uint_as_float(p1);
  isect->v = __uint_as_float(p2);
  isect->prim = p3;
  isect->object = p4;
  isect->type = p5;

  return p5 != PRIMITIVE_NONE;
#  endif
}
#endif

CCL_NAMESPACE_END
