/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-OPTIX-HW-TRACE -- Strict-lossless OptiX hardware ray-tracing helpers:
 *   1. Hardware `OPTIX_RAY_FLAG_DISABLE_ANYHIT` eligibility for closest-hit and opaque shadow
 *      rays whenever hardware TLAS visibility masks are exact and no self-intersection / thick-hair
 *      / shadow-linking any-hit filter is required.
 *   2. Direct BLAS (single-GAS) local-intersection eligibility for `scene_intersect_local<true>`
 *      on random-walk SSS bounce >= 1 (`ray->self.prim == PRIM_NONE`).
 *   3. Single-hit TLAS local-intersection payload bit-packing (`p5` single-hit bit, `p4` direct
 *      BLAS bit) for Tier A closest-hit acceptance and deferred geometric normal calculation.
 *
 * Shared by OptiX GPU kernels (`kernel/device/optix/bvh.h`), host `OptiXDevice`
 * (`device/optix/device_impl.cpp`), and host unit tests (`bevel_optix_hw_trace_test.cpp`). */

#pragma once

#include "kernel/features.h"
#include "kernel/types.h"

#ifdef __KERNEL_GPU__
#  define bevel_optix_hw_trace_fn ccl_device_forceinline
#else
#  define bevel_optix_hw_trace_fn constexpr inline
#endif

CCL_NAMESPACE_BEGIN

/* Flag bits stored in `KernelParamsOptiX::bevel_optix_flags`. */
static constexpr uint32_t BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK = (1u << 0u);
static constexpr uint32_t BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED = (1u << 1u);
static constexpr uint32_t BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS = (1u << 2u);
static constexpr uint32_t BEVEL_OPTIX_FLAG_HW_TRACE_DISABLED = (1u << 3u);

/* Payload bit-packing constants for `scene_intersect_local<single_hit>` and
 * `__anyhit__kernel_optix_local_hit`.
 * - `p5` bit 31 marks Tier A closest-single-hit mode (`single_hit == true && max_hits == 1 &&
 *   lcg_state == nullptr`); bits [0..30] carry `max_hits`.
 * - `p4` bit 31 marks direct-BLAS local traversal; bits [0..30] carry `local_object`. */
static constexpr uint32_t BEVEL_OPTIX_LOCAL_SINGLE_HIT_BIT = 0x80000000u;
static constexpr uint32_t BEVEL_OPTIX_LOCAL_MAX_HITS_MASK = 0x7FFFFFFFu;
static constexpr uint32_t BEVEL_OPTIX_LOCAL_DIRECT_BLAS_BIT = 0x80000000u;
static constexpr uint32_t BEVEL_OPTIX_LOCAL_OBJECT_MASK = 0x7FFFFFFFu;

/* Returns true iff `scene_intersect` can safely replace `OPTIX_RAY_FLAG_ENFORCE_ANYHIT` with
 * `OPTIX_RAY_FLAG_DISABLE_ANYHIT` without altering any hit decision:
 * - `self_object == OBJECT_NONE`: `intersection_skip_self` is guaranteed false.
 * - `ray_mask != 0` and `(visibility & ~0xFFu) == 0u`: all requested visibility bits fit in the
 *   8-bit OptiX hardware instance visibility mask.
 * - `(bevel_optix_flags & BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK) == 0u`: no traceable object had
 *   `(visibility_for_tracing() & 0xFF) == 0` clamped to `0xFF`.
 * - `(kernel_features & KERNEL_FEATURE_HAIR_THICK) == 0ULL`: no built-in thick curves requiring
 *   any-hit end-cap filtering (ribbon hair and pointclouds check visibility inside their custom
 *   intersection programs, which are unaffected by `DISABLE_ANYHIT`). */
bevel_optix_hw_trace_fn bool bevel_optix_can_disable_anyhit_closest(const int self_object,
                                                                    const uint32_t ray_mask,
                                                                    const uint32_t visibility,
                                                                    const uint32_t bevel_optix_flags,
                                                                    const uint64_t kernel_features)
{
  return (self_object == OBJECT_NONE) && (ray_mask != 0u) && ((visibility & ~0xFFu) == 0u) &&
         ((bevel_optix_flags & BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK) == 0u) &&
         ((kernel_features & KERNEL_FEATURE_HAIR_THICK) == 0ULL);
}

/* Returns true iff `scene_intersect_shadow` can safely replace `OPTIX_RAY_FLAG_ENFORCE_ANYHIT`
 * with `OPTIX_RAY_FLAG_DISABLE_ANYHIT` (preserving `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT` when
 * `PATH_RAY_VISIBILITY_SHADOW_OPAQUE` is set):
 * - Same guarantees as `bevel_optix_can_disable_anyhit_closest`, plus:
 * - `self_light_object == OBJECT_NONE`: `intersection_skip_self_shadow` is guaranteed false.
 * - `(kernel_features & KERNEL_FEATURE_SHADOW_LINKING) == 0ULL`: `intersection_skip_shadow_link`
 *   is guaranteed false. */
bevel_optix_hw_trace_fn bool bevel_optix_can_disable_anyhit_shadow(const int self_object,
                                                                   const int self_light_object,
                                                                   const uint32_t ray_mask,
                                                                   const uint32_t visibility,
                                                                   const uint32_t bevel_optix_flags,
                                                                   const uint64_t kernel_features)
{
  return bevel_optix_can_disable_anyhit_closest(
             self_object, ray_mask, visibility, bevel_optix_flags, kernel_features) &&
         (self_light_object == OBJECT_NONE) &&
         ((kernel_features & KERNEL_FEATURE_SHADOW_LINKING) == 0ULL);
}

/* Returns true iff an object's BLAS handle may be recorded in `bevel_object_blas_handle` for
 * direct single-GAS local traversal (`scene_intersect_local<true>` on bounce >= 1):
 * - Must be traceable with a non-zero BLAS traversable handle.
 * - Must be a triangle mesh (`is_mesh && !is_volume`), excluding curves, pointclouds, and volumes.
 * - Must not use motion blur when the OptiX pipeline has motion blur enabled (which introduces
 *   motion BLAS or `OptixSRTMotionTransform` nodes between TLAS and BLAS). */
bevel_optix_hw_trace_fn bool bevel_optix_direct_blas_eligible(const bool is_traceable,
                                                              const bool blas_handle_nonzero,
                                                              const bool is_mesh,
                                                              const bool is_volume,
                                                              const bool pipeline_uses_motion_blur,
                                                              const bool obj_or_geom_motion)
{
  return is_traceable && blas_handle_nonzero && is_mesh && !is_volume &&
         !(pipeline_uses_motion_blur && obj_or_geom_motion);
}

/* Payload `p5` packing/unpacking helpers for local single-hit mode. */
bevel_optix_hw_trace_fn uint32_t bevel_optix_pack_local_max_hits(const uint32_t max_hits,
                                                                 const bool single_hit)
{
  return (max_hits & BEVEL_OPTIX_LOCAL_MAX_HITS_MASK) |
         (single_hit ? BEVEL_OPTIX_LOCAL_SINGLE_HIT_BIT : 0u);
}

bevel_optix_hw_trace_fn uint32_t bevel_optix_unpack_local_max_hits(const uint32_t packed_p5)
{
  return packed_p5 & BEVEL_OPTIX_LOCAL_MAX_HITS_MASK;
}

bevel_optix_hw_trace_fn bool bevel_optix_is_local_single_hit(const uint32_t packed_p5)
{
  return (packed_p5 & BEVEL_OPTIX_LOCAL_SINGLE_HIT_BIT) != 0u;
}

/* Payload `p4` packing/unpacking helpers for direct-BLAS bit tagging. */
bevel_optix_hw_trace_fn uint32_t bevel_optix_pack_local_object(const uint32_t local_object,
                                                               const bool direct_blas)
{
  return (local_object & BEVEL_OPTIX_LOCAL_OBJECT_MASK) |
         (direct_blas ? BEVEL_OPTIX_LOCAL_DIRECT_BLAS_BIT : 0u);
}

bevel_optix_hw_trace_fn uint32_t bevel_optix_unpack_local_object(const uint32_t packed_p4)
{
  return packed_p4 & BEVEL_OPTIX_LOCAL_OBJECT_MASK;
}

bevel_optix_hw_trace_fn bool bevel_optix_is_local_direct_blas(const uint32_t packed_p4)
{
  return (packed_p4 & BEVEL_OPTIX_LOCAL_DIRECT_BLAS_BIT) != 0u;
}

/* Parse `BEVEL_DISABLE_OPTIX_HW_TRACE` environment value (non-empty and not starting with '0'). */
bevel_optix_hw_trace_fn bool bevel_optix_hw_trace_env_value_disabled(const char *env)
{
  return (env != nullptr) && (env[0] != '\0') && (env[0] != '0');
}

/* Compute `KernelParamsOptiX::bevel_optix_flags`. When `disabled_by_env` is true, forces
 * `HAS_VIS_MASK_FALLBACK` on and `DIRECT_BLAS_ENABLED` off so both hardware-trace fast paths
 * cleanly disable. */
bevel_optix_hw_trace_fn uint32_t bevel_optix_compute_flags(const bool has_vis_mask_fallback,
                                                           const bool any_direct_blas,
                                                           const bool allow_single_gas,
                                                           const bool disabled_by_env)
{
  if (disabled_by_env) {
    return BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK;
  }
  uint32_t flags = 0u;
  if (has_vis_mask_fallback) {
    flags |= BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK;
  }
  if (any_direct_blas && allow_single_gas) {
    flags |= BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED;
  }
  return flags;
}

/* Returns true iff the dedicated single-GAS, triangle-only subsurface BLAS pipeline
 * (`bevel_subsurface_blas_pipeline_`) may be created/dispatched for
 * `DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE`:
 * - Must be Bevel variant (never Stock or OSL).
 * - Must not use motion blur (motion blur already configures `ALLOW_ANY` on `PIP_INTERSECT`).
 * - Must have `KERNEL_FEATURE_SUBSURFACE` enabled.
 * - Must not have `KERNEL_FEATURE_VOLUME` enabled (otherwise `subsurface_scatter` may invoke
 *   `integrator_volume_stack_update_for_subsurface`, which traces TLAS with `PG_HITV`).
 * - Must have valid direct BLAS handles for 100% of traceable mesh objects.
 * - Must not be disabled via `BEVEL_DISABLE_OPTIX_HW_TRACE`. */
bevel_optix_hw_trace_fn bool bevel_optix_use_subsurface_blas_pipeline(
    const bool bevel_variant,
    const bool uses_motion_blur,
    const bool has_subsurface,
    const bool all_meshes_have_direct_blas,
    const bool hw_trace_disabled,
    const bool has_volume = false)
{
  return bevel_variant && !uses_motion_blur && has_subsurface && !has_volume &&
         all_meshes_have_direct_blas && !hw_trace_disabled;
}

CCL_NAMESPACE_END
