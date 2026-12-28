/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-WAVEFRONT-SLIM -- Zero-stall GPU path compaction, feature-gated `shadow_isect` SoA
 * allocation, and dirty-flagged `integrator_state` constant-memory uploads.
 *
 * Pure host-side helpers kept free of device state so they can be unit tested directly. */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernel/features.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* Kernel feature bits that require all `INTEGRATOR_SHADOW_ISECT_SIZE_GPU` slots and all fields
 * of `shadow_isect` to be allocated on GPU.
 * Note: `KERNEL_FEATURE_TRANSPARENT`, `KERNEL_FEATURE_BEVEL_CUTOUT`,
 * `KERNEL_FEATURE_BEVEL_GLASS_SHADOW`, and `KERNEL_FEATURE_BEVEL_LT03` are intentionally excluded
 * because whenever multi-hit transparent shadows are actually active, `transparent_shadows`
 * (`kernel_data.integrator.transparent_shadows`) is already true; opaque Bevel scenes with
 * `!transparent_shadows` still compact `shadow_isect` from 96 B to 8 B/state. */
inline constexpr uint64_t BEVEL_SHADOW_ISECT_ALL_SLOTS_FEATURE_MASK =
    KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_MNEE;

/* Returns whether GPU SoA storage is needed for `shadow_isect[array_index].<field>`.
 *
 * CRITICAL INVARIANT: `shadow_isect[INTEGRATOR_SHADOW_ISECT_SIZE_GPU - 1]` (slot 3) `.object` and
 * `.prim` are unconditionally read/written by `integrator_state_write_shadow_ray_self` and
 * `integrator_state_read_shadow_ray_self` (`kernel/integrator/state_util.h`) on every shadow ray,
 * so those two fields MUST always remain allocated.
 *
 * - Stock (`KERNEL_FEATURE_BEVEL_COMPACT_ASYNC` unset): always returns true (96 B/state).
 * - Transparent shadows or any feature in `BEVEL_SHADOW_ISECT_ALL_SLOTS_FEATURE_MASK`: all 4 slots
 *   and all fields are needed (96 B/state).
 * - `KERNEL_FEATURE_SHADOW_LINKING` only: slot 0 (all fields) plus slot 3 `.object`/`.prim`
 *   (32 B/state, saving 64 B/state).
 * - Opaque-only with `KERNEL_FEATURE_BEVEL_COMPACT_ASYNC`: only slot 3 `.object`/`.prim`
 *   (8 B/state, saving 88 B/state). */
inline bool bevel_shadow_isect_slot_needed(const uint64_t kernel_features,
                                           const bool transparent_shadows,
                                           const int array_index,
                                           const bool is_object_or_prim)
{
  if ((kernel_features & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC) == 0ULL) {
    return true;
  }

  if (transparent_shadows || (kernel_features & BEVEL_SHADOW_ISECT_ALL_SLOTS_FEATURE_MASK) != 0ULL)
  {
    return true;
  }

  /* Unconditionally required for `shadow_ray.self.object` and `shadow_ray.self.prim`. */
  if (array_index == int(INTEGRATOR_SHADOW_ISECT_SIZE_GPU) - 1 && is_object_or_prim) {
    return true;
  }

  /* Shadow linking stores the sampled light intersection in `shadow_isect[0]`. */
  if (array_index == 0 && (kernel_features & KERNEL_FEATURE_SHADOW_LINKING) != 0ULL) {
    return true;
  }

  return false;
}

/* Dispatch helper for `KERNEL_STRUCT_ARRAY_MEMBER` macro expansion in `PathTraceWorkGPU`. */
inline bool bevel_state_array_member_needed(const uint64_t kernel_features,
                                            const bool transparent_shadows,
                                            const char *parent_struct_name,
                                            const char *member_name,
                                            const int array_index)
{
  if (std::strcmp(parent_struct_name, "shadow_isect") != 0) {
    return true;
  }
  const bool is_object_or_prim = (std::strcmp(member_name, "object") == 0) ||
                                 (std::strcmp(member_name, "prim") == 0);
  return bevel_shadow_isect_slot_needed(
      kernel_features, transparent_shadows, array_index, is_object_or_prim);
}

/* BEVEL: BV-PATH-POOL-SLIM begin */
/* Returns whether GPU SoA storage is needed for scalar `parent_struct_name.<member_name>`.
 *
 * - Stock (`KERNEL_FEATURE_BEVEL_COMPACT_ASYNC` unset): always returns true.
 * - Non-volume Bevel GPU scenes (`KERNEL_FEATURE_BEVEL_COMPACT_ASYNC` set and
 *   `KERNEL_FEATURE_VOLUME` unset): skips allocating the 4 volume-only tracking fields:
 *     - `path.optical_depth` (4 B)
 *     - `path.volume_bounce` (2 B)
 *     - `path.volume_bounds_bounce` (2 B)
 *     - `shadow_path.volume_bounds_bounce` (2 B)
 *   saving 8 B/main-state + 2 B/shadow-state. */
inline bool bevel_state_member_needed(const uint64_t kernel_features,
                                      const char *parent_struct_name,
                                      const char *member_name)
{
  if ((kernel_features & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC) == 0ULL ||
      (kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL)
  {
    return true;
  }
  if (std::strcmp(parent_struct_name, "path") == 0) {
    if (std::strcmp(member_name, "optical_depth") == 0 ||
        std::strcmp(member_name, "volume_bounce") == 0 ||
        std::strcmp(member_name, "volume_bounds_bounce") == 0)
    {
      return false;
    }
  }
  else if (std::strcmp(parent_struct_name, "shadow_path") == 0) {
    if (std::strcmp(member_name, "volume_bounds_bounce") == 0) {
      return false;
    }
  }
  return true;
}
/* BEVEL: BV-PATH-POOL-SLIM end */

/* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION begin */
/* Exact number of active shader-sort partitions needed to cover `[0, work_size)`:
 *   min(num_sort_partitions, max(ceil(work_size / partition_size), 1))
 *
 * Avoids launching empty trailing blocks in `SORT_BUCKET_PASS` and `SORT_WRITE_PASS` when
 * `max_active_main_path_index_ < max_num_paths_` (tail bounces). Because `write_pass` only sums
 * partition totals for `i < grid_id`, all active blocks `< active_partitions` see exact offsets. */
inline int bevel_active_sort_partitions(const int work_size,
                                        const int partition_size,
                                        const int num_sort_partitions)
{
  if (num_sort_partitions <= 1) {
    return (num_sort_partitions > 0) ? num_sort_partitions : 1;
  }
  if (work_size <= 0 || partition_size <= 0) {
    return 1;
  }
  const int64_t needed = (int64_t(work_size) + int64_t(partition_size) - 1) /
                         int64_t(partition_size);
  if (needed < 1) {
    return 1;
  }
  return (needed > int64_t(num_sort_partitions)) ? num_sort_partitions : int(needed);
}
/* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION end */

/* Exact upper bound on the number of active paths at indices `[num_active_paths,
 * max_active_path_index)` that need to be compacted into gaps in `[0, num_active_paths)`:
 *   max(0, min(num_active_paths, max_active_path_index - num_active_paths))
 *
 * Launching `integrator_compact{_shadow}_states` with `work_size = upper_bound` and passing the
 * device-resident count pointer `num_queued_paths_` eliminates the synchronous DtoH readback and
 * stream stall in `PathTraceWorkGPU::compact_paths()`. */
inline int bevel_compact_paths_upper_bound(const int num_active_paths,
                                           const int max_active_path_index)
{
  if (num_active_paths <= 0 || max_active_path_index <= num_active_paths) {
    return 0;
  }
  const int tail_slots = max_active_path_index - num_active_paths;
  return (num_active_paths < tail_slots) ? num_active_paths : tail_slots;
}

/* Returns true when `device_->const_copy_to("integrator_state", ...)` must be issued:
 * either no upload has been recorded yet, the device's module/const-copy epoch changed, or any
 * byte of `IntegratorStateGPU` differs from the last uploaded snapshot. */
inline bool bevel_integrator_state_upload_needed(const bool valid,
                                                 const uint64_t uploaded_epoch,
                                                 const uint64_t current_epoch,
                                                 const void *uploaded,
                                                 const void *current,
                                                 const size_t size)
{
  if (!valid || uploaded_epoch != current_epoch) {
    return true;
  }
  if (size == 0) {
    return false;
  }
  if (uploaded == nullptr || current == nullptr) {
    return true;
  }
  return std::memcmp(uploaded, current, size) != 0;
}

CCL_NAMESPACE_END
