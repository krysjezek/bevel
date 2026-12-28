/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/state.h"
/* BEVEL: P14-E2 begin */
#include "kernel/features.h"
/* BEVEL: P14-E2 end */

#include "device/graphics_interop.h"
#include "device/memory.h"
#include "device/queue.h"

#include "integrator/path_trace_work.h"
#include "integrator/work_tile_scheduler.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

struct KernelWorkTile;

/* BEVEL: P14-E2 begin */
/* Pure host-side policy helpers for Bevel wavefront sync elimination and disjoint kernel chaining.
 * All helpers strictly return false in Stock mode (`KERNEL_FEATURE_BEVEL_COMPACT_ASYNC` unset) or
 * when `BEVEL_DISABLE_WAVEFRONT_BATCH=1` is set. */
inline bool bevel_can_skip_init_from_camera_sync(const uint64_t kernel_features,
                                                 const bool disabled_by_env,
                                                 const bool is_bake,
                                                 const bool has_adaptive_aux_buffer,
                                                 const bool cam_is_inside_volume,
                                                 const bool has_shadow_catcher,
                                                 const int cam_type,
                                                 const bool all_queues_empty,
                                                 const int new_paths)
{
  if ((kernel_features & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC) == 0ULL || disabled_by_env) {
    return false;
  }
  if (is_bake || has_adaptive_aux_buffer || cam_is_inside_volume || has_shadow_catcher ||
      !all_queues_empty || new_paths <= 0)
  {
    return false;
  }
  if ((kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL) {
    return false;
  }
  return (cam_type == CAMERA_PERSPECTIVE || cam_type == CAMERA_ORTHOGRAPHIC);
}

inline bool bevel_is_batchable_leaf_kernel(const DeviceKernel kernel)
{
  return (kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW ||
          kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND ||
          kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD);
}

/* Returns true when at least two of the three mutually-disjoint leaf kernels
 * (`SHADE_SHADOW`, `SHADE_BACKGROUND`, `SHADE_LIGHT_FORWARD`) have queued paths and can be
 * chained back-to-back on the FIFO GPU stream before a single `update_queue_counter_and_cache()`.
 */
inline bool bevel_can_batch_leaf_kernels(const uint64_t kernel_features,
                                         const bool disabled_by_env,
                                         const bool has_shadow_catcher,
                                         const DeviceKernel selected_kernel,
                                         const int num_shade_shadow,
                                         const int num_shade_background,
                                         const int num_shade_light_forward)
{
  if ((kernel_features & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC) == 0ULL || disabled_by_env) {
    return false;
  }
  if (has_shadow_catcher || !bevel_is_batchable_leaf_kernel(selected_kernel)) {
    return false;
  }
  const int ready_count = (num_shade_shadow > 0 ? 1 : 0) + (num_shade_background > 0 ? 1 : 0) +
                          (num_shade_light_forward > 0 ? 1 : 0);
  return ready_count >= 2;
}

/* Returns true when `INTERSECT_SHADOW` (shadow state array) and `INTERSECT_CLOSEST` (main state
 * array) are BOTH queued and can be chained back-to-back before a single sync. Disabled when
 * shadow-path capacity pressure is forcing a shadow-only drain. */
inline bool bevel_can_batch_intersect_pair(const uint64_t kernel_features,
                                           const bool disabled_by_env,
                                           const bool has_shadow_catcher,
                                           const bool shadow_pressure_drain,
                                           const DeviceKernel selected_kernel,
                                           const int num_intersect_shadow,
                                           const int num_intersect_closest)
{
  if ((kernel_features & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC) == 0ULL || disabled_by_env) {
    return false;
  }
  if (has_shadow_catcher || shadow_pressure_drain) {
    return false;
  }
  if (selected_kernel != DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW &&
      selected_kernel != DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST)
  {
    return false;
  }
  return (num_intersect_shadow > 0 && num_intersect_closest > 0);
}
/* BEVEL: P14-E2 end */

/* Implementation of PathTraceWork which schedules work to the device in tiles which are sized
 * to match device queue's number of path states.
 * This implementation suits best devices which have a lot of integrator states, such as GPU. */
class PathTraceWorkGPU : public PathTraceWork {
 public:
  PathTraceWorkGPU(Device *device,
                   Film *film,
                   DeviceScene *device_scene,
                   const bool *cancel_requested_flag);

  void alloc_work_memory() override;
  void init_execution() override;

  void render_samples(RenderStatistics &statistics,
                      const int start_sample,
                      const int samples_num,
                      const int sample_offset) override;

  void copy_to_display(PathTraceDisplay *display,
                       PassMode pass_mode,
                       const int num_samples) override;
  void destroy_gpu_resources(PathTraceDisplay *display) override;

  bool copy_render_buffers_from_device() override;
  bool copy_render_buffers_to_device() override;
  bool zero_render_buffers() override;

  int adaptive_sampling_converge_filter_count_active(const float threshold, bool reset) override;
  void cryptomatte_postproces() override;
  void denoise_volume_guiding_buffers() override;

  /* BEVEL: BV-B1-4 begin */
  void bevel_release_path_pool() override;
  /* BEVEL: BV-B1-4 end */
  /* BEVEL: BV-B9-1 begin */
  void bevel_free_transient_device_memory(BevelPipeFreedBytes &freed) override;
  bool bevel_vram_info(size_t &total,
                       size_t &free,
                       size_t &map_host_used,
                       size_t &pool_bytes,
                       bool device_wide) override;
  /* BEVEL: BV-B9-1 end */
  /* BEVEL: BV-B5-1 begin */
  size_t bevel_path_pool_stock_bytes() const override;
  /* BEVEL: BV-B5-1 end */

 protected:
  /* BEVEL: BV-B1-4 begin */
  /* Device memory facts for the pool sizing, with `pool_bytes` of the current pool counted as
   * free. */
  BevelPathPoolMemory bevel_path_pool_memory(size_t pool_bytes) const;
  /* At a render reset, whether the enlarged pool needs a new size (or was released). Between two
   * chunks of a tile (no reset), whether device pressure requires a smaller pool (shrink only).
   * False for a stock pool: then only stock's own conditions re-allocate. */
  bool bevel_path_pool_needs_realloc(uint64_t kernel_features,
                                     int volume_stack_size,
                                     bool transparent_shadows);
  /* BEVEL: BV-B1-4 end */

  void alloc_integrator_soa();
  void alloc_integrator_queue();
  void alloc_integrator_sorting();
  void alloc_integrator_path_split();

  /* Returns DEVICE_KERNEL_NUM if there are no scheduled kernels. */
  DeviceKernel get_most_queued_kernel() const;

  void enqueue_reset();

  bool enqueue_work_tiles(bool &finished);
  void enqueue_work_tiles(DeviceKernel kernel,
                          const KernelWorkTile work_tiles[],
                          const int num_work_tiles,
                          const int num_active_paths,
                          const int num_predicted_splits);

  bool enqueue_path_iteration();
  void enqueue_path_iteration(DeviceKernel kernel, const int num_paths_limit = INT_MAX);

  bool update_queue_counter_and_cache();

  void compute_queued_paths(DeviceKernel kernel, DeviceKernel queued_kernel);
  void compute_sorted_queued_paths(DeviceKernel queued_kernel, const int num_paths_limit);

  void compact_main_paths(const int num_active_paths);
  void compact_shadow_paths(const bool force = false);
  void compact_paths(const int num_active_paths,
                     const int max_active_path_index,
                     DeviceKernel terminated_paths_kernel,
                     DeviceKernel compact_paths_kernel,
                     DeviceKernel compact_kernel);

  int num_active_main_paths_paths();

  /* Check whether graphics interop can be used for the PathTraceDisplay update. */
  bool should_use_graphics_interop(PathTraceDisplay *display);

  /* Naive implementation of the `copy_to_display()` which performs film conversion on the
   * device, then copies pixels to the host and pushes them to the `display`. */
  void copy_to_display_naive(PathTraceDisplay *display, PassMode pass_mode, const int num_samples);

  /* Implementation of `copy_to_display()` which uses driver's OpenGL/GPU interoperability
   * functionality, avoiding copy of pixels to the host. */
  bool copy_to_display_interop(PathTraceDisplay *display,
                               PassMode pass_mode,
                               const int num_samples);

  /* Synchronously run film conversion kernel and store display result in the given destination. */
  void get_render_tile_film_pixels(const PassAccessor::Destination &destination,
                                   PassMode pass_mode,
                                   int num_samples);

  int adaptive_sampling_convergence_check_count_active(const float threshold, bool reset);
  void enqueue_adaptive_sampling_filter_x();
  void enqueue_adaptive_sampling_filter_y();

  bool has_shadow_catcher() const;

  /* Count how many currently scheduled paths can still split. */
  int shadow_catcher_count_possible_splits();

  /* Kernel properties. */
  bool kernel_uses_sorting(DeviceKernel kernel);
  bool kernel_creates_shadow_paths(DeviceKernel kernel);
  bool kernel_creates_ao_paths(DeviceKernel kernel);
  bool kernel_is_shadow_path(DeviceKernel kernel);
  int kernel_max_active_main_path_index(DeviceKernel kernel);

  /* Integrator queue. */
  unique_ptr<DeviceQueue> queue_;

  /* Scheduler which gives work to path tracing threads. */
  WorkTileScheduler work_tile_scheduler_;

  /* Integrate state for paths. */
  IntegratorStateGPU integrator_state_gpu_;
  /* SoA arrays for integrator state. */
  vector<unique_ptr<device_memory>> integrator_state_soa_;
  uint64_t integrator_state_soa_kernel_features_;
  int integrator_state_soa_volume_stack_size_ = 0;
  /* BEVEL: BV-WAVEFRONT-SLIM begin */
  bool integrator_state_soa_transparent_shadows_ = false;
  IntegratorStateGPU integrator_state_gpu_uploaded_{};
  bool integrator_state_gpu_uploaded_valid_ = false;
  uint64_t integrator_state_gpu_uploaded_epoch_ = 0;
  /* BEVEL: BV-WAVEFRONT-SLIM end */
  /* BEVEL: BV-B1-4 begin */
  /* Pool factor the current integrator state was allocated with. */
  int bevel_path_pool_factor_allocated_ = 1;
  /* Stock path-state count of the last sizing (the base of the factor). */
  int bevel_path_pool_stock_states_ = 0;
  /* The pool was freed by `bevel_release_path_pool()` and must be allocated again. */
  bool bevel_path_pool_released_ = false;
  /* Largest stock count of the session (`bevel_path_pool_stock_floor`). */
  int bevel_path_pool_session_stock_ = 0;
  /* `Device::bevel_host_mapped_bytes()` when the pool was sized: growth means a spill since. */
  size_t bevel_path_pool_host_mapped_at_alloc_ = 0;
  /* Between-chunks re-checks and the time their memory query took (`--log-level debug`). */
  int64_t bevel_path_pool_chunk_checks_ = 0;
  double bevel_path_pool_chunk_check_seconds_ = 0.0;
  /* BEVEL: BV-B1-4 end */
  /* Keep track of number of queued kernels. */
  device_vector<IntegratorQueueCounter> integrator_queue_counter_;
  /* Shader sorting. */
  device_vector<int> integrator_shader_sort_counter_;
  device_vector<int> integrator_shader_raytrace_sort_counter_;
  device_vector<int> integrator_shader_sort_prefix_sum_;
  device_vector<int> integrator_shader_sort_partition_key_offsets_;
  /* Path split. */
  device_vector<int> integrator_next_main_path_index_;
  device_vector<int> integrator_next_shadow_path_index_;

  /* Temporary buffer to get an array of queued path for a particular kernel. */
  device_vector<int> queued_paths_;
  device_vector<int> num_queued_paths_;
  /* BEVEL: BV-WAVEFRONT-SLIM begin */
  /* Persistent counter for adaptive sampling convergence checks (pinned in Bevel mode). */
  device_vector<uint> adaptive_sampling_num_active_pixels_;
  /* BEVEL: BV-WAVEFRONT-SLIM end */
  /* BEVEL: P14-E2 begin */
  /* True when `enqueue_work_tiles()` skipped the post-`INIT_FROM_CAMERA` sync on bounce-0 so
   * `render_samples()` synchronizes cleanly if cancellation occurs before `INTERSECT_CLOSEST`. */
  bool bevel_init_sync_skipped_ = false;
  /* BEVEL: P14-E2 end */

  /* Temporary buffer for passing work tiles to kernel. */
  device_vector<KernelWorkTile> work_tiles_;

  /* Temporary buffer used by the copy_to_display() whenever graphics interoperability is not
   * available. Is allocated on-demand. */
  device_vector<half4> display_rgba_half_;

  unique_ptr<DeviceGraphicsInterop> device_graphics_interop_;

  /* Cached result of device->should_use_graphics_interop(). */
  bool interop_use_checked_ = false;
  bool interop_use_ = false;

  /* Number of partitions to sort state indices into prior to material sort. */
  int num_sort_partitions_;

  /* Maximum number of concurrent integrator states. */
  int max_num_paths_;

  /* BEVEL: BV-PATH-POOL-SLIM begin */
  /* Maximum number of concurrent shadow path states (equals `max_num_paths_` in Stock mode;
   * `bevel_path_pool_shadow_states(max_num_paths_, stock_states)` under Bevel split shadow pool).
   */
  int max_num_shadow_paths_ = 0;
  /* BEVEL: BV-PATH-POOL-SLIM end */

  /* Minimum number of paths which keeps the device bust. If the actual number of paths falls below
   * this value more work will be scheduled. */
  int min_num_active_main_paths_;

  /* Maximum path index, effective number of paths used may be smaller than
   * the size of the integrator_state_ buffer so can avoid iterating over the
   * full buffer. */
  int max_active_main_path_index_;
};

CCL_NAMESPACE_END
