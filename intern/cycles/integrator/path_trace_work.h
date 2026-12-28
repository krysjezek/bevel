/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B1-4 begin */
#include "integrator/bevel_path_pool.h"
/* BEVEL: BV-B1-4 end */
/* BEVEL: BV-B9-1 begin */
#include "integrator/bevel_pipe_hygiene.h"
/* BEVEL: BV-B9-1 end */
#include "integrator/pass_accessor.h"
#include "scene/pass.h"
#include "session/buffers.h"
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

class BufferParams;
class Device;
class DeviceScene;
class Film;
class PathTraceDisplay;
class RenderBuffers;

class PathTraceWork {
 public:
  struct RenderStatistics {
    float occupancy = 1.0f;
  };

  /* Create path trace work which fits best the device.
   *
   * The cancel request flag is used for a cheap check whether cancel is to be performed as soon as
   * possible. This could be, for example, request to cancel rendering on camera navigation in
   * viewport. */
  static unique_ptr<PathTraceWork> create(Device *device,
                                          Film *film,
                                          DeviceScene *device_scene,
                                          const bool *cancel_requested_flag);

  virtual ~PathTraceWork();

  /* Access the render buffers.
   *
   * Is only supposed to be used by the PathTrace to update buffer allocation and slicing to
   * correspond to the big tile size and relative device performance. */
  RenderBuffers *get_render_buffers();

  /* Set effective parameters of the big tile and the work itself. */
  void set_effective_buffer_params(const BufferParams &effective_big_tile_params,
                                   const BufferParams &effective_buffer_params,
                                   const BufferParams &effective_denoised_big_tile_params,
                                   const BufferParams &effective_denoised_buffer_params);

  /* Check whether the big tile is being worked on by multiple path trace works. */
  bool has_multiple_works() const;

  /* Allocate working memory for execution. Must be called before init_execution(). */
  virtual void alloc_work_memory() {};

  /* Initialize execution of kernels.
   * Will ensure that all device queues are initialized for execution.
   *
   * This method is to be called after any change in the scene. It is not needed to call it prior
   * to an every call of the `render_samples()`. */
  virtual void init_execution() = 0;

  /* Release resources acquired by init_execution(). */
  virtual void deinit_execution() {}

  /* Render given number of samples as a synchronous blocking call.
   * The samples are added to the render buffer associated with this work. */
  virtual void render_samples(RenderStatistics &statistics,
                              const int start_sample,
                              const int samples_num,
                              const int sample_offset) = 0;

  /* Copy render result from this work to the corresponding place of the GPU display.
   *
   * The `pass_mode` indicates whether to access denoised or noisy version of the display pass. The
   * noisy pass mode will be passed here when it is known that the buffer does not have denoised
   * passes yet (because denoiser did not run). If the denoised pass is requested and denoiser is
   * not used then this function will fall-back to the noisy pass instead. */
  virtual void copy_to_display(PathTraceDisplay *display,
                               PassMode pass_mode,
                               const int num_samples) = 0;

  virtual void destroy_gpu_resources(PathTraceDisplay *display) = 0;

  /* Copy data from/to given render buffers.
   * Will copy pixels from a corresponding place (from multi-device point of view) of the render
   * buffers, and copy work's render buffers to the corresponding place of the destination. */

  /* Notes:
   * - Copies work's render buffer from the device.
   * - Copies CPU-side buffer of the given buffer
   * - Does not copy the buffer to its device. */
  void copy_to_render_buffers(RenderBuffers *render_buffers);

  /* Notes:
   * - Does not copy given render buffers from the device.
   * - Copies work's render buffer to its device. */
  void copy_from_render_buffers(const RenderBuffers *render_buffers);

  /* Special version of the `copy_from_render_buffers()` which only copies denoised passes from the
   * given render buffers, leaving rest of the passes.
   *
   * Same notes about device copying applies to this call as well. */
  void copy_from_denoised_render_buffers(const RenderBuffers *render_buffers);

  /* Copy render buffers to/from device using an appropriate device queue when needed so that
   * things are executed in order with the `render_samples()`. */
  virtual bool copy_render_buffers_from_device() = 0;
  virtual bool copy_render_buffers_to_device() = 0;

  /* Zero render buffers to/from device using an appropriate device queue when needed so that
   * things are executed in order with the `render_samples()`. */
  virtual bool zero_render_buffers() = 0;

  /* Access pixels rendered by this work and copy them to the corresponding location in the
   * destination.
   *
   * NOTE: Does not perform copy of buffers from the device. Use `copy_render_tile_from_device()`
   * to update host-side data. */
  bool get_render_tile_pixels(const PassAccessor &pass_accessor,
                              const PassAccessor::Destination &destination);

  /* Set pass data for baking. */
  bool set_render_tile_pixels(PassAccessor &pass_accessor, const PassAccessor::Source &source);

  /* Perform convergence test on the render buffer, and filter the convergence mask.
   * Returns number of active pixels (the ones which did not converge yet). */
  virtual int adaptive_sampling_converge_filter_count_active(const float threshold,
                                                             bool reset) = 0;

  /* Denoise Volume Scattering Probability Guiding buffers. */
  virtual void denoise_volume_guiding_buffers() = 0;

  /* Run cryptomatte pass post-processing kernels. */
  virtual void cryptomatte_postproces() = 0;

  /* Cheap-ish request to see whether rendering is requested and is to be stopped as soon as
   * possible, without waiting for any samples to be finished. */
  bool is_cancel_requested() const
  {
    /* NOTE: Rely on the fact that on x86 CPU reading scalar can happen without atomic even in
     * threaded environment. */
    return *cancel_requested_flag_;
  }

  /* Access to the device which is used to path trace this work on. */
  Device *get_device() const
  {
    return device_;
  }

#if defined(WITH_PATH_GUIDING)
  /* Initializes the per-thread guiding kernel data. */
  virtual void guiding_init_kernel_globals(void * /*unused*/,
                                           void * /*unused*/,
                                           const bool /*unused*/)
  {
  }
#endif

  /* BEVEL: BV-B1-4 begin */
  /* GPU path-state pool size as a multiple of the stock count (1 = stock). Takes effect on the
   * next `alloc_work_memory()`; ignored by CPU work. */
  void bevel_set_path_pool_factor(const int factor)
  {
    bevel_path_pool_factor_ = factor;
    if (factor <= 1) {
      bevel_path_pool_shrink_cap_ = 0;
    }
  }
  /* What the next pool sizing needs to know about the frame (tiling, denoiser). `reset` marks a
   * render reset (new frame or tile): the next `alloc_work_memory()` re-checks the pool size.
   * `new_frame`: a frame reset, which lifts a between-chunks shrink cap (growth waits for it). */
  void bevel_set_path_pool_frame(const BevelPathPoolMemory &frame,
                                 const bool reset,
                                 const bool new_frame)
  {
    bevel_path_pool_frame_ = frame;
    bevel_path_pool_reset_ = bevel_path_pool_reset_ || reset;
    if (new_frame) {
      bevel_path_pool_shrink_cap_ = 0;
    }
  }
  /* Free an enlarged pool while no path tracing runs (before a full-frame denoise); the next
   * `alloc_work_memory()` sizes it again. No-op for CPU work and a stock-size pool. */
  virtual void bevel_release_path_pool() {}
  /* BEVEL: BV-B1-4 end */

  /* BEVEL: BV-B9-1 begin */
  /* Persistent Data VRAM hygiene: free this work's share of the transient allowlist
   * (`integrator/bevel_pipe_hygiene.h`) between frames. Adds the device bytes freed to `freed`
   * by kind. The base frees the render buffers; GPU work also frees its path states and wavefront
   * scratch. */
  virtual void bevel_free_transient_device_memory(BevelPipeFreedBytes &freed);
  /* The budget input of the next pool sizing: with hygiene active the pool sizes
   * from `bevel_pipe_budget_free_bytes` (free minus `pending_realloc`), else from the raw free
   * figure exactly as before. Ignored by CPU work. */
  void bevel_set_pipe_budget(const bool hygiene_active, const size_t pending_realloc)
  {
    bevel_pipe_hygiene_active_ = hygiene_active;
    bevel_pipe_pending_realloc_ = pending_realloc;
  }
  /* VRAM facts of this work's device at a frame end, for `BevelVramState`. False for devices
   * without a device memory query (CPU work). `pool_bytes`: the current path-state pool.
   * `device_wide`: `free` clamped to the device-wide figure (other processes, NVML on Windows);
   * false gives the per-process figure, for differences of this process's own allocations. */
  virtual bool bevel_vram_info(size_t & /*total*/,
                               size_t & /*free*/,
                               size_t & /*map_host_used*/,
                               size_t & /*pool_bytes*/,
                               bool /*device_wide*/)
  {
    return false;
  }
  /* BEVEL: BV-B9-1 end */
  /* BEVEL: BV-B5-1 begin */
  /* Bytes of a stock-size path-state pool (the Block 1 pool's floor) at the current kernel
   * features, also before the first allocation. 0 for CPU work. */
  virtual size_t bevel_path_pool_stock_bytes() const
  {
    return 0;
  }
  /* BEVEL: BV-B5-1 end */

 protected:
  PathTraceWork(Device *device,
                Film *film,
                DeviceScene *device_scene,
                const bool *cancel_requested_flag);

  PassAccessor::PassAccessInfo get_display_pass_access_info(PassMode pass_mode) const;

  /* Get destination which offset and stride are configured so that writing to it will write to a
   * proper location of GPU display texture, taking current tile and device slice into account. */
  PassAccessor::Destination get_display_destination_template(const PathTraceDisplay *display,
                                                             const PassMode mode) const;

  /* Device which will be used for path tracing.
   * Note that it is an actual render device (and never is a multi-device). */
  Device *device_;

  /* Film is used to access display pass configuration for GPU display update.
   * Note that only fields which are not a part of kernel data can be accessed via the Film. */
  Film *film_;

  /* Device side scene storage, that may be used for integrator logic. */
  DeviceScene *device_scene_;

  /* Render buffers where sampling is being accumulated into, allocated for a fraction of the big
   * tile which is being rendered by this work.
   * It also defines possible subset of a big tile in the case of multi-device rendering. */
  unique_ptr<RenderBuffers> buffers_;

  /* Effective parameters of the big tile, and current work render buffer.
   * The latter might be different from `buffers_->params` when there is a resolution divider
   * involved. */
  BufferParams effective_big_tile_params_;
  BufferParams effective_buffer_params_;
  BufferParams effective_denoised_big_tile_params_;
  BufferParams effective_denoised_buffer_params_;

  const bool *cancel_requested_flag_ = nullptr;

  /* BEVEL: BV-B1-4 begin */
  int bevel_path_pool_factor_ = 1;
  /* Frame facts for the pool sizing (device memory fields are filled at sizing time). */
  BevelPathPoolMemory bevel_path_pool_frame_;
  bool bevel_path_pool_reset_ = false;
  /* Set by a between-chunks pressure re-check: no pool sizing may exceed this count until the
   * next frame reset (`bevel_path_pool_apply_shrink_cap`). 0 = none. */
  int bevel_path_pool_shrink_cap_ = 0;
  /* BEVEL: BV-B1-4 end */
  /* BEVEL: BV-B9-1 begin */
  bool bevel_pipe_hygiene_active_ = false;
  size_t bevel_pipe_pending_realloc_ = 0;
  /* BEVEL: BV-B9-1 end */
};

CCL_NAMESPACE_END
