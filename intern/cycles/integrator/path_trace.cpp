/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "integrator/path_trace.h"

#include "device/cpu/device.h"
#include "device/device.h"
/* BEVEL: BV-SMART-UPSCALE-GPU begin */
#include "device/bevel_smart_upscale_gpu.h"
/* BEVEL: BV-SMART-UPSCALE-GPU end */

/* BEVEL: BV-OPTIX-UPSCALE2X begin */
#include "integrator/bevel_upscale2x_sharpen.h"
/* BEVEL: BV-OPTIX-UPSCALE2X end */
/* BEVEL: BV-DN05 begin */
#include "integrator/bevel_metalfx_config.h"
/* BEVEL: BV-DN05 end */
#include "integrator/pass_accessor.h"
/* BEVEL: BV-PASS-FAST begin */
#include "integrator/pass_accessor_cpu.h"
/* BEVEL: BV-PASS-FAST end */
#include "integrator/path_trace_display.h"
#include "integrator/path_trace_tile.h"
#include "integrator/render_scheduler.h"

#include "scene/pass.h"
#include "scene/scene.h"

#include "session/display_driver.h"
#include "session/tile.h"

#include "util/log.h"
#include "util/progress.h"
#include "util/scoped_defer.h"
#include "util/tbb.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

PathTrace::PathTrace(Device *device,
                     Device *denoise_device,
                     Film *film,
                     DeviceScene *device_scene,
                     RenderScheduler &render_scheduler,
                     TileManager &tile_manager)
    : device_(device),
      denoise_device_(denoise_device),
      film_(film),
      device_scene_(device_scene),
      render_scheduler_(render_scheduler),
      tile_manager_(tile_manager)
{
  DCHECK_NE(device_, nullptr);

  {
    vector<DeviceInfo> cpu_devices;
    device_cpu_info(cpu_devices);

    cpu_device_ = device_cpu_create(
        cpu_devices[0], device->stats, device->profiler, device_->headless);
  }

  /* Create path tracing work in advance, so that it can be reused by incremental sampling as much
   * as possible. */
  device_->foreach_device([&](Device *path_trace_device) {
    unique_ptr<PathTraceWork> work = PathTraceWork::create(
        path_trace_device, film, device_scene, &render_cancel_.is_requested);
    if (work) {
      path_trace_works_.emplace_back(std::move(work));
    }
  });

  work_balance_infos_.resize(path_trace_works_.size());
  work_balance_do_initial(work_balance_infos_);

  render_scheduler.set_need_schedule_rebalance(path_trace_works_.size() > 1);
}

PathTrace::~PathTrace()
{
  destroy_gpu_resources();
}

void PathTrace::load_kernels()
{
  if (denoiser_) {
    /* Activate graphics interop while denoiser device is created, so that it can choose a device
     * that supports interop for faster display updates. */
    if (display_ && path_trace_works_.size() > 1) {
      display_->graphics_interop_activate();
    }

    denoiser_->load_kernels(progress_);

    if (display_ && path_trace_works_.size() > 1) {
      display_->graphics_interop_deactivate();
    }
  }
}

void PathTrace::alloc_work_memory()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->alloc_work_memory();
  }
}

bool PathTrace::ready_to_reset()
{
  /* The logic here is optimized for the best feedback in the viewport, which implies having a GPU
   * display. Of there is no such display, the logic here will break. */
  DCHECK(display_);

  /* The logic here tries to provide behavior which feels the most interactive feel to artists.
   * General idea is to be able to reset as quickly as possible, while still providing interactive
   * feel.
   *
   * If the render result was ever drawn after previous reset, consider that reset is now possible.
   * This way camera navigation gives the quickest feedback of rendered pixels, regardless of
   * whether CPU or GPU drawing pipeline is used.
   *
   * Consider reset happening after redraw "slow" enough to not clog anything. This is a bit
   * arbitrary, but seems to work very well with viewport navigation in Blender. */

  if (did_draw_after_reset_) {
    return true;
  }

  return false;
}

void PathTrace::reset(const BufferParams &full_params,
                      const BufferParams &big_tile_params,
                      const bool reset_rendering,
                      const bool camera_only_reset)
{
  if (big_tile_params_.modified(big_tile_params)) {
    big_tile_params_ = big_tile_params;
    render_state_.need_reset_params = true;
    /* BEVEL: BV-MG01 begin */
    bevel_row_activity_state_.reset();
    /* BEVEL: BV-MG01 end */
    /* BEVEL: BV-DN05 begin */
    ++bevel_metalfx_reset_gen_;
    /* BEVEL: BV-DN05 end */
  }

  /* BEVEL: BV-MG01 begin */
  if (reset_rendering) {
    bevel_row_activity_state_.reset();
    for (WorkBalanceInfo &info : work_balance_infos_) {
      info.active_pixels = 0;
      info.prev_active_pixels = 0;
      info.has_active_pixels = false;
    }
    /* BEVEL: BV-DN05 begin */
    if (!camera_only_reset) {
      ++bevel_metalfx_reset_gen_;
    }
    /* BEVEL: BV-DN05 end */
  }
  /* BEVEL: BV-MG01 end */

  full_params_ = full_params;

  /* NOTE: GPU display checks for buffer modification and avoids unnecessary re-allocation.
   * It is requires to inform about reset whenever it happens, so that the redraw state tracking is
   * properly updated. */
  if (display_) {
    display_->reset(big_tile_params, reset_rendering);
  }

  render_state_.has_denoised_result = false;
  render_state_.tile_written = false;

  did_draw_after_reset_ = false;
}

void PathTrace::device_free()
{
  /* Free render buffers used by the path trace work to reduce memory peak. */
  BufferParams empty_params;
  empty_params.pass_stride = 0;
  empty_params.update_offset_stride();
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->get_render_buffers()->reset(empty_params);
  }
  render_state_.need_reset_params = true;
  /* BEVEL: BV-MG01 begin */
  bevel_row_activity_state_.reset();
  /* BEVEL: BV-MG01 end */
  /* BEVEL: BV-DN05 begin */
  ++bevel_metalfx_reset_gen_;
  /* BEVEL: BV-DN05 end */
}

/* BEVEL: BV-MG01 begin */
void PathTrace::set_bevel_multi_work_steal(const bool enabled)
{
  bevel_multi_work_steal_ = enabled;
  render_scheduler_.set_bevel_multi_work_steal(enabled);
}
/* BEVEL: BV-MG01 end */

void PathTrace::set_progress(Progress *progress)
{
  progress_ = progress;
}

void PathTrace::render(const RenderWork &render_work)
{
  /* Indicate that rendering has started and that it can be requested to cancel. */
  {
    const thread_scoped_lock lock(render_cancel_.mutex);
    if (render_cancel_.is_requested) {
      return;
    }
    render_cancel_.is_rendering = true;
  }

  render_pipeline(render_work);

  /* Indicate that rendering has finished, making it so thread which requested `cancel()` can carry
   * on. */
  {
    const thread_scoped_lock lock(render_cancel_.mutex);
    render_cancel_.is_rendering = false;
    render_cancel_.condition.notify_one();
  }
}

void PathTrace::render_pipeline(RenderWork render_work)
{
  /* NOTE: Only check for "instant" cancel here. The user-requested cancel via progress is
   * checked in Session and the work in the event of cancel is to be finished here. */

  render_scheduler_.set_need_schedule_cryptomatte(device_scene_->data.film.cryptomatte_passes !=
                                                  0);

  render_init_kernel_execution();
  SCOPED_DEFER(render_deinit_kernel_execution());

  render_scheduler_.report_work_begin(render_work);

  init_render_buffers(render_work);

  rebalance(render_work);

  /* Reset sample limit. */
  render_scheduler_.set_limit_samples_per_update(0);

  /* Prepare all per-thread guiding structures before we start with the next rendering
   * iteration/progression. */
  const bool use_guiding = device_scene_->data.integrator.use_guiding;
  if (use_guiding) {
    guiding_prepare_structures();
  }

  const bool has_volume = device_scene_->data.integrator.use_volumes;
  if (has_volume) {
    const uint num_rendered_samples = render_scheduler_.get_num_rendered_samples();
    const uint limit = next_power_of_two(num_rendered_samples) - num_rendered_samples;
    render_scheduler_.set_limit_samples_per_update(limit);
  }

  path_trace(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  /* Update the guiding field using the training data/samples collected during the rendering
   * iteration/progression. */
  const bool train_guiding = device_scene_->data.integrator.train_guiding;
  if (use_guiding && train_guiding) {
    guiding_update_structures();
  }

  adaptive_sample(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  cryptomatte_postprocess(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  denoise(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  denoise_volume_guiding_buffers(render_work, has_volume);
  if (render_cancel_.is_requested) {
    return;
  }

  write_tile_buffer(render_work);
  update_display(render_work);

  progress_update_if_needed(render_work);

  finalize_full_buffer_on_disk(render_work);
}

void PathTrace::render_init_kernel_execution()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->init_execution();
  }
}

void PathTrace::render_deinit_kernel_execution()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->deinit_execution();
  }
}

/* Scale down an Y coordinate for slicing the buffer. */
static int scale_window_y(const int window_y,
                          const int window_height,
                          const int scaled_window_height,
                          const float resolution_divider)
{
  if (window_y >= window_height) {
    return scaled_window_height;
  }

  return min(int(window_y / resolution_divider), scaled_window_height);
}

/*
 * Get the parameters of the horizontal slice of the buffer, for a given work index and
 * balancing weights. Note the result can be empty with many devices and small height.
 *
 * The split is computed at the full resolution, and then scaled down. This keeps the slices
 * filling the window exactly at every resolution and keeps a slice that is empty at full
 * resolution empty at the downscaled resolution. Slicing at different resolutions with
 * float weights can lead to mismatches.
 */
static BufferParams slice_buffer_params(const BufferParams &buffer_params,
                                        const float resolution_divider,
                                        const int full_res_window_height,
                                        const vector<WorkBalanceInfo> &work_balance_infos,
                                        const int index,
                                        const int overscan)
{
  const int num_works = work_balance_infos.size();

  /* Find the Y coordinates at which the slice starts and ends, at the full resolution. */
  int full_res_window_y = 0;
  int full_res_window_end_y = 0;

  for (int i = 0; i <= index; i++) {
    full_res_window_y = full_res_window_end_y;

    const double weight = work_balance_infos[i].weight;
    const int slice_window_height = max(lround(full_res_window_height * weight), 1);

    const int remaining_window_height = max(0, full_res_window_height - full_res_window_y);
    full_res_window_end_y = full_res_window_y +
                            ((i < num_works - 1) ?
                                 min(slice_window_height, remaining_window_height) :
                                 remaining_window_height);
  }

  /* Scale the Y coordinates down to the resolution of the buffer. */
  const int window_y = scale_window_y(
      full_res_window_y, full_res_window_height, buffer_params.window_height, resolution_divider);
  const int window_end_y = scale_window_y(full_res_window_end_y,
                                          full_res_window_height,
                                          buffer_params.window_height,
                                          resolution_divider);

  const int slice_window_full_y = buffer_params.full_y + buffer_params.window_y + window_y;

  BufferParams slice_params = buffer_params;

  slice_params.full_y = max(slice_window_full_y - overscan, buffer_params.full_y);
  slice_params.window_y = slice_window_full_y - slice_params.full_y;
  slice_params.window_height = window_end_y - window_y;

  slice_params.height = slice_params.window_y + slice_params.window_height + overscan;
  slice_params.height = min(slice_params.height,
                            buffer_params.height + buffer_params.full_y - slice_params.full_y);

  slice_params.update_offset_stride();

  return slice_params;
}

void PathTrace::update_allocated_work_buffer_params()
{
  const int overscan = tile_manager_.get_tile_overscan();

  const int num_works = path_trace_works_.size();
  for (int i = 0; i < num_works; ++i) {
    const BufferParams slice_params = slice_buffer_params(
        big_tile_params_, 1.0f, big_tile_params_.window_height, work_balance_infos_, i, overscan);

    RenderBuffers *buffers = path_trace_works_[i]->get_render_buffers();
    buffers->reset(slice_params);
  }
}

static BufferParams scale_buffer_params(const BufferParams &params, const float resolution_divider)
{
  BufferParams scaled_params = params;

  scaled_params.window_x = int(params.window_x / resolution_divider);
  scaled_params.window_y = int(params.window_y / resolution_divider);
  scaled_params.window_width = max(1, int(params.window_width / resolution_divider));
  scaled_params.window_height = max(1, int(params.window_height / resolution_divider));

  /* Scaled down buffer size, but not smaller than the window that we need to write into. */
  scaled_params.width = max(int(params.width / resolution_divider),
                            scaled_params.window_x + scaled_params.window_width);
  scaled_params.height = max(int(params.height / resolution_divider),
                             scaled_params.window_y + scaled_params.window_height);

  scaled_params.full_x = int(params.full_x / resolution_divider);
  scaled_params.full_y = int(params.full_y / resolution_divider);
  scaled_params.full_width = max(1, int(params.full_width / resolution_divider));
  scaled_params.full_height = max(1, int(params.full_height / resolution_divider));

  scaled_params.update_offset_stride();

  return scaled_params;
}

void PathTrace::update_effective_work_buffer_params(const RenderWork &render_work)
{
  const float denoised_resolution_divider = render_work.denoised_resolution_divider;
  const float resolution_divider = render_work.resolution_divider / denoised_resolution_divider;

  const BufferParams denoised_big_tile_params = scale_buffer_params(big_tile_params_,
                                                                    denoised_resolution_divider);
  const BufferParams scaled_big_tile_params = scale_buffer_params(denoised_big_tile_params,
                                                                  resolution_divider);

  const int overscan = tile_manager_.get_tile_overscan();
  const int scaled_overscan = int(overscan / resolution_divider);
  const int full_res_window_height = big_tile_params_.window_height;

  const int num_works = path_trace_works_.size();
  for (int i = 0; i < num_works; ++i) {
    const BufferParams denoised_slice_params = slice_buffer_params(denoised_big_tile_params,
                                                                   denoised_resolution_divider,
                                                                   full_res_window_height,
                                                                   work_balance_infos_,
                                                                   i,
                                                                   overscan);

    const BufferParams slice_params = slice_buffer_params(scaled_big_tile_params,
                                                          render_work.resolution_divider,
                                                          full_res_window_height,
                                                          work_balance_infos_,
                                                          i,
                                                          scaled_overscan);

    path_trace_works_[i]->set_effective_buffer_params(
        scaled_big_tile_params, slice_params, denoised_big_tile_params, denoised_slice_params);

    /* BEVEL: BV-MG01 begin */
    if (i < int(work_balance_infos_.size())) {
      work_balance_infos_[i].total_pixels = uint64_t(max(0, slice_params.window_width)) *
                                            uint64_t(max(0, slice_params.window_height));
    }
    /* BEVEL: BV-MG01 end */
  }

  /* BEVEL: BV-MG01 begin */
  if (render_state_.effective_big_tile_params.window_height !=
      scaled_big_tile_params.window_height)
  {
    bevel_row_activity_state_.reset();
  }
  /* BEVEL: BV-MG01 end */

  render_state_.effective_big_tile_params = scaled_big_tile_params;
  render_state_.effective_denoised_big_tile_params = denoised_big_tile_params;
}

void PathTrace::update_work_buffer_params_if_needed(const RenderWork &render_work)
{
  if (render_state_.need_reset_params) {
    update_allocated_work_buffer_params();
  }

  if (render_state_.need_reset_params ||
      render_state_.resolution_divider != render_work.resolution_divider
      /* BEVEL: BV-OPTIX-UPSCALE2X begin */
      || render_state_.denoised_resolution_divider != render_work.denoised_resolution_divider
      /* BEVEL: BV-OPTIX-UPSCALE2X end */
  )
  {
    update_effective_work_buffer_params(render_work);
  }

  render_state_.resolution_divider = render_work.resolution_divider;
  /* BEVEL: BV-OPTIX-UPSCALE2X begin */
  render_state_.denoised_resolution_divider = render_work.denoised_resolution_divider;
  /* BEVEL: BV-OPTIX-UPSCALE2X end */
  render_state_.need_reset_params = false;
}

void PathTrace::init_render_buffers(const RenderWork &render_work)
{
  update_work_buffer_params_if_needed(render_work);

  /* Handle initialization scheduled by the render scheduler. */
  if (render_work.init_render_buffers) {
    /* BEVEL: BV-MG01 begin */
    bevel_row_activity_state_.reset();
    for (WorkBalanceInfo &info : work_balance_infos_) {
      info.active_pixels = 0;
      info.prev_active_pixels = 0;
      info.has_active_pixels = false;
    }
    /* BEVEL: BV-MG01 end */

    parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
      path_trace_work->zero_render_buffers();
    });

    tile_buffer_read();
  }
}

void PathTrace::path_trace(RenderWork &render_work)
{
  if (!render_work.path_trace.num_samples) {
    return;
  }

  LOG_DEBUG << "Will path trace " << render_work.path_trace.num_samples
            << " samples at the resolution divider " << render_work.resolution_divider;

  const double start_time = time_dt();

  const int num_works = path_trace_works_.size();

  thread_capture_fp_settings();

  parallel_for(0, num_works, [&](int i) {
    const double work_start_time = time_dt();
    const int num_samples = render_work.path_trace.num_samples;

    PathTraceWork *path_trace_work = path_trace_works_[i].get();
    if (path_trace_work->get_device()->have_error()) {
      return;
    }

    PathTraceWork::RenderStatistics statistics;
    path_trace_work->render_samples(statistics,
                                    render_work.path_trace.start_sample,
                                    num_samples,
                                    render_work.path_trace.sample_offset);

    DCHECK(isfinite(statistics.occupancy));

    const double work_time = time_dt() - work_start_time;
    work_balance_infos_[i].time_spent += work_time;
    work_balance_infos_[i].occupancy = statistics.occupancy;

    LOG_INFO << "Rendered " << num_samples << " samples in " << work_time << " seconds ("
             << work_time / num_samples
             << " seconds per sample), occupancy: " << statistics.occupancy;
  });

  float occupancy_accum = 0.0f;
  for (const WorkBalanceInfo &balance_info : work_balance_infos_) {
    occupancy_accum += balance_info.occupancy;
  }
  const float occupancy = occupancy_accum / num_works;
  render_scheduler_.report_path_trace_occupancy(render_work, occupancy);

  render_scheduler_.report_path_trace_time(
      render_work, time_dt() - start_time, is_cancel_requested());
}

void PathTrace::adaptive_sample(RenderWork &render_work)
{
  if (!render_work.adaptive_sampling.filter) {
    return;
  }

  bool did_reschedule_on_idle = false;
  /* BEVEL: BV-MG01 begin */
  const int num_works = int(path_trace_works_.size());
  uint last_num_active_pixels = 0;
  /* BEVEL: BV-MG01 end */

  while (true) {
    LOG_DEBUG << "Will filter adaptive stopping buffer, threshold "
              << render_work.adaptive_sampling.threshold;
    if (render_work.adaptive_sampling.reset) {
      LOG_DEBUG << "Will re-calculate convergency flag for currently converged pixels.";
    }

    const double start_time = time_dt();

    uint num_active_pixels = 0;
    parallel_for(0, num_works, [&](const int i) {
      const uint num_active_pixels_in_work =
          path_trace_works_[i]->adaptive_sampling_converge_filter_count_active(
              render_work.adaptive_sampling.threshold, render_work.adaptive_sampling.reset);
      if (num_active_pixels_in_work) {
        atomic_add_and_fetch_u(&num_active_pixels, num_active_pixels_in_work);
      }
      /* BEVEL: BV-MG01 begin */
      if (i < int(work_balance_infos_.size())) {
        WorkBalanceInfo &info = work_balance_infos_[i];
        if (!did_reschedule_on_idle && !render_work.adaptive_sampling.reset) {
          info.prev_active_pixels = info.has_active_pixels ? info.active_pixels :
                                                             info.total_pixels;
        }
        info.active_pixels = uint64_t(num_active_pixels_in_work);
        info.has_active_pixels = true;
      }
      /* BEVEL: BV-MG01 end */
    });

    /* BEVEL: BV-MG01 begin */
    last_num_active_pixels = num_active_pixels;
    /* BEVEL: BV-MG01 end */

    render_scheduler_.report_adaptive_filter_time(
        render_work, time_dt() - start_time, is_cancel_requested());

    if (num_active_pixels == 0) {
      LOG_DEBUG << "All pixels converged.";
      if (!render_scheduler_.render_work_reschedule_on_converge(render_work)) {
        break;
      }
      LOG_DEBUG << "Continuing with lower threshold.";
    }
    else if (did_reschedule_on_idle) {
      break;
    }
    else if (num_active_pixels < 128 * 128) {
      /* NOTE: The hardcoded value of 128^2 is more of an empirical value to keep GPU busy so that
       * there is no performance loss from the progressive noise floor feature.
       *
       * A better heuristic is possible here: for example, use maximum of 128^2 and percentage of
       * the final resolution. */
      if (!render_scheduler_.render_work_reschedule_on_idle(render_work)) {
        LOG_DEBUG << "Rescheduling is not possible: final threshold is reached.";
        break;
      }
      LOG_DEBUG << "Rescheduling lower threshold.";
      did_reschedule_on_idle = true;
    }
    else {
      break;
    }
  }

  /* BEVEL: BV-MG01 begin */
  if (bevel_multi_work_steal_ && num_works > 1 && last_num_active_pixels > 0) {
    const BevelWorkStealConfig cfg;
    if (bevel_work_steal_should_rebalance(work_balance_infos_, cfg)) {
      render_scheduler_.request_immediate_rebalance();
    }
  }
  /* BEVEL: BV-MG01 end */
}

void PathTrace::set_denoiser_params(const DenoiseParams &params)
{
  if (!params.use) {
    denoiser_.reset();
    /* BEVEL: BV-PASS-FAST begin */
    Denoiser::bevel_clear_oidn_gpu_persistent_cache(false);
    /* BEVEL: BV-PASS-FAST end */
    render_scheduler_.set_denoiser_params(params);
    return;
  }

  GraphicsInteropDevice interop_device;
  if (display_) {
    interop_device = display_->graphics_interop_get_device();
  }

  Device *effective_denoise_device;
  Device *cpu_fallback_device = cpu_device_.get();
  const DenoiseParams effective_denoise_params = get_effective_denoise_params(
      denoise_device_, cpu_fallback_device, params, interop_device, effective_denoise_device);

  bool need_to_recreate_denoiser = false;
  if (denoiser_) {
    const DenoiseParams old_denoiser_params = denoiser_->get_params();

    const bool is_cpu_denoising = old_denoiser_params.type == DENOISER_OPENIMAGEDENOISE &&
                                  old_denoiser_params.use_gpu == false;
    const bool always_gpu_denoising = effective_denoise_params.type == DENOISER_DLSS ||
                                      effective_denoise_params.type == DENOISER_OPTIX
                                      /* BEVEL: BV-DN05 begin */
                                      || effective_denoise_params.type == DENOISER_METALFX
                                      /* BEVEL: BV-DN05 end */
                                      ;
    const bool requested_gpu_denoising = always_gpu_denoising ||
                                         (effective_denoise_params.type ==
                                              DENOISER_OPENIMAGEDENOISE &&
                                          effective_denoise_params.use_gpu == true);
    if (requested_gpu_denoising && is_cpu_denoising &&
        effective_denoise_device->info.type == DEVICE_CPU)
    {
      /* It won't be possible to use GPU denoising when according to user settings we have
       * only CPU as available denoising device. So we just exiting early to avoid
       * unnecessary denoiser recreation or parameters update. */
      return;
    }

    const bool is_same_denoising_device_type = old_denoiser_params.use_gpu ==
                                               effective_denoise_params.use_gpu;
    /* Optix Denoiser is not supporting CPU devices, so use_gpu option is not
     * shown in the UI and changes in the option value should not be checked. */
    if (old_denoiser_params.type == effective_denoise_params.type &&
        (is_same_denoising_device_type || always_gpu_denoising))
    {
      denoiser_->set_params(effective_denoise_params);
    }
    else {
      need_to_recreate_denoiser = true;
    }
  }
  else {
    /* if there is no denoiser and param.use is true, then we need to create it. */
    need_to_recreate_denoiser = true;
  }

  if (need_to_recreate_denoiser) {
    denoiser_ = Denoiser::create(
        effective_denoise_device, cpu_fallback_device, effective_denoise_params, interop_device);

    if (denoiser_) {
      /* Only take into account the "immediate" cancel to have interactive rendering responding to
       * navigation as quickly as possible, but allow to run denoiser after user hit Escape key
       * while doing offline rendering. */
      denoiser_->is_cancelled_cb = [this]() { return render_cancel_.is_requested; };
      /* BEVEL: BV-B9-1 begin */
      /* Diagnostics only: stock creates one denoiser per session and denoiser type. */
      bevel_denoiser_create_count_++;
      LOG_INFO << "Bevel: denoiser created (#" << bevel_denoiser_create_count_ << ")";
      /* A new denoiser (or type): its scratch is measured again at its first denoise. */
      bevel_denoiser_scratch_state_.on_denoiser_created();
      /* BEVEL: BV-B9-1 end */
    }
  }

  /* Use actual parameters, if available */
  if (denoise_device_ && denoiser_) {
    render_scheduler_.set_denoiser_params(denoiser_->get_params());
  }
  else {
    render_scheduler_.set_denoiser_params(effective_denoise_params);
  }
}

void PathTrace::set_adaptive_sampling(const AdaptiveSampling &adaptive_sampling)
{
  render_scheduler_.set_adaptive_sampling(adaptive_sampling);
}

void PathTrace::cryptomatte_postprocess(const RenderWork &render_work)
{
  if (!render_work.cryptomatte.postprocess) {
    return;
  }
  LOG_DEBUG << "Perform cryptomatte work.";

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->cryptomatte_postproces();
  });
}

void PathTrace::denoise(const RenderWork &render_work)
{
  if (!render_work.tile.denoise) {
    return;
  }

  if (!denoiser_) {
    /* Denoiser was not configured, so nothing to do here. */
    return;
  }

  LOG_DEBUG << "Perform denoising work.";

  const double start_time = time_dt();

  RenderBuffers *buffer_to_denoise = nullptr;
  bool allow_inplace_modification = false;

  Device *denoiser_device = denoiser_->get_denoiser_device();
  if (path_trace_works_.size() > 1 && denoiser_device && !big_tile_denoise_work_) {
    big_tile_denoise_work_ = PathTraceWork::create(denoiser_device, film_, device_scene_, nullptr);
  }

  if (big_tile_denoise_work_) {
    big_tile_denoise_work_->set_effective_buffer_params(
        render_state_.effective_big_tile_params,
        render_state_.effective_big_tile_params,
        render_state_.effective_denoised_big_tile_params,
        render_state_.effective_denoised_big_tile_params);

    buffer_to_denoise = big_tile_denoise_work_->get_render_buffers();
    buffer_to_denoise->reset(render_state_.effective_denoised_big_tile_params);

    copy_to_render_buffers(buffer_to_denoise);

    allow_inplace_modification = true;
  }
  else {
    DCHECK_EQ(path_trace_works_.size(), 1);

    buffer_to_denoise = path_trace_works_.front()->get_render_buffers();
  }

  /* BEVEL: BV-B9-1 begin */
  const BevelDenoiserScratchProbe bevel_scratch_probe(*this);
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: BV-SMART-UPSCALE begin */
  const bool has_shadow_catcher_pass =
      (render_state_.effective_denoised_big_tile_params.get_pass_offset(
           PASS_SHADOW_CATCHER_MATTE) != PASS_UNUSED) ||
      (render_state_.effective_denoised_big_tile_params.get_pass_offset(PASS_SHADOW_CATCHER) !=
       PASS_UNUSED) ||
      (device_scene_ != nullptr && device_scene_->data.integrator.has_shadow_catcher);
  const bool is_oidn_host_upscale =
      !has_shadow_catcher_pass &&
      (denoiser_->get_params().type == DENOISER_OPENIMAGEDENOISE) &&
      (render_state_.effective_big_tile_params.width !=
           render_state_.effective_denoised_big_tile_params.width ||
       render_state_.effective_big_tile_params.height !=
           render_state_.effective_denoised_big_tile_params.height);

  /* OIDN (both CPU and GPU) denoises at low_params 1:1; host TBB Stage 1 then upscales RGB +
   * transparency cleanly to full-res `effective_denoised_big_tile_params`. */
  const BufferParams &denoiser_out_params =
      is_oidn_host_upscale ? render_state_.effective_big_tile_params :
                             render_state_.effective_denoised_big_tile_params;
  /* BEVEL: BV-SMART-UPSCALE end */

  /* BEVEL: BV-DN05 begin */
  if (denoiser_->get_params().type == DENOISER_METALFX && device_scene_ != nullptr) {
    const KernelCamera &kcam = device_scene_->data.cam;
    BevelMetalFXCameraState cam_state;
    cam_state.worldtocam = kcam.worldtocamera;
    cam_state.camtondc = kcam.worldtondc * kcam.cameratoworld;
    cam_state.type = static_cast<CameraType>(kcam.type);
    cam_state.nearclip = kcam.nearclip;
    cam_state.farclip = (kcam.cliplength == FLT_MAX) ? FLT_MAX :
                                                       (kcam.nearclip + kcam.cliplength);
    cam_state.full_width = render_state_.effective_big_tile_params.full_width;
    cam_state.full_height = render_state_.effective_big_tile_params.full_height;
    cam_state.reset_generation = bevel_metalfx_reset_gen_;
    denoiser_->bevel_set_temporal_camera(cam_state);
  }
  /* BEVEL: BV-DN05 end */

  if (denoiser_->denoise_buffer(render_state_.effective_big_tile_params,
                                denoiser_out_params,
                                buffer_to_denoise,
                                get_num_samples_in_buffer(),
                                allow_inplace_modification,
                                device_scene_->data.integrator.pixel_jitter))
  {
    render_state_.has_denoised_result = true;

    /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE / BV-SMART-UPSCALE-GPU begin */
    if (!has_shadow_catcher_pass && bevel_has_upscaled_result()) {
      const bool run_sharpen = render_scheduler_.is_background() && bevel_upscale2x_sharpen_ &&
                               !bevel_upscale2x_sharpen_disabled_by_env() &&
                               (!progress_ || !progress_->get_cancel()) &&
                               !render_cancel_.is_requested;
      if (is_oidn_host_upscale || run_sharpen) {
        bevel_apply_upscale2x_sharpen(buffer_to_denoise,
                                      render_state_.effective_big_tile_params,
                                      render_state_.effective_denoised_big_tile_params,
                                      get_num_samples_in_buffer(),
                                      is_oidn_host_upscale,
                                      run_sharpen,
                                      render_scheduler_.get_effective_upscale_factor());
      }
    }
    /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE / BV-SMART-UPSCALE-GPU end */
  }

  render_scheduler_.report_denoise_time(render_work, time_dt() - start_time);
}

/* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE begin */
void PathTrace::bevel_apply_upscale2x_sharpen(RenderBuffers *buffer_to_denoise,
                                              const BufferParams &low_params,
                                              const BufferParams &denoised_params,
                                              const int num_samples,
                                              const bool is_oidn_host_upscale,
                                              const bool run_sharpen,
                                              const float upscale_factor)
{
  if (buffer_to_denoise == nullptr) {
    return;
  }

  /* Shadow catcher compositing passes cannot be upscaled/sharpened in place. */
  if (denoised_params.get_pass_offset(PASS_SHADOW_CATCHER_MATTE) != PASS_UNUSED ||
      denoised_params.get_pass_offset(PASS_SHADOW_CATCHER) != PASS_UNUSED ||
      (device_scene_ != nullptr && device_scene_->data.integrator.has_shadow_catcher))
  {
    return;
  }

  const int width = denoised_params.width;
  const int height = denoised_params.height;
  const int low_w = low_params.width;
  const int low_h = low_params.height;
  if (is_oidn_host_upscale) {
    if (low_w < 4 || low_h < 4 || width <= low_w || height <= low_h) {
      return;
    }
  }
  else {
    if (width < 4 || height < 4 || low_w * 2 != width || low_h * 2 != height) {
      return;
    }
  }

  const int pass_combined_denoised = denoised_params.get_pass_offset(PASS_COMBINED,
                                                                     PassMode::DENOISED);
  if (pass_combined_denoised == PASS_UNUSED ||
      pass_combined_denoised + 3 >= denoised_params.pass_stride)
  {
    return;
  }

  const int64_t base_index = int64_t(denoised_params.offset) + denoised_params.full_x +
                             int64_t(denoised_params.full_y) * denoised_params.stride;
  const int64_t last_pixel_end = (base_index + int64_t(height - 1) * denoised_params.stride +
                                  width) *
                                 denoised_params.pass_stride;
  if (base_index < 0 || last_pixel_end > int64_t(buffer_to_denoise->buffer.size())) {
    return;
  }

  const int64_t low_base_index = int64_t(low_params.offset) + low_params.full_x +
                                 int64_t(low_params.full_y) * low_params.stride;
  const int64_t low_last_pixel_end = (low_base_index + int64_t(low_h - 1) * low_params.stride +
                                      low_w) *
                                     low_params.pass_stride;
  if (is_oidn_host_upscale &&
      (low_base_index < 0 || low_last_pixel_end > int64_t(buffer_to_denoise->buffer.size()) ||
       low_params.pass_stride != denoised_params.pass_stride))
  {
    return;
  }

  /* BEVEL: BV-SMART-UPSCALE-GPU begin */
  /* Fast GPU-resident path (single CUDA/OptiX device): runs Anti-Ringed Lanczos-3 and (for F12)
   * pure AMD FidelityFX FSR 1.0 RCAS sharpening entirely in VRAM with zero DtoH/HtoD roundtrips.
   * Falls back transparently to host TBB on CPU/Metal/HIP/multi-GPU, OOM, or when
   * `BEVEL_DISABLE_SMART_UPSCALE_GPU=1` is set. */
  if (bevel_apply_upscale2x_sharpen_gpu(buffer_to_denoise,
                                        low_params,
                                        denoised_params,
                                        num_samples,
                                        is_oidn_host_upscale,
                                        run_sharpen,
                                        upscale_factor))
  {
    return;
  }
  /* BEVEL: BV-SMART-UPSCALE-GPU end */

  PathTraceWork *denoised_owner_work = big_tile_denoise_work_ ?
                                           big_tile_denoise_work_.get() :
                                           (!path_trace_works_.empty() ?
                                                path_trace_works_.front().get() :
                                                nullptr);
  if (denoised_owner_work == nullptr || !denoised_owner_work->copy_render_buffers_from_device()) {
    return;
  }

  float *denoised_buf_data = buffer_to_denoise->buffer.data();
  if (denoised_buf_data == nullptr) {
    return;
  }

  const double sharpen_start_time = time_dt();

  /* Output scaling expected by `PassAccessor` for upscaled `PASS_COMBINED` (Mode::DENOISED):
   * - When `PASS_SAMPLE_COUNT` is absent, denoised combined stores `radiance * num_samples`.
   * - When `PASS_SAMPLE_COUNT` is present (adaptive sampling), `use_sample_count` is disabled on
   *   read so upscaled denoised combined must be stored unscaled (scale = 1.0f). */
  const int pass_sample_count = denoised_params.get_pass_offset(PASS_SAMPLE_COUNT);
  const float out_combined_scale = (pass_sample_count == PASS_UNUSED && num_samples > 0) ?
                                       float(num_samples) :
                                       1.0f;
  const float inv_out_combined_scale = 1.0f / out_combined_scale;

  const int64_t num_pixels = int64_t(width) * int64_t(height);
  vector<float> dst_rgba;
  vector<float> u2x_rgb(size_t(num_pixels) * 3, 0.0f);
  double upscale_time = 0.0;

  if (is_oidn_host_upscale) {
    /* Stage 1 (Mandatory for OIDN host upscale): extract denoised RGBA (RGB + transparency) from
     * `low_params` before writing full-res output in-place, and run HDR-safe Anti-Ringed
     * Lanczos-3 upscaling to exact full resolution.
     * Note: OIDN ran 1:1 on `low_params`, so when `PASS_SAMPLE_COUNT` is present each low-res
     * pixel was multiplied by its own per-pixel sample count; divide it out here so Stage 1/2
     * operate in true linear radiance and unit transparency. */
    const double upscale_start = time_dt();
    const int low_pass_sample_count = low_params.get_pass_offset(PASS_SAMPLE_COUNT);
    const bool low_has_sample_count = (low_pass_sample_count != PASS_UNUSED &&
                                       low_pass_sample_count < low_params.pass_stride);
    const float fixed_inv_scale = (num_samples > 0) ? (1.0f / float(num_samples)) : 1.0f;

    vector<float> src_rgba(size_t(low_w) * size_t(low_h) * 4, 0.0f);
    parallel_for(0, low_h, [&](const int y) {
      const float *row = denoised_buf_data +
                         (low_base_index + int64_t(y) * low_params.stride) *
                             low_params.pass_stride;
      float *dst_row = src_rgba.data() + int64_t(y) * low_w * 4;
      for (int x = 0; x < low_w; ++x) {
        const float *px_base = row + int64_t(x) * low_params.pass_stride;
        float inv_px_scale = fixed_inv_scale;
        if (low_has_sample_count) {
          uint32_t sc = 0;
          std::memcpy(&sc, px_base + low_pass_sample_count, sizeof(sc));
          inv_px_scale = (sc > 0U) ? (1.0f / float(sc)) : 0.0f;
        }
        const float *px = px_base + pass_combined_denoised;
        dst_row[4 * x + 0] = px[0] * inv_px_scale;
        dst_row[4 * x + 1] = px[1] * inv_px_scale;
        dst_row[4 * x + 2] = px[2] * inv_px_scale;
        const float transp = px[3] * inv_px_scale;
        dst_row[4 * x + 3] = clamp(std::isfinite(transp) ? transp : 0.0f, 0.0f, 1.0f);
      }
    });

    dst_rgba.resize(size_t(num_pixels) * 4, 0.0f);
    bevel_upscale_lanczos3_rgba_hdr(src_rgba.data(),
                                    low_w,
                                    low_h,
                                    dst_rgba.data(),
                                    width,
                                    height,
                                    /*anti_ring=*/true,
                                    low_params.full_x,
                                    low_params.full_y,
                                    low_params.full_width,
                                    low_params.full_height,
                                    denoised_params.full_x,
                                    denoised_params.full_y,
                                    denoised_params.full_width,
                                    denoised_params.full_height,
                                    denoised_params.use_transparent_background);

    parallel_for(0, height, [&](const int y) {
      const float *src_row = dst_rgba.data() + int64_t(y) * width * 4;
      float *dst_row = u2x_rgb.data() + int64_t(y) * width * 3;
      for (int x = 0; x < width; ++x) {
        dst_row[3 * x + 0] = src_row[4 * x + 0];
        dst_row[3 * x + 1] = src_row[4 * x + 1];
        dst_row[3 * x + 2] = src_row[4 * x + 2];
      }
    });
    upscale_time = time_dt() - upscale_start;
  }
  else {
    parallel_for(0, height, [&](const int y) {
      const float *row = denoised_buf_data +
                         (base_index + int64_t(y) * denoised_params.stride) *
                             denoised_params.pass_stride;
      float *dst_row = u2x_rgb.data() + int64_t(y) * width * 3;
      for (int x = 0; x < width; ++x) {
        const float *px = row + int64_t(x) * denoised_params.pass_stride + pass_combined_denoised;
        dst_row[3 * x + 0] = px[0] * inv_out_combined_scale;
        dst_row[3 * x + 1] = px[1] * inv_out_combined_scale;
        dst_row[3 * x + 2] = px[2] * inv_out_combined_scale;
      }
    });
  }

  const bool cancelled = render_cancel_.is_requested || (progress_ && progress_->get_cancel());
  double filter_time = 0.0;
  if (run_sharpen && !cancelled) {
    const double filter_start = time_dt();
    BevelUpscale2xSharpenParams sharpen_params = bevel_smart_upscale_default_params(
        is_oidn_host_upscale, upscale_factor);
    sharpen_params.exposure = (std::isfinite(denoised_params.exposure) &&
                               denoised_params.exposure > 1e-6f) ?
                                  denoised_params.exposure :
                                  1.0f;

    vector<float> alpha_buf;
    if (denoised_params.use_transparent_background) {
      alpha_buf.resize(size_t(num_pixels), 1.0f);
      if (is_oidn_host_upscale) {
        parallel_for(int64_t(0), num_pixels, [&](const int64_t i) {
          const float transp = dst_rgba[4 * i + 3];
          alpha_buf[size_t(i)] = 1.0f - clamp(std::isfinite(transp) ? transp : 0.0f, 0.0f, 1.0f);
        });
      }
      else {
        parallel_for(0, height, [&](const int y) {
          const float *row = denoised_buf_data +
                             (base_index + int64_t(y) * denoised_params.stride) *
                                 denoised_params.pass_stride;
          for (int x = 0; x < width; ++x) {
            const float *px = row + int64_t(x) * denoised_params.pass_stride +
                              pass_combined_denoised;
            const float transp = px[3] * inv_out_combined_scale;
            alpha_buf[size_t(int64_t(y) * width + x)] =
                1.0f - clamp(std::isfinite(transp) ? transp : 0.0f, 0.0f, 1.0f);
          }
        });
      }
    }

    bevel_upscale2x_sharpen_rgb(
        u2x_rgb.data(), width, height, sharpen_params, alpha_buf.empty() ? nullptr : alpha_buf.data());
    filter_time = time_dt() - filter_start;
  }

  /* Write final linear RGB (and upscaled transparency for OIDN host upscale) back into
   * `PASS_COMBINED` (Mode::DENOISED), preserving all other passes verbatim. */
  parallel_for(0, height, [&](const int y) {
    float *row = denoised_buf_data +
                 (base_index + int64_t(y) * denoised_params.stride) * denoised_params.pass_stride;
    const float *src_row = u2x_rgb.data() + int64_t(y) * width * 3;
    const float *rgba_row = is_oidn_host_upscale ? (dst_rgba.data() + int64_t(y) * width * 4) :
                                                   nullptr;
    for (int x = 0; x < width; ++x) {
      float *px = row + int64_t(x) * denoised_params.pass_stride + pass_combined_denoised;
      px[0] = src_row[3 * x + 0] * out_combined_scale;
      px[1] = src_row[3 * x + 1] * out_combined_scale;
      px[2] = src_row[3 * x + 2] * out_combined_scale;
      if (rgba_row != nullptr) {
        const float transp = rgba_row[4 * x + 3];
        px[3] = clamp(std::isfinite(transp) ? transp : 0.0f, 0.0f, 1.0f) * out_combined_scale;
      }
    }
  });

  denoised_owner_work->copy_render_buffers_to_device();

  if (is_oidn_host_upscale) {
    LOG_INFO << "Bevel Smart Upscale (OIDN " << upscale_factor << "x, "
             << (run_sharpen && !cancelled ? "lanczos3+rcas" : "lanczos3_only") << ", " << width
             << "x" << height << "): upscale=" << (upscale_time * 1000.0)
             << " ms, rcas=" << (filter_time * 1000.0)
             << " ms, total=" << ((time_dt() - sharpen_start_time) * 1000.0) << " ms";
  }
  else {
    LOG_INFO << "Bevel OptiX UPSCALE2X sharpen (rcas, " << width << "x" << height
             << "): rcas=" << (filter_time * 1000.0)
             << " ms, total=" << ((time_dt() - sharpen_start_time) * 1000.0) << " ms";
  }
}

/* BEVEL: BV-SMART-UPSCALE-GPU begin */
bool PathTrace::bevel_apply_upscale2x_sharpen_gpu(RenderBuffers *buffer_to_denoise,
                                                  const BufferParams &low_params,
                                                  const BufferParams &denoised_params,
                                                  const int num_samples,
                                                  const bool is_oidn_host_upscale,
                                                  const bool run_sharpen,
                                                  const float upscale_factor)
{
  if (buffer_to_denoise == nullptr || path_trace_works_.size() != 1) {
    return false;
  }

  /* Shadow catcher compositing passes cannot be upscaled/sharpened in place. */
  if (denoised_params.get_pass_offset(PASS_SHADOW_CATCHER_MATTE) != PASS_UNUSED ||
      denoised_params.get_pass_offset(PASS_SHADOW_CATCHER) != PASS_UNUSED ||
      (device_scene_ != nullptr && device_scene_->data.integrator.has_shadow_catcher))
  {
    return false;
  }

  PathTraceWork *work = path_trace_works_.front().get();
  PathTraceWork *denoised_owner_work = big_tile_denoise_work_ ? big_tile_denoise_work_.get() :
                                                                work;
  if (work == nullptr || denoised_owner_work == nullptr) {
    return false;
  }

  Device *gpu_dev = work->get_device();
  if (gpu_dev == nullptr || denoised_owner_work->get_device() != gpu_dev ||
      !gpu_dev->bevel_smart_upscale_gpu_supported())
  {
    return false;
  }

  const device_ptr rb_ptr = buffer_to_denoise->buffer.device_pointer;
  const size_t rb_bytes = buffer_to_denoise->buffer.memory_size();
  if (rb_ptr == 0 || rb_bytes == 0) {
    return false;
  }

  const int width = denoised_params.width;
  const int height = denoised_params.height;
  const int low_w = low_params.width;
  const int low_h = low_params.height;

  const int pass_combined_denoised = denoised_params.get_pass_offset(PASS_COMBINED,
                                                                     PassMode::DENOISED);
  const int64_t base_index = int64_t(denoised_params.offset) + denoised_params.full_x +
                             int64_t(denoised_params.full_y) * denoised_params.stride;
  const int64_t low_base_index = int64_t(low_params.offset) + low_params.full_x +
                                 int64_t(low_params.full_y) * low_params.stride;

  const int pass_sample_count = denoised_params.get_pass_offset(PASS_SAMPLE_COUNT);
  const float out_combined_scale = (pass_sample_count == PASS_UNUSED && num_samples > 0) ?
                                       float(num_samples) :
                                       1.0f;
  const float inv_out_combined_scale = 1.0f / out_combined_scale;

  const int low_pass_sample_count = low_params.get_pass_offset(PASS_SAMPLE_COUNT);
  const bool low_has_sample_count = (low_pass_sample_count != PASS_UNUSED &&
                                     low_pass_sample_count < low_params.pass_stride);
  const float low_fixed_inv_scale = (num_samples > 0) ? (1.0f / float(num_samples)) : 1.0f;

  auto fill_oidn_lanczos_params = [&](const device_ptr src_rb,
                                      const device_ptr dst_rgba,
                                      const device_ptr out_rb,
                                      const bool write_rb) {
    BevelSmartUpscaleLanczosParams lp;
    lp.low_render_buffer = src_rb;
    lp.dst_rgba = dst_rgba;
    lp.out_render_buffer = out_rb;
    lp.low_w = low_w;
    lp.low_h = low_h;
    lp.low_stride = low_params.stride;
    lp.low_pass_stride = low_params.pass_stride;
    lp.low_base_index = low_base_index;
    lp.low_window_x = low_params.window_x;
    lp.low_window_y = low_params.window_y;
    lp.low_window_width = low_params.window_width;
    lp.low_window_height = low_params.window_height;
    lp.low_full_x = low_params.full_x;
    lp.low_full_y = low_params.full_y;
    lp.low_full_width = low_params.full_width;
    lp.low_full_height = low_params.full_height;
    lp.low_pass_combined = pass_combined_denoised;
    lp.low_pass_sample_count = low_has_sample_count ? low_pass_sample_count : -1;
    lp.fallback_num_samples = num_samples;
    lp.low_fallback_inv_scale = low_fixed_inv_scale;
    lp.out_w = width;
    lp.out_h = height;
    lp.out_stride = denoised_params.stride;
    lp.out_pass_stride = denoised_params.pass_stride;
    lp.out_base_index = base_index;
    lp.out_window_x = denoised_params.window_x;
    lp.out_window_y = denoised_params.window_y;
    lp.out_window_width = denoised_params.window_width;
    lp.out_window_height = denoised_params.window_height;
    lp.out_full_x = denoised_params.full_x;
    lp.out_full_y = denoised_params.full_y;
    lp.out_full_width = denoised_params.full_width;
    lp.out_full_height = denoised_params.full_height;
    lp.out_pass_combined = pass_combined_denoised;
    lp.out_sample_scale = out_combined_scale;
    lp.write_to_render_buffer = write_rb;
    lp.anti_ring = true;
    lp.premul_transparency = denoised_params.use_transparent_background;
    lp.extract_only = false;
    return lp;
  };

  const double gpu_start_time = time_dt();

  BevelUpscale2xSharpenParams sharpen_params = bevel_smart_upscale_default_params(
      is_oidn_host_upscale, upscale_factor);
  sharpen_params.exposure = (std::isfinite(denoised_params.exposure) &&
                             denoised_params.exposure > 1e-6f) ?
                                denoised_params.exposure :
                                1.0f;

  /* Fast Stage-1-only path: interactive viewport OIDN Smart Upscale (`!run_sharpen`), sharpen
   * disabled, or zero RCAS sharpness. Runs Lanczos-3 directly into `render_buffer` (< 1 ms on GPU,
   * zero DtoH/HtoD). */
  if (!run_sharpen || sharpen_params.rcas_sharpness <= 0.0f) {
    if (!is_oidn_host_upscale) {
      return true;
    }
    const BevelSmartUpscaleLanczosParams lp = fill_oidn_lanczos_params(
        rb_ptr, /*dst_rgba=*/0, rb_ptr, /*write_rb=*/true);
    if (!gpu_dev->bevel_smart_upscale_gpu_lanczos(lp)) {
      return false;
    }
    const double elapsed = time_dt() - gpu_start_time;
    LOG_INFO << "Bevel Smart Upscale (GPU): OIDN " << upscale_factor << "x lanczos3_only, "
             << width << "x" << height << ", upscale=" << (elapsed * 1000.0)
             << " ms, total=" << (elapsed * 1000.0) << " ms";
    return true;
  }

  /* Allocate temporary full-res RGBA staging buffer via `cuMemAlloc` (never `generic_alloc`, so
   * OOM falls back cleanly to host TBB with zero sticky device error). */
  device_ptr u2x_rgba_gpu = gpu_dev->bevel_device_scratch_alloc(size_t(width) * size_t(height) *
                                                                4 * sizeof(float));
  const auto free_gpu_scratch = make_scoped_defer([&]() {
    if (u2x_rgba_gpu != 0) {
      gpu_dev->bevel_device_scratch_free(u2x_rgba_gpu);
    }
  });
  if (u2x_rgba_gpu == 0) {
    return false;
  }

  /* Stage 1: GPU Anti-Ringed Lanczos-3 (OIDN) or normalized RGBA extract (OptiX 2x) into
   * `u2x_rgba_gpu`, leaving `rb_ptr` untouched so any failure falls back cleanly to host TBB. */
  double upscale_time = 0.0;
  {
    const double upscale_start = time_dt();
    if (is_oidn_host_upscale) {
      const BevelSmartUpscaleLanczosParams lp = fill_oidn_lanczos_params(
          rb_ptr, u2x_rgba_gpu, /*out_rb=*/0, /*write_rb=*/false);
      if (!gpu_dev->bevel_smart_upscale_gpu_lanczos(lp)) {
        return false;
      }
    }
    else {
      BevelSmartUpscaleLanczosParams lp;
      lp.low_render_buffer = rb_ptr;
      lp.dst_rgba = u2x_rgba_gpu;
      lp.low_w = width;
      lp.low_h = height;
      lp.low_stride = denoised_params.stride;
      lp.low_pass_stride = denoised_params.pass_stride;
      lp.low_base_index = base_index;
      lp.low_pass_combined = pass_combined_denoised;
      lp.low_pass_sample_count = -1;
      lp.fallback_num_samples = num_samples;
      lp.low_fallback_inv_scale = inv_out_combined_scale;
      lp.extract_only = true;
      if (!gpu_dev->bevel_smart_upscale_gpu_lanczos(lp)) {
        return false;
      }
    }
    upscale_time = time_dt() - upscale_start;
  }

  /* Stage 2: Pure GPU AMD FidelityFX FSR 1.0 RCAS sharpening directly into `rb_ptr`. */
  const double rcas_start = time_dt();
  BevelSmartUpscaleRcasParams rp;
  rp.u2x_rgba = u2x_rgba_gpu;
  rp.out_render_buffer = rb_ptr;
  rp.width = width;
  rp.height = height;
  rp.out_stride = denoised_params.stride;
  rp.out_pass_stride = denoised_params.pass_stride;
  rp.out_base_index = base_index;
  rp.out_pass_combined = pass_combined_denoised;
  rp.out_sample_scale = out_combined_scale;
  rp.write_alpha = is_oidn_host_upscale;
  rp.exposure = sharpen_params.exposure;
  rp.rcas_sharpness = sharpen_params.rcas_sharpness;
  rp.rcas_denoise = sharpen_params.rcas_denoise;
  if (!gpu_dev->bevel_smart_upscale_gpu_rcas(rp)) {
    return false;
  }
  const double rcas_time = time_dt() - rcas_start;

  if (is_oidn_host_upscale) {
    LOG_INFO << "Bevel Smart Upscale (GPU): OIDN " << upscale_factor << "x lanczos3+rcas, "
             << width << "x" << height << ", upscale=" << (upscale_time * 1000.0)
             << " ms, rcas=" << (rcas_time * 1000.0)
             << " ms, total=" << ((time_dt() - gpu_start_time) * 1000.0) << " ms";
  }
  else {
    LOG_INFO << "Bevel Smart Upscale (GPU): OptiX 2x rcas, " << width << "x" << height
             << ", extract=" << (upscale_time * 1000.0) << " ms, rcas=" << (rcas_time * 1000.0)
             << " ms, total=" << ((time_dt() - gpu_start_time) * 1000.0) << " ms";
  }
  return true;
}
/* BEVEL: BV-SMART-UPSCALE-GPU end */
/* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE end */

void PathTrace::denoise_volume_guiding_buffers(const RenderWork &render_work,
                                               const bool has_volume)
{
  if (!has_volume || !render_work.volume_guiding_denoise) {
    return;
  }

  LOG_DEBUG << "Denoise volume guiding buffers.";

  const double start_time = time_dt();

  /* TODO: in the multi-GPU case, we can denoise on one device and copy to the rest, instead of
   * denoising on each device separately. */
  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->denoise_volume_guiding_buffers();
  });

  render_scheduler_.report_volume_guiding_denoise_time(render_work, time_dt() - start_time);
}

void PathTrace::set_output_driver(unique_ptr<OutputDriver> driver)
{
  output_driver_ = std::move(driver);
}

void PathTrace::set_display_driver(unique_ptr<DisplayDriver> driver)
{
  /* The display driver is the source of the drawing context which might be used by
   * path trace works. Make sure there is no graphics interop using resources from
   * the old display, as it might no longer be available after this call. */
  destroy_gpu_resources();

  if (driver) {
    display_ = make_unique<PathTraceDisplay>(std::move(driver));
  }
  else {
    display_ = nullptr;
  }
}

void PathTrace::zero_display()
{
  if (display_) {
    display_->zero();
  }
}

void PathTrace::draw()
{
  if (!display_) {
    return;
  }

  did_draw_after_reset_ |= display_->draw();
}

void PathTrace::flush_display()
{
  if (!display_) {
    return;
  }

  display_->flush();
}

void PathTrace::update_display(const RenderWork &render_work)
{
  if (!render_work.display.update) {
    return;
  }

  if (!display_ && !output_driver_) {
    LOG_DEBUG << "Ignore display update.";
    return;
  }

  if (full_params_.width == 0 || full_params_.height == 0) {
    LOG_DEBUG << "Skipping PathTraceDisplay update due to 0 size of the render buffer.";
    return;
  }

  const double start_time = time_dt();

  if (output_driver_) {
    LOG_DEBUG << "Invoke buffer update callback.";

    const PathTraceTile tile(*this);
    output_driver_->update_render_tile(tile);
  }

  if (display_) {
    Device *const device = (big_tile_denoise_work_ && render_state_.has_denoised_result) ?
                               big_tile_denoise_work_->get_device() :
                               device_;
    if (device->have_error()) {
      /* Don't attempt to update GPU display if the device has errors: the error state will make
       * wrong decisions to happen about interop, causing more chained bugs. */
      return;
    }

    LOG_DEBUG << "Perform copy to GPUDisplay work.";

    const PassType pass_type = film_->get_display_pass();
    const bool show_denoised =
        ((render_work.display.use_denoised_result && has_denoised_result() &&
          big_tile_params_.get_pass_offset(pass_type, PassMode::DENOISED) != PASS_UNUSED) ||
         is_volume_guiding_pass(pass_type));

    const int texture_width = show_denoised ?
                                  render_state_.effective_denoised_big_tile_params.window_width :
                                  render_state_.effective_big_tile_params.window_width;
    const int texture_height = show_denoised ?
                                   render_state_.effective_denoised_big_tile_params.window_height :
                                   render_state_.effective_big_tile_params.window_height;
    if (!display_->update_begin(texture_width, texture_height)) {
      LOG_ERROR << "Error beginning GPUDisplay update.";
      return;
    }

    const PassMode pass_mode = show_denoised ? PassMode::DENOISED : PassMode::NOISY;

    /* TODO(sergey): When using multi-device rendering map the GPUDisplay once and copy data from
     * all works in parallel. */
    const int num_samples = get_num_samples_in_buffer();
    if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
      big_tile_denoise_work_->copy_to_display(display_.get(), pass_mode, num_samples);
    }
    else {
      for (auto &&path_trace_work : path_trace_works_) {
        path_trace_work->copy_to_display(display_.get(), pass_mode, num_samples);
      }
    }

    display_->update_end();
  }

  render_scheduler_.report_display_update_time(render_work, time_dt() - start_time);
}

void PathTrace::rebalance(const RenderWork &render_work)
{
  if (!render_work.rebalance) {
    return;
  }

  const int num_works = path_trace_works_.size();

  if (num_works == 1) {
    LOG_DEBUG << "Ignoring rebalance work due to single device render.";
    return;
  }

  const double start_time = time_dt();

  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    LOG_DEBUG << "Perform rebalance work.";
    LOG_DEBUG << "Per-device path tracing time (seconds):";
    for (int i = 0; i < num_works; ++i) {
      LOG_DEBUG << path_trace_works_[i]->get_device()->info.description << ": "
                << work_balance_infos_[i].time_spent;
    }
  }

  /* BEVEL: BV-MG01 begin */
  if (bevel_multi_work_steal_) {
    const BevelWorkStealConfig cfg;
    const BufferParams &effective_params = render_state_.effective_big_tile_params;
    const bool has_adaptive_aux =
        (effective_params.get_pass_offset(PASS_ADAPTIVE_AUX_BUFFER) != PASS_UNUSED);

    RenderBuffers big_tile_cpu_buffers(cpu_device_.get());
    bool have_cpu_copy = false;
    vector<uint32_t> row_active;
    const vector<uint32_t> *row_active_ptr = nullptr;

    if (has_adaptive_aux && effective_params.window_height > 0 &&
        effective_params.window_width > 0)
    {
      big_tile_cpu_buffers.reset(effective_params);
      copy_to_render_buffers(&big_tile_cpu_buffers);
      have_cpu_copy = true;

      if (bevel_scan_active_rows(
              big_tile_cpu_buffers.buffer.data(), big_tile_cpu_buffers.params, row_active))
      {
        row_active_ptr = &row_active;
      }
    }

    const int scan_height = (row_active_ptr != nullptr) ?
                                big_tile_cpu_buffers.params.window_height :
                                big_tile_params_.window_height;

    const bool did_rebalance = bevel_work_steal_compute_weights(
        work_balance_infos_, row_active_ptr, scan_height, bevel_row_activity_state_, cfg);

    if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
      LOG_DEBUG << "Bevel work-steal calculated per-device weights for works:";
      for (int i = 0; i < num_works; ++i) {
        LOG_DEBUG << path_trace_works_[i]->get_device()->info.description << ": "
                  << work_balance_infos_[i].weight;
      }
    }

    if (!did_rebalance) {
      LOG_DEBUG << "Bevel work-steal: balance did not change.";
      render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, false);
      return;
    }

    if (!have_cpu_copy) {
      big_tile_cpu_buffers.reset(effective_params);
      copy_to_render_buffers(&big_tile_cpu_buffers);
    }

    render_state_.need_reset_params = true;
    update_work_buffer_params_if_needed(render_work);

    if (row_active_ptr != nullptr) {
      const int effective_h = big_tile_cpu_buffers.params.window_height;
      const int full_h = big_tile_params_.window_height;
      const int overscan = tile_manager_.get_tile_overscan();
      const float denoised_div = render_work.denoised_resolution_divider;
      const float res_div = (denoised_div > 0.0f) ?
                                (render_work.resolution_divider / denoised_div) :
                                1.0f;
      const int scaled_overscan = int(overscan / res_div);
      for (int i = 0; i < num_works; ++i) {
        const BufferParams slice_p = slice_buffer_params(effective_params,
                                                         render_work.resolution_divider,
                                                         full_h,
                                                         work_balance_infos_,
                                                         i,
                                                         scaled_overscan);
        const int slice_y0 = (slice_p.full_y + slice_p.window_y) -
                             (effective_params.full_y + effective_params.window_y);
        const int slice_y1 = min(effective_h, slice_y0 + slice_p.window_height);
        uint64_t band_act = 0;
        for (int y = max(0, slice_y0); y < slice_y1; ++y) {
          band_act += (*row_active_ptr)[size_t(y)];
        }
        work_balance_infos_[i].active_pixels = band_act;
        work_balance_infos_[i].prev_active_pixels = band_act;
        work_balance_infos_[i].has_active_pixels = true;
      }
    }

    copy_from_render_buffers(&big_tile_cpu_buffers);

    render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, true);
    return;
  }
  /* BEVEL: BV-MG01 end */

  const bool did_rebalance = work_balance_do_rebalance(work_balance_infos_);

  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    LOG_DEBUG << "Calculated per-device weights for works:";
    for (int i = 0; i < num_works; ++i) {
      LOG_DEBUG << path_trace_works_[i]->get_device()->info.description << ": "
                << work_balance_infos_[i].weight;
    }
  }

  if (!did_rebalance) {
    LOG_DEBUG << "Balance in path trace works did not change.";
    render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, false);
    return;
  }

  RenderBuffers big_tile_cpu_buffers(cpu_device_.get());
  big_tile_cpu_buffers.reset(render_state_.effective_big_tile_params);

  copy_to_render_buffers(&big_tile_cpu_buffers);

  render_state_.need_reset_params = true;
  update_work_buffer_params_if_needed(render_work);

  copy_from_render_buffers(&big_tile_cpu_buffers);

  render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, true);
}

void PathTrace::write_tile_buffer(const RenderWork &render_work)
{
  if (!render_work.tile.write) {
    return;
  }

  LOG_DEBUG << "Write tile result.";

  render_state_.tile_written = true;

  const bool has_multiple_tiles = tile_manager_.has_multiple_tiles();

  /* Write render tile result, but only if not using tiled rendering.
   *
   * Tiles are written to a file during rendering, and written to the software at the end
   * of rendering (wither when all tiles are finished, or when rendering was requested to be
   * canceled).
   *
   * Important thing is: tile should be written to the software via callback only once. */
  if (!has_multiple_tiles) {
    LOG_DEBUG << "Write tile result via buffer write callback.";
    tile_buffer_write();
  }
  /* Write tile to disk, so that the render work's render buffer can be re-used for the next tile.
   */
  else {
    LOG_DEBUG << "Write tile result to disk.";
    tile_buffer_write_to_disk();
  }
}

void PathTrace::finalize_full_buffer_on_disk(const RenderWork &render_work)
{
  if (!render_work.full.write) {
    return;
  }

  LOG_DEBUG << "Handle full-frame render buffer work.";

  if (!tile_manager_.has_written_tiles()) {
    LOG_DEBUG << "No tiles on disk.";
    return;
  }

  /* Make sure writing to the file is fully finished.
   * This will include writing all possible missing tiles, ensuring validness of the file. */
  tile_manager_.finish_write_tiles();

  /* NOTE: The rest of full-frame post-processing (such as full-frame denoising) will be done after
   * all scenes and layers are rendered by the Session (which happens after freeing Session memory,
   * so that we never hold scene and full-frame buffer in memory at the same time). */
}

void PathTrace::cancel()
{
  thread_scoped_lock lock(render_cancel_.mutex);

  /* With interactive denoisers like DLSS always render 1 complete sample,
   * otherwise interactivity becomes bad. Otherwise cancel immediately so
   * the main thread isn't blocked. */
  if (!render_scheduler_.is_denoiser_interactive() || get_num_samples_in_buffer() > 1) {
    render_cancel_.is_requested = true;
  }

  while (render_cancel_.is_rendering) {
    render_cancel_.condition.wait(lock);
  }

  render_cancel_.is_requested = false;

  if (display_) {
    display_->reset();
  }
}

int PathTrace::get_num_samples_in_buffer()
{
  return render_scheduler_.get_num_rendered_samples();
}

bool PathTrace::is_cancel_requested()
{
  if (render_cancel_.is_requested) {
    return true;
  }

  if (progress_ != nullptr) {
    if (progress_->get_cancel()) {
      return true;
    }
  }

  return false;
}

void PathTrace::tile_buffer_write()
{
  if (!output_driver_) {
    return;
  }

  const PathTraceTile tile(*this);
  output_driver_->write_render_tile(tile);
}

void PathTrace::tile_buffer_read()
{
  if (!device_scene_->data.bake.use) {
    return;
  }

  if (!output_driver_) {
    return;
  }

  /* Read buffers back from device. */
  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->copy_render_buffers_from_device();
  });

  /* Read (subset of) passes from output driver. */
  const PathTraceTile tile(*this);
  if (output_driver_->read_render_tile(tile)) {
    /* Copy buffers to device again. */
    parallel_for_each(path_trace_works_, [](unique_ptr<PathTraceWork> &path_trace_work) {
      path_trace_work->copy_render_buffers_to_device();
    });
  }
}

void PathTrace::tile_buffer_write_to_disk()
{
  /* Sample count pass is required to support per-tile partial results stored in the file. */
  DCHECK_NE(big_tile_params_.get_pass_offset(PASS_SAMPLE_COUNT), PASS_UNUSED);

  const int num_rendered_samples = render_scheduler_.get_num_rendered_samples();

  if (num_rendered_samples == 0) {
    /* The tile has zero samples, no need to write it. */
    return;
  }

  /* Get access to the CPU-side render buffers of the current big tile. */
  RenderBuffers *buffers;
  RenderBuffers big_tile_cpu_buffers(cpu_device_.get());

  if (path_trace_works_.size() == 1) {
    path_trace_works_[0]->copy_render_buffers_from_device();
    buffers = path_trace_works_[0]->get_render_buffers();
  }
  else {
    big_tile_cpu_buffers.reset(render_state_.effective_big_tile_params);
    copy_to_render_buffers(&big_tile_cpu_buffers);

    buffers = &big_tile_cpu_buffers;
  }

  if (!tile_manager_.write_tile(*buffers)) {
    device_->set_error("Error writing tile to file");
  }
}

void PathTrace::progress_update_if_needed(const RenderWork &render_work)
{
  if (progress_ != nullptr) {
    const int2 tile_size = get_render_tile_size();
    const uint64_t num_samples_added = uint64_t(tile_size.x) * tile_size.y *
                                       render_work.path_trace.num_samples;
    const int current_sample = render_scheduler_.get_total_rendered_samples();
    progress_->add_samples(num_samples_added, current_sample);
  }

  if (progress_update_cb) {
    progress_update_cb();
  }
}

void PathTrace::progress_set_status(const string &status, const string &substatus)
{
  if (progress_ != nullptr) {
    progress_->set_status(status, substatus);
  }
}

void PathTrace::copy_to_render_buffers(RenderBuffers *render_buffers)
{
  parallel_for_each(path_trace_works_,
                    [&render_buffers](unique_ptr<PathTraceWork> &path_trace_work) {
                      path_trace_work->copy_to_render_buffers(render_buffers);
                    });
  render_buffers->copy_to_device();
}

void PathTrace::copy_from_render_buffers(RenderBuffers *render_buffers)
{
  render_buffers->copy_from_device();
  parallel_for_each(path_trace_works_,
                    [&render_buffers](unique_ptr<PathTraceWork> &path_trace_work) {
                      path_trace_work->copy_from_render_buffers(render_buffers);
                    });
}

/* BEVEL: BV-B3-5 begin */
bool PathTrace::bevel_copy_final_buffers(RenderBuffers *dst)
{
  if (full_frame_state_.render_buffers) {
    const RenderBuffers &src = *full_frame_state_.render_buffers;
    dst->reset(src.params);
    std::copy_n(src.buffer.data(), src.buffer.size(), dst->buffer.data());
    return true;
  }

  if (path_trace_works_.empty()) {
    return false;
  }

  /* BEVEL: BV-OPTIX-UPSCALE2X begin */
  if (bevel_has_upscaled_result()) {
    const BufferParams &denoised_params = render_state_.effective_denoised_big_tile_params;
    PathTraceWork *src_work = big_tile_denoise_work_ ? big_tile_denoise_work_.get() :
                                                       path_trace_works_.front().get();
    if (!src_work->copy_render_buffers_from_device()) {
      return false;
    }
    const RenderBuffers *src = src_work->get_render_buffers();
    if (src->params.width != denoised_params.width ||
        src->params.height != denoised_params.height ||
        src->params.pass_stride != denoised_params.pass_stride)
    {
      return false;
    }
    dst->reset(denoised_params);
    std::copy_n(
        src->buffer.data(), min(src->buffer.size(), dst->buffer.size()), dst->buffer.data());
    dst->params.samples = render_scheduler_.get_num_rendered_samples();
    return true;
  }
  /* BEVEL: BV-OPTIX-UPSCALE2X end */

  const BufferParams &params = render_state_.effective_big_tile_params;
  dst->reset(params);
  copy_to_render_buffers(dst);

  if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
    if (!big_tile_denoise_work_->copy_render_buffers_from_device()) {
      return false;
    }
    const RenderBuffers *denoised = big_tile_denoise_work_->get_render_buffers();
    if (denoised->params.width != params.width || denoised->params.height != params.height ||
        denoised->params.pass_stride != params.pass_stride)
    {
      return false;
    }
    render_buffers_host_copy_denoised(dst, dst->params, denoised, denoised->params);
  }

  dst->params.samples = render_scheduler_.get_num_rendered_samples();
  return true;
}
/* BEVEL: BV-B3-5 end */

/* BEVEL: BV-B3-9 begin */
bool PathTrace::bevel_ensure_denoiser(const DenoiseParams &params, string *error)
{
  set_denoiser_params(params);
  if (!denoiser_) {
    *error = "no denoiser is available for these denoise settings";
    return false;
  }
  if (!denoiser_->load_kernels(progress_)) {
    Device *device = denoiser_->get_denoiser_device();
    *error = (device && !device->error_message().empty()) ? device->error_message() :
                                                             "cannot load the denoising kernels";
    return false;
  }
  return true;
}
/* BEVEL: BV-B3-9 end */

bool PathTrace::copy_render_tile_from_device()
{
  if (full_frame_state_.render_buffers) {
    /* Full-frame buffer is always allocated on CPU. */
    return true;
  }

  if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
    return big_tile_denoise_work_->copy_render_buffers_from_device();
  }

  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->copy_render_buffers_from_device()) {
      success = false;
    }
  });

  return success;
}

static string get_layer_view_name(const RenderBuffers &buffers)
{
  string result;

  if (!buffers.params.layer.empty()) {
    result += string(buffers.params.layer);
  }

  if (!buffers.params.view.empty()) {
    if (!result.empty()) {
      result += ", ";
    }
    result += string(buffers.params.view);
  }

  return result;
}

void PathTrace::process_full_buffer_from_disk(string_view filename)
{
  LOG_DEBUG << "Processing full frame buffer file " << filename;

  /* BEVEL: BV-B1-4 begin */
  /* Path tracing of this frame is done: give the enlarged path-state pool's memory to the
   * full-frame denoise (no-op for a stock-size pool). */
  bevel_release_path_pool();
  /* BEVEL: BV-B1-4 end */

  progress_set_status("Reading full buffer from disk");

  RenderBuffers full_frame_buffers(cpu_device_.get());

  DenoiseParams denoise_params;
  if (!tile_manager_.read_full_buffer_from_disk(filename, &full_frame_buffers, &denoise_params)) {
    const string error_message = "Error reading tiles from file";
    if (progress_) {
      progress_->set_error(error_message);
      progress_->set_cancel(error_message);
    }
    else {
      LOG_ERROR << error_message;
    }
    return;
  }

  const string layer_view_name = get_layer_view_name(full_frame_buffers);

  render_state_.has_denoised_result = false;

  if (denoise_params.use && denoiser_ && !progress_->get_cancel()) {
    progress_set_status(layer_view_name, "Denoising");

    /* If GPU should be used is not based on file metadata. */
    denoise_params.use_gpu = render_scheduler_.is_denoiser_gpu_used();
    /* BEVEL: BV-PASS-FAST begin */
    denoise_params.bevel_oidn_persistent_cache =
        denoiser_->get_params().bevel_oidn_persistent_cache;
    /* BEVEL: BV-PASS-FAST end */
    /* BEVEL: BV-OPTIX-UPSCALE2X begin */
    /* Full-frame disk replay is already at final resolution; never upscale 2x on 1:1 replay. */
    denoise_params.upscale_factor = 1.0f;
    /* BEVEL: BV-OPTIX-UPSCALE2X end */

    /* Re-use the denoiser as much as possible, avoiding possible device re-initialization.
     *
     * It will not conflict with the regular rendering as:
     *  - Rendering is supposed to be finished here.
     *  - The next rendering will go via Session's `run_update_for_next_iteration` which will
     *    ensure proper denoiser is used. */
    set_denoiser_params(denoise_params);

    /* Number of samples doesn't matter too much, since the samples count pass will be used. */
    render_state_.has_denoised_result = denoiser_->denoise_buffer(
        full_frame_buffers.params, full_frame_buffers.params, &full_frame_buffers, 0, false);
  }

  full_frame_state_.render_buffers = &full_frame_buffers;

  progress_set_status(layer_view_name, "Finishing");

  /* Write the full result pretending that there is a single tile.
   * Requires some state change, but allows to use same communication API with the software. */
  tile_buffer_write();

  full_frame_state_.render_buffers = nullptr;
}

/* BEVEL: BV-B3-5 begin */
void PathTrace::bevel_process_full_buffer(RenderBuffers &full_frame_buffers,
                                          DenoiseParams denoise_params)
{
  /* As `process_full_buffer_from_disk` after its read. */
  const string layer_view_name = get_layer_view_name(full_frame_buffers);

  /* BEVEL: BV-B3-10: the denoise is `bevel_denoise_full_buffer`, shared with BOTH's replay. */
  render_state_.has_denoised_result = bevel_denoise_full_buffer(full_frame_buffers,
                                                                denoise_params);

  full_frame_state_.render_buffers = &full_frame_buffers;
  progress_set_status(layer_view_name, "Finishing");
  tile_buffer_write();
  full_frame_state_.render_buffers = nullptr;
}
/* BEVEL: BV-B3-5 end */

/* BEVEL: BV-B3-10 begin */
bool PathTrace::bevel_denoise_full_buffer(RenderBuffers &full_frame_buffers,
                                          DenoiseParams denoise_params)
{
  if (!denoise_params.use || !denoiser_ || progress_->get_cancel()) {
    return false;
  }
  /* BEVEL: BV-B1-4: path tracing is done; the full-frame buffer copy on the denoise device is not
   * in the pool's reserve, so the enlarged path-state pool makes room first (as in
   * `process_full_buffer_from_disk`; replayed frames and Block 3's BOTH replay come here). Only
   * when a denoise actually runs: without one the pool stays for the next frame. */
  bevel_release_path_pool();
  progress_set_status(get_layer_view_name(full_frame_buffers), "Denoising");
  denoise_params.use_gpu = render_scheduler_.is_denoiser_gpu_used();
  /* BEVEL: BV-OPTIX-UPSCALE2X begin */
  /* Full-frame buffer replay is already at final resolution; never upscale 2x on 1:1 replay. */
  denoise_params.upscale_factor = 1.0f;
  /* BEVEL: BV-OPTIX-UPSCALE2X end */
  set_denoiser_params(denoise_params);
  /* Number of samples doesn't matter too much, since the samples count pass will be used. */
  return denoiser_->denoise_buffer(
      full_frame_buffers.params, full_frame_buffers.params, &full_frame_buffers, 0, false);
}
/* BEVEL: BV-B3-10 end */

int PathTrace::get_num_render_tile_samples() const
{
  if (full_frame_state_.render_buffers) {
    return full_frame_state_.render_buffers->params.samples;
  }

  return render_scheduler_.get_num_rendered_samples();
}

bool PathTrace::get_render_tile_pixels(const PassAccessor &pass_accessor,
                                       const PassAccessor::Destination &destination)
{
  if (full_frame_state_.render_buffers) {
    return pass_accessor.get_render_tile_pixels(full_frame_state_.render_buffers, destination);
  }

  if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
    /* Only use the big tile denoised buffer to access the denoised passes.
     * The guiding passes are allowed to be modified in-place for the needs of the denoiser,
     * so copy those from the original devices buffers. */
    if (pass_accessor.get_pass_access_info().mode == PassMode::DENOISED) {
      return big_tile_denoise_work_->get_render_tile_pixels(pass_accessor, destination);
    }
  }

  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->get_render_tile_pixels(pass_accessor, destination)) {
      success = false;
    }
  });

  return success;
}

/* BEVEL: BV-PASS-FAST begin */
void PathTrace::bevel_get_render_tile_passes(std::span<const BevelPassBatchItem> items,
                                             std::span<uint8_t> ok_out)
{
  const size_t count = std::min(items.size(), ok_out.size());
  for (size_t i = 0; i < count; ++i) {
    ok_out[i] = 0;
  }
  if (count == 0) {
    return;
  }

  auto run_sequential = [&](const vector<size_t> &indices) {
    for (const size_t idx : indices) {
      const BevelPassBatchItem &item = items[idx];
      const PassAccessorCPU pass_accessor(item.pass_access_info, item.exposure, item.num_samples);
      ok_out[idx] = get_render_tile_pixels(pass_accessor, item.destination) ? 1 : 0;
    }
  };

  auto run_batched_on_buffer = [&](const RenderBuffers *rb,
                                   const vector<size_t> &indices,
                                   const int slice_offset_pixels) -> bool {
    vector<PassAccessorCPU::BatchedPass> batched;
    batched.reserve(indices.size());
    for (const size_t idx : indices) {
      const BevelPassBatchItem &item = items[idx];
      PassAccessorCPU::BatchedPass bp;
      bp.pass_access_info = item.pass_access_info;
      bp.exposure = item.exposure;
      bp.num_samples = item.num_samples;
      bp.destination = item.destination;
      bp.destination.offset += slice_offset_pixels;
      batched.push_back(bp);
    }
    return PassAccessorCPU::bevel_get_render_tile_passes_batched(
        rb, rb->params, std::span<const PassAccessorCPU::BatchedPass>(batched.data(), batched.size()));
  };

  if (full_frame_state_.render_buffers) {
    vector<size_t> all_indices(count);
    for (size_t i = 0; i < count; ++i) {
      all_indices[i] = i;
    }
    const bool ok = run_batched_on_buffer(full_frame_state_.render_buffers, all_indices, 0);
    for (size_t i = 0; i < count; ++i) {
      ok_out[i] = ok ? 1 : 0;
    }
    return;
  }

  vector<size_t> denoised_indices;
  vector<size_t> regular_indices;
  denoised_indices.reserve(count);
  regular_indices.reserve(count);

  const bool use_denoise_work = (big_tile_denoise_work_ && render_state_.has_denoised_result);
  for (size_t i = 0; i < count; ++i) {
    if (use_denoise_work && items[i].pass_access_info.mode == PassMode::DENOISED) {
      denoised_indices.push_back(i);
    }
    else {
      regular_indices.push_back(i);
    }
  }

  if (!denoised_indices.empty()) {
    if (denoised_indices.size() >= 2 && !big_tile_denoise_work_->has_multiple_works()) {
      const bool ok = run_batched_on_buffer(
          big_tile_denoise_work_->get_render_buffers(), denoised_indices, 0);
      for (const size_t idx : denoised_indices) {
        ok_out[idx] = ok ? 1 : 0;
      }
    }
    else {
      for (const size_t idx : denoised_indices) {
        const BevelPassBatchItem &item = items[idx];
        const PassAccessorCPU pass_accessor(
            item.pass_access_info, item.exposure, item.num_samples);
        ok_out[idx] =
            big_tile_denoise_work_->get_render_tile_pixels(pass_accessor, item.destination) ? 1 :
                                                                                              0;
      }
    }
  }

  if (!regular_indices.empty()) {
    if (path_trace_works_.empty()) {
      for (const size_t idx : regular_indices) {
        ok_out[idx] = 1;
      }
    }
    else if (path_trace_works_.size() == 1 && !path_trace_works_[0]->has_multiple_works() &&
             regular_indices.size() >= 2)
    {
      const bool ok = run_batched_on_buffer(
          path_trace_works_[0]->get_render_buffers(), regular_indices, 0);
      for (const size_t idx : regular_indices) {
        ok_out[idx] = ok ? 1 : 0;
      }
    }
    else if (path_trace_works_.size() > 1 && regular_indices.size() >= 2 &&
             render_state_.resolution_divider == 1.0f &&
             render_state_.effective_big_tile_params.width == big_tile_params_.width &&
             render_state_.effective_big_tile_params.height == big_tile_params_.height)
    {
      bool can_batch_multi = true;
      for (const unique_ptr<PathTraceWork> &work : path_trace_works_) {
        const RenderBuffers *rb = work->get_render_buffers();
        if (rb == nullptr || rb->buffer.data() == nullptr ||
            rb->params.window_width != rb->params.width ||
            rb->params.window_height != rb->params.height)
        {
          can_batch_multi = false;
          break;
        }
      }

      if (can_batch_multi) {
        bool ok = true;
        for (const unique_ptr<PathTraceWork> &work : path_trace_works_) {
          const RenderBuffers *rb = work->get_render_buffers();
          const int offset_y = (rb->params.full_y + rb->params.window_y) -
                               (big_tile_params_.full_y + big_tile_params_.window_y);
          const int slice_offset = offset_y * rb->params.width;
          if (!run_batched_on_buffer(rb, regular_indices, slice_offset)) {
            ok = false;
            break;
          }
        }
        for (const size_t idx : regular_indices) {
          ok_out[idx] = ok ? 1 : 0;
        }
      }
      else {
        run_sequential(regular_indices);
      }
    }
    else {
      run_sequential(regular_indices);
    }
  }
}
/* BEVEL: BV-PASS-FAST end */

bool PathTrace::set_render_tile_pixels(PassAccessor &pass_accessor,
                                       const PassAccessor::Source &source)
{
  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->set_render_tile_pixels(pass_accessor, source)) {
      success = false;
    }
  });

  return success;
}

int2 PathTrace::get_render_tile_size() const
{
  if (full_frame_state_.render_buffers) {
    return make_int2(full_frame_state_.render_buffers->params.window_width,
                     full_frame_state_.render_buffers->params.window_height);
  }

  const Tile &tile = tile_manager_.get_current_tile();
  return make_int2(tile.window_width, tile.window_height);
}

int2 PathTrace::get_render_tile_offset() const
{
  if (full_frame_state_.render_buffers) {
    return make_int2(0, 0);
  }

  const Tile &tile = tile_manager_.get_current_tile();
  return make_int2(tile.x + tile.window_x, tile.y + tile.window_y);
}

int2 PathTrace::get_render_size() const
{
  return tile_manager_.get_size();
}

const BufferParams &PathTrace::get_render_tile_params() const
{
  if (full_frame_state_.render_buffers) {
    return full_frame_state_.render_buffers->params;
  }

  return big_tile_params_;
}

bool PathTrace::has_denoised_result() const
{
  return render_state_.has_denoised_result;
}

/* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE begin */
bool PathTrace::bevel_has_upscaled_result() const
{
  if (full_frame_state_.render_buffers || !render_state_.has_denoised_result) {
    return false;
  }
  return render_state_.effective_big_tile_params.width !=
             render_state_.effective_denoised_big_tile_params.width ||
         render_state_.effective_big_tile_params.height !=
             render_state_.effective_denoised_big_tile_params.height;
}

const BufferParams &PathTrace::get_effective_big_tile_params() const
{
  if (full_frame_state_.render_buffers) {
    return full_frame_state_.render_buffers->params;
  }
  return render_state_.effective_big_tile_params;
}

bool PathTrace::bevel_get_effective_render_tile_pixels(
    const PassAccessor &pass_accessor, const PassAccessor::Destination &destination)
{
  if (full_frame_state_.render_buffers) {
    return pass_accessor.get_render_tile_pixels(full_frame_state_.render_buffers, destination);
  }

  if (path_trace_works_.empty()) {
    return false;
  }

  if (path_trace_works_.size() == 1) {
    return pass_accessor.get_render_tile_pixels(path_trace_works_.front()->get_render_buffers(),
                                                render_state_.effective_big_tile_params,
                                                destination);
  }

  RenderBuffers low_cpu_buffers(cpu_device_.get());
  low_cpu_buffers.reset(render_state_.effective_big_tile_params);
  copy_to_render_buffers(&low_cpu_buffers);
  return pass_accessor.get_render_tile_pixels(
      &low_cpu_buffers, low_cpu_buffers.params, destination);
}
/* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE end */

void PathTrace::destroy_gpu_resources()
{
  /* Destroy any GPU resource which was used for graphics interop.
   * Need to have access to the PathTraceDisplay as it is the only source of drawing context which
   * is used for interop. */
  if (display_) {
    for (auto &&path_trace_work : path_trace_works_) {
      path_trace_work->destroy_gpu_resources(display_.get());
    }

    if (big_tile_denoise_work_) {
      big_tile_denoise_work_->destroy_gpu_resources(display_.get());
    }
  }
}

/* --------------------------------------------------------------------
 * Report generation.
 */

static const char *device_type_for_description(const DeviceType type)
{
  switch (type) {
    case DEVICE_NONE:
      return "None";

    case DEVICE_CPU:
      return "CPU";
    case DEVICE_CUDA:
      return "CUDA";
    case DEVICE_OPTIX:
      return "OptiX";
    case DEVICE_HIP:
      return "HIP";
    case DEVICE_HIPRT:
      return "HIPRT";
    case DEVICE_ONEAPI:
      return "oneAPI";
    case DEVICE_DUMMY:
      return "Dummy";
    case DEVICE_MULTI:
      return "Multi";
    case DEVICE_METAL:
      return "Metal";
  }

  return "UNKNOWN";
}

/* Construct description of the device which will appear in the full report. */
/* TODO(sergey): Consider making it more reusable utility. */
static string full_device_info_description(const DeviceInfo &device_info)
{
  string full_description = device_info.description;

  full_description += " (" + string(device_type_for_description(device_info.type)) + ")";

  if (device_info.display_device) {
    full_description += " (display)";
  }

  if (device_info.type == DEVICE_CPU) {
    full_description += " (" + to_string(device_info.cpu_threads) + " threads)";
  }

  full_description += " [" + device_info.id + "]";

  return full_description;
}

/* Construct string which will contain information about devices, possibly multiple of the devices.
 *
 * In the simple case the result looks like:
 *
 *   Message: Full Device Description
 *
 * If there are multiple devices then the result looks like:
 *
 *   Message: Full First Device Description
 *            Full Second Device Description
 *
 * Note that the newlines are placed in a way so that the result can be easily concatenated to the
 * full report. */
static string device_info_list_report(const string &message,
                                      const DeviceInfo &device_info,
                                      const bool show_hardware_raytracing)
{
  string result = "\n" + message + ": ";
  const string pad(message.length() + 2, ' ');

  if (device_info.multi_devices.empty()) {
    result += full_device_info_description(device_info) + "\n";
    if (show_hardware_raytracing) {
      result += pad +
                "  Hardware Ray-Tracing: " + (device_info.use_hardware_raytracing ? "On" : "Off") +
                "\n";
    }
    return result;
  }

  bool is_first = true;
  for (const DeviceInfo &sub_device_info : device_info.multi_devices) {
    if (!is_first) {
      result += pad;
    }

    result += full_device_info_description(sub_device_info) + "\n";
    if (show_hardware_raytracing) {
      result += pad + "  Hardware Ray-Tracing: " +
                (sub_device_info.use_hardware_raytracing ? "On" : "Off") + "\n";
    }

    is_first = false;
  }

  return result;
}

static string path_trace_devices_report(const vector<unique_ptr<PathTraceWork>> &path_trace_works)
{
  DeviceInfo device_info;
  device_info.type = DEVICE_MULTI;

  for (auto &&path_trace_work : path_trace_works) {
    device_info.multi_devices.push_back(path_trace_work->get_device()->info);
  }

  return device_info_list_report("Path tracing on", device_info, true);
}

static string denoiser_device_report(const Denoiser *denoiser)
{
  if (!denoiser) {
    return "";
  }

  if (!denoiser->get_params().use) {
    return "";
  }

  const Device *denoiser_device = denoiser->get_denoiser_device();
  if (!denoiser_device) {
    return "";
  }

  return device_info_list_report("Denoising on", denoiser_device->info, false);
}

string PathTrace::full_report() const
{
  string result = "Full path tracing report:\n";

  result += path_trace_devices_report(path_trace_works_);
  result += denoiser_device_report(denoiser_.get());

  /* Report from the render scheduler, which includes:
   * - Render mode (interactive, offline, headless)
   * - Adaptive sampling and denoiser parameters
   * - Breakdown of timing. */
  result += render_scheduler_.full_report();

  return result;
}

/* BEVEL: BV-B1-4 begin */
void PathTrace::bevel_set_path_pool(const int factor,
                                    const bool reset,
                                    const bool new_frame,
                                    const bool tiled,
                                    const BufferParams &full_frame_params)
{
  const Device *denoiser_device = (factor > 1 && denoiser_) ? denoiser_->get_denoiser_device() :
                                                              nullptr;
  size_t work_index = 0;
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->bevel_set_path_pool_factor(factor);
    if (factor <= 1) {
      continue;
    }
    const Device *device = path_trace_work->get_device();
    BevelPathPoolMemory frame;
    frame.tiled = tiled;
    /* BEVEL: BV-VP-1 begin */
    frame.viewport = !render_scheduler_.is_background();
    /* BEVEL: BV-VP-1 end */
    frame.gpu_denoiser = denoiser_device && denoiser_device->info.type != DEVICE_CPU &&
                         (denoiser_device == device ||
                          bevel_path_pool_same_gpu(denoiser_device->info.id, device->info.id));
    frame.denoiser_resident = frame.gpu_denoiser && denoiser_->bevel_has_denoised();
    /* A denoiser on another device object, or several path-trace devices (big-tile denoise
     * work), copies the render buffer to its own device memory. */
    frame.denoiser_copies_buffer = frame.gpu_denoiser &&
                                   (denoiser_device != device || path_trace_works_.size() > 1);
    frame.denoise_pixels = int64_t(full_frame_params.width) * full_frame_params.height;
    const size_t pass_stride = size_t(std::max(full_frame_params.pass_stride, 0));
    frame.full_frame_buffer_bytes = size_t(frame.denoise_pixels) * pass_stride * sizeof(float);
    /* The work's render buffer for the coming tile is re-allocated in `render_pipeline()`, after
     * the pool: its growth is pending (same slice as `update_allocated_work_buffer_params`). */
    if (work_index < work_balance_infos_.size()) {
      const BufferParams slice_params = slice_buffer_params(big_tile_params_,
                                                            1.0f,
                                                            big_tile_params_.window_height,
                                                            work_balance_infos_,
                                                            int(work_index),
                                                            tile_manager_.get_tile_overscan());
      const size_t next_bytes = size_t(std::max(slice_params.width, 0)) *
                                size_t(std::max(slice_params.height, 0)) *
                                size_t(std::max(slice_params.pass_stride, 0)) * sizeof(float);
      /* Reserve the growth to the frame's largest tile, so smaller tiles neither grow the pool
       * nor make the next frame's first tile shrink it again (re-allocation jitter). */
      const size_t max_tile_bytes = bevel_path_pool_max_tile_buffer_bytes(
          next_bytes,
          int64_t(std::max(big_tile_params_.width, 0)) * std::max(big_tile_params_.height, 0),
          tile_manager_.bevel_max_tile_pixels());
      RenderBuffers *buffers = path_trace_work->get_render_buffers();
      frame.pending_buffer_bytes = bevel_path_pool_pending_buffer_bytes(
          max_tile_bytes, buffers->buffer.memory_size(), buffers->buffer.device_pointer != 0);
    }
    work_index++;
    path_trace_work->bevel_set_path_pool_frame(frame, reset, new_frame);
  }
}

void PathTrace::bevel_release_path_pool()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->bevel_release_path_pool();
  }
}
/* BEVEL: BV-B1-4 end */

/* BEVEL: BV-B9-1 begin */
BevelPipeFreedBytes PathTrace::bevel_free_transient_device_memory()
{
  /* The allowlist (`bevel_pipe_hygiene.h`). Excluded on purpose, and never touched here:
   * - `denoiser_` and everything inside it (OIDN/OptiX device, filters, scratch): re-creating it
   *   every frame was the Phase 0 denoiser tax
   * - `big_tile_denoise_work_` itself (only its buffers are freed below)
   * - `cpu_device_`
   * - Block 3's `bevel_host_device_` / `bevel_full_buffers_` (owned by `BlenderSession`)
   * - any later block's cross-frame memory */
  BevelPipeFreedBytes freed;
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->bevel_free_transient_device_memory(freed);
  }
  if (big_tile_denoise_work_) {
    big_tile_denoise_work_->bevel_free_transient_device_memory(freed);
  }
  /* The next frame's reset re-allocates the render buffers (as after `device_free()`). */
  render_state_.need_reset_params = true;
  render_state_.has_denoised_result = false;
  return freed;
}

void PathTrace::bevel_set_pipe_budget(const bool hygiene_active, const size_t pending_realloc)
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->bevel_set_pipe_budget(hygiene_active, pending_realloc);
  }
}

bool PathTrace::bevel_vram_state(BevelVramState &state)
{
  bool found = false;
  const Device *tightest_device = nullptr;
  for (auto &&path_trace_work : path_trace_works_) {
    size_t total = 0, free = 0, map_host_used = 0, pool_bytes = 0;
    if (!path_trace_work->bevel_vram_info(total, free, map_host_used, pool_bytes, true)) {
      continue;
    }
    /* The tightest device decides. */
    if (found && free >= state.free) {
      continue;
    }
    found = true;
    state.total = total;
    state.free = free;
    state.map_host_used = map_host_used;
    state.pool_bytes = pool_bytes;
    /* `pool_bytes` is the pool allocated right now: the next frame keeps it. */
    state.resident_pool_bytes = pool_bytes;
    /* BEVEL: BV-B5-1 begin */
    state.pool_stock_bytes = path_trace_work->bevel_path_pool_stock_bytes();
    /* BEVEL: BV-B5-1 end */
    /* BEVEL: BV-B9-1: the per-process view too, for other processes' use. */
    {
      size_t process_total = 0, process_free = 0, unused_map = 0, unused_pool = 0;
      state.process_free = path_trace_work->bevel_vram_info(
                               process_total, process_free, unused_map, unused_pool, false) ?
                               process_free :
                               0;
    }
    const RenderBuffers *buffers = path_trace_work->get_render_buffers();
    state.next_buffers_bytes = (buffers && buffers->buffer.device_pointer) ?
                                   0 :
                                   size_t(std::max(big_tile_params_.width, 0)) *
                                       size_t(std::max(big_tile_params_.height, 0)) *
                                       size_t(std::max(big_tile_params_.pass_stride, 0)) *
                                       sizeof(float);
    tightest_device = path_trace_work->get_device();
  }
  state.denoiser_scratch = bevel_denoiser_scratch_state_.bytes;
  /* The scratch of the live denoiser stays allocated between frames (as stock). */
  /* BEVEL: BV-B5-1: once it has denoised, the unmeasured fallback the reserve holds is resident
   * too (crediting 0 counted it twice). */
  state.resident_denoiser_scratch = bevel_pipe_resident_denoiser_scratch(
      bool(denoiser_),
      denoiser_ && denoiser_->bevel_has_denoised(),
      bevel_denoiser_scratch_state_.bytes);
  /* BEVEL: BV-B5-1 / Phase 5B #2A begin */
  /* BEVEL: BV-B9-1: the denoiser's scratch lives on its own GPU only. When denoising is inactive
   * (`denoiser_ == nullptr` or `!denoiser_->get_params().use`), or when the denoiser lives on CPU
   * or a different physical GPU than the tightest work's (the one that decides), reserve and
   * credit cancel (cancelling the phantom 768 MiB fallback on non-denoised renders); a separate
   * Device object on the same GPU keeps the reserve. An unknown denoiser device
   * (kernels not loaded yet) while active keeps the conservative reserve. Shared with the BV-B5-1
   * untiled accounting, so it applies with hygiene off too. */
  const bool denoiser_active = denoiser_ && denoiser_->get_params().use;
  const Device *denoiser_device = denoiser_active ? denoiser_->get_denoiser_device() : nullptr;
  if (found &&
      (!denoiser_active ||
       (denoiser_device && tightest_device &&
        !bevel_pipe_scratch_on_tightest_gpu(
            denoiser_device->info.type == DEVICE_CPU,
            denoiser_device == tightest_device,
            bevel_path_pool_same_gpu(denoiser_device->info.id, tightest_device->info.id)))))
  {
    state.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(
        false, state.resident_denoiser_scratch, bevel_denoiser_scratch_state_.bytes);
  }
  /* BEVEL: BV-B5-1 / Phase 5B #2A end */
  return found;
}

/* BEVEL: BV-B5-1 begin */
size_t PathTrace::bevel_device_buffer_bytes() const
{
  size_t bytes = 0;
  for (auto &&path_trace_work : path_trace_works_) {
    if (path_trace_work->get_device()->info.type == DEVICE_CPU) {
      continue;
    }
    RenderBuffers *buffers = path_trace_work->get_render_buffers();
    if (buffers && buffers->buffer.device_pointer) {
      bytes = std::max(bytes, buffers->buffer.memory_size());
    }
  }
  return bytes;
}

bool PathTrace::bevel_gpu_denoiser_resident() const
{
  if (!denoiser_ || !denoiser_->bevel_has_denoised()) {
    return false;
  }
  const Device *denoiser_device = denoiser_->get_denoiser_device();
  return denoiser_device && denoiser_device->info.type != DEVICE_CPU;
}
/* BEVEL: BV-B5-1 end */

PathTrace::BevelDenoiserScratchProbe::BevelDenoiserScratchProbe(PathTrace &path_trace)
    : path_trace(path_trace)
{
  if (!path_trace.denoiser_) {
    return;
  }
  const Device *denoiser_device = path_trace.denoiser_->get_denoiser_device();
  BevelDenoiserScratchState &state = path_trace.bevel_denoiser_scratch_state_;
  if (!state.should_measure(path_trace.bevel_measure_denoiser_scratch_,
                            denoiser_device && denoiser_device->info.type != DEVICE_CPU))
  {
    return;
  }
  /* The work on the denoiser's GPU; a denoiser on a GPU without a path-trace work keeps the
   * fallback scratch. */
  for (auto &&path_trace_work : path_trace.path_trace_works_) {
    const Device *device = path_trace_work->get_device();
    if (device != denoiser_device &&
        !bevel_path_pool_same_gpu(denoiser_device->info.id, device->info.id))
    {
      continue;
    }
    size_t total = 0, map_host_used = 0, pool_bytes = 0;
    /* Per-process figure for both readings (`free_after` too): the drop measures this process's
     * denoiser, and the device-wide clamp could switch source between the two readings when
     * another process's use changes during the denoise. */
    if (path_trace_work->bevel_vram_info(
            total, free_before, map_host_used, pool_bytes, /*device_wide=*/false))
    {
      work = path_trace_work.get();
    }
    break;
  }
  if (!work) {
    /* No path-trace work on the denoiser's GPU: keep the fallback for this denoiser. */
    state.record(0, 0);
  }
}

PathTrace::BevelDenoiserScratchProbe::~BevelDenoiserScratchProbe()
{
  if (!work) {
    return;
  }
  size_t total = 0, free_after = 0, map_host_used = 0, pool_bytes = 0;
  if (!work->bevel_vram_info(total, free_after, map_host_used, pool_bytes, /*device_wide=*/false))
  {
    free_after = free_before;
  }
  /* 0 (no drop seen) keeps the fallback (`BEVEL_DENOISER_SCRATCH_FALLBACK`). */
  BevelDenoiserScratchState &state = path_trace.bevel_denoiser_scratch_state_;
  state.record(free_before, free_after);
  LOG_INFO << "Bevel VRAM hygiene: denoiser scratch " << (state.bytes >> 20)
           << " MiB (free-VRAM drop across the first denoise)";
}
/* BEVEL: BV-B9-1 end */

void PathTrace::set_guiding_params(const GuidingParams &guiding_params, const bool reset)
{
#if defined(WITH_PATH_GUIDING)
  if (guiding_params_.modified(guiding_params)) {
    guiding_params_ = guiding_params;

#  if !(OPENPGL_VERSION_MAJOR == 0 && OPENPGL_VERSION_MINOR <= 5)
#    define OPENPGL_USE_FIELD_CONFIG
#  endif

    if (guiding_params_.use) {
#  ifdef OPENPGL_USE_FIELD_CONFIG
      openpgl::cpp::FieldConfig field_config;
#  else
      PGLFieldArguments field_args;
#  endif
      switch (guiding_params_.type) {
        default:
        /* Parallax-aware von Mises-Fisher mixture models. */
        case GUIDING_TYPE_PARALLAX_AWARE_VMM: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_PARALLAX_AWARE_VMM,
              guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_PARALLAX_AWARE_VMM);
#  endif
          break;
        }
        /* Directional quad-trees. */
        case GUIDING_TYPE_DIRECTIONAL_QUAD_TREE: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_QUADTREE,
              guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_QUADTREE);
#  endif
          break;
        }
        /* von Mises-Fisher mixture models. */
        case GUIDING_TYPE_VMM: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
                            PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_VMM,
                            guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_VMM);
#  endif
          break;
        }
      }
#  ifdef OPENPGL_USE_FIELD_CONFIG
      field_config.SetSpatialStructureArgMaxDepth(16);
#  else
      field_args.deterministic = guiding_params.deterministic;
      reinterpret_cast<PGLKDTreeArguments *>(field_args.spatialSturctureArguments)->maxDepth = 16;
#  endif
      openpgl::cpp::Device *guiding_device = static_cast<openpgl::cpp::Device *>(
          device_->get_guiding_device());
      if (guiding_device) {
        guiding_sample_data_storage_ = make_unique<openpgl::cpp::SampleStorage>();
#  ifdef OPENPGL_USE_FIELD_CONFIG
        guiding_field_ = make_unique<openpgl::cpp::Field>(guiding_device, field_config);
#  else
        guiding_field_ = make_unique<openpgl::cpp::Field>(guiding_device, field_args);
#  endif
      }
      else {
        guiding_sample_data_storage_ = nullptr;
        guiding_field_ = nullptr;
      }
    }
    else {
      guiding_sample_data_storage_ = nullptr;
      guiding_field_ = nullptr;
    }
  }
  else if (reset) {
    if (guiding_field_) {
      guiding_field_->Reset();
    }
  }
#else
  (void)guiding_params;
  (void)reset;
#endif
}

void PathTrace::guiding_prepare_structures()
{
#if defined(WITH_PATH_GUIDING)
  const bool train = (guiding_params_.training_samples == 0) ||
                     (guiding_field_->GetIteration() < guiding_params_.training_samples);

  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->guiding_init_kernel_globals(
        guiding_field_.get(), guiding_sample_data_storage_.get(), train);
  }

  if (train) {
    /* For training the guiding distribution we need to force the number of samples
     * per update to be limited, for reproducible results and reasonable training size.
     *
     * Idea: we could stochastically discard samples with a probability of 1/num_samples_per_update
     * we can then update only after the num_samples_per_update iterations are rendered. */
    render_scheduler_.set_limit_samples_per_update(4);
  }
  else {
    render_scheduler_.set_limit_samples_per_update(0);
  }
#endif
}

void PathTrace::guiding_update_structures()
{
#if defined(WITH_PATH_GUIDING)
  LOG_DEBUG << "Update path guiding structures";

  LOG_TRACE << "Number of surface samples: " << guiding_sample_data_storage_->GetSizeSurface();
  LOG_TRACE << "Number of volume samples: " << guiding_sample_data_storage_->GetSizeVolume();

  const size_t num_valid_samples = guiding_sample_data_storage_->GetSizeSurface() +
                                   guiding_sample_data_storage_->GetSizeVolume();

  /* we wait until we have at least 1024 samples */
  if (num_valid_samples >= 1024) {
    guiding_field_->Update(*guiding_sample_data_storage_);
    guiding_update_count++;

    LOG_TRACE << "Path guiding field valid: " << guiding_field_->Validate();

    guiding_sample_data_storage_->Clear();
  }
#endif
}

CCL_NAMESPACE_END
