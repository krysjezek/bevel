/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cstdlib>
#include <cstring>

#include "device/cpu/device.h"
#include "device/device.h"
/* BEVEL: BV-PASS-FAST begin */
#include "integrator/denoiser.h"
/* BEVEL: BV-PASS-FAST end */
#include "integrator/path_trace.h"
/* BEVEL: BV-B9-1 begin */
#include "integrator/bevel_pipe_hygiene.h"
/* BEVEL: BV-B9-1 end */
/* BEVEL: BV-B10-1 begin */
#include "scene/bevel_cutout.h"
/* BEVEL: BV-B10-1 end */
/* BEVEL: BV-B5-1 begin */
#include "scene/bake.h"
/* BEVEL: BV-B5-1 end */
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "session/buffers.h"
#include "session/display_driver.h"
#include "session/output_driver.h"
#include "session/session.h"

#include "util/log.h"
#include "util/math.h"
/* BEVEL: BV-SMART-UPSCALE begin */
#include "util/system.h"
/* BEVEL: BV-SMART-UPSCALE end */
#include "util/task.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

Session::Session(const SessionParams &params_, const SceneParams &scene_params)
    : params(params_),
      eviction_manager_(params_.background),
      render_scheduler_(tile_manager_, params)
{
  TaskScheduler::init(params.threads);

  delayed_reset_.do_reset = false;

  pause_ = false;
  new_work_added_ = false;

  device = Device::create(params.device, stats, profiler, params_.headless);

  if (device->have_error()) {
    progress.set_error(device->error_message());
  }

  scene = make_unique<Scene>(scene_params, device.get());

  if (params.device == params.denoise_device) {
    /* Reuse render device. */
  }
  else {
    denoise_device_ = Device::create(params.denoise_device, stats, profiler, params_.headless);

    if (denoise_device_->have_error()) {
      progress.set_error(denoise_device_->error_message());
    }
  }

  /* Configure path tracer. */
  path_trace_ = make_unique<PathTrace>(device.get(),
                                       denoise_device(),
                                       scene->film,
                                       &scene->dscene,
                                       render_scheduler_,
                                       tile_manager_);
  path_trace_->set_progress(&progress);
  path_trace_->progress_update_cb = [&]() { update_status_time(); };

  tile_manager_.full_buffer_written_cb = [&](string_view filename) {
    if (!full_buffer_written_cb) {
      return;
    }
    full_buffer_written_cb(filename);
  };

  /* Create session thread. */
  session_thread_ = make_unique<thread>([this] { thread_run(); });
}

Session::~Session()
{
  /* Cancel any ongoing render operation. */
  cancel();

  /* Signal session thread to end. */
  {
    const thread_scoped_lock session_thread_lock(session_thread_mutex_);
    session_thread_state_ = SESSION_THREAD_END;
  }
  session_thread_cond_.notify_all();

  /* Destroy session thread. */
  session_thread_->join();
  session_thread_.reset();

  /* Destroy path tracer, before the device. This is needed because destruction might need to
   * access device for device memory free.
   * TODO(sergey): Convert device to be unique_ptr, and rely on C++ to destruct objects in the
   * pre-defined order. */
  path_trace_.reset();

  /* Destroy scene and device. */
  scene.reset();
  denoise_device_.reset();
  device.reset();

  /* Stop task scheduler. */
  TaskScheduler::exit();
}

void Session::start()
{
  {
    /* Signal session thread to start rendering. */
    const thread_scoped_lock session_thread_lock(session_thread_mutex_);
    if (session_thread_state_ == SESSION_THREAD_RENDER) {
      /* Already rendering, nothing to do. */
      return;
    }
    session_thread_state_ = SESSION_THREAD_RENDER;
  }

  session_thread_cond_.notify_all();
}

void Session::cancel(bool quick)
{
  /* Cancel any long running device operations (e.g. shader compilations). */
  device->cancel();

  /* Check if session thread is rendering. */
  const bool rendering = is_session_thread_rendering();

  if (rendering) {
    /* Cancel path trace operations. */
    if (quick && path_trace_) {
      path_trace_->cancel();
    }

    /* Cancel other operations. */
    progress.set_cancel("Exiting");

    /* Signal unpause in case the render was paused. */
    {
      const thread_scoped_lock pause_lock(pause_mutex_);
      pause_ = false;
    }
    pause_cond_.notify_all();

    /* Wait for render thread to be cancelled or finished. */
    wait();
  }
}

bool Session::ready_to_reset()
{
  return path_trace_->ready_to_reset();
}

void Session::run_main_render_loop()
{
  path_trace_->zero_display();

  while (true) {
    RenderWork render_work = run_update_for_next_iteration();

    const bool did_cancel = progress.get_cancel();

    if (!render_work) {
      if (LOG_IS_ON(LOG_LEVEL_INFO)) {
        if (did_cancel) {
          LOG_INFO << "Rendering was canceled.";
        }
        else {
          double total_time;
          double render_time;
          progress.get_time(total_time, render_time);
          LOG_INFO << "Rendering in main loop is done in " << render_time << " seconds.";
          LOG_INFO << path_trace_->full_report();
        }
      }

      if (params.background) {
        /* if no work left and in background mode, we can stop immediately. */
        progress.set_status("Finished");
        break;
      }
    }

    if (did_cancel) {
      render_scheduler_.render_work_reschedule_on_cancel(render_work);
      if (!render_work) {
        break;
      }
    }
    else if (run_wait_for_work(render_work)) {
      continue;
    }

    /* Stop rendering if error happened during scene update or other step of preparing scene
     * for render. */
    if (device->have_error()) {
      progress.set_error(device->error_message());
      break;
    }

    {
      /* buffers mutex is locked entirely while rendering each
       * sample, and released/reacquired on each iteration to allow
       * reset and draw in between */
      const thread_scoped_lock buffers_lock(buffers_mutex_);

      /* update status and timing */
      update_status_time();

      /* render */
      path_trace_->render(render_work);

      /* update status and timing */
      update_status_time();

      /* Stop rendering if error happened during path tracing. */
      if (device->have_error()) {
        progress.set_error(device->error_message());
        break;
      }
    }

    progress.set_update();

    if (did_cancel) {
      break;
    }
  }
}

void Session::thread_run()
{
  while (true) {
    {
      thread_scoped_lock session_thread_lock(session_thread_mutex_);

      if (session_thread_state_ == SESSION_THREAD_WAIT) {
        /* Continue waiting for any signal from the main thread. */
        session_thread_cond_.wait(session_thread_lock);
        continue;
      }
      if (session_thread_state_ == SESSION_THREAD_END) {
        /* End thread immediately. */
        break;
      }
    }

    /* Execute a render. */
    thread_render();

    /* Go back from rendering to waiting. */
    {
      const thread_scoped_lock session_thread_lock(session_thread_mutex_);
      if (session_thread_state_ == SESSION_THREAD_RENDER) {
        session_thread_state_ = SESSION_THREAD_WAIT;
      }
    }
    session_thread_cond_.notify_all();
  }

  /* Flush any remaining operations and destroy display driver here. This ensure
   * graphics API resources are created and destroyed all in the session thread,
   * which can avoid problems contexts and multiple threads. */
  path_trace_->flush_display();
  path_trace_->set_display_driver(nullptr);
}

void Session::thread_render()
{
  if (params.use_profiling && (params.device.type == DEVICE_CPU)) {
    profiler.start();
  }

  /* session thread loop */
  progress.set_status("Waiting for render to start");

  /* run */
  if (!progress.get_cancel()) {
    /* reset number of rendered samples */
    progress.reset_sample();

    run_main_render_loop();
  }

  profiler.stop();

  /* progress update */
  if (progress.get_cancel()) {
    progress.set_status(progress.get_cancel_message());
  }
  else {
    progress.set_update();
  }
}

bool Session::is_session_thread_rendering()
{
  const thread_scoped_lock session_thread_lock(session_thread_mutex_);
  return (session_thread_state_ == SESSION_THREAD_RENDER);
}

RenderWork Session::run_update_for_next_iteration()
{
  RenderWork render_work;

  thread_scoped_lock scene_lock(scene->mutex);

  /* BEVEL: BV-DN05 begin */
  const uint64_t cam_updates_before = scene->bevel_get_camera_only_updates();
  /* BEVEL: BV-DN05 end */

  /* Perform delayed reset if requested. */
  const bool reset_buffers = delayed_reset_buffer_params();

  /* Update scene */
  const bool reset_scene = update_scene(delayed_reset_.do_reset);

  /* Update buffers for new parameters. After scene update which influences the passes used. */
  bool have_tiles = true;
  bool switched_to_new_tile = false;

  if (reset_buffers) {
    /* BEVEL: BV-B5-1 begin */
    bevel_tiles_after_scene_update();
    /* BEVEL: BV-B5-1 end */
    update_buffers_for_params();

    /* After reset make sure the tile manager is at the first big tile. */
    have_tiles = tile_manager_.next();
    switched_to_new_tile = true;

    eviction_manager_.reset();
  }
  /* BEVEL: BV-B5-1 begin */
  /* Without a buffer reset the kernel's pass layout must still be the one the buffers were
   * allocated with; a mismatch scrambles the frame. Balanced tiles only (off in Stock mode). */
  else if (params.bevel_balanced_tiles &&
           scene->dscene.data.film.pass_stride != buffer_params_.pass_stride)
  {
    LOG_ERROR << "Bevel tiles: film pass stride " << scene->dscene.data.film.pass_stride
              << " differs from the render buffers' " << buffer_params_.pass_stride
              << " without a buffer reset";
  }
  /* BEVEL: BV-B5-1 end */

  /* Update denoiser settings. */
  {
    DenoiseParams denoise_params = scene->integrator->get_denoise_params();
    /* BEVEL: BV-SMART-UPSCALE begin */
    if (scene->has_shadow_catcher() && denoise_params.upscale_factor > 1.0f) {
      LOG_INFO << "Bevel Smart Upscale: bypassed because scene has a shadow catcher.";
      denoise_params.upscale_factor = 1.0f;
    }
    /* BEVEL: BV-SMART-UPSCALE end */
    /* BEVEL: BV-PASS-FAST begin */
    const char *disable_oidn_cache = getenv("BEVEL_DISABLE_OIDN_CACHE");
    const bool oidn_cache_env_disabled = (disable_oidn_cache != nullptr &&
                                          disable_oidn_cache[0] != '\0' &&
                                          strcmp(disable_oidn_cache, "0") != 0);
    denoise_params.bevel_oidn_persistent_cache =
        scene->integrator->get_bevel_enabled() && !oidn_cache_env_disabled;
    /* BEVEL: BV-PASS-FAST end */
    path_trace_->set_denoiser_params(denoise_params);
  }

  /* Update adaptive sampling. */
  {
    const AdaptiveSampling adaptive_sampling = scene->integrator->get_adaptive_sampling();
    path_trace_->set_adaptive_sampling(adaptive_sampling);
  }

  /* Update path guiding. */
  {
    const GuidingParams guiding_params = scene->integrator->get_guiding_params(device.get());
    const bool guiding_reset = (guiding_params.use) ? reset_scene : false;
    path_trace_->set_guiding_params(guiding_params, guiding_reset);
  }

  render_scheduler_.set_sample_params(params.samples,
                                      params.use_sample_subset,
                                      params.sample_subset_offset,
                                      params.sample_subset_length);
  render_scheduler_.set_time_limit(params.time_limit);
  /* BEVEL: BV-P1-2 begin */
  const bool bevel_enabled = scene->integrator->get_bevel_enabled();
  device->foreach_device([bevel_enabled](Device *sub_device) {
    sub_device->set_bevel_async_launch_params(bevel_enabled);
    /* BEVEL: Phase 3A begin */
    sub_device->set_bevel_shader_specialization(bevel_enabled);
    /* BEVEL: Phase 3A end */
    /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
    sub_device->set_bevel_async_bvh(bevel_enabled);
    /* BEVEL: BV-OPTIX-ASYNC-BVH end */
  });
  /* BEVEL: BV-P1-2 end */
  /* BEVEL: BV-P1-3 begin */
  render_scheduler_.set_bevel_sample0_batch(
      bevel_enabled && !scene->dscene.data.integrator.use_volumes &&
      !scene->dscene.data.integrator.use_guiding && !scene->integrator->get_use_guiding());
  if (bevel_enabled) {
    /* Ensure Cryptomatte postprocess is scheduled even when `bevel_sample0_batch_` completes all
     * samples on iteration 0 (before `PathTrace::render_pipeline()` updates the flag). */
    render_scheduler_.set_need_schedule_cryptomatte(
        scene->dscene.data.film.cryptomatte_passes != 0);
  }
  /* BEVEL: BV-P1-3 end */
  /* BEVEL: BV-VP-1 begin */
  render_scheduler_.set_bevel_mode(bevel_enabled);
  /* BEVEL: BV-VP-1 end */
  /* BEVEL: Phase 4A begin */
  path_trace_->set_bevel_upscale2x_sharpen(
      bevel_enabled && scene->integrator->get_bevel_optix_upscale2x_sharpen());
  /* BEVEL: Phase 4A end */
  /* BEVEL: BV-MG01 begin */
  path_trace_->set_bevel_multi_work_steal(
      bevel_enabled && scene->integrator->get_bevel_multi_work_steal());
  /* BEVEL: BV-MG01 end */
  /* BEVEL: BV-DN05 begin */
  const bool cam_only_reset =
      reset_buffers && (scene->bevel_get_camera_only_updates() > cam_updates_before);
  if (!reset_buffers && reset_scene) {
    path_trace_->bevel_notify_metalfx_reset();
  }
  /* BEVEL: BV-DN05 end */

  while (have_tiles) {
    render_work = render_scheduler_.get_render_work();
    if (render_work) {
      break;
    }

    progress.add_finished_tile(false);

    have_tiles = tile_manager_.next();
    if (have_tiles) {
      render_scheduler_.reset_for_next_tile();
      switched_to_new_tile = true;
    }
  }

  /* Evict unused image tiles periodically. */
  bool evicted_tiles = false;
  if (eviction_manager_.need_eviction(!render_work, switched_to_new_tile)) {
    scene->image_manager->evict_unused(device.get(), scene.get());
    evicted_tiles = true;
  }
  /* BEVEL: Phase 3C Mid-Render VRAM Pressure Eviction begin */
  if (!evicted_tiles && render_work && !reset_buffers && bevel_enabled && device &&
      !device->have_error() && bevel_pipe_is_discrete_vram(device->info) &&
      scene->image_manager->bevel_is_packed_streaming_active())
  {
    BevelVramState vram;
    if (bevel_vram_state(vram)) {
      const size_t available = bevel_pipe_available(vram);
      const size_t reserve = bevel_pipe_frame_reserve(vram);
      if (available < reserve) {
        LOG_DEBUG << "Bevel Packed Mip Streaming: VRAM headroom below safety reserve ("
                  << (available >> 20) << " MiB available < " << (reserve >> 20)
                  << " MiB reserve); evicting cold image tiles.";
        scene->image_manager->evict_unused(device.get(), scene.get());
      }
    }
  }
  /* BEVEL: Phase 3C Mid-Render VRAM Pressure Eviction end */

  if (render_work) {
    const scoped_timer update_timer;

    if (switched_to_new_tile) {
      BufferParams tile_params = buffer_params_;

      const Tile &tile = tile_manager_.get_current_tile();

      tile_params.width = tile.width;
      tile_params.height = tile.height;

      tile_params.window_x = tile.window_x;
      tile_params.window_y = tile.window_y;
      tile_params.window_width = tile.window_width;
      tile_params.window_height = tile.window_height;

      tile_params.full_x = tile.x + buffer_params_.full_x;
      tile_params.full_y = tile.y + buffer_params_.full_y;
      tile_params.full_width = buffer_params_.full_width;
      tile_params.full_height = buffer_params_.full_height;

      tile_params.update_offset_stride();

      path_trace_->reset(buffer_params_, tile_params, reset_buffers, cam_only_reset);
    }

    /* Update camera if dimensions changed for progressive render. the camera
     * knows nothing about progressive or cropped rendering, it just gets the
     * image dimensions passed in. */
    const float resolution = render_work.resolution_divider;
    const int width = max(1, int(buffer_params_.full_width / resolution));
    const int height = max(1, int(buffer_params_.full_height / resolution));

    scene->update_camera_resolution(progress, width, height);

    /* BEVEL: BV-B1-4 begin */
    /* GPU path-state pool size, re-checked at every reset (frame or tile). Sync only sets a
     * factor above 1 for final renders in Bevel mode; everything else keeps 1, which leaves the
     * stock pool untouched. */
    path_trace_->bevel_set_path_pool(scene->integrator->get_bevel_enabled() ?
                                         scene->integrator->get_bevel_path_pool_factor() :
                                         1,
                                     switched_to_new_tile,
                                     reset_buffers,
                                     tile_manager_.has_multiple_tiles(),
                                     buffer_params_);
    /* BEVEL: BV-B1-4 end */
    /* BEVEL: BV-B9-1 begin */
    /* Pool sizes from free minus `pending_realloc` while VRAM hygiene is active. */
    path_trace_->bevel_set_pipe_budget(bevel_pipe_hygiene_on_, bevel_pipe_pending_realloc_.load());
    /* BEVEL: BV-B9-1 end */

    /* Unlock scene mutex before loading denoiser kernels, since that may attempt to activate
     * graphics interop, which can deadlock when the scene mutex is still being held. */
    scene_lock.unlock();

    path_trace_->load_kernels();
    path_trace_->alloc_work_memory();
    /* BEVEL: BV-B9-1 begin */
    /* Cleared here, right after `alloc_work_memory()` re-allocated the path states and scratch
     * and before the render pipeline re-allocates the render buffers: the only consumer, the
     * pool sizing in `alloc_work_memory()`, has run. */
    bevel_pipe_pending_realloc_.store(0);
    /* BEVEL: BV-B9-1 end */

    /* Wait for device to be ready (e.g. finish any background compilations). */
    string device_status;
    while (!device->is_ready(device_status)) {
      progress.set_status(device_status);
      if (progress.get_cancel()) {
        break;
      }
      device_status.clear();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    /* BEVEL: Phase 5.1 begin */
    if (!device_status.empty() && !progress.get_cancel()) {
      progress.set_status(device_status);
    }
    /* BEVEL: Phase 5.1 end */

    progress.add_skip_time(update_timer, params.background);
  }

  return render_work;
}

bool Session::run_wait_for_work(const RenderWork &render_work)
{
  /* In an offline rendering there is no pause, and no tiles will mean the job is fully done. */
  if (params.background) {
    return false;
  }

  thread_scoped_lock pause_lock(pause_mutex_);

  if (!pause_ && render_work) {
    /* Rendering is not paused and there is work to be done. No need to wait for anything. */
    return false;
  }

  const bool no_work = !render_work;
  update_status_time(pause_, no_work);

  /* Only leave the loop when rendering is not paused. But even if the current render is
   * un-paused but there is nothing to render keep waiting until new work is added. */
  while (!progress.get_cancel()) {
    const scoped_timer pause_timer;

    if (!pause_ && (render_work || new_work_added_ || delayed_reset_.do_reset)) {
      break;
    }

    const std::chrono::milliseconds wait_time = eviction_manager_.wait_time(!render_work);
    if (wait_time == std::chrono::milliseconds::zero()) {
      /* Break out of the loop for cache eviction. */
      break;
    }

    /* Wait for either pause state changed, extra samples added to render, or idle
     * timer before performing eviction. */
    if (wait_time == std::chrono::milliseconds::max()) {
      pause_cond_.wait(pause_lock);
    }
    else {
      pause_cond_.wait_for(pause_lock, wait_time);
    }

    if (pause_) {
      progress.add_skip_time(pause_timer, params.background);
    }

    update_status_time(pause_, no_work);
    progress.set_update();
  }

  new_work_added_ = false;

  return no_work;
}

void Session::draw()
{
  path_trace_->draw();
}

/* BEVEL: BV-OPTIX-UPSCALE2X begin */
static bool bevel_device_supports_optix_denoiser(const Device *dev)
{
  if (dev == nullptr) {
    return false;
  }
  if (Denoiser::is_device_supported(DENOISER_OPTIX, dev->info)) {
    return true;
  }
  for (const DeviceInfo &sub_info : dev->info.multi_devices) {
    if (Denoiser::is_device_supported(DENOISER_OPTIX, sub_info)) {
      return true;
    }
  }
  return false;
}

/* BEVEL: BV-SMART-UPSCALE begin */
static bool bevel_cpu_oidn_supported()
{
#ifdef WITH_OPENIMAGEDENOISE
#  if defined(__APPLE__)
  return true;
#  elif defined(__aarch64__) || defined(_M_ARM64)
  return true;
#  else
  return system_cpu_support_sse42();
#  endif
#else
  return false;
#endif
}

static bool bevel_device_supports_oidn_gpu(const Device *dev)
{
  if (dev == nullptr) {
    return false;
  }
  if (Denoiser::is_device_supported(DENOISER_OPENIMAGEDENOISE, dev->info)) {
    return true;
  }
  for (const DeviceInfo &sub_info : dev->info.multi_devices) {
    if (Denoiser::is_device_supported(DENOISER_OPENIMAGEDENOISE, sub_info)) {
      return true;
    }
  }
  return false;
}

static bool bevel_session_uses_smart_upscale(const SessionParams &params,
                                             Scene *scene,
                                             const BufferParams &buffer_params,
                                             const Device *denoise_dev)
{
  if (!params.background || !scene || !scene->integrator ||
      !scene->integrator->get_bevel_enabled())
  {
    return false;
  }
  if (scene->bake_manager && scene->bake_manager->get_baking()) {
    return false;
  }
  if (scene->has_shadow_catcher()) {
    if (scene->integrator->get_use_denoise() &&
        scene->integrator->get_denoiser_upscale_factor() > 1.0f)
    {
      LOG_INFO << "Bevel Smart Upscale: bypassed because scene has a shadow catcher.";
    }
    return false;
  }
  const DenoiseParams denoise_params = scene->integrator->get_denoise_params();
  if (!denoise_params.use) {
    return false;
  }
  if (denoise_params.type == DENOISER_OPTIX) {
    if (denoise_params.upscale_factor != 2.0f) {
      return false;
    }
    if (!bevel_device_supports_optix_denoiser(denoise_dev)) {
      return false;
    }
    return bevel_optix_upscale2x_dims_valid(buffer_params);
  }
  if (denoise_params.type == DENOISER_OPENIMAGEDENOISE) {
    if (denoise_params.upscale_factor <= 1.0f || denoise_params.upscale_factor > 2.0f) {
      return false;
    }
    if (!bevel_cpu_oidn_supported() &&
        !(denoise_params.use_gpu && bevel_device_supports_oidn_gpu(denoise_dev)))
    {
      return false;
    }
    return bevel_smart_upscale_dims_valid(buffer_params, denoise_params.upscale_factor);
  }
  return false;
}
/* BEVEL: BV-SMART-UPSCALE end */
/* BEVEL: BV-OPTIX-UPSCALE2X end */

int2 Session::get_effective_tile_size() const
{
  /* BEVEL: BV-SMART-UPSCALE begin */
  /* Force single-tile (untiled) when F12 Smart Upscale (OIDN or OptiX 2x) is active so 4K frames
   * do not split into tiles and bypass upscaling. */
  const Device *denoise_dev = denoise_device_ ? denoise_device_.get() : device.get();
  if (bevel_session_uses_smart_upscale(params, scene.get(), buffer_params_, denoise_dev)) {
    return make_int2(buffer_params_.width, buffer_params_.height);
  }
  /* BEVEL: BV-SMART-UPSCALE end */

  /* BEVEL: BV-B5-1 begin */
  if (params.bevel_balanced_tiles) {
    return bevel_effective_tile_size(bevel_tile_inputs());
  }
  /* BEVEL: BV-B5-1 end */

  const int image_width = buffer_params_.width;
  const int image_height = buffer_params_.height;

  if (!params.use_auto_tile) {
    return make_int2(image_width, image_height);
  }

  const int64_t image_area = static_cast<int64_t>(image_width) * image_height;

  /* TODO(sergey): Take available memory into account, and if there is enough memory do not
   * tile and prefer optimal performance. */

  const int tile_size = tile_manager_.compute_render_tile_size(params.tile_size);
  const int64_t actual_tile_area = static_cast<int64_t>(tile_size) * tile_size;

  if (actual_tile_area >= image_area && image_width <= TileManager::MAX_TILE_SIZE &&
      image_height <= TileManager::MAX_TILE_SIZE)
  {
    return make_int2(image_width, image_height);
  }

  return make_int2(tile_size, tile_size);
}

/* BEVEL: BV-B5-1 begin */
BevelTileInputs Session::bevel_tile_inputs() const
{
  BevelTileInputs in;
  in.width = buffer_params_.width;
  in.height = buffer_params_.height;
  in.tile_size = params.tile_size;
  in.use_auto_tile = params.use_auto_tile;
  in.balanced = params.bevel_balanced_tiles;
  in.untile_at_default = params.bevel_untile_at_default;
  /* Bakes keep stock tiles (not covered by the BV-B5-1 measurements). */
  in.baking = scene->bake_manager->get_baking();
  return in;
}

bool Session::bevel_untiled_budget(BevelUntiledBudget &budget)
{
  if (!device || device->have_error() || !bevel_pipe_is_discrete_vram(device->info)) {
    return false;
  }
  BevelVramState state;
  if (!bevel_vram_state(state)) {
    return false;
  }
  /* Single free-memory input for the tile decision. With VRAM hygiene
   * active, free minus `pending_realloc`, which holds only the wavefront / sort scratch of a
   * frame-end transient free (`BevelPipeFreedBytes::pending_realloc_bytes`):
   * - Render buffers: after the frame-end free `current_buffer_bytes` below is 0, so
   *   `bevel_untiled_need_bytes` already counts the whole full-frame buffer.
   * - Path pool: the hygiene free (`PathTraceWorkGPU::bevel_free_transient_device_memory`)
   *   releases the whole pool, its enlarged part included, so that part is not resident. The
   *   untiled reserve already holds the stock pool (`pool_stock_bytes`), and the enlarged part
   *   must not be charged against untiled (the pool yields first).
   * Host reclaim ran before this decision (end of `update_scene`) within the same reserve, so the
   * free memory it used is gone here: textures back in VRAM rank above an untiled frame. */
  budget.vram = state;
  budget.vram.free = bevel_pipe_budget_free_bytes(bevel_pipe_hygiene_on_, state);

  /* The full frame with the final passes (the scene update has run). */
  BufferParams full_params = buffer_params_;
  full_params.update_passes(scene->passes);
  budget.full_frame_bytes = size_t(max(full_params.width, 0)) *
                            size_t(max(full_params.height, 0)) *
                            size_t(max(full_params.pass_stride, 0)) * sizeof(float);
  budget.current_buffer_bytes = path_trace_->bevel_device_buffer_bytes();

  const DenoiseParams denoise_params = scene->integrator->get_denoise_params();
  const Device *denoiser_device = denoise_device();
  budget.gpu_denoiser = denoise_params.use && denoise_params.type != DENOISER_NONE &&
                        !(denoise_params.type == DENOISER_OPENIMAGEDENOISE &&
                          !denoise_params.use_gpu) &&
                        denoiser_device && denoiser_device->info.type != DEVICE_CPU;
  budget.denoiser_resident = budget.gpu_denoiser && path_trace_->bevel_gpu_denoiser_resident();
  return true;
}

void Session::bevel_tiles_after_scene_update()
{
  if (!params.bevel_balanced_tiles) {
    return;
  }
  /* BEVEL: BV-SMART-UPSCALE begin */
  /* Keep F12 Smart Upscale (OIDN or OptiX 2x) renders single-tile (never re-split into balanced
   * tiles). */
  if (bevel_session_uses_smart_upscale(params, scene.get(), buffer_params_, denoise_device())) {
    return;
  }
  /* BEVEL: BV-SMART-UPSCALE end */
  /* The SAMPLE_COUNT pass follows the tiling scheduled at the delayed reset (balanced, several
   * tiles, `update_scene` sets `Film::use_sample_count` from it), and the buffers are allocated
   * with it. `update_scene` runs again before every render iteration, not once per reset, and
   * would drop the pass for a single tile, so an untiled frame keeps it through
   * `bevel_tiles_keep_sample_count_` until the next buffer reset: 4 bytes per pixel (32 MiB at
   * 4K), counted in `full_frame_bytes` because the passes are final here, and the image is the
   * same. Deciding before `update_scene` is not possible: on a fresh session the scene is not on
   * the device yet, so free VRAM would be overstated. Scheduling untiled optimistically instead
   * would drop the pass from a frame that then has to tile.
   * The first frame of a session also counts a full-frame denoise buffer while the GPU denoiser
   * has not run (`bevel_untiled_need_bytes`), which can keep that frame tiled; left as is. */
  BevelTileInputs in = bevel_tile_inputs();
  /* What the delayed reset scheduled (`get_effective_tile_size`, no memory facts). */
  const BevelTileDecision scheduled = bevel_tile_decision(in);
  if (bevel_untile_candidate(in)) {
    in.have_memory_info = bevel_untiled_budget(in.budget);
  }
  const BevelTileDecision decision = bevel_tile_decision(in);
  if (decision.size.x != scheduled.size.x || decision.size.y != scheduled.size.y) {
    const thread_scoped_lock buffers_lock(buffers_mutex_);
    tile_manager_.reset_scheduling(buffer_params_, decision.size);
    /* The buffers are laid out with the passes `update_scene` just built from the scheduled
     * (several tiles) tiling, SAMPLE_COUNT included. `update_scene` runs again before every
     * render iteration and would drop the pass for the now single tile, changing the kernel's
     * pass offsets and stride under buffers that keep the old layout (scrambled frame). Keep the
     * pass until the next buffer reset. */
    bevel_tiles_keep_sample_count_ = scene->film->get_use_sample_count();
  }
  LOG_INFO << "Bevel tiles: " << decision.size.x << "x" << decision.size.y << " ("
           << bevel_tile_kind_name(decision.kind) << ") for " << in.width << "x" << in.height
           << ", tile size " << in.tile_size;
  if (in.have_memory_info) {
    const BevelUntiledBudget &b = in.budget;
    LOG_INFO << "Bevel tiles: untiled " << (bevel_untiled_fits(b) ? "fits" : "does not fit")
             << ": need " << (bevel_untiled_need_bytes(b) >> 20) << " MiB (full frame "
             << (b.full_frame_bytes >> 20) << " MiB, current buffers "
             << (b.current_buffer_bytes >> 20) << " MiB"
             << (b.gpu_denoiser ?
                     (b.denoiser_resident ? ", GPU denoiser resident" : ", GPU denoiser") :
                     "")
             << "), headroom " << (bevel_untiled_headroom_bytes(b) >> 20) << " MiB ("
             << (b.vram.free >> 20) << " MiB free, " << (bevel_pipe_available(b.vram) >> 20)
             << " MiB available, reserve " << (bevel_untiled_reserve_bytes(b) >> 20)
             << " MiB, pool " << (b.vram.pool_bytes >> 20) << " MiB (stock "
             << (b.vram.pool_stock_bytes >> 20) << " MiB reserved), denoiser scratch "
             << (b.vram.denoiser_scratch >> 20) << " MiB ("
             << (b.vram.resident_denoiser_scratch >> 20) << " MiB resident), host-mapped "
             << (b.vram.map_host_used >> 20) << " MiB, total " << (b.vram.total >> 20) << " MiB)";
  }
}
/* BEVEL: BV-B5-1 end */

bool Session::delayed_reset_buffer_params()
{
  /* Reset buffer parameters, delayed from when we got the reset call so we can complete
   * rendering the sample. Otherwise e.g. viewport navigation might reset without ever
   * finishing anything. */
  const thread_scoped_lock reset_lock(delayed_reset_.mutex);
  if (!delayed_reset_.do_reset) {
    return false;
  }

  const thread_scoped_lock buffers_lock(buffers_mutex_);
  delayed_reset_.do_reset = false;

  params = delayed_reset_.session_params;
  buffer_params_ = delayed_reset_.buffer_params;

  /* Store parameters used for buffers access outside of scene graph. */
  buffer_params_.samples = min(params.samples, Integrator::MAX_SAMPLES);
  buffer_params_.exposure = scene->film->get_exposure();
  buffer_params_.use_approximate_shadow_catcher =
      scene->film->get_use_approximate_shadow_catcher();
  buffer_params_.use_transparent_background = scene->background->get_transparent();

  /* Tile and work scheduling. */
  tile_manager_.reset_scheduling(buffer_params_, get_effective_tile_size());
  /* BEVEL: BV-B5-1 begin */
  bevel_tiles_keep_sample_count_ = false;
  /* BEVEL: BV-B5-1 end */

  return true;
}

void Session::update_buffers_for_params()
{
  render_scheduler_.set_sample_params(params.samples,
                                      params.use_sample_subset,
                                      params.sample_subset_offset,
                                      params.sample_subset_length);
  /* BEVEL: BV-VP-1 begin */
  render_scheduler_.set_bevel_mode(scene->integrator->get_bevel_enabled());
  /* BEVEL: BV-VP-1 end */
  /* BEVEL: BV-MG01 begin */
  path_trace_->set_bevel_multi_work_steal(
      scene->integrator->get_bevel_enabled() && scene->integrator->get_bevel_multi_work_steal());
  /* BEVEL: BV-MG01 end */
  render_scheduler_.reset(buffer_params_);

  /* Update for new state of scene and passes. */
  buffer_params_.update_passes(scene->passes);
  tile_manager_.update(buffer_params_, scene.get());

  /* Update temp directory on reset.
   * This potentially allows to finish the existing rendering with a previously configure
   * temporary
   * directory in the host software and switch to a new temp directory when new render starts. */
  tile_manager_.set_temp_dir(params.temp_dir);

  /* Progress. */
  progress.reset_sample();
  progress.set_total_pixel_samples(static_cast<uint64_t>(buffer_params_.width) *
                                   buffer_params_.height * buffer_params_.samples);

  if (!params.background) {
    progress.set_start_time();
  }
  const double time_limit = params.time_limit * ((double)tile_manager_.get_num_tiles());
  progress.set_render_start_time();
  progress.set_time_limit(time_limit);
}

void Session::reset(const SessionParams &session_params, const BufferParams &buffer_params)
{
  {
    const thread_scoped_lock reset_lock(delayed_reset_.mutex);
    const thread_scoped_lock pause_lock(pause_mutex_);

    delayed_reset_.do_reset = true;
    delayed_reset_.session_params = session_params;
    delayed_reset_.buffer_params = buffer_params;

    /* BEVEL: BV-B10-1 begin */
    /* A final render starts: Fast Cut-Out Shadows logs its status once for it. */
    if (session_params.background && scene->bevel_cutout) {
      scene->bevel_cutout->begin_render();
    }
    /* BEVEL: BV-B10-1 end */

    scene->scene_updated_while_loading_kernels = true;

    path_trace_->cancel();
  }

  pause_cond_.notify_all();
}

void Session::set_samples(const int samples)
{
  if (samples == params.samples) {
    return;
  }

  params.samples = samples;

  {
    const thread_scoped_lock pause_lock(pause_mutex_);
    new_work_added_ = true;
  }

  pause_cond_.notify_all();
}

void Session::set_time_limit(const double time_limit)
{
  if (time_limit == params.time_limit) {
    return;
  }

  params.time_limit = time_limit;

  {
    const thread_scoped_lock pause_lock(pause_mutex_);
    new_work_added_ = true;
  }

  pause_cond_.notify_all();
}

void Session::set_pause(bool pause)
{
  bool notify = false;

  {
    const thread_scoped_lock pause_lock(pause_mutex_);

    if (pause != pause_) {
      pause_ = pause;
      notify = true;
    }
  }

  if (is_session_thread_rendering()) {
    if (notify) {
      pause_cond_.notify_all();
    }
  }
  else if (pause_) {
    update_status_time(pause_);
  }
}

void Session::set_navigating(bool navigating)
{
  eviction_manager_.set_navigating(navigating);
}

void Session::set_output_driver(unique_ptr<OutputDriver> driver)
{
  path_trace_->set_output_driver(std::move(driver));
}

void Session::set_display_driver(unique_ptr<DisplayDriver> driver)
{
  path_trace_->set_display_driver(std::move(driver));
}

double Session::get_estimated_remaining_time() const
{
  const double completed = progress.get_progress();
  if (completed == 0.0) {
    return 0.0;
  }

  double total_time;
  double render_time;
  progress.get_time(total_time, render_time);
  double remaining = (1.0 - (double)completed) * (render_time / (double)completed);

  const double time_limit = render_scheduler_.get_time_limit() *
                            ((double)tile_manager_.get_num_tiles());
  if (time_limit != 0.0) {
    remaining = min(remaining, max(time_limit - render_time, 0.0));
  }

  return remaining;
}

void Session::wait()
{
  /* Wait until session thread either is waiting or ending. */
  while (true) {
    thread_scoped_lock session_thread_lock(session_thread_mutex_);
    if (session_thread_state_ != SESSION_THREAD_RENDER) {
      break;
    }
    session_thread_cond_.wait(session_thread_lock);
  }
}

bool Session::update_scene(const bool reset_samples)
{
  /* Update number of samples in the integrator.
   * Ideally this would need to happen once in `Session::set_samples()`, but the issue there is
   * the initial configuration when Session is created where the `set_samples()` is not used.
   *
   * NOTE: Unless reset was requested only allow increasing number of samples. */
  if (reset_samples || scene->integrator->get_aa_samples() < params.samples) {
    scene->integrator->set_aa_samples(params.samples);
  }

  scene->integrator->set_use_sample_subset(params.use_sample_subset);
  scene->integrator->set_sample_subset_offset(params.sample_subset_offset);
  scene->integrator->set_sample_subset_length(params.sample_subset_length);

  /* When multiple tiles are used SAMPLE_COUNT pass is used to keep track of possible partial
   * tile results. */
  /* BEVEL: BV-B5-1 begin */
  /* An untiled Bevel frame keeps the pass its buffers were laid out with (see
   * `bevel_tiles_after_scene_update`). Always false with the switch off. */
  scene->film->set_use_sample_count(tile_manager_.has_multiple_tiles() ||
                                    bevel_tiles_keep_sample_count_);
  /* BEVEL: BV-B5-1 end */

  const bool reset = scene->need_reset(false);

  /* BEVEL: BV-B10-5 begin */
  /* Fast Cut-Out Shadows resident cap from the shared VRAM budget (zero tax when off). */
  bevel_cutout_update_byte_cap();
  /* BEVEL: BV-B10-5 end */

  /* BEVEL: Phase 3A begin */
  /* Propagate Bevel mode before `scene->update()` invokes `device->optimize_for_scene(this)` so
   * Frame 1 triggers specialization in Bevel mode and immediately unloads in Stock mode. */
  device->set_bevel_shader_specialization(scene->integrator->get_bevel_enabled());
  /* BEVEL: Phase 3A end */
  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  /* Propagate Bevel mode before `scene->update()` builds geometry BVHs so Frame 1 uses batched
   * async OptiX BLAS builds in Bevel mode and bypasses them completely in Stock mode. */
  device->set_bevel_async_bvh(scene->integrator->get_bevel_enabled());
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */

  if (scene->update(progress)) {
    profiler.reset(scene->shaders.size(), scene->objects.size());
  }

  /* BEVEL: BV-B10-5 begin */
  /* Measure the cap again now that the scene is on the device; if resident cut-out memory exceeds
   * it, update the scene once more with the lower cap so cut-outs yield before untiled room. */
  if (bevel_cutout_yield_after_update()) {
    scene->update(progress);
  }
  /* BEVEL: BV-B10-5 end */

  /* BEVEL: BV-B9-1 begin */
  if (bevel_pipe_reclaim_pending_) {
    bevel_pipe_reclaim_after_scene_update();
  }
  /* BEVEL: BV-B9-1 end */

  return reset;
}

static string status_append(const string &status, const string &suffix)
{
  string prefix = status;
  if (!prefix.empty()) {
    prefix += ", ";
  }
  return prefix + suffix;
}

void Session::update_status_time(bool show_pause, bool show_done)
{
  string status;
  string substatus;

  const int current_tile = progress.get_rendered_tiles();
  const int num_tiles = tile_manager_.get_num_tiles();

  const int current_sample = progress.get_current_sample();
  const int num_samples = render_scheduler_.get_num_samples();

  /* TIle. */
  if (tile_manager_.has_multiple_tiles()) {
    substatus = status_append(substatus,
                              string_printf("Rendered %d/%d Tiles", current_tile, num_tiles));
  }

  /* Sample. */
  if (!params.background && num_samples == Integrator::MAX_SAMPLES) {
    substatus = status_append(substatus, string_printf("Sample %d", current_sample));
  }
  else {
    substatus = status_append(substatus,
                              string_printf("Sample %d/%d", current_sample, num_samples));
  }

  /* Append any device-specific status (such as background kernel optimization) */
  string device_status;
  if (device->is_ready(device_status) && !device_status.empty()) {
    /* BEVEL: Phase 5.1 begin */
    if (device_status.rfind("Bevel:", 0) == 0) {
      if (!substatus.empty()) {
        substatus += " | ";
      }
      substatus += device_status;
    }
    else {
      substatus += string_printf(" (%s)", device_status.c_str());
    }
    /* BEVEL: Phase 5.1 end */
  }

  /* TODO(sergey): Denoising status from the path trace. */

  if (show_pause) {
    status = "Rendering Paused";
  }
  else if (show_done) {
    status = "Rendering Done";
    progress.set_end_time(); /* Save end time so that further calls to get_time are accurate. */
  }
  else {
    status = substatus;
    substatus.clear();
  }

  progress.set_status(status, substatus);
}

void Session::device_free()
{
  scene->device_free();
  path_trace_->device_free();
}

void Session::collect_statistics(RenderStats *render_stats)
{
  scene->collect_statistics(render_stats);
  if (params.use_profiling && (params.device.type == DEVICE_CPU)) {
    render_stats->collect_profiling(scene.get(), profiler);
  }
}

/* --------------------------------------------------------------------
 * Full-frame on-disk storage.
 */

void Session::process_full_buffer_from_disk(string_view filename)
{
  path_trace_->process_full_buffer_from_disk(filename);
}

/* BEVEL: BV-B3-5 begin */
bool Session::bevel_copy_final_buffers(RenderBuffers *dst)
{
  return path_trace_->bevel_copy_final_buffers(dst);
}
/* BEVEL: BV-B3-5 end */

/* BEVEL: BV-B3-9 begin */
bool Session::bevel_ensure_denoiser(const DenoiseParams &params, string *error)
{
  return path_trace_->bevel_ensure_denoiser(params, error);
}
/* BEVEL: BV-B3-9 end */

/* BEVEL: BV-B3-5 begin */
void Session::bevel_process_full_buffer(RenderBuffers &full_frame_buffers,
                                        const DenoiseParams &denoise_params)
{
  path_trace_->bevel_process_full_buffer(full_frame_buffers, denoise_params);
}
/* BEVEL: BV-B3-5 end */

/* BEVEL: BV-B3-10 begin */
bool Session::bevel_denoise_full_buffer(RenderBuffers &full_frame_buffers,
                                        const DenoiseParams &denoise_params)
{
  return path_trace_->bevel_denoise_full_buffer(full_frame_buffers, denoise_params);
}
/* BEVEL: BV-B3-10 end */

/* BEVEL: BV-B9-1 begin */
bool Session::bevel_pipe_hygiene_is_active(const bool persistent_data) const
{
  return bevel_pipe_hygiene_active(bevel_pipe_vram_hygiene,
                                   persistent_data,
                                   device && bevel_pipe_is_discrete_vram(device->info));
}

void Session::bevel_pipe_frame_begin(const bool persistent_data)
{
  bevel_pipe_hygiene_on_ = bevel_pipe_hygiene_is_active(persistent_data);
  if (!bevel_pipe_hygiene_on_) {
    bevel_pipe_reclaim_pending_ = false;
    path_trace_->bevel_set_measure_denoiser_scratch(false);
    if (bevel_pipe_vram_hygiene && persistent_data && device && !bevel_pipe_logged_not_discrete_) {
      LOG_INFO << "Bevel VRAM hygiene: " << device->info.description
               << " has no discrete VRAM, hygiene does nothing";
      bevel_pipe_logged_not_discrete_ = true;
    }
    return;
  }
  path_trace_->bevel_set_measure_denoiser_scratch(true);
  if (bevel_pipe_frame_open_) {
    return; /* A later view layer of the same frame. */
  }
  bevel_pipe_frame_open_ = true;
  BevelVramState state;
  bevel_pipe_map_host_frame_start_ = path_trace_->bevel_vram_state(state) ? state.map_host_used :
                                                                            0;
  /* Host reclaim after this frame's scene update, unless a ping-pong disabled it. */
  bevel_pipe_reclaim_pending_ = bevel_pipe_reclaim_latch_.allows_reclaim();
}

void Session::bevel_pipe_reclaim_after_scene_update()
{
  bevel_pipe_reclaim_pending_ = false;
  if (!device || device->have_error() || progress.get_cancel()) {
    return;
  }
  BevelVramState state;
  if (!path_trace_->bevel_vram_state(state)) {
    return;
  }
  if (bevel_pipe_reclaim_latch_.observe(state.map_host_used)) {
    LOG_INFO << "Bevel VRAM reclaim: spill after a promotion (host-mapped "
             << (bevel_pipe_reclaim_latch_.map_host_after_promotion >> 20) << " -> "
             << (state.map_host_used >> 20) << " MiB), reclaim disabled for this session";
    return;
  }
  if (!bevel_pipe_reclaim_latch_.allows_reclaim() || state.map_host_used == 0) {
    return; /* The common case: nothing spilled. */
  }
  if (device->info.type == DEVICE_MULTI) {
    /* Memory reached through multi-device keys is never eligible for single-GPU reclaim. */
    if (!bevel_pipe_logged_multi_no_reclaim_) {
      LOG_INFO << "Bevel VRAM reclaim: multi-device sessions do not reclaim ("
               << (state.map_host_used >> 20) << " MiB host-mapped)";
      bevel_pipe_logged_multi_no_reclaim_ = true;
    }
    return;
  }
  /* Delayed OptiX BVH frees first: their memory is free for the reclaim too. */
  device->bevel_flush_delayed_frees();
  path_trace_->bevel_vram_state(state);
  state.frame_transient_bytes = bevel_pipe_frame_transient_bytes();
  const size_t external = bevel_pipe_external_bytes(state);
  const BevelVramReclaimBudget budget = bevel_vram_reclaim_charge_external(
      bevel_vram_reclaim_budget(state),
      external,
      bevel_pipe_have_external_baseline_,
      bevel_pipe_external_baseline_);
  if (!bevel_vram_reclaim_worth_trying(state.map_host_used, budget.allowance)) {
    LOG_INFO << "Bevel VRAM reclaim: nothing promoted (host-mapped " << (state.map_host_used >> 20)
             << " MiB, " << (state.free >> 20) << " MiB free, "
             << (bevel_pipe_available(state) >> 20) << " MiB available, allowance 0 MiB, floor "
             << (budget.free_floor >> 20) << " MiB; other processes " << (external >> 20)
             << " MiB, baseline " << (bevel_pipe_external_baseline_ >> 20) << " MiB)";
    return;
  }
  LOG_INFO << "Bevel VRAM reclaim: " << (state.map_host_used >> 20) << " MiB host-mapped, "
           << (state.free >> 20) << " MiB free, allowance " << (budget.allowance >> 20)
           << " MiB (floor " << (budget.free_floor >> 20) << " MiB incl. denoise transient "
           << (state.frame_transient_bytes >> 20) << " MiB)";
  const size_t promoted = device->bevel_reclaim_host_memory(budget);
  BevelVramState after;
  const size_t map_host_now = path_trace_->bevel_vram_state(after) ? after.map_host_used :
                                                                     state.map_host_used;
  bevel_pipe_reclaim_latch_.on_promoted(promoted, map_host_now);
  /* The frame-end spill check (hygiene pressure) measures from after the promotion. */
  bevel_pipe_map_host_frame_start_ = map_host_now;
}

size_t Session::bevel_pipe_frame_transient_bytes()
{
  const DenoiseParams denoise_params = scene->integrator->get_denoise_params();
  const Device *denoiser_device = denoise_device();
  /* As `bevel_untiled_budget`: OIDN on the CPU or a CPU denoise device needs no GPU memory. */
  const bool gpu_denoiser = denoise_params.use && denoise_params.type != DENOISER_NONE &&
                            !(denoise_params.type == DENOISER_OPENIMAGEDENOISE &&
                              !denoise_params.use_gpu) &&
                            denoiser_device && denoiser_device->info.type != DEVICE_CPU;
  BufferParams full_params = buffer_params_;
  full_params.update_passes(scene->passes);
  const size_t full_frame_bytes = size_t(max(full_params.width, 0)) *
                                  size_t(max(full_params.height, 0)) *
                                  size_t(max(full_params.pass_stride, 0)) * sizeof(float);
  /* The tiling scheduled for this frame (BV-B5-1 may still make it untiled after this: then the
   * term is conservative by one full-frame buffer). */
  size_t transient = bevel_vram_reclaim_frame_transient(tile_manager_.has_multiple_tiles(),
                                                        denoise_device_ != nullptr,
                                                        gpu_denoiser,
                                                        full_frame_bytes);
  /* BEVEL: BV-B10-2 begin */
  /* Fast Cut-Out Shadows: the next scene update may re-bake with as much scratch as the last
   * bake took, so host reclaim leaves room for it. */
  if (scene->bevel_cutout) {
    transient = bevel_vram_sat_add(transient, scene->bevel_cutout->last_scratch_bytes());
  }
  /* BEVEL: BV-B10-2 end */
  return transient;
}

void Session::bevel_pipe_frame_end(const bool persistent_data)
{
  const bool frame_open = bevel_pipe_frame_open_;
  bevel_pipe_frame_open_ = false;
  /* A frame cancelled before its scene update leaves no reclaim armed for a later one (M4). */
  bevel_pipe_reclaim_pending_ = false;
  if (!bevel_pipe_hygiene_is_active(persistent_data) || !device || device->have_error()) {
    return;
  }

  BevelVramState state;
  if (!path_trace_->bevel_vram_state(state)) {
    return;
  }
  state.map_host_used_frame_start = frame_open ? bevel_pipe_map_host_frame_start_ :
                                                 state.map_host_used;
  state.pending_realloc = bevel_pipe_pending_realloc_.load();
  /* Host reclaim: other processes' use when this session's frame fit entirely on the device. */
  if (bevel_vram_reclaim_external_baseline_frame(state.map_host_used)) {
    bevel_pipe_external_baseline_ = bevel_pipe_external_bytes(state);
    bevel_pipe_have_external_baseline_ = true;
  }
  /* Host reclaim latch: a spill during a frame that followed a promotion disables the reclaim. */
  if (bevel_pipe_reclaim_latch_.observe(state.map_host_used)) {
    LOG_INFO << "Bevel VRAM reclaim: spill after a promotion (host-mapped "
             << (bevel_pipe_reclaim_latch_.map_host_after_promotion >> 20) << " -> "
             << (state.map_host_used >> 20) << " MiB), reclaim disabled for this session";
  }

  const BevelPipeFrameEndPlan plan = bevel_pipe_frame_end_plan(state);
  /* BEVEL: Phase 5B #2C begin */
  /* On Persistent Data sessions, avoid freeing path states / render buffers at frame end unless
   * the GPU actually spilled to host memory (`map_host_used > 0`) or raw free VRAM dropped below
   * half the base reserve (`bevel_path_pool_reserve_bytes(state.total) / 2`). Eliminates repeated
   * persistent-data camera-orbit free/re-alloc thrash while preserving `BEVEL_PIPE_HYGIENE_ALWAYS`
   * and low-VRAM safety. */
  const bool persistent_severe_pressure =
      bevel_pipe_hygiene_always() || (state.map_host_used > 0) ||
      (state.free < bevel_path_pool_reserve_bytes(state.total) / 2);
  const bool skip_free_for_persistent = persistent_data && !persistent_severe_pressure;
  /* BEVEL: Phase 5B #2C end */
  if (!plan.free_transient || skip_free_for_persistent) {
    if (plan.flush_delayed_frees) {
      device->bevel_flush_delayed_frees();
      if (denoise_device_) {
        denoise_device_->bevel_flush_delayed_frees();
      }
    }
    LOG_INFO << "Bevel VRAM hygiene: " << (state.free >> 20) << " MiB free, "
             << (bevel_pipe_available(state) >> 20) << " MiB available, frame reserve "
             << (bevel_pipe_frame_reserve(state) >> 20) << " MiB, nothing freed"
             << (skip_free_for_persistent && plan.free_transient ? " (persistent data kept)" : "");
    return;
  }

  /* BEVEL: BV-PASS-FAST begin */
  /* Under VRAM pressure, also release any idle cached OIDN GPU device/filters. */
  Denoiser::bevel_clear_oidn_gpu_persistent_cache(false);
  /* BEVEL: BV-PASS-FAST end */

  const BevelPipeFreedBytes freed = bevel_free_transient_device_memory();
  bevel_pipe_pending_realloc_.store(bevel_pipe_pending_realloc_after(
      plan, state.pending_realloc, freed.pending_realloc_bytes()));
  LOG_INFO << "Bevel VRAM hygiene: freed " << (freed.total() >> 20)
           << " MiB of transient buffers (" << (freed.buffers >> 20) << " MiB buffers, "
           << (freed.pool >> 20) << " MiB path states, " << (freed.scratch >> 20)
           << " MiB scratch; " << (state.free >> 20) << " MiB free, "
           << (bevel_pipe_available(state) >> 20) << " MiB available, frame reserve "
           << (bevel_pipe_frame_reserve(state) >> 20) << " MiB, host-mapped "
           << (state.map_host_used >> 20) << " MiB"
           << (bevel_pipe_hygiene_always() ? ", BEVEL_PIPE_HYGIENE_ALWAYS" : "")
           << "); denoiser kept";
}

BevelPipeFreedBytes Session::bevel_free_transient_device_memory()
{
  const thread_scoped_lock buffers_lock(buffers_mutex_);
  const BevelPipeFreedBytes freed = path_trace_->bevel_free_transient_device_memory();
  device->bevel_flush_delayed_frees();
  if (denoise_device_) {
    denoise_device_->bevel_flush_delayed_frees();
  }
  return freed;
}

/* BEVEL: BV-B9-2 begin */
BevelPipeFreedBytes Session::bevel_pipe_park_transient()
{
  /* BEVEL: BV-B10-5 begin */
  /* Auto-Evict park frees Fast Cut-Out Shadows device tables and bake cache (idempotent if
   * BlenderSession already freed them before geometry). */
  if (scene && scene->bevel_cutout && device) {
    const size_t cutout_freed = scene->bevel_cutout->park_free(device.get(), &scene->dscene);
    if (cutout_freed > 0) {
      LOG_INFO << "Bevel arbiter: parked cut-out memory " << cutout_freed << " bytes";
    }
  }
  /* BEVEL: BV-B10-5 end */
  /* BEVEL: BV-PASS-FAST begin */
  /* Under VRAM pressure, also release any idle cached OIDN GPU device/filters. */
  Denoiser::bevel_clear_oidn_gpu_persistent_cache(false);
  /* BEVEL: BV-PASS-FAST end */

  const BevelPipeFreedBytes freed = bevel_free_transient_device_memory();
  bevel_pipe_pending_realloc_.store(
      bevel_vram_sat_add(bevel_pipe_pending_realloc_.load(), freed.pending_realloc_bytes()));
  return freed;
}
/* BEVEL: BV-B9-2 end */

/* BEVEL: BV-B10-5 begin */
void Session::bevel_cutout_update_byte_cap()
{
  BevelCutoutManager *cutout = scene->bevel_cutout.get();
  if (cutout == nullptr) {
    return;
  }
  /* Zero tax: nothing is queried unless Bevel mode and the cut-out switch are enabled. */
  if (!scene->integrator->get_bevel_enabled() ||
      !scene->integrator->get_bevel_cutout_switch() || !device || device->have_error())
  {
    cutout->has_session_cap = false;
    return;
  }
  const bool discrete = bevel_pipe_is_discrete_vram(device->info);
  BevelVramState state;
  const bool have_state = discrete && bevel_vram_state(state);
  size_t untiled_need = 0;
  if (have_state) {
    state.bevel_cutout_bytes = cutout->resident_bytes();
    /* The untiled frame (BV-B5-1) keeps its room: the cut-out cap yields first. */
    BevelTileInputs in = bevel_tile_inputs();
    if (bevel_untile_candidate(in) && bevel_untiled_budget(in.budget) &&
        bevel_untiled_fits(in.budget))
    {
      untiled_need = bevel_untiled_need_bytes(in.budget);
    }
  }
  /* A discrete GPU whose memory cannot be queried keeps the fixed maximum. */
  const size_t cap = bevel_cutout_byte_cap(state, have_state, untiled_need);
  if (!cutout->has_session_cap || cap != cutout->session_byte_cap) {
    LOG_INFO << "Bevel cut-out budget: cap " << (cap >> 20) << " MiB"
             << (have_state ? "" : " (fixed)") << ", resident " << (state.bevel_cutout_bytes >> 20)
             << " MiB, free " << (state.free >> 20) << " MiB, frame reserve "
             << (bevel_pipe_frame_reserve(state) >> 20) << " MiB, untiled need "
             << (untiled_need >> 20) << " MiB";
  }
  cutout->has_session_cap = true;
  cutout->session_byte_cap = cap;
}

bool Session::bevel_cutout_yield_after_update()
{
  BevelCutoutManager *cutout = scene->bevel_cutout.get();
  /* Only when this render charged a session cap and something is resident. */
  if (cutout == nullptr || !cutout->has_session_cap || !device || device->have_error() ||
      cutout->inputs.byte_cap != cutout->session_byte_cap)
  {
    return false;
  }
  const size_t resident = cutout->resident_bytes();
  BevelVramState state;
  if (resident == 0 || !bevel_pipe_is_discrete_vram(device->info) || !bevel_vram_state(state)) {
    return false;
  }
  state.bevel_cutout_bytes = resident;
  /* The untiled frame keeps its room when it fits without the cut-out memory. */
  size_t untiled_need = 0;
  bool untiled_yield = false;
  BevelTileInputs in = bevel_tile_inputs();
  if (bevel_untile_candidate(in) && bevel_untiled_budget(in.budget)) {
    BevelUntiledBudget without = in.budget;
    without.vram.free = bevel_vram_sat_add(without.vram.free, resident);
    if (bevel_untiled_fits(without)) {
      untiled_need = bevel_untiled_need_bytes(without);
      untiled_yield = !bevel_untiled_fits(in.budget);
    }
  }
  const size_t cap = bevel_cutout_byte_cap(state, true, untiled_need);
  if (!bevel_cutout_must_yield(resident, cap)) {
    return false;
  }
  LOG_INFO << "Bevel cut-out budget: yield after the scene update: resident " << resident
           << " bytes, cap " << cap << " bytes (free " << (state.free >> 20)
           << " MiB, untiled need " << (untiled_need >> 20) << " MiB"
           << (untiled_yield ? ", the untiled frame fits only without the cut-out memory" : "")
           << ")";
  cutout->session_byte_cap = cap;
  scene->integrator->tag_bevel_cutout_cap_mb_modified();
  return true;
}
/* BEVEL: BV-B10-5 end */

bool Session::bevel_vram_state(BevelVramState &state)
{
  if (!path_trace_->bevel_vram_state(state)) {
    return false;
  }
  state.pending_realloc = bevel_pipe_pending_realloc_.load();
  return true;
}

int Session::bevel_denoiser_create_count() const
{
  return path_trace_->bevel_denoiser_create_count();
}
/* BEVEL: BV-B9-1 end */

CCL_NAMESPACE_END
