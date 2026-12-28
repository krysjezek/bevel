/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <functional>
/* BEVEL: BV-B9-1 begin */
#include <atomic>
/* BEVEL: BV-B9-1 end */

#include "device/device.h"
/* BEVEL: BV-B9-1 begin */
#include "device/bevel_vram_budget.h"
#include "device/bevel_vram_reclaim.h"
#include "integrator/bevel_pipe_hygiene.h"
/* BEVEL: BV-B9-1 end */
#include "integrator/render_scheduler.h"
#include "scene/shader.h"
#include "scene/stats.h"
#include "session/buffers.h"
#include "session/cache_eviction.h"
#include "session/tile.h"
/* BEVEL: BV-B5-1 begin */
#include "session/bevel_tiles.h"
/* BEVEL: BV-B5-1 end */

#include "util/progress.h"
#include "util/stats.h"
#include "util/thread.h"
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

class BufferParams;
class Device;
class DeviceScene;
class DisplayDriver;
class OutputDriver;
class PathTrace;
class Progress;
class RenderBuffers;
class Scene;
class SceneParams;

/* Session Parameters */

class SessionParams {
 public:
  /* Device, which is chosen based on Blender Cycles preferences, as well as Scene settings and
   * command line arguments. */
  DeviceInfo device;
  /* Device from Cycles preferences for denoising. */
  DeviceInfo denoise_device;

  bool headless;
  bool background;

  int samples;
  bool use_sample_subset;
  int sample_subset_offset;
  int sample_subset_length;
  int pixel_size;
  int threads;

  /* Limit in seconds for how long path tracing is allowed to happen.
   * Zero means no limit is applied. */
  double time_limit;

  bool use_profiling;

  bool use_auto_tile;
  int tile_size;

  /* BEVEL: BV-B5-1 begin */
  /* Balanced tiles, and untiled frames that fit in VRAM at the default tile size
   * (`session/bevel_tiles.h`). Set by the Blender sync for final renders in Bevel mode only. */
  bool bevel_balanced_tiles;
  bool bevel_untile_at_default;
  /* BEVEL: BV-B5-1 end */

  bool use_resolution_divider;

  ShadingSystem shadingsystem;

  /* Session-specific temporary directory to store in-progress EXR files in. */
  string temp_dir;

  SessionParams()
  {
    headless = false;
    background = false;

    samples = 1024;
    use_sample_subset = false;
    sample_subset_offset = 0;
    sample_subset_length = 1024;
    pixel_size = 1;
    threads = 0;
    time_limit = 0.0;

    use_profiling = false;

    use_auto_tile = true;
    tile_size = 2048;

    /* BEVEL: BV-B5-1 begin */
    bevel_balanced_tiles = false;
    bevel_untile_at_default = false;
    /* BEVEL: BV-B5-1 end */

    use_resolution_divider = true;

    shadingsystem = SHADINGSYSTEM_SVM;
  }

  bool modified(const SessionParams &params) const
  {
    /* Modified means we have to recreate the session, any parameter changes
     * that can be handled by an existing Session are omitted. */
    return !(device == params.device && headless == params.headless &&
             background == params.background && pixel_size == params.pixel_size &&
             threads == params.threads && use_profiling == params.use_profiling &&
             use_auto_tile == params.use_auto_tile && tile_size == params.tile_size &&
             /* BEVEL: BV-B5-1 begin */
             bevel_balanced_tiles == params.bevel_balanced_tiles &&
             bevel_untile_at_default == params.bevel_untile_at_default &&
             /* BEVEL: BV-B5-1 end */
             use_resolution_divider == params.use_resolution_divider &&
             shadingsystem == params.shadingsystem);
  }
};

/* Session
 *
 * This is the class that contains the session thread, running the render
 * control loop and dispatching tasks. */

class Session {
 public:
  unique_ptr<Device> device;
  /* Denoiser device. Could be the same as the path trace device. */
  unique_ptr<Device> denoise_device_;
  unique_ptr<Scene> scene;
  Progress progress;
  SessionParams params;
  Stats stats;
  Profiler profiler;

  /* Callback is invoked by tile manager whenever on-dist tiles storage file is closed after
   * writing. Allows an engine integration to keep track of those files without worry about
   * transferring the information when it needs to re-create session during rendering. */
  std::function<void(string_view)> full_buffer_written_cb;

  explicit Session(const SessionParams &params, const SceneParams &scene_params);
  ~Session();

  void start();

  /* When quick cancel is requested path tracing is cancels as soon as possible, without waiting
   * for the buffer to be uniformly sampled. */
  void cancel(bool quick = false);

  void draw();
  void wait();

  bool ready_to_reset();
  void reset(const SessionParams &session_params, const BufferParams &buffer_params);

  void set_pause(bool pause);
  void set_navigating(bool navigating);

  void set_samples(const int samples);
  void set_time_limit(const double time_limit);

  void set_output_driver(unique_ptr<OutputDriver> driver);
  void set_display_driver(unique_ptr<DisplayDriver> driver);

  double get_estimated_remaining_time() const;

  void device_free();

  /* Returns the rendering progress or 0 if no progress can be determined
   * (for example, when rendering with unlimited samples). */
  float get_progress();

  void collect_statistics(RenderStats *stats);

  /* --------------------------------------------------------------------
   * Full-frame on-disk storage.
   */

  /* Read given full-frame file from disk, perform needed processing and write it to the software
   * via the write callback. */
  void process_full_buffer_from_disk(string_view filename);

  /* BEVEL: BV-B3-5 begin */
  /* Host copy of the final (denoised) render buffers of the layer and view being written to the
   * output driver; see `PathTrace::bevel_copy_final_buffers`. Call from `write_render_tile`. */
  bool bevel_copy_final_buffers(RenderBuffers *dst);
  /* BEVEL: BV-B3-5 end */
  /* BEVEL: BV-B3-9 begin */
  /* Creates (or reuses) the denoiser for `params` and loads its kernels, for full-buffer files
   * processed by a session that never started rendering (temporal replay). False, with `error`,
   * when there is no usable denoiser (`PathTrace::bevel_ensure_denoiser`). */
  bool bevel_ensure_denoiser(const DenoiseParams &params, string *error);
  /* BEVEL: BV-B3-9 end */
  /* BEVEL: BV-B3-5 begin */
  /* See `PathTrace::bevel_process_full_buffer`. */
  void bevel_process_full_buffer(RenderBuffers &full_frame_buffers,
                                 const DenoiseParams &denoise_params);
  /* BEVEL: BV-B3-5 end */
  /* BEVEL: BV-B3-10 begin */
  /* See `PathTrace::bevel_denoise_full_buffer`. */
  bool bevel_denoise_full_buffer(RenderBuffers &full_frame_buffers,
                                 const DenoiseParams &denoise_params);
  /* BEVEL: BV-B3-10 end */

  /* BEVEL: BV-B9-1 begin */
  /* Persistent Data VRAM hygiene switch (Block 9 Part 1), set by the Blender glue from
   * `bevel_pipe_settings()` (all-off in Stock mode). A plain field, not in `SessionParams`, so
   * toggling it never re-creates the session. */
  bool bevel_pipe_vram_hygiene = false;
  /* Start of a final-render frame (each view layer; the first one counts): records the
   * host-mapped bytes for the spill check, arms the denoiser-scratch measurement and the host
   * reclaim after the next scene update. No device query unless hygiene is active (switch,
   * Persistent Data, discrete VRAM). */
  void bevel_pipe_frame_begin(bool persistent_data);
  /* End of a final-render frame, after every full frame was denoised and written: flushes
   * delayed device frees and, under VRAM pressure (`bevel_pipe_under_pressure`, or
   * `BEVEL_PIPE_HYGIENE_ALWAYS=1`), frees the transient allowlist. Never the denoiser. */
  void bevel_pipe_frame_end(bool persistent_data);
  /* Frees the transient allowlist (`PathTrace::bevel_free_transient_device_memory`) under
   * `buffers_mutex_`, and flushes delayed device frees. Returns the device bytes freed by kind. */
  BevelPipeFreedBytes bevel_free_transient_device_memory();
  /* The device's VRAM budget now (`device/bevel_vram_budget.h`); false without a GPU work. */
  bool bevel_vram_state(BevelVramState &state);
  /* Denoisers created in this session (diagnostics; 1 per denoiser type is stock). */
  int bevel_denoiser_create_count() const;
  /* Bytes the transient free released that the next frame re-allocates (0 once allocated). */
  size_t bevel_pipe_pending_realloc() const
  {
    return bevel_pipe_pending_realloc_.load();
  }
  /* BEVEL: BV-B9-1 end */
  /* BEVEL: BV-B9-2 begin */
  /* Auto-evict park of an idle session: frees the transient allowlist (as the Part 1a frame end)
   * and adds what the next frame re-allocates to `pending_realloc`. Never the denoiser. */
  BevelPipeFreedBytes bevel_pipe_park_transient();
  /* BEVEL: BV-B9-2 end */

 protected:
  struct DelayedReset {
    thread_mutex mutex;
    bool do_reset;
    SessionParams session_params;
    BufferParams buffer_params;
  } delayed_reset_;

  void thread_run();
  void thread_render();

  /* Check whether the session thread is in `SESSION_THREAD_RENDER` state.
   * Returns true if it is so. */
  bool is_session_thread_rendering();

  /* Update for the new iteration of the main loop in run implementation (run_cpu and run_gpu).
   *
   * Will take care of the following things:
   *  - Delayed reset
   *  - Scene update
   *  - Tile manager advance
   *  - Render scheduler work request
   *
   * The updates are done in a proper order with proper locking around them, which guarantees
   * that the device side of scene and render buffers are always in a consistent state.
   *
   * Returns render work which is to be rendered next. */
  RenderWork run_update_for_next_iteration();

  /* Wait for rendering to be unpaused, or for new tiles for render to arrive.
   * Returns true if new main render loop iteration is required after this function call.
   *
   * The `render_work` is the work which was scheduled by the render scheduler right before
   * checking the pause. */
  bool run_wait_for_work(const RenderWork &render_work);

  void run_main_render_loop();

  bool update_scene(const bool reset_samples);

  void update_status_time(bool show_pause = false, bool show_done = false);

  bool delayed_reset_buffer_params();
  void update_buffers_for_params();

  int2 get_effective_tile_size() const;

  /* BEVEL: BV-B5-1 begin */
  /* Inputs of the Bevel tile decision without memory facts: what `get_effective_tile_size`
   * schedules at the delayed reset, before the scene update. */
  BevelTileInputs bevel_tile_inputs() const;
  /* The VRAM facts of the untiled fit (`bevel_untiled_fits`), after the scene update. False when
   * the device has no discrete VRAM query (CPU, Metal, HIP, oneAPI): balanced tiles then. */
  bool bevel_untiled_budget(BevelUntiledBudget &budget);
  /* BEVEL: BV-B10-5: the Fast Cut-Out Shadows resident cap from the shared VRAM budget, before the
   * scene update (only with the switch on in Bevel mode). */
  void bevel_cutout_update_byte_cap();
  /* BEVEL: BV-B10-5: the cap again after the scene update, with the scene on the device; true
   * (cap lowered, integrator tagged) when the resident cut-out memory exceeds it, so the caller
   * updates the scene once more. */
  bool bevel_cutout_yield_after_update();
  /* Called once per buffer reset, after the scene update (the scene is on the device and the
   * passes are final) and before the buffers are updated: re-schedules the tiles when the full
   * frame fits the shared VRAM budget, and logs "Bevel tiles: ...". No-op with the switch off. */
  void bevel_tiles_after_scene_update();
  /* BEVEL: BV-B5-1 end */

  /* Get device used for denoising, may be the same as render device. */
  Device *denoise_device()
  {
    return (denoise_device_) ? denoise_device_.get() : device.get();
  }

  /* Session thread that performs rendering tasks decoupled from the thread
   * controlling the sessions. The thread is created and destroyed along with
   * the session. */
  unique_ptr<thread> session_thread_ = nullptr;
  thread_condition_variable session_thread_cond_;
  thread_mutex session_thread_mutex_;
  enum {
    SESSION_THREAD_WAIT,
    SESSION_THREAD_RENDER,
    SESSION_THREAD_END,
  } session_thread_state_ = SESSION_THREAD_WAIT;

  bool pause_ = false;
  bool new_work_added_ = false;

  thread_condition_variable pause_cond_;
  thread_mutex pause_mutex_;
  thread_mutex tile_mutex_;
  thread_mutex buffers_mutex_;

  TileManager tile_manager_;
  BufferParams buffer_params_;

  /* Manages when image cache eviction happens. */
  CacheEvictionManager eviction_manager_;

  /* Render scheduler is used to get work to be rendered with the current big tile. */
  RenderScheduler render_scheduler_;

  /* Path tracer object.
   *
   * Is a single full-frame path tracer for interactive viewport rendering.
   * A path tracer for the current big-tile for an offline rendering. */
  unique_ptr<PathTrace> path_trace_;

  /* BEVEL: BV-B9-1 begin */
  bool bevel_pipe_hygiene_is_active(bool persistent_data) const;
  /* Bytes the frame-end free released that the next frame re-allocates. Written by the Blender
   * thread at frame end (`bevel_pipe_frame_end`, while the session thread waits for work) and
   * cleared by the session thread in `run_update_for_next_iteration`; atomic for that handoff. */
  std::atomic<size_t> bevel_pipe_pending_realloc_{0};
  size_t bevel_pipe_map_host_frame_start_ = 0;
  bool bevel_pipe_frame_open_ = false;
  bool bevel_pipe_logged_not_discrete_ = false;
  /* Hygiene is active for the current frame (`bevel_pipe_hygiene_is_active` at frame begin): the
   * budget consumers then use `bevel_pipe_budget_free_bytes`. */
  bool bevel_pipe_hygiene_on_ = false;
  /* Host reclaim (Part 1b): armed once per frame by `bevel_pipe_frame_begin`, run once after that
   * frame's scene update (`bevel_pipe_reclaim_after_scene_update`). */
  bool bevel_pipe_reclaim_pending_ = false;
  BevelReclaimLatch bevel_pipe_reclaim_latch_;
  /* Moves spilled scene data back to VRAM within the shared frame reserve, and updates the latch.
   * Runs on the session thread, after `Scene::update`, before the frame's buffers and path states
   * are allocated. */
  void bevel_pipe_reclaim_after_scene_update();
  /* Other processes' device memory at the last frame end with nothing host-mapped
   * (`bevel_vram_reclaim_charge_external`). */
  bool bevel_pipe_have_external_baseline_ = false;
  size_t bevel_pipe_external_baseline_ = 0;
  /* The "multi-device session, no reclaim walk" line was logged (once per session). */
  bool bevel_pipe_logged_multi_no_reclaim_ = false;
  /* The coming frame's GPU denoise transient (`bevel_vram_reclaim_frame_transient`). */
  size_t bevel_pipe_frame_transient_bytes();
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: BV-B5-1 begin */
  /* The frame was scheduled tiled and re-scheduled untiled after the scene update: keep the
   * SAMPLE_COUNT pass its buffers were laid out with until the next buffer reset (`update_scene`
   * would otherwise drop it on the next render iteration). */
  bool bevel_tiles_keep_sample_count_ = false;
  /* BEVEL: BV-B5-1 end */
};

CCL_NAMESPACE_END
