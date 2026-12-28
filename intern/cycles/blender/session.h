/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-2 begin */
#include <atomic>
/* BEVEL: BV-B9-2 end */

#include "device/device.h"

#include "scene/scene.h"
#include "session/session.h"

#include "util/unique_ptr.h"
#include "util/vector.h"

namespace blender {
struct bScreen;
struct Depsgraph;
struct Main;
struct Object;
struct RegionView3D;
struct RenderData;
struct RenderEngine;
struct Scene;
struct SpaceImage;
struct UserDef;
struct View3D;
}  // namespace blender

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-B3-5 begin */
class BevelTemporalBake;
/* BEVEL: BV-B3-5 end */
/* BEVEL: BV-B3-6 begin */
class BevelTemporalReplay;
/* BEVEL: BV-B3-6 end */
class BlenderDisplayDriver;
class BlenderSync;
class ImageMetaData;
class Scene;
class Session;

class BlenderSession {
 public:
  BlenderSession(blender::RenderEngine &b_engine,
                 blender::UserDef &b_userpref,
                 blender::Main &b_data,
                 bool preview_osl);

  BlenderSession(blender::RenderEngine &b_engine,
                 blender::UserDef &b_userpref,
                 blender::Main &b_data,
                 blender::bScreen *b_screen,
                 blender::View3D *b_v3d,
                 blender::RegionView3D *b_rv3d,
                 const int width,
                 int height);

  ~BlenderSession();

  /* session */
  void create_session();
  void free_session();

  void reset_session(blender::Main &b_data, blender::Depsgraph &b_depsgraph);

  /* offline render */
  void render(blender::Depsgraph &b_depsgraph);

  void render_frame_finish();

  void bake(blender::Depsgraph &b_depsgraph_,
            blender::Object &b_object,
            const string &bake_type,
            const int bake_filter,
            const int bake_width,
            const int bake_height);

  void full_buffer_written(string_view filename);
  /* interactive updates */
  void synchronize(blender::Depsgraph &b_depsgraph);

  /* drawing */
  void draw(blender::bScreen &b_screen, blender::SpaceImage &space_image);
  void view_draw(const int w, const int h);
  void view_pause(const bool pause);
  void tag_redraw();
  void tag_update();
  void get_status(string &status, string &substatus);
  void get_progress(double &progress, double &total_time, double &render_time);
  void test_cancel();
  void update_status_progress();
  void update_bake_progress();

  bool background;
  bool view_paused = false;
  unique_ptr<Session> session;
  Scene *scene;
  unique_ptr<BlenderSync> sync;
  double last_redraw_time;

  blender::RenderEngine &b_engine;
  blender::UserDef &b_userpref;
  blender::Main *b_data;
  blender::RenderData *b_render;
  blender::Depsgraph *b_depsgraph;
  /* NOTE: Blender's scene might become invalid after call
   * #free_blender_memory_if_possible(). */
  blender::Scene *b_scene;
  blender::bScreen *b_screen;
  blender::View3D *b_v3d;
  blender::RegionView3D *b_rv3d;
  string b_rlay_name;
  string b_rview_name;

  string last_status;
  string last_error;
  double last_progress;
  double last_status_time;

  int width, height;
  float pixelsize;
  bool preview_osl;
  double start_resize_time;

  bool use_developer_ui;

  /* Global state which is common for all render sessions created from Blender.
   * Usually denotes command line arguments.
   */
  static DeviceTypeMask device_override;

  /* Blender is running from the command line, no windows are shown and some
   * extra render optimization is possible (possible to free draw-only data and
   * so on.
   */
  static bool headless;

  static bool print_render_stats;

  /* BEVEL: BV-B3-6 begin */
  /* Temporal replay state of the frame being rendered (blender/bevel_temporal_replay.h). */
  unique_ptr<BevelTemporalReplay> bevel_temporal_replay_;
  /* BEVEL: BV-B3-6 end */

  /* BEVEL: BV-B3-5 begin */
  /* CPU device of the replayed full frames held until `render_frame_finish`, owned here: the
   * Cycles session can be recreated between the view layers of one frame. */
  Device *bevel_host_device();
  /* A replayed full frame, on `bevel_host_device`, processed at `render_frame_finish` like a
   * full-buffer file (`full_buffer_written`) but without writing and reading it back. */
  void bevel_full_buffer_ready(unique_ptr<RenderBuffers> buffers,
                               const DenoiseParams &denoise_params);
  /* Bytes of the frames held by `bevel_full_buffer_ready`. */
  size_t bevel_full_buffer_bytes() const;
  /* BEVEL: BV-B3-5 end */

  /* BEVEL: BV-B9-1 begin */
  /* Copies the Block 9 switches of `b_scene` (`bevel_pipe_settings`, all-off in Stock mode) to
   * the Cycles session's plain fields. */
  void bevel_pipe_apply_settings();
  /* BEVEL: BV-B9-1 end */

 protected:
  void stamp_view_layer_metadata(Scene *scene, const string &view_layer_name);

  /* Check whether session error happened.
   * If so, it is reported to the render engine and true is returned.
   * Otherwise false is returned. */
  bool check_and_report_session_error();

  void builtin_images_load();

  /* Is used after each render layer synchronization is done with the goal
   * of freeing render engine data which is held from Blender side (for
   * example, dependency graph).
   */
  void free_blender_memory_if_possible();

  void ensure_display_driver_if_needed();

  struct {
    thread_mutex mutex;
    int last_pass_index = -1;
  } draw_state_;

  /* NOTE: The BlenderSession references the display driver. */
  BlenderDisplayDriver *display_driver_ = nullptr;

  vector<string> full_buffer_files_;

  int bake_id = 0;

  /* BEVEL: BV-B3-5 begin */
  /* Temporal bake state of the frame being rendered (blender/bevel_temporal_bake.h). */
  unique_ptr<BevelTemporalBake> bevel_temporal_bake_;
  /* Declared before the buffers on it, so destroyed after them. */
  Stats bevel_host_stats_;
  Profiler bevel_host_profiler_;
  unique_ptr<Device> bevel_host_device_;
  struct BevelFullBuffer {
    unique_ptr<RenderBuffers> buffers;
    DenoiseParams denoise_params;
  };
  vector<BevelFullBuffer> bevel_full_buffers_;
  /* BEVEL: BV-B3-5 end */

  /* BEVEL: BV-B9-2 begin */
  /* F12 / rendered-viewport auto-evict (`device/bevel_session_arbiter.h`). Registers this session
   * with the arbiter, updates it, or unregisters it, from the switch read by
   * `bevel_pipe_apply_settings` (off in Stock mode). */
  void bevel_arbiter_update(bool auto_evict);
  /* Unregisters (waits for an in-flight park or resume of this session). */
  void bevel_unregister_arbiter();
  /* Arbiter callbacks. Park: frees the scene's device data (BVH, geometry, objects, lights,
   * particles, volumes, file-backed images) and the Part 1a transient allowlist; keeps the
   * denoiser and the CPU scene. Resume: tags everything so the next frame re-uploads. */
  void bevel_park_gpu_memory();
  void bevel_resume_gpu_memory();
  /* The session holds work between frames: in-memory replayed frames, or a temporal overlap run
   * armed (a temporal bake/replay mid-run). */
  bool bevel_arbiter_pending_work() const;

  bool bevel_arbiter_registered_ = false;
  bool bevel_arbiter_logged_not_discrete_ = false;
  std::atomic<bool> bevel_gpu_parked_{false};
  /* BEVEL: BV-B9-2 end */
};

CCL_NAMESPACE_END
