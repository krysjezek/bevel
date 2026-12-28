/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-5 -- temporal bake stage.
 *
 * In an active temporal bake (bevel_temporal_session.h, stage BAKE) every (layer, view, frame)
 * renders as stock and, once its final buffers exist after the frame's own denoise, one record
 * (integrator/bevel_temporal_record.h) is written into the folder of the stage's manifest.
 *
 * - Passes: the bake adds the Cycles-only passes the blends need when the view layer lacks them,
 *   never a duplicate. Passes added only for part 1 of the record (the light passes of the
 *   reflective share; BV-B3-9: Denoising Backward Motion, whose .z is kept as `bevel_back_z`) are
 *   dropped from part 0; every other pass of the render buffers is recorded.
 * - Copy point: `BevelTemporalBakeDriver::write_render_tile` forwards to the wrapped driver, then,
 *   only for the final full-frame tile of a render that was neither cancelled nor failed, copies
 *   the buffers with `Session::bevel_copy_final_buffers` (one path for tiled and untiled frames).
 * - Writing: one process-wide worker thread runs queued tasks in order: it computes the share and
 *   back_z, drops those passes in place, writes the record and updates the manifest. At most one
 *   record is in flight; the next frame's copy waits for it, and within a run nothing else on the
 *   render path does (a run's first frame checks the cache's ownership once the queue is empty;
 *   the worker checks it again before clearing each frame). A failed write (out of memory included) marks the frame "failed: <reason>" and never
 *   stops the render. `bevel_temporal_bake_flush` waits until every queued task has run.
 * - Manifest frame status: the first baked layer of a frame queues the removal of the frame's
 *   records left by earlier bakes and marks it "incomplete" (run by the worker before the frame's
 *   own records); the frame is "complete" only once the records of every (view layer, view) Blender renders
 *   for it are on disk, else "incomplete" (or "failed: ..."). A view layer that cannot bake
 *   (e.g. denoising off) keeps its frames incomplete.
 *
 * Settings hash: a record carries the hash of its view layer (`passes` = the names of the scene
 * passes it holds, its own sample count and denoise parameters). The manifest carries the
 * scene-wide hash: the same inputs with `passes` empty, the scene's sample count and the scene's
 * denoise parameters, so all view layers of a bake agree on it. Cameras are listed for the
 * whole scene frame range, so chunked and farm bakes of one scene agree on both hashes. */

#pragma once

#include <functional> /* BEVEL: BV-B5-7 */

#include "integrator/bevel_temporal_record.h"

#include "scene/pass.h"

#include "session/output_driver.h"

#include "util/map.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

namespace blender {
struct Main;
struct RenderEngine;
struct Scene;
struct ViewLayer;
}  // namespace blender

CCL_NAMESPACE_BEGIN

class BlenderSync;
class Scene;
class Session;
class SessionParams;

/* Settings-hash inputs of a temporal render of `b_view_layer`, everything but `passes`, read from
 * the Blender scene the same way by the bake and the replay (which never synchronizes): render
 * size and border, the view layer's effective sample count, adaptive sampling, seed, the denoise
 * parameters of the view layer, the render camera of every frame of the scene range, mode, radius
 * and every `scene.cycles.bevel_*` property. */
void bevel_temporal_hash_inputs(blender::Scene &b_scene,
                                blender::ViewLayer &b_view_layer,
                                bool background,
                                const SessionParams &session_params,
                                BevelTemporalHashInputs &h);

/* The scene's final-render denoise parameters, without any view layer's override (BV-B3-7). */
DenoiseParams bevel_temporal_scene_denoise(blender::Scene &b_scene,
                                           bool background,
                                           const SessionParams &session_params);

/* The two settings hashes of a view layer from its `bevel_temporal_hash_inputs`. The scene-wide
 * manifest hash leaves out what may differ between the view layers of one bake: the record passes,
 * the layer's sample count and its denoise parameters (the scene's sample count,
 * `SessionParams::samples`, and `scene_denoise` from `bevel_temporal_scene_denoise` are hashed
 * instead). The layer's record hash holds the layer's own values. */
void bevel_temporal_layer_hashes(const BevelTemporalHashInputs &layer_inputs,
                                 int scene_samples,
                                 const DenoiseParams &scene_denoise,
                                 const vector<string> &record_passes,
                                 string &manifest_hash,
                                 string &record_hash,
                                 bool scene_motion_blur = false);

/* Names of the scene passes a record of this view layer holds, given `scene` as
 * `sync_render_passes` leaves it (before the bake adds its passes): the view layer's passes and
 * the record passes the bake adds, without the light passes it adds only for the share. */
vector<string> bevel_temporal_record_passes(const Scene *scene);

/* What the records of one view layer need, captured on the render thread. */
struct BevelTemporalBakeLayer {
  string layer;
  int frame = 0;
  /* Scene frame range. */
  int frame_start = 0, frame_end = 0;
  /* "<object>|<camera data>" of the render camera. */
  string camera;
  /* Per-frame thin-lens DoF parameters of the active camera (0 when DoF is off). */
  float dof_focus_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  /* Per-frame shutter duration for motion blur (0 when motion blur is off). */
  float motion_shutter_time = 0.0f;
  bool scene_motion_blur = false;
  string cache_dir;
  string manifest_path;
  BevelTemporalHashInputs hash_inputs;
  /* `bevel_temporal_record_passes` of the layer, the scene's sample count and denoise
   * parameters. */
  vector<string> record_passes;
  int scene_samples = 0;
  DenoiseParams scene_denoise;
  /* Record hash of the layer and scene-wide manifest hash; empty until `capture_view`. */
  string settings_hash;
  string manifest_hash;
  /* Manifest fields other than the hash and the frame status. */
  string blend_path;
  int64_t blend_mtime = 0;
  string build_hash;
  /* BV-B3-7: the scene the cache belongs to (with `blend_path`). */
  string scene;
  /* BV-B3-7: the run marker written into the manifest (`bevel_temporal_run_id`). */
  string run_id;
  /* Denoise parameters of the render, stored in the record. */
  DenoiseParams denoise;
  /* Passes the bake added only for part 1 of the record (the share's light passes, BV-B3-9:
   * Denoising Backward Motion); dropped from part 0. */
  vector<PassType> dropped;
  /* Cryptomatte metadata of the layer's output, kept in the record (BV-B3-7). */
  vector<std::pair<string, string>> metadata;
  /* Every (view layer, view) record the frame needs before it counts as complete. */
  vector<std::pair<string, string>> expected;
};

/* Temporal bake state of one BlenderSession: the view layers of the frame being baked. */
class BevelTemporalBake {
 public:
  /* Next to `sync_render_passes`: when this render of `b_view_layer` is an active temporal bake,
   * adds the missing passes to `scene`, remembers the layer and returns true. */
  bool setup_layer(BlenderSync &sync,
                   Scene *scene,
                   blender::RenderEngine &b_engine,
                   blender::Main &b_data,
                   blender::Scene &b_scene,
                   blender::ViewLayer &b_view_layer,
                   bool background,
                   const SessionParams &session_params);
  /* A layer of the current frame is baked: the render needs the bake output driver (tiled frames
   * of every layer reach the last installed driver at `render_frame_finish`). */
  bool use_bake_driver() const;

  /* Before `Session::reset`, after the scene is synchronized: captures the denoise parameters the
   * render uses (stored in the records) and the layer's cryptomatte metadata, and computes the
   * layer's hashes (once per layer and frame). */
  void capture_view(Scene *scene, const string &layer);

  /* Data for a record of `layer`, or false when the layer is not baked in this frame. */
  bool find_layer(const string &layer, BevelTemporalBakeLayer &out) const;

 private:
  mutable thread_mutex mutex_;
  bool have_frame_ = false;
  int frame_ = 0;
  map<string, BevelTemporalBakeLayer> layers_;
  vector<std::pair<string, string>> expected_;
  /* The frame's old records are removed (by its first baked layer). */
  bool cleared_ = false;
  /* BV-B3-7: the manifest belongs to another file or scene (or is not a temporal manifest): the
   * frame is neither cleared nor recorded. */
  bool foreign_ = false;
};

/* Output driver of a temporal bake, wrapping the stock Blender output driver. */
class BevelTemporalBakeDriver : public OutputDriver {
 public:
  BevelTemporalBakeDriver(unique_ptr<OutputDriver> inner,
                          Session &session,
                          const BevelTemporalBake &bake);

  void write_render_tile(const Tile &tile) override;
  bool update_render_tile(const Tile &tile) override;
  bool read_render_tile(const Tile &tile) override;

 private:
  unique_ptr<OutputDriver> inner_;
  Session &session_;
  const BevelTemporalBake &bake_;
};

/* Waits until every queued record is written. */
void bevel_temporal_bake_flush();

/* BEVEL: BV-B5-7: runs `fn` on the calling thread while the record writer runs nothing (no
 * manifest is being replaced), so another thread can read the manifests during a bake (on
 * Windows a manifest open for reading cannot be replaced). */
void bevel_temporal_bake_exclusive(const std::function<void()> &fn);

/* BEVEL: BV-B5-7 test hook (`_cycles.bevel_temporal_test_poison_frame`): the bake writes NaN,
 * +Inf and -Inf into the denoised Combined of frame `frame`'s records (0: never). */
void bevel_temporal_bake_poison_for_test(int frame);

CCL_NAMESPACE_END
