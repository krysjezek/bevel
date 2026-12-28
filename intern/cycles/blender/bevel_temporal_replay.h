/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-6 -- temporal replay stage.
 *
 * In an active temporal replay (bevel_temporal_session.h, stage REPLAY) a view of a frame is not
 * synchronized or path traced. `BlenderSession::render` calls `bevel_temporal_replay_view` in
 * place of `sync_data ... session->wait()`; it loads frame t's record of the (layer, view) from
 * the cache beside the stage's manifest, writes the blended result into that buffer and registers
 * it as a stock full-buffer file (`BlenderSession::full_buffer_written`), so the stock
 * `render_frame_finish` -> `Session::process_full_buffer_from_disk` -> output driver -> compositor
 * -> colour management -> file output does the rest. Every other pass of the user's output comes
 * from the record (half precision, FLOAT for the passes records keep in float).
 *
 * - Cache check: the manifest's settings hash must equal the scene-wide hash recomputed from the
 *   current scene (`bevel_temporal_layer_hashes`: no passes, the scene's sample count); records
 *   are opened with the layer's hash (its record passes and sample count). Only manifest frames
 *   with status "complete" count as baked; any other frame ends a window like a missing record
 *   does.
 * - Window: frames around t within the radius and the scene range, ending at range ends, a camera
 *   change, an invalid or missing record and a frame not complete in the manifest
 *   (`BevelTemporalCache::window`); inside the blend, at a structure mismatch. In farm mode
 *   (`bevel_temporal_farm`) every frame of the halo must be baked (complete in the manifest, with a
 *   record), else the replay fails listing the frames.
 * - STABLE: the blend of the window (`bevel_temporal_stable`) of what the output showed as
 *   Combined goes into the NOISY slot of the pass the output reads as Combined (the Shadow Catcher
 *   Matte in a scene with a shadow catcher, else Combined), with the alpha the output showed for
 *   the centre frame, and the file's denoise `use` is false, so the stock path skips denoising and
 *   its Combined falls back to the noisy slot. A user-enabled Noisy Image pass therefore carries
 *   the stable image too. Shadow catchers are supported, approximate shadow, transparent film or
 *   not; a view layer with the Shadow Catcher pass on does not activate (that pass would be the
 *   noisy shadow catcher divided against the blend).
 * - A baked centre frame whose record is a cut (all black, as in a fade to black, or NaN) is
 *   written as it was baked, unblended (BV-B3-7).
 * - Render-result metadata: the replayed layer's cryptomatte metadata comes from the record (the
 *   bake kept what its output got); `BevelTemporalReplay::stamp_metadata` stamps it in place of
 *   `stamp_view_layer_metadata`, which would describe the unsynchronized scene (BV-B3-7).
 * - ACCUMULATE (BV-B3-9): `bevel_temporal_accumulate` blends the window's NOISY images of the pass
 *   the output reads as Combined, guided by what the output showed (`BevelTemporalCache` in its
 *   ACCUMULATE view, `bevel_temporal_record_read_accum`). The result goes into that pass's NOISY
 *   slot with the centre's own transparency; the file keeps the record's denoise parameters with
 *   `use` true, so the stock path denoises it with the centre frame's Denoising Albedo / Normal
 *   (and, with a shadow catcher, composes the approximate shadow as for any render). The replayed
 *   view never started its session, so `Session::bevel_ensure_denoiser` creates the denoiser
 *   first. A user-enabled Noisy Image pass carries the accumulated noisy image (without a shadow
 *   catcher; with one it keeps the centre's own noisy Combined).
 * - BOTH (BV-B3-10) is one fused replay, with no intermediate records. The accumulated view of a
 *   baked frame k is what the ACCUMULATE replay of k gives before the output: the ACCUMULATE blend
 *   of k's raw window (the cache of the ACCUMULATE view, as above) into k's record buffers (read
 *   on the host device), denoised in place with the record's denoise parameters by the session's
 *   denoiser (`Session::bevel_denoise_full_buffer`, the denoise of the stock full-buffer path; a
 *   denoiser failure fails the frame); a cut k stays as baked. From those buffers come the STABLE
 *   view of k (`bevel_temporal_stable_frame_from_buffers`, the code of
 *   `bevel_temporal_record_read_stable`, with k's `bevel_share`; a view failing
 *   `bevel_temporal_record_validate` is a cut) and the raw values of every DENOISED-mode pass.
 *   Output frame t is the STABLE blend of the accumulated views around t (the window rules of
 *   `BevelTemporalCache::window`: range, radius, t's camera; a frame not baked complete or whose
 *   view is a cut ends it) written, as STABLE writes its blend, into t's record buffers whose
 *   DENOISED-mode passes are t's accumulated ones; a cut t is written accumulated, unblended. An
 *   output frame thus reads baked frames up to 2R around it; a farm replay needs all of them.
 *   Accumulated views are made once per frame and kept in an LRU of 2R + 2 views per (layer,
 *   view) with the stage's other caches; views and raw records before t - R are released after
 *   frame t. Memory per accumulated 4K view: ~13 floats per pixel (colour 3, vector 4, depth 1,
 *   share 1, denoised Combined 4; more with a shadow catcher), ~430 MB, so ~3.5 GB for R = 3, on
 *   top of the raw ACCUMULATE cache (~16 floats per pixel per decoded frame, 2R + 2 frames).
 * - Records are decoded once per stage: the decoded-frame caches are process-wide, per (folder,
 *   layer, view, hash), and dropped when the stage changes (the folder is scanned when a cache is
 *   created, after the bake has finished). */

#pragma once

#include "integrator/bevel_temporal_record.h"

#include "scene/pass.h" /* BEVEL: BV-B5-7 */

#include <functional> /* BEVEL: BV-B5-7 */

#include "util/list.h" /* BEVEL: BV-B5-7 */
#include "util/map.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/unique_ptr.h" /* BEVEL: BV-B5-7 */
#include "util/vector.h"

namespace blender {
struct ViewLayer;
}  // namespace blender

CCL_NAMESPACE_BEGIN

class BlenderSession;
class Device; /* BEVEL: BV-B5-7 */
class RenderBuffers;          /* BEVEL: BV-B5-7 */
struct BevelTemporalBakeLayer; /* BEVEL: BV-B5-7 */
class Session;
class SessionParams;

enum BevelTemporalMode { BEVEL_TEMPORAL_STABLE, BEVEL_TEMPORAL_ACCUMULATE, BEVEL_TEMPORAL_BOTH };

const char *bevel_temporal_mode_name(BevelTemporalMode mode);

/* BV-B3-9 test hook (`_cycles.bevel_temporal_test_fail_denoiser`): while set, the ACCUMULATE and
 * BOTH replays treat the denoiser as unavailable, to exercise their failure path. */
void bevel_temporal_replay_fail_denoiser_for_test(bool fail);

/* What the views of one replayed view layer need, captured before the view loop. */
struct BevelTemporalReplayLayer {
  string layer;
  string manifest_path;
  string cache_dir;
  /* BV-B3-7: the .blend file and scene the cache must belong to. */
  string blend_path;
  string scene;
  /* Scene-wide hash the manifest must carry, and the layer's record hash. */
  string manifest_hash;
  string settings_hash;
  BevelTemporalMode mode = BEVEL_TEMPORAL_STABLE;
  int radius = 0;
  /* Scene frame range. */
  int frame_start = 0, frame_end = 0;
  /* Session temporary folder, where the full-buffer file is written. */
  string temp_dir;
  /* From the last replayed record (BV-B3-7): its sample count and render-result metadata. */
  int samples = 0;
  vector<std::pair<string, string>> metadata;
};

/* Temporal replay state of one BlenderSession. */
class BevelTemporalReplay {
 public:
  /* Before the view loop, after `sync_render_passes`: when this render of `b_view_layer` is an
   * active temporal replay, captures what its views need, sets `mode` and returns true. Records
   * the activation in the temporal status, since a replayed layer is never synchronized. */
  bool setup_layer(BlenderSession &session,
                   blender::ViewLayer &b_view_layer,
                   const SessionParams &session_params,
                   BevelTemporalMode *mode);

  bool find_layer(const string &layer, BevelTemporalReplayLayer &out) const;

  /* BV-B3-7: remembers the record's sample count and metadata for `stamp_metadata`. */
  void set_metadata(const string &layer,
                    int samples,
                    const vector<std::pair<string, string>> &metadata);
  /* After the view loop of a replayed layer, in place of `stamp_view_layer_metadata`: stamps the
   * layer's sample count, the bake's cryptomatte metadata and the replay's times. */
  void stamp_metadata(BlenderSession &session, const string &layer) const;

 private:
  mutable thread_mutex mutex_;
  map<string, BevelTemporalReplayLayer> layers_;
};

/* Frees the decoded records of the process-wide caches. Called when the stage changes and at exit,
 * so nothing outlives the allocator. */
void bevel_temporal_replay_release();

/* BEVEL: BV-B5-7 begin */
/* BV-B3-10: one DENOISED-mode pass of BOTH's accumulated and denoised buffers of a frame, raw
 * values in buffer order. */
struct BevelFusedPass {
  PassType type = PASS_NONE;
  int components = 0;
  vector<float> data;
};

/* BV-B3-10: BOTH's accumulated view of a frame. */
struct BevelFusedFrame {
  /* What the STABLE blend reads; nullptr when the view is a cut (fails
   * `bevel_temporal_record_validate`, as the old ACCUMULATE record of the frame would). */
  unique_ptr<BevelStableFrame> stable;
  /* Every DENOISED-mode pass of the accumulated and denoised buffers. */
  vector<BevelFusedPass> denoised;
};

/* BV-B3-10: LRU of BOTH's accumulated views of one (dir, layer, view, hash), as
 * `BevelTemporalCache` keeps its decoded records. */
class BevelFusedCache {
 public:
  void set_capacity(const size_t capacity)
  {
    capacity_ = capacity;
  }

  /* The view of `frame` when it is held (it becomes the most recently used), else nullptr. */
  const BevelFusedFrame *find(const int frame)
  {
    const auto it = frames_.find(frame);
    if (it == frames_.end()) {
      return nullptr;
    }
    lru_.remove(frame);
    lru_.push_front(frame);
    return it->second.get();
  }

  /* Holds `view` as the view of `frame`, evicting the least recently used ones past the
   * capacity. The pointer stays valid until the frame is evicted or released. */
  const BevelFusedFrame *insert(const int frame, unique_ptr<BevelFusedFrame> view)
  {
    while (!lru_.empty() && frames_.size() >= capacity_) {
      frames_.erase(lru_.back());
      lru_.pop_back();
    }
    lru_.push_front(frame);
    return (frames_[frame] = std::move(view)).get();
  }

  /* Drops the views of frames before `frame`. */
  void release_before(const int frame)
  {
    for (auto it = frames_.begin(); it != frames_.end() && it->first < frame;) {
      lru_.remove(it->first);
      it = frames_.erase(it);
    }
  }

 private:
  map<int, unique_ptr<BevelFusedFrame>> frames_;
  list<int> lru_;
  size_t capacity_ = 8;
};

/* The replay's computation of one output (layer, view, frame): everything but writing it into the
 * frame's record buffers, which `bevel_temporal_replay_view` does from this. */
struct BevelReplayResult {
  /* The centre frame is a cut, written as baked (BOTH: as accumulated), unblended. */
  bool unblended = false;
  /* The blended window. */
  int lo = 0, hi = 0;
  /* The STABLE blend (STABLE, BOTH) or the ACCUMULATE blend; empty when `unblended`. */
  BevelImage rgb;
  /* BOTH: the DENOISED-mode passes of the centre's accumulated view. */
  vector<BevelFusedPass> denoised;
  /* BOTH in the replay (M9): the centre's passes in the replay's own view cache, valid until the
   * replay releases it after writing the frame (no copy); `denoised` stays empty then. The
   * overlap worker copies them into `denoised` (`bevel_temporal_replay_result_own`). */
  const vector<BevelFusedPass> *denoised_ref = nullptr;
  /* M7: what the result was computed for (the layer's record hash, the mode). */
  string settings_hash;
  int mode = -1;

  const vector<BevelFusedPass> &denoised_passes() const
  {
    return denoised_ref ? *denoised_ref : denoised;
  }

  size_t bytes() const
  {
    size_t n = rgb.data.size() * sizeof(float);
    for (const BevelFusedPass &pass : denoised) {
      n += pass.data.size() * sizeof(float);
    }
    return n;
  }
};

/* A denoise of an accumulated view in place (false with `error`; empty when cancelled). */
using BevelReplayDenoiseFn =
    std::function<bool(RenderBuffers &buffers, const DenoiseParams &params, string *error)>;

/* What `bevel_temporal_replay_compute` works with. */
struct BevelReplayCompute {
  /* Host device the records are read on. */
  Device *host_device = nullptr;
  /* The Session whose denoiser BOTH uses (the replay's own); its progress is the cancel. nullptr
   * in the overlap worker, which sets `denoise` and `cancelled`. */
  Session *denoise_session = nullptr;
  const BevelTemporalReplayLayer *layer = nullptr;
  /* Frames count as baked when "complete" here. */
  const BevelTemporalManifest *manifest = nullptr;
  BevelReplayDenoiseFn denoise;
  /* The overlap worker: denoises a batch in place (`bevel_temporal_replay_prefetch`). */
  std::function<bool(vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch,
                     string *error)>
      denoise_many;
  std::function<bool()> cancelled;
};

/* BOTH, the overlap worker: makes the accumulated views of [frame - R, frame + R] that `fused`
 * does not hold yet, exactly as the replay makes them one by one, but with one `denoise_many` for
 * all of them. */
bool bevel_temporal_replay_prefetch(const BevelReplayCompute &ctx,
                                    BevelTemporalCache &raw,
                                    BevelFusedCache &fused,
                                    int frame,
                                    string *error);

/* The denoise of an accumulated view by `session` (the replay's, or the bake's serving the
 * overlap worker): the denoiser is made when missing (honouring the BV-B3-9 test hook), then
 * `Session::bevel_denoise_full_buffer`. */
bool bevel_temporal_replay_denoise(Session &session,
                                   RenderBuffers &buffers,
                                   const DenoiseParams &denoise_params,
                                   string *error);

/* Factored from `bevel_temporal_replay_view` (behaviour unchanged). `raw` is the (layer, view)
 * cache of records (of the ACCUMULATE view unless `mode` is STABLE), `fused` BOTH's accumulated
 * views (nullptr otherwise). False with `error` set when the frame cannot be replayed (empty
 * when BOTH was cancelled). */
bool bevel_temporal_replay_compute(const BevelReplayCompute &ctx,
                                   BevelTemporalCache &raw,
                                   BevelFusedCache *fused,
                                   int frame,
                                   BevelTemporalMode mode,
                                   BevelReplayResult &out,
                                   string *error);
/* BEVEL: BV-B5-7 end */

/* Replays one view of a frame (see above). Returns false with `error` set when the frame cannot be
 * replayed; nothing is registered then. BV-B3-10: also false when the render is cancelled while
 * BOTH computes its accumulated views; the caller treats that as a cancel, not an error. */
bool bevel_temporal_replay_view(BlenderSession &session,
                                Session &cycles_session,
                                const string &layer,
                                const string &view,
                                int frame,
                                BevelTemporalMode mode,
                                string *error);

/* BEVEL: BV-B5-7 begin: the temporal overlap worker's production glue (bevel_temporal_overlap.h).
 * Bake writer thread, after a record and the manifest are written: starts the armed worker at
 * the bake's first record and lets it read the manifest again. */
void bevel_temporal_overlap_frame_baked(const BevelTemporalBakeLayer &layer);
/* The worker's queued denoises on `session` (`bake`: after a bake frame; else at the replay's
 * setup). */
void bevel_temporal_overlap_serve(Session &session, bool bake);
/* BEVEL: BV-B5-7 end */

CCL_NAMESPACE_END
