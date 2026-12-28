/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-7 -- temporal replay work during the bake, in the same process (P3b).
 *
 * With `bevel_temporal_overlap` on, a whole-range temporal run (Render Temporal Animation, stage
 * ALL, no chunks, not a farm run) arms one process-wide worker before the bake. Once the records
 * of every frame an output frame's replay reads are on disk (`bevel_temporal_overlap_ready`;
 * BOTH reads 2R around it, STABLE and ACCUMULATE R), the worker runs the replay's computation of
 * that frame (`bevel_temporal_replay_compute`: decode, blends and, in BOTH, the accumulated views
 * and their denoise) on its own caches and keeps the result. The replay then takes the finished
 * result (`take`) and only writes the frame's output, as it always has.
 *
 * - Order: output frames strictly in output order, one at a time.
 * - CPU: the worker thread runs at low OS priority, its parallel loops in a task arena of
 *   `threads` threads at low arena priority, and record decodes with at most `threads` threads.
 * - Float mode: the worker thread starts in Blender's mode for the threads it owns, flush-to-zero
 *   and denormals-are-zero on (`BLI_task_scheduler_init(true)`, `tslot_thread_start`), before its
 *   task arena exists, so every parallel body runs in it as the replay's on the render thread do.
 *   The mode of the threads that arm and serve the worker is checked against it (one warning).
 * - GPU (BETWEEN_FRAMES): the worker has no Session and no denoiser of its own. Its denoises are
 *   queued; the bake's session runs them after each bake frame (`serve`, once the frame's render
 *   is done and before the next starts) and the replay's session runs them in `take` and when the
 *   replay sets up. So the worker adds no GPU memory and no GPU work while the bake path traces.
 * - Memory: results are held in memory up to the budget; past it they are spilled into
 *   `<cache>/_overlap/` when the disk has room, else the worker pauses and the replay computes
 *   the remaining frames itself, as without the worker.
 * - Readiness counts only frames whose records this run wrote (`read_baked` of the glue), so
 *   records an earlier run left in the cache are never blended, nor opened while the bake may
 *   still delete or replace them; once the bake has finished, every complete frame counts (a
 *   resumed run's kept frames).
 * - A failed computation stops the worker; the replay computes the frame itself and reports the
 *   error as it always has. `discard` (end of the run, Esc, failure) stops the worker and drops
 *   everything it holds, spill files included.
 *
 * The scheduling core here knows nothing about Blender, records or sessions: the computation,
 * the baked frames and the denoise are injected (`BevelOverlapSetup`, `take`, `serve`), so it is
 * unit tested with fakes. The production glue is in `bevel_temporal_replay.cpp`. */

#pragma once

#include <functional>

#include "blender/bevel_temporal_replay.h"

#include "util/map.h"
#include "util/set.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#include <deque>

CCL_NAMESPACE_BEGIN

class Progress;
class RenderBuffers;
struct BevelTemporalBakeLayer;
class Session;

inline constexpr size_t BEVEL_TEMPORAL_OVERLAP_BUDGET = size_t(4) << 30;
/* Worker CPU threads (task arena size and record decode threads). */
inline constexpr int BEVEL_TEMPORAL_OVERLAP_THREADS = 6;
/* Free disk space a spill leaves. */
inline constexpr size_t BEVEL_TEMPORAL_OVERLAP_DISK_RESERVE = size_t(2) << 30;

/* The flush-to-zero / denormals-are-zero mode of the calling thread. */
struct BevelFloatMode {
  /* Bit 0: FTZ, bit 1: DAZ; -1 where the platform cannot read the mode back. */
  int bits = -1;

  static BevelFloatMode current();
  /* Sets Blender's mode for the threads it owns (FTZ and DAZ on) on the calling thread. False
   * where the platform cannot set it. */
  static bool set_blender();

  bool known() const
  {
    return bits >= 0;
  }
  /* Blender's mode: FTZ and DAZ on. */
  bool is_blender() const
  {
    return bits == 3;
  }
};

/* Pure readiness rule: every frame of [t - reach, t + reach] within [bake_first, bake_last] is in
 * `baked`. */
bool bevel_temporal_overlap_ready(
    int t, int reach, int bake_first, int bake_last, const set<int> &baked);

struct BevelOverlapJob {
  string layer, view;
  int frame = 0;
};

/* What the computation may use while it runs on the worker. */
class BevelOverlapEnv {
 public:
  virtual ~BevelOverlapEnv() = default;
  /* Queues the denoises and waits until a serving session ran them all. False when one failed
   * (with `error`) or the worker stopped (empty `error`). */
  virtual bool denoise_many(vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch,
                            string *error) = 0;
  virtual bool cancelled() = 0;
};

using BevelOverlapComputeFn = std::function<bool(
    const BevelOverlapJob &job, BevelOverlapEnv &env, BevelReplayResult &out, string *error)>;
/* A serving session's denoise of one queued request. */
using BevelOverlapServeFn =
    std::function<bool(RenderBuffers &buffers, const DenoiseParams &params, string *error)>;

struct BevelOverlapSetup {
  int output_first = 0, output_last = -1;
  int bake_first = 0, bake_last = -1;
  /* Frames around an output frame its replay reads (2R in BOTH, R otherwise). */
  int reach = 0;
  /* Every (view layer, view) of an output frame. */
  vector<std::pair<string, string>> pairs;
  /* Folder of the spill files, removed by `discard`. */
  string spill_dir;
  size_t budget = BEVEL_TEMPORAL_OVERLAP_BUDGET;
  int threads = BEVEL_TEMPORAL_OVERLAP_THREADS;
  BevelOverlapComputeFn compute;
  /* Reads the frames the worker may use (after `notify_baked`, `bake_finished`); `bake_finished`
   * is true once the bake has ended. nullptr: `set_baked` only. */
  std::function<bool(set<int> &baked, bool bake_finished)> read_baked;
  /* The disk has room for a spill of `bytes` in `dir`; nullptr: free space >= bytes + reserve. */
  std::function<bool(const string &dir, size_t bytes)> disk_ok;
  /* Called on the worker thread when it computes nothing more (done, paused, failed, stopped),
   * to free what the computation keeps. */
  std::function<void()> release;
};

class BevelTemporalOverlap {
 public:
  BevelTemporalOverlap() = default;
  ~BevelTemporalOverlap();

  /* The process-wide worker. */
  static BevelTemporalOverlap &get();

  /* Python, before the bake of a whole-range run with the switch on. The production glue starts
   * the worker (`start`) at the bake's first record. `budget` 0: the default. `start` does
   * nothing unless armed, so a late record after `discard` never starts a worker. */
  void arm(int output_first, int output_last, int bake_first, int bake_last, size_t budget);
  bool armed() const;
  bool started() const;
  /* Arm parameters (valid while armed). */
  void armed_range(int &output_first, int &output_last, int &bake_first, int &bake_last,
                   size_t &budget) const;

  /* Starts the worker thread. */
  void start(const BevelOverlapSetup &setup);
  /* Frames were baked: the worker reads `read_baked` again. */
  void notify_baked();
  /* Replaces the baked frames (tests; production uses `read_baked`). */
  void set_baked(const set<int> &baked);
  /* After the bake: every remaining output frame is ready. */
  void bake_finished();

  /* Runs the queued denoises with `serve` (`bake`: after a bake frame; else the replay's
   * setup). */
  void serve(const BevelOverlapServeFn &serve, bool bake = false);

  /* The finished result of (layer, view, frame), serving the denoise queue first and while it
   * waits for the worker to finish the frame. The result must be of `settings_hash` and `mode`
   * (else it is dropped). False when the worker is not started, has stopped, failed or paused
   * before the frame, or `progress` is cancelled: the caller computes the frame itself. */
  bool take(const string &layer,
            const string &view,
            int frame,
            const string &settings_hash,
            int mode,
            const BevelOverlapServeFn &serve,
            Progress *progress,
            BevelReplayResult &out);

  /* End of the run, Esc, failure, process exit: stops the worker and drops everything it holds.
   * Returns once the worker thread has ended, also while it waits for a denoise nobody serves. */
  void discard();

  struct Status {
    bool armed = false;
    /* The native worker thread exists (started and not yet joined by `discard`). */
    bool worker_alive = false;
    int done = 0;
    int spilled = 0;
    int paused_at = 0;
    int taken = 0;
    bool failed = false;
    string error;
    size_t held_bytes = 0, peak_bytes = 0;
    double worker_seconds = 0.0;
    double denoise_wait_seconds = 0.0;
    int served = 0;
    /* Denoises the bake's session served (between bake frames). */
    int served_bake = 0;
    double served_seconds = 0.0;
    vector<int> computed;
    /* The worker thread's float mode (`BevelFloatMode::bits`, -1 unknown or not started) and
     * whether a thread that armed or served it ran in another mode (warned once per arm). */
    int worker_float_mode = -1;
    bool float_mode_mismatch = false;
  };
  Status status() const;

 private:
  class Env;
  friend class Env;

  struct DenoiseRequest {
    RenderBuffers *buffers = nullptr;
    const DenoiseParams *params = nullptr;
    bool done = false, ok = false;
    string error;
  };

  void run();
  void refresh_baked(thread_scoped_lock &lock);
  bool frame_ready_locked(int t) const;
  bool denoise_many(vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch,
                    string *error);
  void serve_locked(thread_scoped_lock &lock, const BevelOverlapServeFn &serve, bool bake);
  bool disk_ok(size_t bytes) const;
  void stop_and_join(thread_scoped_lock &lock);
  /* Warns once per arm when the calling thread's float mode is known and not the worker's. */
  void check_float_mode_locked(const char *where);
  static string key(const string &layer, const string &view, int frame);

  mutable thread_mutex mutex_;
  thread_condition_variable cond_;

  /* `arm` */
  bool armed_ = false;
  int arm_output_first_ = 0, arm_output_last_ = -1, arm_bake_first_ = 0, arm_bake_last_ = -1;
  size_t arm_budget_ = 0;
  int worker_float_mode_ = -1;
  bool float_mode_mismatch_ = false;

  /* `start` */
  bool started_ = false;
  BevelOverlapSetup setup_;
  set<int> baked_;
  bool dirty_ = false;
  bool bake_finished_ = false;
  /* N1: a read of the baked frames made after `bake_finished` succeeded: from then on every frame
   * is ready (the read's set holds a resumed run's kept frames). */
  bool baked_final_ = false;

  int next_ = 0;
  bool computing_ = false;
  map<string, BevelReplayResult> held_;
  map<string, string> spilled_;
  size_t held_bytes_ = 0, peak_bytes_ = 0, last_bytes_ = 0;
  bool paused_ = false;
  int paused_at_ = 0;
  bool failed_ = false;
  bool finished_ = false;
  string error_;
  int done_count_ = 0, spill_count_ = 0, taken_ = 0;
  vector<int> computed_;
  double worker_seconds_ = 0.0, denoise_wait_seconds_ = 0.0;

  std::deque<DenoiseRequest *> requests_;
  bool serving_ = false;
  int served_ = 0, served_bake_ = 0;
  double served_seconds_ = 0.0;

  bool stop_ = false;
  unique_ptr<thread> worker_;
};

/* BEVEL: BV-B5-7 test hooks (`_cycles.bevel_temporal_overlap_test`): the production computation
 * fails at output frame `fail_frame` (0: never) and the disk guard refuses every spill. */
void bevel_temporal_overlap_set_test_hooks(int fail_frame, bool refuse_disk, int read_delay_ms = 0);
/* The production glue waits this long before each read of the baked frames (N1 test hook). */
int bevel_temporal_overlap_test_read_delay_ms();
int bevel_temporal_overlap_test_fail_frame();
bool bevel_temporal_overlap_test_refuse_disk();

CCL_NAMESPACE_END
