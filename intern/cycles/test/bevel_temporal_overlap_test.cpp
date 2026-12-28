/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-7 -- the temporal overlap worker's scheduling, with a fake computation. */

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <set>
#include <thread>

#include <gtest/gtest.h>

#include "blender/bevel_temporal_overlap.h"

#include "util/path.h"
#include "util/simd.h"
#include "util/system.h"
#include "util/tbb.h"
#include "util/thread.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr int FRAME_FLOATS = 1024;
constexpr size_t FRAME_BYTES = FRAME_FLOATS * sizeof(float);

/* A fake result: `FRAME_FLOATS` floats of value `frame`. */
BevelReplayResult fake_result(const int frame)
{
  BevelReplayResult r;
  r.lo = frame - 1;
  r.hi = frame + 1;
  r.rgb.width = FRAME_FLOATS / 4;
  r.rgb.height = 1;
  r.rgb.channels = 4;
  r.rgb.data.assign(FRAME_FLOATS, float(frame));
  r.settings_hash = "H";
  r.mode = 0;
  return r;
}

/* A temporary folder for the spill files, with an unrelated file the worker must not touch. */
struct TempDir {
  string dir;
  string other;
  TempDir()
  {
    static std::atomic<int> counter = 0;
    const std::filesystem::path p = std::filesystem::temp_directory_path() /
                                    ("bevel_overlap_test_" +
                                     std::to_string(system_self_process_id()) + "_" +
                                     std::to_string(counter.fetch_add(1)));
    std::filesystem::create_directories(p);
    dir = p.string();
    other = path_join(dir, "record.exr");
    path_write_text(other, "record");
  }
  ~TempDir()
  {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  string spill_dir() const
  {
    return path_join(dir, "_overlap");
  }
};

/* Waits up to 10 s for `cond`. */
template<typename Fn> bool wait_until(const Fn &cond)
{
  for (int i = 0; i < 1000; i++) {
    if (cond()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return cond();
}

const BevelOverlapServeFn no_serve = [](RenderBuffers &, const DenoiseParams &, string *) {
  return true;
};

struct Fixture {
  TempDir tmp;
  BevelTemporalOverlap overlap;
  thread_mutex mutex;
  vector<int> computed;
  std::atomic<int> in_flight = 0, max_in_flight = 0;

  BevelOverlapSetup setup(const int first, const int last, const int reach)
  {
    BevelOverlapSetup s;
    s.output_first = first;
    s.output_last = last;
    s.bake_first = first - reach;
    s.bake_last = last + reach;
    s.reach = reach;
    s.pairs = {{"L", "V"}};
    s.spill_dir = tmp.spill_dir();
    s.budget = size_t(64) << 20;
    s.threads = 2;
    s.compute = [this](const BevelOverlapJob &job,
                       BevelOverlapEnv & /*env*/,
                       BevelReplayResult &out,
                       string * /*error*/) {
      const int n = ++in_flight;
      int m = max_in_flight.load();
      while (n > m && !max_in_flight.compare_exchange_weak(m, n)) {
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      {
        const thread_scoped_lock lock(mutex);
        computed.push_back(job.frame);
      }
      out = fake_result(job.frame);
      --in_flight;
      return true;
    };
    return s;
  }

  /* M2: the worker starts only when armed. */
  void start(const BevelOverlapSetup &s)
  {
    overlap.arm(s.output_first, s.output_last, s.bake_first, s.bake_last, s.budget);
    overlap.start(s);
  }

  vector<int> computed_frames()
  {
    const thread_scoped_lock lock(mutex);
    return computed;
  }
};

}  // namespace

TEST(BevelTemporalOverlap, ReadyOnlyWhenWindowBaked)
{
  set<int> baked;
  /* R 3, bake 1-20: t 4 is ready only when 1-7 are baked. */
  for (int k = 1; k <= 6; k++) {
    baked.insert(k);
  }
  EXPECT_FALSE(bevel_temporal_overlap_ready(4, 3, 1, 20, baked));
  baked.insert(7);
  EXPECT_TRUE(bevel_temporal_overlap_ready(4, 3, 1, 20, baked));
  baked.erase(1);
  EXPECT_FALSE(bevel_temporal_overlap_ready(4, 3, 1, 20, baked));
  /* t 19 is ready with 16-20 (the window ends at the bake range). */
  baked = {16, 17, 18, 19, 20};
  EXPECT_TRUE(bevel_temporal_overlap_ready(19, 3, 1, 20, baked));
  baked.erase(20);
  EXPECT_FALSE(bevel_temporal_overlap_ready(19, 3, 1, 20, baked));
  /* BOTH reach 6 = 2R. */
  baked.clear();
  for (int k = 1; k <= 13; k++) {
    baked.insert(k);
  }
  EXPECT_TRUE(bevel_temporal_overlap_ready(7, 6, 1, 20, baked));
  baked.erase(13);
  EXPECT_FALSE(bevel_temporal_overlap_ready(7, 6, 1, 20, baked));
}

TEST(BevelTemporalOverlap, FrameOrder)
{
  Fixture f;
  /* Output 4-11, reach 1, bake 3-12. */
  f.start(f.setup(4, 11, 1));
  const vector<int> order = {3, 5, 4, 7, 6, 9, 8, 12, 11, 10};
  set<int> baked;
  for (const int k : order) {
    baked.insert(k);
    f.overlap.set_baked(baked);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  ASSERT_TRUE(wait_until([&] { return f.computed_frames().size() == 8; }));
  EXPECT_EQ(f.computed_frames(), vector<int>({4, 5, 6, 7, 8, 9, 10, 11}));
  EXPECT_EQ(f.max_in_flight.load(), 1);
  BevelReplayResult r;
  for (int t = 4; t <= 11; t++) {
    ASSERT_TRUE(f.overlap.take("L", "V", t, "H", 0, no_serve, nullptr, r));
    EXPECT_EQ(r.rgb.data[0], float(t));
  }
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, BudgetSpills)
{
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 5, 0);
  s.budget = 2 * FRAME_BYTES;
  f.start(s);
  f.overlap.set_baked({1, 2, 3, 4, 5});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 5; }));
  const BevelTemporalOverlap::Status st = f.overlap.status();
  EXPECT_EQ(st.held_bytes, 2 * FRAME_BYTES);
  EXPECT_EQ(st.spilled, 3);
  EXPECT_LE(st.peak_bytes, s.budget);
  EXPECT_TRUE(path_exists(s.spill_dir));
  BevelReplayResult r;
  for (int t = 1; t <= 5; t++) {
    ASSERT_TRUE(f.overlap.take("L", "V", t, "H", 0, no_serve, nullptr, r)) << t;
    ASSERT_EQ(r.rgb.data.size(), FRAME_FLOATS);
    EXPECT_EQ(r.rgb.data[FRAME_FLOATS - 1], float(t));
    EXPECT_EQ(r.lo, t - 1);
    EXPECT_EQ(r.hi, t + 1);
    EXPECT_LE(f.overlap.status().held_bytes, s.budget);
  }
  f.overlap.discard();
  EXPECT_FALSE(path_exists(s.spill_dir));
}

TEST(BevelTemporalOverlap, BudgetPausesWithoutDisk)
{
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 5, 0);
  s.budget = 2 * FRAME_BYTES;
  s.disk_ok = [](const string & /*dir*/, size_t /*bytes*/) { return false; };
  f.start(s);
  f.overlap.set_baked({1, 2, 3, 4, 5});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().paused_at == 3; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(f.computed_frames(), vector<int>({1, 2}));
  BevelReplayResult r;
  EXPECT_TRUE(f.overlap.take("L", "V", 1, "H", 0, no_serve, nullptr, r));
  EXPECT_FALSE(f.overlap.take("L", "V", 3, "H", 0, no_serve, nullptr, r));
  EXPECT_EQ(f.overlap.status().spilled, 0);
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, DiscardDropsEverything)
{
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 4, 0);
  s.budget = FRAME_BYTES;
  f.start(s);
  f.overlap.set_baked({1, 2, 3, 4});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 4; }));
  EXPECT_TRUE(path_exists(s.spill_dir));
  f.overlap.discard();
  const BevelTemporalOverlap::Status st = f.overlap.status();
  EXPECT_EQ(st.held_bytes, 0);
  EXPECT_FALSE(st.armed);
  EXPECT_FALSE(path_exists(s.spill_dir));
  /* The records next to it are untouched. */
  EXPECT_TRUE(path_exists(f.tmp.other));
  BevelReplayResult r;
  EXPECT_FALSE(f.overlap.take("L", "V", 1, "H", 0, no_serve, nullptr, r));
}

TEST(BevelTemporalOverlap, BetweenFramesGate)
{
  /* BETWEEN_FRAMES: the worker has no denoiser; a denoise runs only when a session serves the
   * queue (after a bake frame, or in the replay's `take`). */
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 2, 0);
  std::atomic<int> denoised = 0;
  s.compute = [&](const BevelOverlapJob &job,
                  BevelOverlapEnv &env,
                  BevelReplayResult &out,
                  string *error) {
    int dummy = 0;
    DenoiseParams params;
    vector<std::pair<RenderBuffers *, const DenoiseParams *>> batch = {
        {reinterpret_cast<RenderBuffers *>(&dummy), &params},
        {reinterpret_cast<RenderBuffers *>(&dummy), &params}};
    if (!env.denoise_many(batch, error)) {
      return false;
    }
    out = fake_result(job.frame);
    return true;
  };
  const BevelOverlapServeFn serve = [&](RenderBuffers &, const DenoiseParams &, string *) {
    denoised++;
    return true;
  };
  f.start(s);
  f.overlap.set_baked({1, 2});
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(denoised.load(), 0);
  EXPECT_EQ(f.overlap.status().done, 0);
  /* A bake frame end: both denoises of frame 1 in one serve. */
  ASSERT_TRUE(wait_until([&] {
    f.overlap.serve(serve);
    return denoised.load() >= 2;
  }));
  EXPECT_EQ(denoised.load(), 2);
  /* The replay's take serves the rest while it waits. */
  BevelReplayResult r;
  EXPECT_TRUE(f.overlap.take("L", "V", 2, "H", 0, serve, nullptr, r));
  EXPECT_EQ(denoised.load(), 4);
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, ComputeFailureStopsWorker)
{
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 4, 0);
  s.compute = [&](const BevelOverlapJob &job,
                  BevelOverlapEnv & /*env*/,
                  BevelReplayResult &out,
                  string *error) {
    if (job.frame == 2) {
      *error = "injected";
      return false;
    }
    out = fake_result(job.frame);
    return true;
  };
  f.start(s);
  f.overlap.set_baked({1, 2, 3, 4});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().failed; }));
  EXPECT_EQ(f.overlap.status().error, "injected");
  BevelReplayResult r;
  EXPECT_TRUE(f.overlap.take("L", "V", 1, "H", 0, no_serve, nullptr, r));
  /* The replay computes the failed frame itself. */
  EXPECT_FALSE(f.overlap.take("L", "V", 2, "H", 0, no_serve, nullptr, r));
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, DiscardWhileBlockedInDenoise)
{
  /* I1: the computation waits in `denoise_many` and nothing serves (Esc during the bake):
   * `discard` returns promptly, the native thread is gone and nothing counts as failed. */
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 3, 0);
  std::atomic<bool> waiting = false;
  s.compute = [&](const BevelOverlapJob &job,
                  BevelOverlapEnv &env,
                  BevelReplayResult &out,
                  string *error) {
    int dummy = 0;
    DenoiseParams params;
    vector<std::pair<RenderBuffers *, const DenoiseParams *>> batch = {
        {reinterpret_cast<RenderBuffers *>(&dummy), &params}};
    waiting = true;
    if (!env.denoise_many(batch, error)) {
      return false;
    }
    out = fake_result(job.frame);
    return true;
  };
  f.start(s);
  f.overlap.set_baked({1, 2, 3});
  ASSERT_TRUE(wait_until([&] { return waiting.load(); }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_TRUE(f.overlap.status().worker_alive);
  const auto t0 = std::chrono::steady_clock::now();
  f.overlap.discard();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(seconds, 2.0);
  const BevelTemporalOverlap::Status st = f.overlap.status();
  EXPECT_FALSE(st.worker_alive);
  EXPECT_FALSE(st.failed);
  EXPECT_EQ(st.done, 0);
  EXPECT_EQ(st.held_bytes, 0);
}

TEST(BevelTemporalOverlap, TakeChecksHashAndMode)
{
  /* M7: a result of other settings or another mode is never handed over. */
  Fixture f;
  f.start(f.setup(1, 3, 0));
  f.overlap.set_baked({1, 2, 3});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 3; }));
  BevelReplayResult r;
  EXPECT_FALSE(f.overlap.take("L", "V", 1, "other", 0, no_serve, nullptr, r));
  EXPECT_FALSE(f.overlap.take("L", "V", 2, "H", 2, no_serve, nullptr, r));
  EXPECT_TRUE(f.overlap.take("L", "V", 3, "H", 0, no_serve, nullptr, r));
  EXPECT_EQ(f.overlap.status().taken, 1);
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, StartNeedsArm)
{
  /* M2: a record after `discard` (or without `arm`) starts no worker. */
  Fixture f;
  f.overlap.start(f.setup(1, 2, 0));
  EXPECT_FALSE(f.overlap.started());
  EXPECT_FALSE(f.overlap.status().worker_alive);
  f.start(f.setup(1, 2, 0));
  EXPECT_TRUE(f.overlap.started());
  f.overlap.discard();
  f.overlap.start(f.setup(1, 2, 0));
  EXPECT_FALSE(f.overlap.started());
}

TEST(BevelTemporalOverlap, SpillRoundTripsUnblendedAndPasses)
{
  /* M6: spill files carry exact sizes; an unblended result (no blend) with passes round-trips. */
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 2, 0);
  s.budget = 1;
  s.compute = [&](const BevelOverlapJob &job,
                  BevelOverlapEnv & /*env*/,
                  BevelReplayResult &out,
                  string * /*error*/) {
    out = BevelReplayResult();
    out.unblended = true;
    out.lo = out.hi = job.frame;
    out.settings_hash = "H";
    out.mode = 0;
    BevelFusedPass pass;
    pass.type = PASS_COMBINED;
    pass.components = 4;
    pass.data.assign(4 * 16, float(job.frame));
    out.denoised.push_back(pass);
    return true;
  };
  f.start(s);
  f.overlap.set_baked({1, 2});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 2; }));
  EXPECT_EQ(f.overlap.status().spilled, 2);
  BevelReplayResult r;
  ASSERT_TRUE(f.overlap.take("L", "V", 2, "H", 0, no_serve, nullptr, r));
  EXPECT_TRUE(r.unblended);
  ASSERT_EQ(r.denoised.size(), 1);
  EXPECT_EQ(r.denoised[0].components, 4);
  EXPECT_EQ(r.denoised[0].data.size(), 4 * 16);
  EXPECT_EQ(r.denoised[0].data[63], 2.0f);
  f.overlap.discard();
}

/* N1: a read of the baked frames that started before `bake_finished` and returns the bake-time
 * set (without a resumed run's kept frames). */
struct RacingRead {
  std::atomic<bool> in_flight = false, release = false, final_read_done = false;
  std::atomic<bool> fail_final = false;
  std::atomic<int> computed_before_final = 0;
};

static BevelOverlapSetup racing_setup(Fixture &f, RacingRead &rr)
{
  /* Output 2-3, reach 1, bake 1-4. Frames 1-2 are kept (complete from an earlier run, not
   * written by this one); this run writes 3-4. */
  BevelOverlapSetup s = f.setup(2, 3, 1);
  s.read_baked = [&rr](set<int> &baked, const bool bake_finished) {
    if (!bake_finished) {
      rr.in_flight = true;
      while (!rr.release) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      baked = {3, 4};
      return true;
    }
    if (rr.fail_final) {
      return false;
    }
    baked = {1, 2, 3, 4};
    rr.final_read_done = true;
    return true;
  };
  const BevelOverlapComputeFn inner = s.compute;
  s.compute = [&rr, inner](const BevelOverlapJob &job,
                           BevelOverlapEnv &env,
                           BevelReplayResult &out,
                           string *error) {
    if (!rr.final_read_done) {
      rr.computed_before_final++;
    }
    return inner(job, env, out, error);
  };
  return s;
}

TEST(BevelTemporalOverlap, PostBakeReadGatesReadiness)
{
  /* N1: `bake_finished` while a bake-time read is in flight: nothing is computed until a read
   * made after the bake has succeeded. */
  Fixture f;
  RacingRead rr;
  f.start(racing_setup(f, rr));
  f.overlap.notify_baked();
  ASSERT_TRUE(wait_until([&] { return rr.in_flight.load(); }));
  f.overlap.bake_finished();
  rr.release = true;
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 2; }));
  EXPECT_EQ(rr.computed_before_final.load(), 0);
  EXPECT_TRUE(rr.final_read_done.load());
  BevelReplayResult r;
  EXPECT_TRUE(f.overlap.take("L", "V", 2, "H", 0, no_serve, nullptr, r));
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, FailedPostBakeReadComputesNothing)
{
  /* N1: when the read after the bake fails, the frames that need the kept frames are left to the
   * replay: the worker stops, nothing is computed from the bake-time set. */
  Fixture f;
  RacingRead rr;
  rr.fail_final = true;
  f.start(racing_setup(f, rr));
  f.overlap.notify_baked();
  ASSERT_TRUE(wait_until([&] { return rr.in_flight.load(); }));
  f.overlap.bake_finished();
  rr.release = true;
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().failed; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(f.overlap.status().done, 0);
  EXPECT_EQ(rr.computed_before_final.load(), 0);
  BevelReplayResult r;
  EXPECT_FALSE(f.overlap.take("L", "V", 2, "H", 0, no_serve, nullptr, r));
  f.overlap.discard();
}

/* The worker runs in Blender's float mode for the threads it owns (FTZ and DAZ
 * on), set before its task arena exists, so every parallel body sees it, whatever the mode of the
 * thread that started it. x86 only (elsewhere the mode is not readable the same way). */
#if defined(__x86_64__) || defined(_M_X64)
namespace {

/* The calling thread's FTZ/DAZ off for the scope, then restored. */
struct ScopedFloatModeOff {
  const unsigned int csr = _mm_getcsr();
  ScopedFloatModeOff()
  {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
  }
  ~ScopedFloatModeOff()
  {
    _mm_setcsr(csr);
  }
};

}  // namespace

TEST(BevelTemporalOverlap, WorkerArenaRunsInBlenderFloatMode)
{
  const ScopedFloatModeOff off;
  ASSERT_EQ(BevelFloatMode::current().bits, 0);
  Fixture f;
  BevelOverlapSetup s = f.setup(1, 1, 0);
  s.threads = 4;
  constexpr int N = 4096;
  std::atomic<int> bodies = 0, flushed = 0, in_mode = 0;
  thread_mutex ids_mutex;
  std::set<std::thread::id> ids;
  s.compute = [&](const BevelOverlapJob &job,
                  BevelOverlapEnv & /*env*/,
                  BevelReplayResult &out,
                  string * /*error*/) {
    parallel_for(0, N, [&](const int i) {
      /* 1e-30 * 1e-10 is an fp32 subnormal: zero under flush-to-zero. */
      volatile float tiny = 1e-30f;
      volatile float scale = 1e-10f;
      const float product = tiny * scale;
      bodies++;
      flushed += (product == 0.0f);
      in_mode += BevelFloatMode::current().is_blender();
      {
        const thread_scoped_lock lock(ids_mutex);
        ids.insert(std::this_thread::get_id());
      }
      if (i % 64 == 0) {
        /* Long enough for the other arena threads to join. */
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
    out = fake_result(job.frame);
    return true;
  };
  f.start(s);
  f.overlap.set_baked({1});
  ASSERT_TRUE(wait_until([&] { return f.overlap.status().done == 1; }));
  EXPECT_EQ(bodies.load(), N);
  EXPECT_EQ(flushed.load(), N);
  EXPECT_EQ(in_mode.load(), N);
  EXPECT_EQ(f.overlap.status().worker_float_mode, 3);
  std::cout << "worker arena bodies ran on " << ids.size() << " threads" << std::endl;
  /* The starting thread's own mode is untouched. */
  EXPECT_EQ(BevelFloatMode::current().bits, 0);
  f.overlap.discard();
}

TEST(BevelTemporalOverlap, ArmAndServeFloatModeCrossChecked)
{
  /* Armed from a thread in Blender's mode: no mismatch. Served from one without: flagged once;
   * the next arm starts clean. */
  Fixture f;
  std::thread([&] {
    const ScopedFlushToZero ftz;
    f.start(f.setup(1, 2, 0));
  }).join();
  EXPECT_FALSE(f.overlap.status().float_mode_mismatch);
  std::thread([&] {
    const ScopedFloatModeOff off;
    f.overlap.serve(no_serve, true);
  }).join();
  EXPECT_TRUE(f.overlap.status().float_mode_mismatch);
  f.overlap.discard();
  std::thread([&] {
    const ScopedFlushToZero ftz;
    f.start(f.setup(1, 2, 0));
    f.overlap.serve(no_serve, true);
  }).join();
  EXPECT_FALSE(f.overlap.status().float_mode_mismatch);
  f.overlap.discard();
}
#endif

CCL_NAMESPACE_END
