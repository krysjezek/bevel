/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-7 -- temporal replay work during the bake (see the header). */

#include "blender/bevel_temporal_overlap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>

#ifndef _WIN32
#  include <sys/resource.h>
#endif

#include "util/log.h"
#include "util/path.h"
#include "util/progress.h"
#include "util/simd.h"
#include "util/tbb.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

bool bevel_temporal_overlap_ready(
    const int t, const int reach, const int bake_first, const int bake_last, const set<int> &baked)
{
  const int lo = std::max(t - reach, bake_first);
  const int hi = std::min(t + reach, bake_last);
  for (int k = lo; k <= hi; k++) {
    if (baked.count(k) == 0) {
      return false;
    }
  }
  return true;
}

BevelFloatMode BevelFloatMode::current()
{
  BevelFloatMode m;
#if defined(__x86_64__) || defined(_M_X64) || \
    ((defined(__aarch64__) || defined(_M_ARM64)) && defined(_MM_SET_FLUSH_ZERO_MODE))
  m.bits = (_MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_ON ? 1 : 0) |
           (_MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_ON ? 2 : 0);
#elif defined(__aarch64__) || defined(_M_ARM64)
  /* One FZ bit flushes inputs and outputs alike. */
  m.bits = SIMD_GET_FLUSH_TO_ZERO ? 3 : 0;
#endif
  return m;
}

bool BevelFloatMode::set_blender()
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
  SIMD_SET_FLUSH_TO_ZERO;
  return true;
#else
  return false;
#endif
}

namespace {

std::atomic<int> g_test_fail_frame = 0;
std::atomic<bool> g_test_refuse_disk = false;
std::atomic<int> g_test_read_delay_ms = 0;

void lower_thread_priority()
{
#ifdef _WIN32
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
  /* On Linux the nice value is per thread. */
  setpriority(PRIO_PROCESS, 0, 10);
#endif
}

std::filesystem::path fs_path(const string &path)
{
  return std::filesystem::u8path(path);
}

/* Spill files: a raw dump of a `BevelReplayResult`, read back once by `take`. */
constexpr uint32_t SPILL_MAGIC = 0x56305642; /* "BV0V" */

template<typename T> bool write_pod(FILE *f, const T &v)
{
  return fwrite(&v, sizeof(T), 1, f) == 1;
}

template<typename T> bool read_pod(FILE *f, T &v)
{
  return fread(&v, sizeof(T), 1, f) == 1;
}

bool write_floats(FILE *f, const vector<float> &data)
{
  const uint64_t n = data.size();
  return write_pod(f, n) && (n == 0 || fwrite(data.data(), sizeof(float), n, f) == n);
}

/* Reads a float block of exactly `expected` values (M6: a corrupt file never sizes memory). */
bool read_floats(FILE *f, vector<float> &data, const uint64_t expected)
{
  uint64_t n = 0;
  if (!read_pod(f, n) || n != expected) {
    return false;
  }
  data.resize(n);
  return n == 0 || fread(data.data(), sizeof(float), n, f) == n;
}

FILE *open_file(const string &path, const char *mode)
{
#ifdef _WIN32
  const std::wstring wmode(mode, mode + strlen(mode));
  return _wfopen(fs_path(path).wstring().c_str(), wmode.c_str());
#else
  return fopen(path.c_str(), mode);
#endif
}

/* Pixels of a result: its blend's, or its denoised passes' (an unblended result has no blend). */
uint64_t result_pixels(const BevelReplayResult &r)
{
  if (!r.rgb.data.empty() && r.rgb.channels > 0) {
    return r.rgb.data.size() / r.rgb.channels;
  }
  for (const BevelFusedPass &pass : r.denoised) {
    if (pass.components > 0) {
      return pass.data.size() / pass.components;
    }
  }
  return 0;
}

bool write_spill(const string &path, const BevelReplayResult &r)
{
  FILE *f = open_file(path, "wb");
  if (f == nullptr) {
    return false;
  }
  const uint64_t pixels = result_pixels(r);
  bool ok = write_pod(f, SPILL_MAGIC) && write_pod(f, pixels) &&
            write_pod(f, uint8_t(r.unblended)) && write_pod(f, int32_t(r.lo)) &&
            write_pod(f, int32_t(r.hi)) && write_pod(f, int32_t(r.mode)) &&
            write_pod(f, uint32_t(r.settings_hash.size())) &&
            fwrite(r.settings_hash.data(), 1, r.settings_hash.size(), f) ==
                r.settings_hash.size() &&
            write_pod(f, int32_t(r.rgb.width)) && write_pod(f, int32_t(r.rgb.height)) &&
            write_pod(f, int32_t(r.rgb.channels)) && write_floats(f, r.rgb.data) &&
            write_pod(f, uint32_t(r.denoised.size()));
  for (size_t i = 0; ok && i < r.denoised.size(); i++) {
    ok = write_pod(f, int32_t(r.denoised[i].type)) &&
         write_pod(f, int32_t(r.denoised[i].components)) && write_floats(f, r.denoised[i].data);
  }
  ok = (fclose(f) == 0) && ok;
  if (!ok) {
    path_remove(path);
  }
  return ok;
}

bool read_spill(const string &path, BevelReplayResult &r)
{
  FILE *f = open_file(path, "rb");
  if (f == nullptr) {
    return false;
  }
  uint32_t magic = 0, hash_size = 0, passes = 0;
  uint64_t pixels = 0;
  uint8_t unblended = 0;
  int32_t lo = 0, hi = 0, mode = 0, w = 0, h = 0, c = 0;
  bool ok = read_pod(f, magic) && magic == SPILL_MAGIC && read_pod(f, pixels) &&
            pixels < (uint64_t(1) << 32) && read_pod(f, unblended) && read_pod(f, lo) &&
            read_pod(f, hi) && read_pod(f, mode) && read_pod(f, hash_size) && hash_size < 256;
  if (ok) {
    r.settings_hash.resize(hash_size);
    ok = fread(r.settings_hash.data(), 1, hash_size, f) == hash_size && read_pod(f, w) &&
         read_pod(f, h) && read_pod(f, c) && w >= 0 && h >= 0 && c >= 0 && c <= 16 &&
         read_floats(f, r.rgb.data, (w > 0 && h > 0) ? pixels * uint64_t(c) : 0) &&
         read_pod(f, passes) && passes < 64;
  }
  r.unblended = unblended != 0;
  r.lo = lo;
  r.hi = hi;
  r.mode = mode;
  r.rgb.width = w;
  r.rgb.height = h;
  r.rgb.channels = c;
  r.denoised.clear();
  for (uint32_t i = 0; ok && i < passes; i++) {
    BevelFusedPass pass;
    int32_t type = 0, components = 0;
    ok = read_pod(f, type) && read_pod(f, components) && components > 0 && components <= 16 &&
         read_floats(f, pass.data, pixels * uint64_t(components));
    pass.type = PassType(type);
    pass.components = components;
    r.denoised.push_back(std::move(pass));
  }
  fclose(f);
  return ok;
}

}  // namespace

void bevel_temporal_overlap_set_test_hooks(const int fail_frame,
                                           const bool refuse_disk,
                                           const int read_delay_ms)
{
  g_test_fail_frame = fail_frame;
  g_test_refuse_disk = refuse_disk;
  g_test_read_delay_ms = read_delay_ms;
}

int bevel_temporal_overlap_test_read_delay_ms()
{
  return g_test_read_delay_ms;
}

int bevel_temporal_overlap_test_fail_frame()
{
  return g_test_fail_frame;
}

bool bevel_temporal_overlap_test_refuse_disk()
{
  return g_test_refuse_disk;
}

/* The computation's view of the worker. */
class BevelTemporalOverlap::Env : public BevelOverlapEnv {
 public:
  explicit Env(BevelTemporalOverlap &overlap) : overlap_(overlap) {}

  bool denoise_many(vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch,
                    string *error) override
  {
    return overlap_.denoise_many(batch, error);
  }

  bool cancelled() override
  {
    const thread_scoped_lock lock(overlap_.mutex_);
    return overlap_.stop_;
  }

 private:
  BevelTemporalOverlap &overlap_;
};

BevelTemporalOverlap &BevelTemporalOverlap::get()
{
  static BevelTemporalOverlap overlap;
  return overlap;
}

BevelTemporalOverlap::~BevelTemporalOverlap()
{
  discard();
}

string BevelTemporalOverlap::key(const string &layer, const string &view, const int frame)
{
  return layer + '\n' + view + '\n' + to_string(frame);
}

void BevelTemporalOverlap::arm(const int output_first,
                               const int output_last,
                               const int bake_first,
                               const int bake_last,
                               const size_t budget)
{
  discard();
  const thread_scoped_lock lock(mutex_);
  armed_ = true;
  arm_output_first_ = output_first;
  arm_output_last_ = output_last;
  arm_bake_first_ = bake_first;
  arm_bake_last_ = bake_last;
  arm_budget_ = budget ? budget : BEVEL_TEMPORAL_OVERLAP_BUDGET;
  worker_float_mode_ = -1;
  float_mode_mismatch_ = false;
  check_float_mode_locked("the thread that armed it");
  LOG_INFO << "Bevel temporal overlap: armed for output frames " << output_first << ".."
           << output_last << " of the bake " << bake_first << ".." << bake_last << ", budget "
           << (arm_budget_ >> 20) << " MiB";
}

bool BevelTemporalOverlap::armed() const
{
  const thread_scoped_lock lock(mutex_);
  return armed_;
}

bool BevelTemporalOverlap::started() const
{
  const thread_scoped_lock lock(mutex_);
  return started_;
}

void BevelTemporalOverlap::armed_range(
    int &output_first, int &output_last, int &bake_first, int &bake_last, size_t &budget) const
{
  const thread_scoped_lock lock(mutex_);
  output_first = arm_output_first_;
  output_last = arm_output_last_;
  bake_first = arm_bake_first_;
  bake_last = arm_bake_last_;
  budget = arm_budget_;
}

void BevelTemporalOverlap::start(const BevelOverlapSetup &setup)
{
  const thread_scoped_lock lock(mutex_);
  /* M2: only an armed, not yet started worker starts (a record after `discard` does nothing). */
  if (started_ || !armed_) {
    return;
  }
  setup_ = setup;
  if (setup_.threads <= 0) {
    setup_.threads = BEVEL_TEMPORAL_OVERLAP_THREADS;
  }
  started_ = true;
  next_ = setup.output_first;
  done_count_ = spill_count_ = taken_ = paused_at_ = 0;
  computed_.clear();
  error_.clear();
  held_bytes_ = peak_bytes_ = last_bytes_ = 0;
  worker_seconds_ = denoise_wait_seconds_ = served_seconds_ = 0.0;
  served_ = served_bake_ = 0;
  baked_final_ = false;
  dirty_ = true;
  worker_ = make_unique<thread>([this] { run(); });
}

void BevelTemporalOverlap::notify_baked()
{
  const thread_scoped_lock lock(mutex_);
  dirty_ = true;
  cond_.notify_all();
}

void BevelTemporalOverlap::set_baked(const set<int> &baked)
{
  const thread_scoped_lock lock(mutex_);
  baked_ = baked;
  cond_.notify_all();
}

void BevelTemporalOverlap::bake_finished()
{
  const thread_scoped_lock lock(mutex_);
  bake_finished_ = true;
  dirty_ = true;
  cond_.notify_all();
}

void BevelTemporalOverlap::refresh_baked(thread_scoped_lock &lock)
{
  if (!dirty_) {
    return;
  }
  if (!setup_.read_baked) {
    /* `set_baked` feeds the frames (tests): the bake's end is final at once. */
    dirty_ = false;
    baked_final_ = bake_finished_;
    return;
  }
  dirty_ = false;
  const std::function<bool(set<int> &, bool)> read = setup_.read_baked;
  const bool bake_finished = bake_finished_;
  lock.unlock();
  set<int> baked;
  const bool ok = read(baked, bake_finished);
  lock.lock();
  if (ok) {
    baked_ = std::move(baked);
    /* N1: only a read made after the bake makes every frame ready (a read in flight when the
     * bake ended returns the bake-time set; `bake_finished` set `dirty_` again for the next). */
    baked_final_ = baked_final_ || bake_finished;
  }
  else if (bake_finished && !failed_) {
    /* Without the final set the kept frames are unknown: the replay computes the rest. */
    failed_ = true;
    error_ = "cannot read the temporal manifest after the bake";
    LOG_WARNING << "Bevel temporal overlap: " << error_ << "; the replay computes the rest";
    cond_.notify_all();
  }
}

bool BevelTemporalOverlap::frame_ready_locked(const int t) const
{
  return baked_final_ ||
         bevel_temporal_overlap_ready(t, setup_.reach, setup_.bake_first, setup_.bake_last, baked_);
}

bool BevelTemporalOverlap::disk_ok(const size_t bytes) const
{
  if (g_test_refuse_disk) {
    return false;
  }
  if (setup_.disk_ok) {
    return setup_.disk_ok(setup_.spill_dir, bytes);
  }
  std::error_code ec;
  const std::filesystem::path dir = fs_path(path_dirname(setup_.spill_dir));
  const std::filesystem::space_info space = std::filesystem::space(dir, ec);
  return !ec && space.available >= bytes + BEVEL_TEMPORAL_OVERLAP_DISK_RESERVE;
}

bool BevelTemporalOverlap::denoise_many(
    vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch, string *error)
{
  vector<DenoiseRequest> requests(batch.size());
  thread_scoped_lock lock(mutex_);
  const double t0 = time_dt();
  for (size_t i = 0; i < batch.size(); i++) {
    requests[i].buffers = batch[i].first;
    requests[i].params = batch[i].second;
    requests_.push_back(&requests[i]);
  }
  cond_.notify_all();
  auto all_done = [&] {
    return std::all_of(
        requests.begin(), requests.end(), [](const DenoiseRequest &r) { return r.done; });
  };
  while (!all_done() && !stop_) {
    cond_.wait(lock);
  }
  denoise_wait_seconds_ += time_dt() - t0;
  if (!all_done()) {
    /* Stopped: nothing else touches a request once it is out of the queue. */
    for (DenoiseRequest &r : requests) {
      requests_.erase(std::remove(requests_.begin(), requests_.end(), &r), requests_.end());
    }
    while (serving_) {
      cond_.wait(lock);
    }
    if (error) {
      error->clear();
    }
    return false;
  }
  for (const DenoiseRequest &r : requests) {
    if (!r.ok) {
      if (error) {
        *error = r.error;
      }
      return false;
    }
  }
  return true;
}

void BevelTemporalOverlap::serve_locked(thread_scoped_lock &lock,
                                        const BevelOverlapServeFn &serve,
                                        const bool bake)
{
  while (!requests_.empty() && !stop_ && !serving_) {
    DenoiseRequest *request = requests_.front();
    requests_.pop_front();
    serving_ = true;
    lock.unlock();
    const double t0 = time_dt();
    string error;
    const bool ok = serve(*request->buffers, *request->params, &error);
    const double seconds = time_dt() - t0;
    lock.lock();
    request->ok = ok;
    request->error = error;
    request->done = true;
    serving_ = false;
    served_++;
    served_bake_ += bake ? 1 : 0;
    served_seconds_ += seconds;
    cond_.notify_all();
  }
}

void BevelTemporalOverlap::check_float_mode_locked(const char *where)
{
  const BevelFloatMode mode = BevelFloatMode::current();
  if (float_mode_mismatch_ || !mode.known() || mode.is_blender()) {
    return;
  }
  float_mode_mismatch_ = true;
  LOG_WARNING << "Bevel temporal overlap: " << where << " runs with float mode " << mode.bits
              << ", not flush-to-zero and denormals-are-zero as the worker does; frames "
                 "blended during the bake may differ from the replay's at subnormal level";
}

void BevelTemporalOverlap::serve(const BevelOverlapServeFn &serve, const bool bake)
{
  thread_scoped_lock lock(mutex_);
  if (!started_) {
    return;
  }
  /* The render thread the replay runs on too. */
  check_float_mode_locked(bake ? "the bake's render thread" : "the replay's render thread");
  serve_locked(lock, serve, bake);
}

void BevelTemporalOverlap::run()
{
  /* Set Blender's float mode first: the task arena captures the float settings of the thread that
   * initialises it, and every parallel body in it runs with them. */
  const bool float_mode_set = BevelFloatMode::set_blender();
  lower_thread_priority();
  thread_scoped_lock lock(mutex_);
  worker_float_mode_ = BevelFloatMode::current().bits;
  if (!float_mode_set || !BevelFloatMode::current().known()) {
    static std::atomic<bool> warned = false;
    if (!warned.exchange(true)) {
      LOG_WARNING << "Bevel temporal overlap: this platform cannot "
                  << (float_mode_set ? "read back" : "set")
                  << " the worker's float mode (flush-to-zero, denormals-are-zero); frames "
                     "blended during the bake may differ from the replay's at subnormal level";
    }
  }
  tbb::task_arena arena(setup_.threads, 1, tbb::task_arena::priority::low);
  arena.initialize();
  Env env(*this);
  bool released = false;
  auto release = [&] {
    if (!released && setup_.release) {
      released = true;
      const std::function<void()> fn = setup_.release;
      lock.unlock();
      fn();
      lock.lock();
    }
  };

  while (true) {
    refresh_baked(lock);
    if (stop_) {
      break;
    }
    if (finished_ || paused_ || failed_ || next_ > setup_.output_last ||
        !frame_ready_locked(next_))
    {
      if (next_ > setup_.output_last && !finished_) {
        finished_ = true;
        LOG_INFO << "Bevel temporal overlap: all output frames computed";
      }
      if (finished_ || paused_ || failed_) {
        release();
      }
      /* A notification during the last read (`bake_finished`, a record) left `dirty_` set: read
       * again instead of waiting for one that already came. `release()` unlocks, so a `discard()`
       * may have set `stop_` meanwhile: never wait past it. */
      if (!dirty_ && !stop_) {
        cond_.wait(lock);
      }
      continue;
    }

    const int t = next_;
    /* The next frame might not fit: spill it if the disk has room, else pause before it. */
    if (held_bytes_ + last_bytes_ > setup_.budget && !disk_ok(last_bytes_)) {
      paused_ = true;
      paused_at_ = t;
      LOG_INFO << "Bevel temporal overlap: paused at frame " << t
               << " (memory budget, no disk room)";
      continue;
    }

    const vector<std::pair<string, string>> pairs = setup_.pairs;
    const BevelOverlapComputeFn compute = setup_.compute;
    computing_ = true;
    lock.unlock();

    const double t0 = time_dt();
    bool ok = true;
    string error;
    vector<std::pair<string, BevelReplayResult>> results;
    for (const auto &[layer, view] : pairs) {
      BevelOverlapJob job;
      job.layer = layer;
      job.view = view;
      job.frame = t;
      BevelReplayResult result;
      arena.execute([&] { ok = compute(job, env, result, &error); });
      if (!ok) {
        break;
      }
      results.emplace_back(key(layer, view, t), std::move(result));
    }
    const double seconds = time_dt() - t0;

    lock.lock();
    computing_ = false;
    cond_.notify_all();
    worker_seconds_ += seconds;
    if (stop_) {
      break;
    }
    if (!ok) {
      failed_ = true;
      error_ = error.empty() ? string("cancelled") : error;
      LOG_WARNING << "Bevel temporal overlap: frame " << t << " failed: " << error_
                  << "; the replay computes it";
      continue;
    }
    size_t bytes = 0;
    bool kept = true;
    for (auto &[k, r] : results) {
      const size_t b = r.bytes();
      bytes += b;
      if (held_bytes_ + b <= setup_.budget) {
        held_bytes_ += b;
        held_[k] = std::move(r);
        continue;
      }
      /* Past the budget: a spill file, or the replay computes the frame. */
      if (disk_ok(b)) {
        std::error_code ec;
        std::filesystem::create_directories(fs_path(setup_.spill_dir), ec);
        const string path = path_join(setup_.spill_dir,
                                      string_printf("spill_%d_%d.bin", t, spill_count_));
        lock.unlock();
        const bool written = write_spill(path, r);
        lock.lock();
        if (written) {
          spilled_[k] = path;
          spill_count_++;
          continue;
        }
      }
      kept = false;
    }
    peak_bytes_ = std::max(peak_bytes_, held_bytes_);
    last_bytes_ = bytes;
    if (!kept) {
      /* Drop what was kept of the frame: the replay computes it whole. */
      for (auto &[k, r] : results) {
        const auto h = held_.find(k);
        if (h != held_.end()) {
          held_bytes_ -= std::min(held_bytes_, h->second.bytes());
          held_.erase(h);
        }
        const auto s = spilled_.find(k);
        if (s != spilled_.end()) {
          path_remove(s->second);
          spilled_.erase(s);
          spill_count_--;
        }
      }
      paused_ = true;
      paused_at_ = t;
      LOG_INFO << "Bevel temporal overlap: paused at frame " << t << " (cannot hold or spill)";
      continue;
    }
    done_count_++;
    computed_.push_back(t);
    next_ = t + 1;
    LOG_INFO << "Bevel temporal overlap: frame " << t << " computed in " << seconds << " s, "
             << (held_bytes_ >> 20) << " MiB held, " << spilled_.size() << " spilled";
  }
  release();
  cond_.notify_all();
}

bool BevelTemporalOverlap::take(const string &layer,
                                const string &view,
                                const int frame,
                                const string &settings_hash,
                                const int mode,
                                const BevelOverlapServeFn &serve,
                                Progress *progress,
                                BevelReplayResult &out)
{
  /* M7: a result of other settings or another mode is never handed over. */
  auto matches = [&](const BevelReplayResult &r) {
    if (r.settings_hash == settings_hash && r.mode == mode) {
      return true;
    }
    LOG_WARNING << "Bevel temporal overlap: frame " << frame << " of " << layer
                << " was computed for other settings; the replay computes it";
    return false;
  };
  thread_scoped_lock lock(mutex_);
  if (!started_ || frame < setup_.output_first || frame > setup_.output_last) {
    return false;
  }
  const string k = key(layer, view, frame);
  /* The queued denoises first, on every call: the tail of the run overlaps the replay's output
   * work instead of waiting for a frame the worker has not finished. */
  serve_locked(lock, serve, false);
  while (true) {
    const auto h = held_.find(k);
    if (h != held_.end()) {
      out = std::move(h->second);
      held_bytes_ -= std::min(held_bytes_, out.bytes());
      held_.erase(h);
      if (!matches(out)) {
        return false;
      }
      taken_++;
      return true;
    }
    const auto s = spilled_.find(k);
    if (s != spilled_.end()) {
      const string path = s->second;
      spilled_.erase(s);
      lock.unlock();
      const bool ok = read_spill(path, out);
      path_remove(path);
      lock.lock();
      if (!ok) {
        LOG_WARNING << "Bevel temporal overlap: cannot read " << path << "; the replay computes "
                    << "frame " << frame;
        return false;
      }
      if (!matches(out)) {
        return false;
      }
      taken_++;
      return true;
    }
    const bool stopped = stop_ || ((failed_ || paused_) && !computing_) || !worker_;
    if (stopped || frame < next_ || (progress && progress->get_cancel())) {
      return false;
    }
    serve_locked(lock, serve, false);
    cond_.wait_for(lock, std::chrono::milliseconds(50));
  }
}

void BevelTemporalOverlap::stop_and_join(thread_scoped_lock &lock)
{
  stop_ = true;
  cond_.notify_all();
  unique_ptr<thread> worker = std::move(worker_);
  lock.unlock();
  if (worker) {
    worker->join();
  }
  lock.lock();
}

void BevelTemporalOverlap::discard()
{
  thread_scoped_lock lock(mutex_);
  if (!armed_ && !started_ && !worker_) {
    return;
  }
  stop_and_join(lock);
  if (started_) {
    LOG_INFO << "Bevel temporal overlap: discarded (" << done_count_ << " computed, " << taken_
             << " taken, " << spill_count_ << " spilled, peak " << (peak_bytes_ >> 20)
             << " MiB)";
  }
  if (!setup_.spill_dir.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(fs_path(setup_.spill_dir), ec);
  }
  armed_ = false;
  started_ = false;
  setup_ = BevelOverlapSetup();
  baked_.clear();
  dirty_ = false;
  bake_finished_ = false;
  baked_final_ = false;
  held_.clear();
  spilled_.clear();
  held_bytes_ = 0;
  paused_ = false;
  failed_ = false;
  finished_ = false;
  computing_ = false;
  requests_.clear();
  stop_ = false;
  /* Kept for `status` until the next start: counters, peak, error and the computed frames. */
}

BevelTemporalOverlap::Status BevelTemporalOverlap::status() const
{
  const thread_scoped_lock lock(mutex_);
  Status s;
  s.armed = armed_;
  s.worker_alive = worker_ != nullptr;
  s.done = done_count_;
  s.spilled = spill_count_;
  s.paused_at = paused_at_;
  s.taken = taken_;
  s.failed = failed_ || !error_.empty();
  s.error = error_;
  s.held_bytes = held_bytes_;
  s.peak_bytes = peak_bytes_;
  s.worker_seconds = worker_seconds_;
  s.denoise_wait_seconds = denoise_wait_seconds_;
  s.served = served_;
  s.served_bake = served_bake_;
  s.served_seconds = served_seconds_;
  s.computed = computed_;
  s.worker_float_mode = worker_float_mode_;
  s.float_mode_mismatch = float_mode_mismatch_;
  return s;
}

CCL_NAMESPACE_END
