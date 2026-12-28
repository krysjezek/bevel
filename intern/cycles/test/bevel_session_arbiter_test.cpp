/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-2 -- F12 / rendered-viewport auto-evict: the session arbiter and its pure park
 * eligibility (Phase 0 cases plus the Block 9 rules: render job, pending work, the 2 s grace,
 * unregister during a park, Stock mode). */

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "blender/bevel_pipe_settings.h"
#include "device/bevel_session_arbiter.h"
#include "device/bevel_vram_budget.h"

CCL_NAMESPACE_BEGIN

namespace {

/* A clock the test moves by hand. */
struct BevelFakeClock {
  std::atomic<double> now{100.0};
  BevelSessionArbiter::Clock fn()
  {
    return [this]() { return now.load(); };
  }
};

struct BevelFakeF12 {
  int token = 0;
  std::atomic<int> parks{0};
  std::atomic<int> resumes{0};
  std::atomic<bool> job_running{false};
  std::atomic<bool> pending{false};

  BevelArbiterSession desc(const bool persistent = true)
  {
    BevelArbiterSession s;
    s.id = &token;
    s.discrete_vram = true;
    s.is_background_f12 = true;
    s.is_persistent = persistent;
    s.park_gpu = [this]() { parks.fetch_add(1); };
    s.resume_gpu = [this]() { resumes.fetch_add(1); };
    s.render_job_running = [this]() { return job_running.load(); };
    s.pending_work = [this]() { return pending.load(); };
    return s;
  }
};

BevelArbiterSession bevel_viewport(int *token)
{
  BevelArbiterSession s;
  s.id = token;
  s.discrete_vram = true;
  s.is_background_f12 = false;
  return s;
}

/* Registers `f12`, renders one frame (begin + idle at the clock's time) and moves the clock past
 * the grace. */
void bevel_render_one_frame(BevelSessionArbiter &arbiter, BevelFakeF12 &f12, BevelFakeClock &clock)
{
  arbiter.register_session(f12.desc());
  arbiter.notify_f12_begin(&f12.token, true);
  arbiter.notify_f12_idle(&f12.token, true);
  clock.now = clock.now + BEVEL_ARBITER_IDLE_GRACE_S + 0.5;
}

BevelArbiterParkState bevel_parkable()
{
  BevelArbiterParkState s;
  s.registered = true;
  s.is_background_f12 = true;
  s.is_persistent = true;
  s.active_rendering = false;
  s.parked = false;
  s.idle_since = 10.0;
  return s;
}

}  // namespace

TEST(BevelSessionArbiter, CanParkPureRules)
{
  const double now = 10.0 + BEVEL_ARBITER_IDLE_GRACE_S;
  EXPECT_TRUE(bevel_arbiter_can_park(bevel_parkable(), now, false, false));

  BevelArbiterParkState s = bevel_parkable();
  s.registered = false;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));
  s = bevel_parkable();
  s.is_background_f12 = false;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));
  s = bevel_parkable();
  s.is_persistent = false;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));
  s = bevel_parkable();
  s.active_rendering = true;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));
  s = bevel_parkable();
  s.parked = true;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));
  /* Never finished a frame: nothing of a frame is resident yet, and the render is about to run. */
  s = bevel_parkable();
  s.idle_since = -1.0;
  EXPECT_FALSE(bevel_arbiter_can_park(s, now, false, false));

  EXPECT_FALSE(bevel_arbiter_can_park(bevel_parkable(), now, true, false));
  EXPECT_FALSE(bevel_arbiter_can_park(bevel_parkable(), now, false, true));
  EXPECT_FALSE(bevel_arbiter_can_park(bevel_parkable(), now - 0.001, false, false));
}

TEST(BevelSessionArbiter, RegistersOnlyDiscreteVram)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  BevelArbiterSession desc = f12.desc();
  desc.discrete_vram = false; /* Metal, CPU, HIP, oneAPI. */
  EXPECT_FALSE(arbiter.register_session(desc));
  int vp_token = 0;
  BevelArbiterSession vp = bevel_viewport(&vp_token);
  vp.discrete_vram = false;
  EXPECT_FALSE(arbiter.register_session(vp));
  arbiter.notify_f12_begin(&f12.token, true);
  arbiter.notify_f12_idle(&f12.token, true);
  clock.now = clock.now + 10.0;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(arbiter.notify_viewport_active_unregistered(), 0);
  EXPECT_EQ(arbiter.registered_count(), 0u);
  EXPECT_EQ(f12.parks.load(), 0);
  EXPECT_EQ(f12.resumes.load(), 0);
}

TEST(BevelSessionArbiter, ParksIdleF12OnViewportAndResumesOnF12Begin)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  EXPECT_TRUE(arbiter.register_session(f12.desc()));
  /* Updating a registered session is not a new registration. */
  EXPECT_FALSE(arbiter.register_session(f12.desc()));
  arbiter.notify_f12_begin(&f12.token, true);
  arbiter.notify_f12_idle(&f12.token, true);
  clock.now = clock.now + BEVEL_ARBITER_IDLE_GRACE_S + 0.5;

  /* A viewport registering parks the idle F12 Persistent Data session. */
  int vp_token = 0;
  EXPECT_TRUE(arbiter.register_session(bevel_viewport(&vp_token)));
  EXPECT_EQ(f12.parks.load(), 1);
  EXPECT_TRUE(arbiter.is_parked(&f12.token));
  EXPECT_EQ(arbiter.parked_count(), 1u);

  /* Idempotent: no second park. */
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 1);

  /* The next F12 resumes once. */
  arbiter.notify_f12_begin(&f12.token, true);
  EXPECT_EQ(f12.resumes.load(), 1);
  EXPECT_FALSE(arbiter.is_parked(&f12.token));

  /* While rendering, never parked. */
  clock.now = clock.now + 10.0;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 1);

  /* Idle again and past the grace: parked again. */
  arbiter.notify_f12_idle(&f12.token, true);
  clock.now = clock.now + BEVEL_ARBITER_IDLE_GRACE_S;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 1);
  EXPECT_EQ(f12.parks.load(), 2);

  arbiter.unregister_session(&vp_token);
  arbiter.unregister_session(&f12.token);
  EXPECT_EQ(arbiter.registered_count(), 0u);
}

TEST(BevelSessionArbiter, NotifyFromUnregisteredOrF12IsNoOp)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  BevelFakeF12 other;
  bevel_render_one_frame(arbiter, f12, clock);
  bevel_render_one_frame(arbiter, other, clock);
  /* An F12 session is not a viewport; an unknown id is not either. */
  EXPECT_EQ(arbiter.notify_viewport_active(&other.token), 0);
  int unknown = 0;
  EXPECT_EQ(arbiter.notify_viewport_active(&unknown), 0);
  EXPECT_EQ(arbiter.notify_viewport_active(nullptr), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  EXPECT_EQ(other.parks.load(), 0);
}

TEST(BevelSessionArbiter, NonPersistentF12IsNotParked)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  arbiter.register_session(f12.desc(false));
  arbiter.notify_f12_begin(&f12.token, false);
  arbiter.notify_f12_idle(&f12.token, false);
  clock.now = clock.now + 10.0;
  int vp_token = 0;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 0);
}

TEST(BevelSessionArbiter, NeverIdleIsNotParked)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  /* Registered by the session's creation, no frame finished yet. */
  arbiter.register_session(f12.desc());
  clock.now = clock.now + 10.0;
  int vp_token = 0;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 0);
}

TEST(BevelSessionArbiter, GraceTwoSeconds)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  arbiter.register_session(f12.desc());
  arbiter.notify_f12_begin(&f12.token, true);
  clock.now = 50.0;
  arbiter.notify_f12_idle(&f12.token, true);
  int vp_token = 0;
  clock.now = 51.0;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(f12.parks.load(), 0);
  clock.now = 50.0 + BEVEL_ARBITER_IDLE_GRACE_S - 0.01;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  clock.now = 50.0 + BEVEL_ARBITER_IDLE_GRACE_S;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 1);
  EXPECT_EQ(f12.parks.load(), 1);
}

TEST(BevelSessionArbiter, NoParkDuringRenderJob)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  /* Between frames of a Ctrl+F12 animation: the session is idle, the render job is not. */
  bevel_render_one_frame(arbiter, f12, clock);
  f12.job_running = true;
  int vp_token = 0;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(arbiter.notify_viewport_active_unregistered(), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  EXPECT_FALSE(arbiter.is_parked(&f12.token));
  /* The job ended. */
  f12.job_running = false;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 1);
  EXPECT_EQ(f12.parks.load(), 1);
}

TEST(BevelSessionArbiter, NoParkWithPendingWork)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  /* In-memory frames still to write, or a temporal bake/replay run mid-way. */
  bevel_render_one_frame(arbiter, f12, clock);
  f12.pending = true;
  int vp_token = 0;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  f12.pending = false;
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 1);
  EXPECT_EQ(f12.parks.load(), 1);
}

TEST(BevelSessionArbiter, DebugViewportActiveParksWithoutRegistering)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  bevel_render_one_frame(arbiter, f12, clock);
  EXPECT_EQ(arbiter.registered_count(), 1u);
  EXPECT_EQ(arbiter.notify_viewport_active_unregistered(), 1);
  EXPECT_EQ(arbiter.registered_count(), 1u);
  EXPECT_EQ(f12.parks.load(), 1);
  EXPECT_EQ(arbiter.notify_viewport_active_unregistered(), 0);
}

TEST(BevelSessionArbiter, UnregisterDuringPark)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  int f12_token = 0;

  std::mutex m;
  std::condition_variable cv;
  bool park_entered = false;
  bool release_park = false;
  std::atomic<bool> park_done{false};
  std::atomic<bool> unregistered{false};
  std::atomic<int> callbacks_after_unregister{0};

  BevelArbiterSession f12;
  f12.id = &f12_token;
  f12.discrete_vram = true;
  f12.is_background_f12 = true;
  f12.is_persistent = true;
  f12.park_gpu = [&]() {
    if (unregistered.load()) {
      callbacks_after_unregister.fetch_add(1);
    }
    std::unique_lock<std::mutex> lock(m);
    park_entered = true;
    cv.notify_all();
    cv.wait(lock, [&]() { return release_park; });
    park_done = true;
  };
  f12.resume_gpu = [&]() {
    if (unregistered.load()) {
      callbacks_after_unregister.fetch_add(1);
    }
  };
  arbiter.register_session(f12);
  arbiter.notify_f12_begin(&f12_token, true);
  arbiter.notify_f12_idle(&f12_token, true);
  clock.now = clock.now + 10.0;

  std::thread parker([&]() { arbiter.notify_viewport_active_unregistered(); });
  {
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&]() { return park_entered; });
  }

  /* The session is destroyed while its park runs: unregister waits for the park to return. */
  std::atomic<bool> unregister_returned{false};
  std::thread destroyer([&]() {
    arbiter.unregister_session(&f12_token);
    unregister_returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_FALSE(unregister_returned.load());
  {
    std::lock_guard<std::mutex> lock(m);
    release_park = true;
  }
  cv.notify_all();
  destroyer.join();
  parker.join();
  EXPECT_TRUE(park_done.load());
  EXPECT_TRUE(unregister_returned.load());
  unregistered = true;

  /* Nothing reaches the destroyed session afterwards. */
  arbiter.notify_f12_begin(&f12_token, true);
  arbiter.notify_f12_idle(&f12_token, true);
  clock.now = clock.now + 10.0;
  arbiter.notify_viewport_active_unregistered();
  EXPECT_EQ(callbacks_after_unregister.load(), 0);
  EXPECT_EQ(arbiter.registered_count(), 0u);
}

TEST(BevelSessionArbiter, ConcurrentParkResumeAndUnregister)
{
  BevelFakeClock clock;
  clock.now = 1000.0;
  BevelSessionArbiter arbiter(clock.fn());
  constexpr int kCycles = 150;
  std::atomic<bool> callback_after_unregister{false};
  int f12_token = 10;
  int vp_token = 20;
  std::atomic<bool> f12_alive{false};

  std::thread f12_thread([&]() {
    for (int i = 0; i < kCycles; ++i) {
      f12_alive.store(true);
      BevelArbiterSession f12;
      f12.id = &f12_token;
      f12.discrete_vram = true;
      f12.is_background_f12 = true;
      f12.is_persistent = true;
      f12.park_gpu = [&]() {
        if (!f12_alive.load()) {
          callback_after_unregister = true;
        }
      };
      f12.resume_gpu = [&]() {
        if (!f12_alive.load()) {
          callback_after_unregister = true;
        }
      };
      arbiter.register_session(f12);
      arbiter.notify_f12_begin(&f12_token, true);
      arbiter.notify_f12_idle(&f12_token, true);
      /* Past the grace for the viewport thread. */
      clock.now = clock.now + BEVEL_ARBITER_IDLE_GRACE_S + 1.0;
      arbiter.notify_f12_begin(&f12_token, true);
      arbiter.notify_f12_idle(&f12_token, true);
      arbiter.unregister_session(&f12_token);
      f12_alive.store(false);
    }
  });
  std::thread vp_thread([&]() {
    for (int i = 0; i < kCycles; ++i) {
      arbiter.register_session(bevel_viewport(&vp_token));
      arbiter.notify_viewport_active(&vp_token);
      arbiter.unregister_session(&vp_token);
    }
  });
  f12_thread.join();
  vp_thread.join();
  EXPECT_FALSE(callback_after_unregister.load());
  EXPECT_EQ(arbiter.registered_count(), 0u);
}

TEST(BevelSessionArbiter, NoRegisterInStockMode)
{
  BevelPipeSettings raw;
  raw.auto_evict = true;
  /* Stock mode: the switch reads as off, so no session registers. */
  const BevelPipeSettings stock = bevel_pipe_settings_resolve(false, raw);
  EXPECT_FALSE(bevel_arbiter_should_register(stock.auto_evict, false, true));
  const BevelPipeSettings bevel = bevel_pipe_settings_resolve(true, raw);
  EXPECT_TRUE(bevel_arbiter_should_register(bevel.auto_evict, false, true));
  /* Material previews and non-discrete devices never register. */
  EXPECT_FALSE(bevel_arbiter_should_register(bevel.auto_evict, true, true));
  DeviceInfo metal;
  metal.type = DEVICE_METAL;
  EXPECT_FALSE(
      bevel_arbiter_should_register(bevel.auto_evict, false, bevel_pipe_is_discrete_vram(metal)));
  DeviceInfo optix;
  optix.type = DEVICE_OPTIX;
  EXPECT_TRUE(
      bevel_arbiter_should_register(bevel.auto_evict, false, bevel_pipe_is_discrete_vram(optix)));
  /* Off in Bevel mode: no registration either. */
  EXPECT_FALSE(bevel_arbiter_should_register(false, false, true));
}

/* A park refused only by the grace window is retried by the viewport's redraw poll, with no
 * further sync. */
TEST(BevelSessionArbiter, DeferredParkAfterGraceOnDraw)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  arbiter.register_session(f12.desc());
  arbiter.notify_f12_begin(&f12.token, true);
  clock.now = 200.0;
  arbiter.notify_f12_idle(&f12.token, true);

  /* The viewport unpauses right after F12 and syncs once, inside the grace. */
  int vp_token = 0;
  clock.now = 200.1;
  arbiter.register_session(bevel_viewport(&vp_token));
  EXPECT_EQ(f12.parks.load(), 0);
  /* Redraws before the deadline do nothing. */
  clock.now = 200.0 + BEVEL_ARBITER_IDLE_GRACE_S - 0.01;
  EXPECT_EQ(arbiter.poll_deferred(), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  /* The first redraw after it parks. */
  clock.now = 200.0 + BEVEL_ARBITER_IDLE_GRACE_S + 0.01;
  EXPECT_EQ(arbiter.poll_deferred(), 1);
  EXPECT_EQ(f12.parks.load(), 1);
  /* Done: nothing pending. */
  EXPECT_EQ(arbiter.poll_deferred(), 0);
  EXPECT_EQ(f12.parks.load(), 1);
}

TEST(BevelSessionArbiter, DeferredParkStillHonoursTheRules)
{
  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  arbiter.register_session(f12.desc());
  arbiter.notify_f12_begin(&f12.token, true);
  arbiter.notify_f12_idle(&f12.token, true);
  int vp_token = 0;
  arbiter.register_session(bevel_viewport(&vp_token));
  /* A new frame began before the deadline: the poll must not park it. */
  arbiter.notify_f12_begin(&f12.token, true);
  clock.now = clock.now + 10.0;
  EXPECT_EQ(arbiter.poll_deferred(), 0);
  EXPECT_EQ(f12.parks.load(), 0);

  /* Deferred, then the viewport goes away: no park on its behalf. */
  arbiter.notify_f12_idle(&f12.token, true);
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  arbiter.unregister_session(&vp_token);
  clock.now = clock.now + 10.0;
  EXPECT_EQ(arbiter.poll_deferred(), 0);
  EXPECT_EQ(f12.parks.load(), 0);
}

/* A viewport parks only F12 sessions that share one of its GPUs. */
TEST(BevelSessionArbiter, SameDeviceOnly)
{
  EXPECT_TRUE(bevel_arbiter_shares_device({"CUDA_0"}, {"CUDA_0"}));
  EXPECT_FALSE(bevel_arbiter_shares_device({"CUDA_0"}, {"CUDA_1"}));
  EXPECT_TRUE(bevel_arbiter_shares_device({"CUDA_0", "CUDA_1"}, {"CUDA_1"}));
  /* Unknown (the debug viewport): assumed shared. */
  EXPECT_TRUE(bevel_arbiter_shares_device({}, {"CUDA_1"}));

  DeviceInfo multi;
  multi.type = DEVICE_MULTI;
  DeviceInfo cpu;
  cpu.type = DEVICE_CPU;
  cpu.id = "CPU";
  DeviceInfo gpu;
  gpu.type = DEVICE_OPTIX;
  gpu.id = "OPTIX_A";
  multi.multi_devices = {cpu, gpu};
  const std::vector<std::string> ids = bevel_arbiter_device_ids(multi);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], "OPTIX_A");

  BevelFakeClock clock;
  BevelSessionArbiter arbiter(clock.fn());
  BevelFakeF12 f12;
  BevelArbiterSession desc = f12.desc();
  desc.device_ids = {"OPTIX_A"};
  arbiter.register_session(desc);
  arbiter.notify_f12_begin(&f12.token, true);
  arbiter.notify_f12_idle(&f12.token, true);
  clock.now = clock.now + 10.0;
  int vp_token = 0;
  BevelArbiterSession vp = bevel_viewport(&vp_token);
  vp.device_ids = {"OPTIX_B"};
  arbiter.register_session(vp);
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 0);
  EXPECT_EQ(f12.parks.load(), 0);
  vp.device_ids = {"OPTIX_A"};
  arbiter.register_session(vp); /* An update (e.g. the device changed). */
  EXPECT_EQ(arbiter.notify_viewport_active(&vp_token), 1);
  EXPECT_EQ(f12.parks.load(), 1);
}

/* A CUDA viewport and an OptiX F12 session on the same card share one physical GPU. */
TEST(BevelSessionArbiter, CudaAndOptixOnOneCardMatch)
{
  DeviceInfo cuda;
  cuda.type = DEVICE_CUDA;
  cuda.id = "CUDA_NVIDIA GeForce RTX 3080_0000:01:00";
  DeviceInfo optix;
  optix.type = DEVICE_OPTIX;
  optix.id = "CUDA_NVIDIA GeForce RTX 3080_0000:01:00_OptiX";
  DeviceInfo other;
  other.type = DEVICE_OPTIX;
  other.id = "CUDA_NVIDIA GeForce RTX 3080_0000:02:00_OptiX";
  EXPECT_EQ(bevel_arbiter_device_ids(cuda), bevel_arbiter_device_ids(optix));
  EXPECT_TRUE(bevel_arbiter_shares_device(bevel_arbiter_device_ids(cuda),
                                          bevel_arbiter_device_ids(optix)));
  EXPECT_FALSE(bevel_arbiter_shares_device(bevel_arbiter_device_ids(cuda),
                                           bevel_arbiter_device_ids(other)));
  EXPECT_EQ(bevel_arbiter_physical_id("_OptiX"), "_OptiX");
}

CCL_NAMESPACE_END
