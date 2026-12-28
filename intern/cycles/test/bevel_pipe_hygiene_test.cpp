/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-1 -- Persistent Data VRAM hygiene: the frame-end transient free policy. */

#include <cstdlib>
#include <cstring>
#include <string>

#include <gtest/gtest.h>

#include "device/bevel_vram_budget.h"
#include "integrator/bevel_pipe_hygiene.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;
constexpr size_t TOTAL_3080 = 10 * GiB;

void bevel_set_env(const char *name, const char *value)
{
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) {
    setenv(name, value, 1);
  }
  else {
    unsetenv(name);
  }
#endif
}

/* Unsets `BEVEL_PIPE_HYGIENE_ALWAYS` for the test's lifetime and restores it after. */
class BevelAlwaysEnvGuard {
 public:
  BevelAlwaysEnvGuard()
  {
    const char *value = getenv("BEVEL_PIPE_HYGIENE_ALWAYS");
    had_ = value != nullptr;
    if (had_) {
      saved_ = value;
    }
    bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  }
  ~BevelAlwaysEnvGuard()
  {
    bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", had_ ? saved_.c_str() : nullptr);
  }

 private:
  bool had_ = false;
  std::string saved_;
};

/* A 3080 at a frame end with room to spare: 6 GiB free, the next frame needs about 3.4 GiB. */
BevelVramState bevel_roomy_state()
{
  BevelVramState s;
  s.total = TOTAL_3080;
  s.free = 6 * GiB;
  s.next_buffers_bytes = 0; /* Still allocated. */
  s.pool_bytes = 640 * MiB;
  s.denoiser_scratch = 900 * MiB;
  return s;
}

bool bevel_name_has(const char *name, const char *part)
{
  return name != nullptr && strstr(name, part) != nullptr;
}

}  // namespace

TEST(BevelPipeHygiene, AllowlistExcludesDenoiser)
{
  const std::vector<BevelPipeTransientEntry> allowlist = bevel_pipe_transient_allowlist();
  const std::vector<const char *> never = bevel_pipe_transient_never_freed();

  /* Buffers that must be released by the transient free. */
  bool has_buffers = false, has_states = false, has_scratch = false, has_display = false,
       has_denoise_work_buffers = false;
  for (const BevelPipeTransientEntry &entry : allowlist) {
    ASSERT_NE(entry.owner, nullptr);
    ASSERT_NE(entry.member, nullptr);
    has_buffers |= entry.kind == BEVEL_PIPE_TRANSIENT_RENDER_BUFFERS;
    has_states |= entry.kind == BEVEL_PIPE_TRANSIENT_PATH_STATES &&
                  strcmp(entry.member, "integrator_state_soa_") == 0;
    has_scratch |= entry.kind == BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH;
    has_display |= entry.kind == BEVEL_PIPE_TRANSIENT_DISPLAY_SCRATCH;
    has_denoise_work_buffers |= entry.kind == BEVEL_PIPE_TRANSIENT_DENOISE_WORK_BUFFERS;

    /* Never the denoiser, the CPU fallback device or Block 3's members. */
    EXPECT_FALSE(bevel_name_has(entry.member, "denoiser")) << entry.member;
    EXPECT_FALSE(bevel_name_has(entry.owner, "Denoiser")) << entry.owner;
    EXPECT_FALSE(bevel_name_has(entry.member, "cpu_device")) << entry.member;
    EXPECT_FALSE(bevel_name_has(entry.member, "bevel_host_device")) << entry.member;
    EXPECT_FALSE(bevel_name_has(entry.member, "bevel_full_buffers")) << entry.member;
    /* The big-tile denoise work only through its buffers, never the object. */
    EXPECT_STRNE(entry.member, "big_tile_denoise_work_") << "the object must be kept";
    for (const char *excluded : never) {
      EXPECT_STRNE(entry.member, excluded);
    }
  }
  EXPECT_TRUE(has_buffers);
  EXPECT_TRUE(has_states);
  EXPECT_TRUE(has_scratch);
  EXPECT_TRUE(has_display);
  EXPECT_TRUE(has_denoise_work_buffers);

  /* The exclusions are written down. */
  auto never_has = [&](const char *name) {
    for (const char *excluded : never) {
      if (strcmp(excluded, name) == 0) {
        return true;
      }
    }
    return false;
  };
  EXPECT_TRUE(never_has("denoiser_"));
  EXPECT_TRUE(never_has("big_tile_denoise_work_"));
  EXPECT_TRUE(never_has("cpu_device_"));
  EXPECT_TRUE(never_has("bevel_host_device_"));
  EXPECT_TRUE(never_has("bevel_full_buffers_"));
}

TEST(BevelPipeHygiene, ActiveOnlyWithSwitchPersistentDataAndDiscreteVram)
{
  EXPECT_TRUE(bevel_pipe_hygiene_active(true, true, true));
  EXPECT_FALSE(bevel_pipe_hygiene_active(false, true, true));
  EXPECT_FALSE(bevel_pipe_hygiene_active(true, false, true));
  EXPECT_FALSE(bevel_pipe_hygiene_active(true, true, false)); /* CPU, Metal, HIP, oneAPI. */
}

TEST(BevelPipeHygiene, NoFreeWithoutPressure)
{
  const BevelAlwaysEnvGuard guard;
  const BevelVramState s = bevel_roomy_state();
  ASSERT_FALSE(bevel_pipe_under_pressure(s));

  const BevelPipeFrameEndPlan plan = bevel_pipe_frame_end_plan(s);
  EXPECT_TRUE(plan.flush_delayed_frees);
  EXPECT_FALSE(plan.free_transient);
  /* Nothing freed: nothing pending, whatever the work would have released. */
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, 0), 0u);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, 900 * MiB), 0u);
}

TEST(BevelPipeHygiene, FreeUnderPressureSetsPendingRealloc)
{
  const BevelAlwaysEnvGuard guard;

  /* Less free than the reserve. */
  BevelVramState s = bevel_roomy_state();
  s.free = 1500 * MiB;
  ASSERT_TRUE(bevel_pipe_under_pressure(s));
  BevelPipeFrameEndPlan plan = bevel_pipe_frame_end_plan(s);
  EXPECT_TRUE(plan.flush_delayed_frees);
  EXPECT_TRUE(plan.free_transient);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, 1200 * MiB), 1200 * MiB);
  /* Adds to an earlier pending amount (two frees before an allocation), saturating. */
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 100 * MiB, 1200 * MiB), 1300 * MiB);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, size_t(-1) - 1, 1200 * MiB), size_t(-1));

  /* A spill during the frame, with plenty free. */
  s = bevel_roomy_state();
  s.map_host_used_frame_start = 0;
  s.map_host_used = 64 * MiB;
  ASSERT_TRUE(bevel_pipe_under_pressure(s));
  plan = bevel_pipe_frame_end_plan(s);
  EXPECT_TRUE(plan.free_transient);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, 700 * MiB), 700 * MiB);
}

TEST(BevelPipeHygiene, ScratchProbeRearmsWhenDenoiserIsRecreated)
{
  BevelDenoiserScratchState s;
  /* Not armed (hygiene off or not discrete) or a CPU denoiser: never measured. */
  EXPECT_FALSE(s.should_measure(false, true));
  EXPECT_FALSE(s.should_measure(true, false));

  s.on_denoiser_created(); /* OIDN GPU */
  EXPECT_TRUE(s.should_measure(true, true));
  s.record(5 * GiB, 5 * GiB - 724 * MiB);
  EXPECT_EQ(s.bytes, 724 * MiB);
  EXPECT_FALSE(s.should_measure(true, true)); /* Once per denoiser. */

  /* Type change mid-session (OIDN GPU -> OptiX): the old reading no longer applies. */
  s.on_denoiser_created();
  EXPECT_EQ(s.bytes, 0u); /* Fallback until measured. */
  EXPECT_TRUE(s.should_measure(true, true));
  s.record(5 * GiB, 5 * GiB - 484 * MiB);
  EXPECT_EQ(s.bytes, 484 * MiB);
  EXPECT_FALSE(s.should_measure(true, true));

  /* No drop seen: measured, and 0 keeps the fallback. */
  s.on_denoiser_created();
  s.record(5 * GiB, 5 * GiB + 1);
  EXPECT_EQ(s.bytes, 0u);
  EXPECT_FALSE(s.should_measure(true, true));
}

TEST(BevelPipeHygiene, AlwaysEnvFrees)
{
  const BevelAlwaysEnvGuard guard;
  const BevelVramState s = bevel_roomy_state();

  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "1");
  BevelPipeFrameEndPlan plan = bevel_pipe_frame_end_plan(s);
  EXPECT_TRUE(plan.flush_delayed_frees);
  EXPECT_TRUE(plan.free_transient);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, 800 * MiB), 800 * MiB);

  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "0");
  plan = bevel_pipe_frame_end_plan(s);
  EXPECT_FALSE(plan.free_transient);
}

TEST(BevelPipeHygiene, PendingReallocCountsOnlyScratch)
{
  /* What the next frame's budget consumers subtract from free memory after a transient free:
   * only the wavefront / sort / display scratch.
   * - Render buffers: the consumers count them already (pool: pending buffer term; untiled: the
   *   whole full-frame need while `current_buffer_bytes` is 0). Subtracting them again counted
   *   them twice.
   * - Path pool: the consumer sizes the pool itself. */
  BevelPipeFreedBytes freed;
  freed.buffers = 1360 * MiB;
  freed.pool = 2218 * MiB;
  freed.scratch = 12 * MiB;
  EXPECT_EQ(freed.total(), 3590 * MiB);
  EXPECT_EQ(freed.pending_realloc_bytes(), 12 * MiB);

  BevelAlwaysEnvGuard env;
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "1");
  const BevelPipeFrameEndPlan plan = bevel_pipe_frame_end_plan(bevel_roomy_state());
  ASSERT_TRUE(plan.free_transient);
  EXPECT_EQ(bevel_pipe_pending_realloc_after(plan, 0, freed.pending_realloc_bytes()), 12 * MiB);
  BevelVramState next = bevel_roomy_state();
  next.pending_realloc = freed.pending_realloc_bytes();
  EXPECT_EQ(bevel_pipe_free_effective(next), 6 * GiB - 12 * MiB);
}

CCL_NAMESPACE_END
