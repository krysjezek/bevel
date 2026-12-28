/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-0 -- shared VRAM budget helper and the PIPE settings resolution. */

#include <cstdlib>

#include <gtest/gtest.h>

#include "blender/bevel_pipe_settings.h"
#include "device/bevel_vram_budget.h"
#include "integrator/bevel_path_pool.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;
constexpr size_t TOTAL_3080 = 10 * GiB;

DeviceInfo bevel_device(const DeviceType type)
{
  DeviceInfo info;
  info.type = type;
  return info;
}

DeviceInfo bevel_multi(const DeviceType a, const DeviceType b)
{
  DeviceInfo info;
  info.type = DEVICE_MULTI;
  info.multi_devices.push_back(bevel_device(a));
  info.multi_devices.push_back(bevel_device(b));
  return info;
}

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

/* A 3080 with room to spare: 6 GiB free, the frame needs about 3.4 GiB. */
BevelVramState bevel_roomy_state()
{
  BevelVramState s;
  s.total = TOTAL_3080;
  s.free = 6 * GiB;
  s.next_buffers_bytes = 700 * MiB;
  s.pool_bytes = 640 * MiB;
  s.denoiser_scratch = 900 * MiB;
  return s;
}

}  // namespace

TEST(BevelVramBudget, DiscretePredicate)
{
  EXPECT_TRUE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_CUDA)));
  EXPECT_TRUE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_OPTIX)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_METAL)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_CPU)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_HIP)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_ONEAPI)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_device(DEVICE_NONE)));
  /* Multi-device: every non-CPU sub-device must be CUDA/OptiX. */
  EXPECT_TRUE(bevel_pipe_is_discrete_vram(bevel_multi(DEVICE_CUDA, DEVICE_CPU)));
  EXPECT_TRUE(bevel_pipe_is_discrete_vram(bevel_multi(DEVICE_OPTIX, DEVICE_CUDA)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_multi(DEVICE_CUDA, DEVICE_METAL)));
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_multi(DEVICE_HIP, DEVICE_CUDA)));
  /* No GPU at all is not discrete VRAM. */
  EXPECT_FALSE(bevel_pipe_is_discrete_vram(bevel_multi(DEVICE_CPU, DEVICE_CPU)));
}

TEST(BevelVramBudget, FrameReserveSums)
{
  BevelVramState s = bevel_roomy_state();
  /* 10 GiB total: the Block 1 base reserve is 1 GiB. */
  ASSERT_EQ(bevel_path_pool_reserve_bytes(TOTAL_3080), GiB);
  EXPECT_EQ(bevel_pipe_frame_reserve(s), 700 * MiB + 640 * MiB + 900 * MiB + GiB);
  /* Unknown denoiser scratch: the OIDN retry cap stands in for it. */
  EXPECT_EQ(BEVEL_DENOISER_SCRATCH_FALLBACK, 768 * MiB);
  s.denoiser_scratch = 0;
  EXPECT_EQ(bevel_pipe_frame_reserve(s), 700 * MiB + 640 * MiB + 768 * MiB + GiB);
  /* Large cards: the base reserve is 10 % of total. */
  s.total = 24 * GiB;
  EXPECT_EQ(bevel_pipe_frame_reserve(s),
            700 * MiB + 640 * MiB + 768 * MiB + bevel_path_pool_reserve_bytes(24 * GiB));
  /* Buffers still allocated (0) count nothing. */
  s.next_buffers_bytes = 0;
  s.pool_bytes = 0;
  EXPECT_EQ(bevel_pipe_frame_reserve(s), 768 * MiB + bevel_path_pool_reserve_bytes(24 * GiB));
}

TEST(BevelVramBudget, PressureByFreeOrSpill)
{
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  BevelVramState s = bevel_roomy_state();
  const size_t reserve = bevel_pipe_frame_reserve(s);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  /* Exactly the reserve free is enough. */
  s.free = reserve;
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  /* One byte short. */
  s.free = reserve - 1;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  /* Plenty free but the device spilled to host memory during the frame. */
  s = bevel_roomy_state();
  s.map_host_used_frame_start = 100 * MiB;
  s.map_host_used = 100 * MiB;
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  s.map_host_used = 100 * MiB + 1;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  /* Host memory given back during the frame is not a spill. */
  s.map_host_used = 50 * MiB;
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
}

/* BEVEL: BV-B9-1 -- at a frame end the resident path-state pool and denoiser scratch count as
 * available against the frame reserve. */
TEST(BevelVramBudget, ResidentPoolAndScratchThatFitDoNotFire)
{
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  BevelVramState s = bevel_roomy_state();
  const size_t reserve = bevel_pipe_frame_reserve(s);
  /* Free alone is short of the reserve by less than what is resident: no pressure. */
  s.free = reserve - 1200 * MiB;
  s.resident_pool_bytes = s.pool_bytes;             /* 640 MiB */
  s.resident_denoiser_scratch = s.denoiser_scratch; /* 900 MiB */
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  /* Exactly enough with the resident bytes. */
  s.free = reserve - 1540 * MiB;
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  /* The same free without the resident bytes (released pool, unmeasured scratch) fires. */
  s.resident_pool_bytes = 0;
  s.resident_denoiser_scratch = 0;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
}

TEST(BevelVramBudget, RealShortfallWithResidentStillFires)
{
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  BevelVramState s = bevel_roomy_state();
  s.resident_pool_bytes = s.pool_bytes;
  s.resident_denoiser_scratch = s.denoiser_scratch;
  const size_t reserve = bevel_pipe_frame_reserve(s);
  /* One byte short even with the resident bytes counted. */
  s.free = reserve - 1540 * MiB - 1;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  s.free = 0;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
}

TEST(BevelVramBudget, SpillWithResidentStillFires)
{
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  BevelVramState s = bevel_roomy_state();
  s.resident_pool_bytes = s.pool_bytes;
  s.resident_denoiser_scratch = s.denoiser_scratch;
  ASSERT_FALSE(bevel_pipe_under_pressure(s));
  s.map_host_used_frame_start = 10 * MiB;
  s.map_host_used = 10 * MiB + 1;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
}

TEST(BevelVramBudget, AllowanceCountsResidentLikePressure)
{
  BevelVramState s = bevel_roomy_state();
  const size_t reserve = bevel_pipe_frame_reserve(s);
  s.resident_pool_bytes = s.pool_bytes;
  s.resident_denoiser_scratch = s.denoiser_scratch;
  /* Same accounting as the pressure check: (free + resident) - reserve. */
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), 6 * GiB + 1540 * MiB - reserve);
  s.free = reserve - 1540 * MiB;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
  s.free = 0;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
  /* The allowance is positive exactly when there is no pressure from free memory. */
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  s.free = reserve - 1540 * MiB + 1;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(1));
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
}

TEST(BevelVramBudget, FreeEffectiveSaturates)
{
  BevelVramState s = bevel_roomy_state();
  EXPECT_EQ(bevel_pipe_free_effective(s), 6 * GiB);
  s.pending_realloc = 2 * GiB;
  EXPECT_EQ(bevel_pipe_free_effective(s), 4 * GiB);
  s.pending_realloc = 6 * GiB;
  EXPECT_EQ(bevel_pipe_free_effective(s), size_t(0));
  s.pending_realloc = 7 * GiB;
  EXPECT_EQ(bevel_pipe_free_effective(s), size_t(0));
}

TEST(BevelVramBudget, AllowanceSaturates)
{
  BevelVramState s = bevel_roomy_state();
  const size_t reserve = bevel_pipe_frame_reserve(s);
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), 6 * GiB - reserve);
  s.free = reserve;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
  s.free = reserve / 2;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
  s.free = 0;
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
}

TEST(BevelVramBudget, AlwaysEnvForcesPressure)
{
  BevelVramState s = bevel_roomy_state();
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "1");
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  /* "0" is off, like unset. */
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "0");
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  /* The env var never changes the other budget numbers. */
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", "1");
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), 6 * GiB - bevel_pipe_frame_reserve(s));
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
}

/* BEVEL: BV-B9-1 begin */
TEST(BevelVramBudget, PoolInputUsesFreeEffectiveOnlyWithHygiene)
{
  /* The path pool (and untiled fit) size from `bevel_pipe_free_effective`
   * while VRAM hygiene is active, and from the raw free figure otherwise. */
  BevelVramState s = bevel_roomy_state();
  s.pending_realloc = 48 * MiB;
  EXPECT_EQ(bevel_pipe_budget_free_bytes(false, s), 6 * GiB);
  EXPECT_EQ(bevel_pipe_budget_free_bytes(true, s), 6 * GiB - 48 * MiB);
  s.pending_realloc = 0;
  EXPECT_EQ(bevel_pipe_budget_free_bytes(true, s), 6 * GiB);
  s.pending_realloc = 7 * GiB;
  EXPECT_EQ(bevel_pipe_budget_free_bytes(true, s), size_t(0));
  EXPECT_EQ(bevel_pipe_budget_free_bytes(false, s), 6 * GiB);
}

TEST(BevelVramBudget, UntiledSteadyStateIsNotPressure)
{
  /* Untiled steady state on a 10 GB GPU (1711 MiB free at frame end, pool 739 MiB and full-frame
   * buffers resident, OIDN GPU resident): frame-end hygiene must not treat this as pressure, or it
   * would free and re-allocate every frame. */
  bevel_set_env("BEVEL_PIPE_HYGIENE_ALWAYS", nullptr);
  BevelVramState s;
  s.total = TOTAL_3080;
  s.free = 1711 * MiB;
  s.next_buffers_bytes = 0; /* Still allocated. */
  s.pool_bytes = s.resident_pool_bytes = 739 * MiB;
  /* Hygiene off: the scratch is not measured, the resident fallback is credited. */
  s.resident_denoiser_scratch = bevel_pipe_resident_denoiser_scratch(true, true, 0);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), 687 * MiB);
  /* Hygiene on: the probe measured OIDN's 1590 MiB at 4K; reserve and credit cancel the same. */
  s.denoiser_scratch = 1590 * MiB;
  s.resident_denoiser_scratch = bevel_pipe_resident_denoiser_scratch(true, true, 1590 * MiB);
  EXPECT_FALSE(bevel_pipe_under_pressure(s));
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), 687 * MiB);
  /* A real shortfall (another process took 720 MiB) still fires. */
  s.free -= 720 * MiB;
  EXPECT_TRUE(bevel_pipe_under_pressure(s));
  EXPECT_EQ(bevel_pipe_reclaim_allowance(s), size_t(0));
}

TEST(BevelVramBudget, ScratchOnTightestGpuComparesPhysicalGpus)
{
  /* Check whether the denoiser's scratch lands on the GPU that decides the budget. A separate
   * `denoise_device_` object on the same physical GPU (e.g. a `--cycles-device` override whose
   * DeviceInfo differs from the preferences one) still puts its scratch on this GPU: keep the
   * reserve. Cancel only for a CPU denoiser or a different GPU (`bevel_path_pool_same_gpu`, as the
   * BV-B1-4 pool sizing does). */
  /* Same Device object. */
  EXPECT_TRUE(bevel_pipe_scratch_on_tightest_gpu(false, true, true));
  /* Separate Device object, same PCI bus id. */
  EXPECT_TRUE(bevel_pipe_scratch_on_tightest_gpu(false, false, true));
  /* A different GPU. */
  EXPECT_FALSE(bevel_pipe_scratch_on_tightest_gpu(false, false, false));
  /* OIDN on the CPU: no GPU scratch anywhere. */
  EXPECT_FALSE(bevel_pipe_scratch_on_tightest_gpu(true, false, false));
}

TEST(BevelVramBudget, ResidentScratchOnOtherDeviceCancels)
{
  /* Multi-GPU: the denoiser lives on one device; the tightest device decides the budget. On a
   * device without the denoiser, the scratch is neither needed nor present: the credit equals what
   * the reserve holds, so the two cancel. */
  EXPECT_EQ(bevel_pipe_resident_scratch_for_device(true, 900 * MiB, 900 * MiB), 900 * MiB);
  EXPECT_EQ(bevel_pipe_resident_scratch_for_device(true, 0, 0), size_t(0));
  EXPECT_EQ(bevel_pipe_resident_scratch_for_device(false, 0, 900 * MiB), 900 * MiB);
  EXPECT_EQ(bevel_pipe_resident_scratch_for_device(false, 0, 0), BEVEL_DENOISER_SCRATCH_FALLBACK);
  EXPECT_EQ(bevel_pipe_resident_scratch_for_device(false, 900 * MiB, 900 * MiB), 900 * MiB);

  BevelVramState other = bevel_roomy_state();
  other.resident_pool_bytes = other.pool_bytes;
  other.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(
      false, 0, other.denoiser_scratch);
  /* available - reserve = free - next buffers - base reserve: no scratch term. */
  EXPECT_EQ(bevel_pipe_reclaim_allowance(other), 6 * GiB - 700 * MiB - 1 * GiB);
  BevelVramState unmeasured = other;
  unmeasured.denoiser_scratch = 0;
  unmeasured.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(false, 0, 0);
  EXPECT_EQ(bevel_pipe_reclaim_allowance(unmeasured), 6 * GiB - 700 * MiB - 1 * GiB);
}
/* BEVEL: BV-B9-1 end */

TEST(BevelPipeSettings, StockModeForcesAllOff)
{
  BevelPipeSettings raw;
  raw.vram_hygiene = true;
  raw.auto_evict = true;
  raw.image_dedupe = true;

  const BevelPipeSettings stock = bevel_pipe_settings_resolve(false, raw);
  EXPECT_FALSE(stock.bevel_mode);
  EXPECT_FALSE(stock.vram_hygiene);
  EXPECT_FALSE(stock.auto_evict);
  EXPECT_FALSE(stock.image_dedupe);

  const BevelPipeSettings bevel = bevel_pipe_settings_resolve(true, raw);
  EXPECT_TRUE(bevel.bevel_mode);
  EXPECT_TRUE(bevel.vram_hygiene);
  EXPECT_TRUE(bevel.auto_evict);
  EXPECT_TRUE(bevel.image_dedupe);

  /* Bevel mode passes each switch through as it is. */
  BevelPipeSettings one;
  one.image_dedupe = true;
  const BevelPipeSettings only = bevel_pipe_settings_resolve(true, one);
  EXPECT_FALSE(only.vram_hygiene);
  EXPECT_FALSE(only.auto_evict);
  EXPECT_TRUE(only.image_dedupe);
}

CCL_NAMESPACE_END
