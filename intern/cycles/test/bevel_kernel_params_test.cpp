/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Bevel kernel data arrays and GPU launch-parameter tail invariants
 * (`KernelParamsCUDA` and `KernelParamsOptiX`), plus per-device bound-pointer replay. */

#include <cstddef>

#include <gtest/gtest.h>

#include "device/bevel_kernel_params.h"

#include "kernel/device/cuda/globals.h"
#undef kernel_data
#undef kernel_data_fetch
#undef kernel_data_write
#undef kernel_data_array
#undef kernel_integrator_state
#define KernelGlobalsGPU KernelGlobalsOptiXLayoutTest_
#define KernelGlobals KernelGlobalsOptiXLayoutTestPtr_
#include "kernel/device/optix/globals.h"
#undef KernelGlobalsGPU
#undef KernelGlobals

CCL_NAMESPACE_BEGIN

TEST(BevelKernelParams, BevelArrayNames)
{
  EXPECT_TRUE(bevel_kernel_array_name("bevel_cutout_shader"));
  EXPECT_TRUE(bevel_kernel_array_name("bevel_cutout_object"));
  EXPECT_TRUE(bevel_kernel_array_name("bevel_cutout_grid"));
  EXPECT_TRUE(bevel_kernel_array_name("bevel_cutout_states"));
  EXPECT_TRUE(bevel_kernel_array_name("bevel_light_mults"));

  /* Stock arrays and unrelated names are not Bevel arrays. */
  EXPECT_FALSE(bevel_kernel_array_name("tri_shader"));
  EXPECT_FALSE(bevel_kernel_array_name("data"));
  EXPECT_FALSE(bevel_kernel_array_name("integrator_state"));
  EXPECT_FALSE(bevel_kernel_array_name("bevel_"));
  EXPECT_FALSE(bevel_kernel_array_name("bevel_cutout_objects"));
  EXPECT_FALSE(bevel_kernel_array_name(nullptr));
}

TEST(BevelKernelParams, FeatureMaskInvariants)
{
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_SMART_CLAMP, 1ULL << 40ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_COMPACT_ASYNC, 1ULL << 41ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_GEOM_COMPACT, 1ULL << 42ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_OPTIX_OPAQUE, 1ULL << 48ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_SHADOW_DIRECT, 1ULL << 49ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS, 1ULL << 50ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LT03, 1ULL << 52ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_MAT08, 1ULL << 53ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LT04, 1ULL << 54ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LT04_SHADOW, 1ULL << 55ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_CUTOUT, 1ULL << 56ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_BOUNDED_VNDF, 1ULL << 57ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS, 1ULL << 58ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_GLASS_SHADOW, 1ULL << 59ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT, 1ULL << 60ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT, 1ULL << 61ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_VARIANT_MASK,
            KERNEL_FEATURE_BEVEL_SMART_CLAMP | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC |
                KERNEL_FEATURE_BEVEL_GEOM_COMPACT | KERNEL_FEATURE_BEVEL_OPTIX_OPAQUE |
                KERNEL_FEATURE_BEVEL_SHADOW_DIRECT | KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS |
                KERNEL_FEATURE_BEVEL_LT03 |
                KERNEL_FEATURE_BEVEL_MAT08 | KERNEL_FEATURE_BEVEL_LT04 |
                KERNEL_FEATURE_BEVEL_LT04_SHADOW | KERNEL_FEATURE_BEVEL_CUTOUT |
                KERNEL_FEATURE_BEVEL_BOUNDED_VNDF | KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS |
                KERNEL_FEATURE_BEVEL_GLASS_SHADOW | KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT |
                KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT);
}

TEST(BevelKernelParams, CudaStockLaunchParamsTailInvariants)
{
  const size_t stock_end = offsetof(KernelParamsCUDA, integrator_state) +
                           sizeof(IntegratorStateGPU);
  const size_t stock_size = align_up(stock_end, alignof(KernelParamsCUDA));
  const size_t off_shader = offsetof(KernelParamsCUDA, bevel_cutout_shader);
  const size_t off_object = offsetof(KernelParamsCUDA, bevel_cutout_object);
  const size_t off_grid = offsetof(KernelParamsCUDA, bevel_cutout_grid);
  const size_t off_states = offsetof(KernelParamsCUDA, bevel_cutout_states);
  const size_t off_light_mults = offsetof(KernelParamsCUDA, bevel_light_mults);

  /* Bevel arrays sit strictly after every stock member so stock modules stay bit-identical. */
  EXPECT_GE(off_shader, stock_end);
  EXPECT_LE(stock_size, sizeof(KernelParamsCUDA));
  EXPECT_LT(off_shader, off_object);
  EXPECT_LT(off_object, off_grid);
  EXPECT_LT(off_grid, off_states);
  EXPECT_LT(off_states, off_light_mults);
  EXPECT_GT(sizeof(KernelParamsCUDA), stock_size);
  EXPECT_EQ(sizeof(KernelParamsCUDA) % alignof(KernelParamsCUDA), size_t(0));
}

TEST(BevelKernelParams, OptixStockLaunchParamsTailInvariants)
{
  const size_t stock_end = offsetof(KernelParamsOptiX, osl_colorsystem) + sizeof(void *);
  const size_t stock_size = align_up(stock_end, alignof(KernelParamsOptiX));
  const size_t off_shader = offsetof(KernelParamsOptiX, bevel_cutout_shader);
  const size_t off_object = offsetof(KernelParamsOptiX, bevel_cutout_object);
  const size_t off_grid = offsetof(KernelParamsOptiX, bevel_cutout_grid);
  const size_t off_states = offsetof(KernelParamsOptiX, bevel_cutout_states);
  const size_t off_light_mults = offsetof(KernelParamsOptiX, bevel_light_mults);

  EXPECT_GE(off_shader, stock_end);
  EXPECT_LE(stock_size, sizeof(KernelParamsOptiX));
  EXPECT_LT(off_shader, off_object);
  EXPECT_LT(off_object, off_grid);
  EXPECT_LT(off_grid, off_states);
  EXPECT_LT(off_states, off_light_mults);
  EXPECT_GT(sizeof(KernelParamsOptiX), stock_size);
  EXPECT_EQ(sizeof(KernelParamsOptiX) % alignof(KernelParamsOptiX), size_t(0));
}

TEST(BevelKernelParams, RecordKeepsLastPointerAndFreeDropsEntry)
{
  BevelKernelParamsBindings b;
  b.record("bevel_cutout_shader", 0x1000);
  b.record("bevel_cutout_shader", 0x2000);
  b.record("bevel_cutout_states", 0x3000);
  ASSERT_EQ(b.bound().size(), 2u);
  EXPECT_EQ(b.bound().at("bevel_cutout_shader"), device_ptr(0x2000));
  EXPECT_EQ(b.bound().at("bevel_cutout_states"), device_ptr(0x3000));

  b.record("bevel_cutout_shader", 0);
  ASSERT_EQ(b.bound().size(), 1u);
  EXPECT_EQ(b.bound().count("bevel_cutout_shader"), 0u);
  EXPECT_EQ(b.bound().at("bevel_cutout_states"), device_ptr(0x3000));
}

TEST(BevelKernelParams, PerDeviceRecordsIsolated)
{
  BevelKernelParamsBindings gpu0;
  BevelKernelParamsBindings gpu1;
  gpu0.record("bevel_cutout_states", 0xA000);
  gpu1.record("bevel_cutout_states", 0xB000);
  EXPECT_EQ(gpu0.bound().at("bevel_cutout_states"), device_ptr(0xA000));
  EXPECT_EQ(gpu1.bound().at("bevel_cutout_states"), device_ptr(0xB000));
}

CCL_NAMESPACE_END
