/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-OPTIX-UPSCALE2X -- OptiX UPSCALE2X F12 guards, OIDN GPU fallback clamp,
 * and RenderScheduler divider / timing verification. */

#include <gtest/gtest.h>

/* BEVEL: P15-A begin */
#include <cmath>
#include <limits>
/* BEVEL: P15-A end */
#include <string>

#include "device/device.h"
#include "device/dummy/device.h"
#include "integrator/bevel_upscale2x_sharpen.h"
#include "integrator/denoiser.h"
#include "integrator/render_scheduler.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "session/buffers.h"
#include "session/display_driver.h"
#include "session/session.h"
#include "session/tile.h"
#include "util/colorspace.h"
#include "util/profiling.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

BufferParams make_buffer_params(const int width,
                                const int height,
                                const int full_width = 0,
                                const int full_height = 0)
{
  BufferParams params;
  params.width = width;
  params.height = height;
  params.window_width = width;
  params.window_height = height;
  params.full_width = (full_width > 0) ? full_width : width;
  params.full_height = (full_height > 0) ? full_height : height;
  params.update_offset_stride();
  return params;
}

struct UpscaleSchedulerFixture {
  TileManager tile_manager;
  SessionParams session_params;
  BufferParams buffer_params;

  UpscaleSchedulerFixture(const int width,
                          const int height,
                          const int tile_w = 0,
                          const int tile_h = 0,
                          const bool background = true,
                          const bool headless = true)
      : buffer_params(make_buffer_params(width, height))
  {
    session_params.background = background;
    session_params.headless = headless;
    session_params.use_resolution_divider = !background;
    const int2 tile_size = make_int2(tile_w > 0 ? tile_w : width, tile_h > 0 ? tile_h : height);
    tile_manager.reset_scheduling(buffer_params, tile_size);
    tile_manager.next();
  }
};

}  // namespace

TEST(bevel_optix_upscale2x, even_dimension_guard)
{
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_buffer_params(4, 4)));
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_buffer_params(512, 512)));
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_buffer_params(1920, 1080)));
  EXPECT_TRUE(bevel_optix_upscale2x_dims_valid(make_buffer_params(3840, 2160)));

  /* Odd width, odd height, or both odd must be rejected. */
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(513, 512)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(512, 513)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(513, 513)));

  /* Below minimum 4x4 must be rejected. */
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(0, 0)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(2, 2)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(2, 4)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(4, 2)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(3, 3)));

  /* Even border window inside odd full resolution must also be rejected. */
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(512, 512, 513, 512)));
  EXPECT_FALSE(bevel_optix_upscale2x_dims_valid(make_buffer_params(512, 512, 512, 513)));
}

TEST(bevel_optix_upscale2x, smart_upscale_dimension_guard)
{
  /* Standard and odd dimensions >= 8x8 with factor in (1.0, 2.0] must be accepted. */
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(8, 8), 1.5f));
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(8, 8), 2.0f));
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(513, 513), 1.5f));
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(513, 513), 2.0f));
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(1920, 1080), 1.5f));
  EXPECT_TRUE(bevel_smart_upscale_dims_valid(make_buffer_params(1920, 1080), 2.0f));

  /* Out-of-range factors must be rejected. */
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(512, 512), 1.0f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(512, 512), 0.5f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(512, 512), 2.5f));

  /* Tiny targets (< 8x8) must be rejected. */
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(0, 0), 1.5f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(6, 6), 1.5f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(7, 8), 1.5f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(8, 7), 2.0f));

  /* Border window inside tiny full resolution must be rejected. */
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(16, 16, 6, 16), 1.5f));
  EXPECT_FALSE(bevel_smart_upscale_dims_valid(make_buffer_params(16, 16, 16, 6), 2.0f));
}

TEST(bevel_optix_upscale2x, oidn_gpu_and_cpu_clamp_upscale_factor)
{
  Stats stats;
  Profiler profiler;

  DeviceInfo gpu_info;
  gpu_info.type = DEVICE_OPTIX;
  gpu_info.id = "OPTIX_0";
  gpu_info.description = "Mock OptiX GPU";
  gpu_info.denoisers = DENOISER_OPTIX | DENOISER_OPENIMAGEDENOISE;

  DeviceInfo cpu_info;
  cpu_info.type = DEVICE_CPU;
  cpu_info.id = "CPU";
  cpu_info.description = "Mock CPU";
  cpu_info.denoisers = DENOISER_OPENIMAGEDENOISE;

  unique_ptr<Device> gpu_dev = device_dummy_create(gpu_info, stats, profiler, true);
  unique_ptr<Device> cpu_dev = device_dummy_create(cpu_info, stats, profiler, true);
  GraphicsInteropDevice interop;
  Device *single_device = nullptr;

  /* OIDN on GPU preserves Smart Upscale factors in [1.0, 2.0] and clamps out-of-range values. */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = true;
    params.upscale_factor = 1.5f;

    const DenoiseParams effective = get_effective_denoise_params(
        gpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.5f);
  }
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = true;
    params.upscale_factor = 2.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        gpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 2.0f);
  }
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = true;
    params.upscale_factor = 2.5f;

    const DenoiseParams effective = get_effective_denoise_params(
        gpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }

  /* OIDN on CPU preserves Smart Upscale factors in [1.0, 2.0] and clamps out-of-range values. */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = false;
    params.upscale_factor = 1.5f;

    const DenoiseParams effective = get_effective_denoise_params(
        cpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.5f);
  }
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = false;
    params.upscale_factor = 2.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        cpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 2.0f);
  }
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPENIMAGEDENOISE;
    params.use_gpu = false;
    params.upscale_factor = 3.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        cpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }

  /* OptiX on CPU-only device falls back to CPU OIDN and clamps upscale_factor to 1.0f. */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPTIX;
    params.upscale_factor = 2.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        cpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }

#ifdef WITH_OPTIX
  /* OptiX on OptiX-capable GPU preserves 2.0x and clamps unsupported factors (e.g. 1.5x). */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPTIX;
    params.upscale_factor = 2.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        gpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPTIX);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 2.0f);
    EXPECT_EQ(single_device, gpu_dev.get());
  }
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_OPTIX;
    params.upscale_factor = 1.5f;

    const DenoiseParams effective = get_effective_denoise_params(
        gpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPTIX);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }
#endif
}

TEST(bevel_optix_upscale2x, scheduler_f12_divider_and_start_render_time)
{
  UpscaleSchedulerFixture fx(512, 512);
  RenderScheduler scheduler(fx.tile_manager, fx.session_params);

  DenoiseParams denoise;
  denoise.use = true;
  denoise.type = DENOISER_OPTIX;
  denoise.upscale_factor = 2.0f;
  scheduler.set_denoiser_params(denoise);
  scheduler.set_sample_params(16, false, 0, 16);
  scheduler.reset(fx.buffer_params);

  EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 2.0f);
  EXPECT_DOUBLE_EQ(scheduler.get_start_render_time(), 0.0);

  bool saw_denoise = false;
  bool saw_write = false;
  int total_samples = 0;
  int guard = 0;

  while (true) {
    RenderWork work = scheduler.get_render_work();
    if (!work) {
      break;
    }

    EXPECT_FLOAT_EQ(work.resolution_divider, 2.0f);
    EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);

    scheduler.report_work_begin(work);
    if (work.path_trace.num_samples > 0) {
      /* Must record start_render_time even though resolution_divider == 2 (denoised == 1). */
      EXPECT_GT(scheduler.get_start_render_time(), 0.0);
      total_samples += work.path_trace.num_samples;
      scheduler.report_path_trace_time(work, 0.01 * work.path_trace.num_samples, false);
      scheduler.report_path_trace_occupancy(work, 0.8f);
    }
    if (work.tile.denoise) {
      saw_denoise = true;
      scheduler.report_denoise_time(work, 0.02);
    }
    if (work.tile.write) {
      saw_write = true;
    }

    ++guard;
    ASSERT_LT(guard, 64);
  }

  EXPECT_EQ(total_samples, 16);
  EXPECT_TRUE(saw_denoise);
  EXPECT_TRUE(saw_write);
}

TEST(bevel_optix_upscale2x, scheduler_clamps_odd_dims_multitile_and_oidn)
{
  /* Odd dimensions clamp to 1.0x. */
  {
    UpscaleSchedulerFixture fx(513, 513);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPTIX;
    denoise.upscale_factor = 2.0f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.resolution_divider, 1.0f);
    EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);
  }

  /* Multi-tile clamps to 1.0x defensively. */
  {
    UpscaleSchedulerFixture fx(512, 512, 256, 256);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPTIX;
    denoise.upscale_factor = 2.0f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.resolution_divider, 1.0f);
    EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);
  }

  /* OIDN F12 single-tile allows 1.5x (Quality) and 2.0x (Performance), including odd dims. */
  {
    UpscaleSchedulerFixture fx(513, 513);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.5f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.resolution_divider, 1.5f);
    EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);
    EXPECT_NE(scheduler.full_report().find("Upscale Factor: 1.50x"), std::string::npos);
  }
  {
    UpscaleSchedulerFixture fx(512, 512);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = false;
    denoise.upscale_factor = 2.0f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 2.0f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.resolution_divider, 2.0f);
    EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);
    EXPECT_NE(scheduler.full_report().find("Upscale Factor: 2.00x"), std::string::npos);
  }

  /* OIDN Viewport (!background) must still clamp upscale_factor to 1.0x. */
  {
    UpscaleSchedulerFixture fx(512, 512, 0, 0, /*background=*/false, /*headless=*/false);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
  }

  /* OIDN multi-tile and tiny dimensions (< 8x8) must clamp to 1.0x. */
  {
    UpscaleSchedulerFixture fx(512, 512, 256, 256);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
  }
  {
    UpscaleSchedulerFixture fx(6, 6);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_sample_params(8, false, 0, 8);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
  }
}

TEST(bevel_optix_upscale2x, stock_mode_untouched)
{
  UpscaleSchedulerFixture fx(512, 512);
  RenderScheduler scheduler(fx.tile_manager, fx.session_params);
  DenoiseParams denoise;
  denoise.use = true;
  denoise.type = DENOISER_OPTIX;
  denoise.upscale_factor = 1.0f;
  scheduler.set_denoiser_params(denoise);
  scheduler.set_sample_params(8, false, 0, 8);
  scheduler.reset(fx.buffer_params);

  EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
  const RenderWork work = scheduler.get_render_work();
  EXPECT_FLOAT_EQ(work.resolution_divider, 1.0f);
  EXPECT_FLOAT_EQ(work.denoised_resolution_divider, 1.0f);

  scheduler.report_work_begin(work);
  EXPECT_GT(scheduler.get_start_render_time(), 0.0);

  const std::string report = scheduler.full_report();
  EXPECT_EQ(report.find("Upscale Factor:"), std::string::npos);
}

/* BEVEL: P15-A begin */
TEST(bevel_optix_upscale2x, p15a_upscale_allows_adaptive_sampling)
{
  /* When denoising is disabled, adaptive sampling is always allowed regardless of mode/factor. */
  for (const bool bevel_enabled : {false, true}) {
    for (const DenoiserType type : {DENOISER_NONE,
                                    DENOISER_OPTIX,
                                    DENOISER_OPENIMAGEDENOISE,
                                    DENOISER_DLSS,
                                    DENOISER_METALFX})
    {
      for (const float factor : {1.0f, 1.5f, 2.0f}) {
        EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(bevel_enabled, false, type, factor));
      }
    }
  }

  /* Stock mode (!bevel_enabled): exact upstream behavior (any upscale_factor != 1.0f or DLSS
   * disables adaptive sampling). */
  EXPECT_TRUE(
      bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_OPENIMAGEDENOISE, 1.0f));
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_OPTIX, 1.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_DLSS, 1.0f));
  EXPECT_FALSE(
      bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_OPENIMAGEDENOISE, 1.5f));
  EXPECT_FALSE(
      bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_OPENIMAGEDENOISE, 2.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_OPTIX, 2.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_DLSS, 2.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(false, true, DENOISER_METALFX, 1.5f));

  /* Bevel mode: keep AS enabled for spatial upscalers (OIDN Smart Upscale & OptiX 2x), while
   * keeping 1-spp temporal viewport upscalers (DLSS, MetalFX) and unsupported upscalers off. */
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_OPENIMAGEDENOISE, 1.0f));
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_OPENIMAGEDENOISE, 1.5f));
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_OPENIMAGEDENOISE, 2.0f));
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_OPTIX, 1.0f));
  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_OPTIX, 2.0f));

  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_DLSS, 1.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_DLSS, 2.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_METALFX, 1.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_METALFX, 1.5f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_METALFX, 2.0f));

  EXPECT_TRUE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_NONE, 1.0f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_NONE, 1.5f));
  EXPECT_FALSE(bevel_upscale_allows_adaptive_sampling(true, true, DENOISER_NONE, 2.0f));
}

TEST(bevel_optix_upscale2x, p15a_upscale_adaptive_threshold_math)
{
  /* 1.0x and <= 1.0x factors return base_threshold bitwise unchanged. */
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.05f, 1.0f), 0.05f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.05f, 0.5f), 0.05f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.25f, 1.0f), 0.25f);

  /* Auto / zero / negative thresholds pass through unchanged. */
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.0f, 1.0f), 0.0f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.0f, 1.5f), 0.0f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.0f, 2.0f), 0.0f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(-0.01f, 2.0f), -0.01f);

  /* Non-finite upscale factor returns base_threshold unchanged. */
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.05f, qnan), 0.05f);
  EXPECT_EQ(bevel_upscale_adaptive_threshold(0.05f, inf), 0.05f);

  /* Exact 1 / sqrt(factor) scaling for 1.5x and 2.0x. */
  EXPECT_NEAR(bevel_upscale_adaptive_threshold(0.05f, 1.5f), 0.05f / std::sqrt(1.5f), 1e-7f);
  EXPECT_NEAR(bevel_upscale_adaptive_threshold(0.05f, 2.0f), 0.05f / std::sqrt(2.0f), 1e-7f);
  EXPECT_NEAR(bevel_upscale_adaptive_threshold(0.25f, 1.5f), 0.25f / std::sqrt(1.5f), 1e-7f);
  EXPECT_NEAR(bevel_upscale_adaptive_threshold(0.25f, 2.0f), 0.25f / std::sqrt(2.0f), 1e-7f);

  /* Safe 1e-4f floor clamp without raising already-smaller thresholds. */
  EXPECT_FLOAT_EQ(bevel_upscale_adaptive_threshold(1.1e-4f, 2.0f), 1e-4f);
  EXPECT_FLOAT_EQ(bevel_upscale_adaptive_threshold(1.0e-4f, 2.0f), 1e-4f);
  EXPECT_FLOAT_EQ(bevel_upscale_adaptive_threshold(5.0e-5f, 2.0f), 5.0e-5f);

  /* Strict monotonic tightening with increasing upscale factor. */
  const float t100 = bevel_upscale_adaptive_threshold(0.05f, 1.0f);
  const float t125 = bevel_upscale_adaptive_threshold(0.05f, 1.25f);
  const float t150 = bevel_upscale_adaptive_threshold(0.05f, 1.5f);
  const float t175 = bevel_upscale_adaptive_threshold(0.05f, 1.75f);
  const float t200 = bevel_upscale_adaptive_threshold(0.05f, 2.0f);
  EXPECT_GT(t100, t125);
  EXPECT_GT(t125, t150);
  EXPECT_GT(t150, t175);
  EXPECT_GT(t175, t200);
}

TEST(bevel_optix_upscale2x, p15a_scheduler_upscale_adaptive_threshold)
{
  auto make_as = [](const float threshold) {
    AdaptiveSampling as;
    as.use = true;
    as.adaptive_step = 16;
    as.min_samples = 16;
    as.threshold = threshold;
    return as;
  };

  /* Bevel mode + OIDN Smart Upscale 1.5x (F12 single-tile) scales work adaptive threshold. */
  {
    UpscaleSchedulerFixture fx(512, 512);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const float expected = bevel_upscale_adaptive_threshold(0.05f, 1.5f);
    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.5f);
    EXPECT_FLOAT_EQ(scheduler.get_effective_adaptive_threshold(), expected);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.resolution_divider, 1.5f);
    EXPECT_FLOAT_EQ(work.adaptive_sampling.threshold, expected);
  }

  /* Bevel mode + OIDN 2.0x and OptiX 2.0x scale by 1 / sqrt(2). */
  for (const DenoiserType type : {DENOISER_OPENIMAGEDENOISE, DENOISER_OPTIX}) {
    UpscaleSchedulerFixture fx(512, 512);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = type;
    denoise.use_gpu = true;
    denoise.upscale_factor = 2.0f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    const float expected = bevel_upscale_adaptive_threshold(0.05f, 2.0f);
    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 2.0f);
    EXPECT_FLOAT_EQ(scheduler.get_effective_adaptive_threshold(), expected);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_FLOAT_EQ(work.adaptive_sampling.threshold, expected);
  }

  /* Stock mode (!bevel_mode_) keeps threshold bitwise untouched even if upscale_factor > 1.0f. */
  {
    UpscaleSchedulerFixture fx(512, 512);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(false);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    EXPECT_EQ(scheduler.get_effective_adaptive_threshold(), 0.05f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_EQ(work.adaptive_sampling.threshold, 0.05f);
  }

  /* Bevel mode + clamped upscale (viewport OIDN, multi-tile, OptiX odd dims) keeps 1.0x
   * threshold untouched so no spurious tightening occurs when upscaling falls back to 1.0x. */
  {
    UpscaleSchedulerFixture fx(512, 512, 0, 0, /*background=*/false, /*headless=*/false);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
    EXPECT_EQ(scheduler.get_effective_adaptive_threshold(), 0.05f);
  }
  {
    UpscaleSchedulerFixture fx(512, 512, 256, 256);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPENIMAGEDENOISE;
    denoise.use_gpu = true;
    denoise.upscale_factor = 1.5f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
    EXPECT_EQ(scheduler.get_effective_adaptive_threshold(), 0.05f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_EQ(work.adaptive_sampling.threshold, 0.05f);
  }
  {
    UpscaleSchedulerFixture fx(513, 513);
    RenderScheduler scheduler(fx.tile_manager, fx.session_params);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = DENOISER_OPTIX;
    denoise.use_gpu = true;
    denoise.upscale_factor = 2.0f;
    scheduler.set_denoiser_params(denoise);
    scheduler.set_adaptive_sampling(make_as(0.05f));
    scheduler.set_bevel_mode(true);
    scheduler.set_sample_params(64, false, 0, 64);
    scheduler.reset(fx.buffer_params);

    EXPECT_FLOAT_EQ(scheduler.get_effective_upscale_factor(), 1.0f);
    EXPECT_EQ(scheduler.get_effective_adaptive_threshold(), 0.05f);
    const RenderWork work = scheduler.get_render_work();
    EXPECT_EQ(work.adaptive_sampling.threshold, 0.05f);
  }
}
/* BEVEL: P15-A end */

TEST(bevel_optix_upscale2x, smart_upscale_rcas_default_params)
{
  const BevelUpscale2xSharpenParams params;
  EXPECT_FLOAT_EQ(params.exposure, 1.0f);
  EXPECT_FLOAT_EQ(params.rcas_sharpness, 0.32f);
  EXPECT_TRUE(params.rcas_denoise);

  const BevelUpscale2xSharpenParams qual = bevel_smart_upscale_default_params(true, 1.5f);
  EXPECT_FLOAT_EQ(qual.exposure, 1.0f);
  EXPECT_FLOAT_EQ(qual.rcas_sharpness, 0.32f);
  EXPECT_TRUE(qual.rcas_denoise);

  const BevelUpscale2xSharpenParams perf = bevel_smart_upscale_default_params(true, 2.0f);
  EXPECT_FLOAT_EQ(perf.exposure, 1.0f);
  EXPECT_FLOAT_EQ(perf.rcas_sharpness, 0.28f);
  EXPECT_TRUE(perf.rcas_denoise);

  const BevelUpscale2xSharpenParams optix = bevel_smart_upscale_default_params(false, 2.0f);
  EXPECT_FLOAT_EQ(optix.exposure, 1.0f);
  EXPECT_FLOAT_EQ(optix.rcas_sharpness, 0.16f);
  EXPECT_TRUE(optix.rcas_denoise);
}

TEST(bevel_optix_upscale2x, shadow_catcher_disables_smart_upscale_before_device_update)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo info;
  unique_ptr<Device> dev(Device::create(info, stats, profiler, true));
  SceneParams scene_params;
  scene_params.background = true;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, dev.get());

  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_denoise(true);
  scene->integrator->set_denoiser_type(DENOISER_OPENIMAGEDENOISE);
  scene->integrator->set_denoiser_upscale_factor(1.5f);

  /* Without a shadow catcher, Smart Upscale factor is preserved. */
  EXPECT_FLOAT_EQ(scene->integrator->get_denoise_params().upscale_factor, 1.5f);

  /* Add a shadow catcher mesh object and tag OBJECT_MANAGER WITHOUT running device_update(). */
  Mesh *mesh = scene->create_node<Mesh>();
  Object *obj = scene->create_node<Object>();
  obj->set_geometry(mesh);
  obj->set_is_shadow_catcher(true);
  scene->tag_shadow_catcher_modified();
  scene->integrator->tag_update(scene.get(), Integrator::OBJECT_MANAGER);

  EXPECT_TRUE(scene->has_shadow_catcher());
  EXPECT_FLOAT_EQ(scene->integrator->get_denoise_params().upscale_factor, 1.0f);

  /* Clearing shadow catcher restores upscaling after re-tagging. */
  obj->set_is_shadow_catcher(false);
  scene->tag_shadow_catcher_modified();
  scene->integrator->tag_update(scene.get(), Integrator::OBJECT_MANAGER);
  EXPECT_FALSE(scene->has_shadow_catcher());
  EXPECT_FLOAT_EQ(scene->integrator->get_denoise_params().upscale_factor, 1.5f);
}

TEST(bevel_optix_upscale2x, shadow_catcher_tag_update_defers_object_scan)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo info;
  unique_ptr<Device> dev(Device::create(info, stats, profiler, true));
  SceneParams scene_params;
  scene_params.background = true;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, dev.get());

  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_denoise(true);
  scene->integrator->set_denoiser_type(DENOISER_OPENIMAGEDENOISE);
  scene->integrator->set_denoiser_upscale_factor(1.5f);
  scene->integrator->set_use_adaptive_sampling(true);

  /* Simulate syncing thousands of scattered instances: each added object tags the scene's
   * shadow-catcher flag and calls `Integrator::tag_update(OBJECT_MANAGER)`. This must stay O(1)
   * per object (deferred) rather than re-scanning `scene->objects` quadratically. */
  Mesh *mesh = scene->create_node<Mesh>();
  constexpr int kNumInstances = 4000;
  Object *last_obj = nullptr;
  for (int i = 0; i < kNumInstances; ++i) {
    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    scene->tag_shadow_catcher_modified();
    scene->integrator->tag_update(scene.get(), Integrator::OBJECT_MANAGER);
    last_obj = obj;
  }

  /* Deferred: the dirty flag stays set until `get_denoise_params()` / `get_adaptive_sampling()`
   * or `device_update()` actually needs the answer. */
  EXPECT_TRUE(scene->integrator->shadow_catcher_cache_dirty_);
  EXPECT_FLOAT_EQ(scene->integrator->get_denoise_params().upscale_factor, 1.5f);
  EXPECT_FALSE(scene->integrator->shadow_catcher_cache_dirty_);

  /* Marking an object as shadow catcher invalidates the cache and disables upscaling lazily. */
  last_obj->set_is_shadow_catcher(true);
  scene->tag_shadow_catcher_modified();
  scene->integrator->tag_update(scene.get(), Integrator::OBJECT_MANAGER);
  EXPECT_TRUE(scene->integrator->shadow_catcher_cache_dirty_);
  EXPECT_FLOAT_EQ(scene->integrator->get_denoise_params().upscale_factor, 1.0f);
  EXPECT_FALSE(scene->integrator->shadow_catcher_cache_dirty_);
}

TEST(bevel_optix_upscale2x, dof_adaptive_depth_disabled_during_smart_upscale)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo info;
  unique_ptr<Device> dev(Device::create(info, stats, profiler, true));
  SceneParams scene_params;
  scene_params.background = true;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, dev.get());

  scene->camera->set_camera_type(CAMERA_PERSPECTIVE);
  scene->camera->set_aperturesize(0.05f);

  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_denoise(true);
  scene->integrator->set_denoiser_type(DENOISER_OPENIMAGEDENOISE);
  scene->integrator->set_denoiser_passes(DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL);
  scene->integrator->set_bevel_perceptual_as(true);
  scene->integrator->set_use_adaptive_sampling(true);

  /* At native 1.0x resolution, BV-DOF-ADAPTIVE requests PASS_DENOISING_DEPTH for DoF scenes. */
  scene->integrator->set_denoiser_upscale_factor(1.0f);
  scene->film->tag_modified();
  scene->film->update_passes(scene.get());
  EXPECT_TRUE(Pass::contains(scene->passes, PASS_DENOISING_DEPTH));

  /* Under Smart Upscale (1.5x or 2.0x), BV-DOF-ADAPTIVE must omit PASS_DENOISING_DEPTH so
   * low-resolution bokeh discs do not starve for adaptive samples. */
  scene->integrator->set_denoiser_upscale_factor(1.5f);
  scene->film->tag_modified();
  scene->film->update_passes(scene.get());
  EXPECT_FALSE(Pass::contains(scene->passes, PASS_DENOISING_DEPTH));

  scene->integrator->set_denoiser_upscale_factor(2.0f);
  scene->film->tag_modified();
  scene->film->update_passes(scene.get());
  EXPECT_FALSE(Pass::contains(scene->passes, PASS_DENOISING_DEPTH));
}

CCL_NAMESPACE_END
