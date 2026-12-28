/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-PASS-FAST -- Unit tests for single-pass L2-tiled multi-pass extraction,
 * `OutputDriver::Tile::get_passes_pixels()` backwards-compatible default fallback, and
 * 1-slot persistent OIDN GPU device/filter cache policy & key matching. */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>

#include <gtest/gtest.h>

#include "device/denoise.h"
#include "device/device.h"
#include "integrator/pass_accessor_cpu.h"
#ifdef WITH_OPENIMAGEDENOISE
#  include "integrator/denoiser_oidn_gpu.h"
#endif
#include "session/buffers.h"
#include "session/output_driver.h"

#include "util/profiling.h"
#include "util/stats.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

namespace {

struct TestRng {
  uint64_t state;
  explicit TestRng(uint64_t seed) : state(seed * 6364136223846793005ull + 1442695040888963407ull)
  {
  }
  float uniform(float lo, float hi)
  {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const double u = double(state >> 11) * (1.0 / 9007199254740992.0);
    return float(lo + (hi - lo) * u);
  }
};

struct PassDef {
  PassType type;
  PassMode mode;
  const char *name;
  int req_channels;
};

const vector<PassDef> &multi_pass_defs()
{
  static const vector<PassDef> defs = {
      {PASS_COMBINED, PassMode::NOISY, "Combined", 4},
      {PASS_DEPTH, PassMode::NOISY, "Depth", 1},
      {PASS_NORMAL, PassMode::NOISY, "Normal", 3},
      {PASS_DIFFUSE_DIRECT, PassMode::NOISY, "DiffDir", 3},
      {PASS_DIFFUSE_INDIRECT, PassMode::NOISY, "DiffInd", 3},
      {PASS_DIFFUSE_COLOR, PassMode::NOISY, "DiffCol", 3},
      {PASS_MIST, PassMode::NOISY, "Mist", 1},
      {PASS_SAMPLE_COUNT, PassMode::NOISY, "Sample Count", 1},
      {PASS_CRYPTOMATTE, PassMode::NOISY, "CryptoObject00", 4},
  };
  return defs;
}

BufferParams make_test_buffer_params(const int width,
                                     const int height,
                                     const vector<PassDef> &defs,
                                     const int window_x = 0,
                                     const int window_y = 0,
                                     const int window_width = -1,
                                     const int window_height = -1)
{
  BufferParams params;
  params.width = width;
  params.height = height;
  params.window_x = window_x;
  params.window_y = window_y;
  params.window_width = (window_width >= 0) ? window_width : width;
  params.window_height = (window_height >= 0) ? window_height : height;
  params.full_width = width;
  params.full_height = height;
  params.exposure = 1.25f;
  params.layer = ustring("ViewLayer");
  params.view = ustring("");

  int offset = 0;
  for (const PassDef &def : defs) {
    BufferPass pass;
    pass.type = def.type;
    pass.mode = def.mode;
    pass.name = ustring(def.name);
    pass.offset = offset;
    offset += pass.get_info().num_components;
    params.passes.push_back(pass);
  }
  params.update_passes();
  params.update_offset_stride();
  return params;
}

void fill_synthetic_render_buffers(RenderBuffers &rb, const int samples, const uint64_t seed)
{
  TestRng rng(seed);
  const BufferParams &p = rb.params;
  float *base = rb.buffer.data();
  for (int y = 0; y < p.height; ++y) {
    for (int x = 0; x < p.width; ++x) {
      float *px = base + (int64_t(y) * p.stride + x) * p.pass_stride;
      for (const BufferPass &pass : p.passes) {
        const int n = pass.get_info().num_components;
        for (int c = 0; c < n; ++c) {
          float v = 0.0f;
          if (pass.type == PASS_SAMPLE_COUNT) {
            const uint count = uint(samples + ((x + y) & 3));
            std::memcpy(&v, &count, sizeof(v));
          }
          else if (pass.type == PASS_DEPTH) {
            v = rng.uniform(0.25f, 50.0f);
          }
          else if (pass.type == PASS_NORMAL) {
            v = rng.uniform(-1.0f, 1.0f) * float(samples);
          }
          else if (pass.type == PASS_DIFFUSE_COLOR) {
            v = rng.uniform(0.05f, 0.95f) * float(samples);
          }
          else if (pass.type == PASS_COMBINED && c == 3) {
            v = rng.uniform(0.0f, 1.0f) * float(samples);
          }
          else {
            v = rng.uniform(0.0f, 4.0f) * float(samples);
          }
          px[pass.offset + c] = v;
        }
      }
    }
  }
}

void verify_batched_bit_identical(const int width,
                                  const int height,
                                  const int samples,
                                  const uint64_t seed,
                                  const int dest_pixel_offset = 0,
                                  const int window_x = 0,
                                  const int window_y = 0,
                                  const int window_width = -1,
                                  const int window_height = -1)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = Device::create(Device::dummy_device(), stats, profiler, true);
  ASSERT_NE(device.get(), nullptr);

  const vector<PassDef> &defs = multi_pass_defs();
  const BufferParams params = make_test_buffer_params(
      width, height, defs, window_x, window_y, window_width, window_height);

  RenderBuffers rb(device.get());
  rb.reset(params);
  fill_synthetic_render_buffers(rb, samples, seed);

  /* Build requests covering native 1/3/4 channels AND padded destinations (1->4, 1->3, 3->4). */
  struct ExtractionCase {
    PassAccessor::PassAccessInfo info;
    int num_components;
    string label;
  };
  vector<ExtractionCase> cases;
  for (size_t i = 0; i < defs.size(); ++i) {
    const BufferPass &bp = params.passes[i];
    cases.push_back({PassAccessor::PassAccessInfo(bp), defs[i].req_channels, defs[i].name});
  }
  /* Add padded variants exercising `bevel_pad_strip_pixels` (1->4, 1->3, 3->4). */
  if (const BufferPass *depth = params.find_pass("Depth")) {
    cases.push_back({PassAccessor::PassAccessInfo(*depth), 4, "Depth_pad4"});
    cases.push_back({PassAccessor::PassAccessInfo(*depth), 3, "Depth_pad3"});
  }
  if (const BufferPass *normal = params.find_pass("Normal")) {
    cases.push_back({PassAccessor::PassAccessInfo(*normal), 4, "Normal_pad4"});
  }
  if (const BufferPass *diff_col = params.find_pass("DiffCol")) {
    cases.push_back({PassAccessor::PassAccessInfo(*diff_col), 4, "DiffCol_pad4"});
  }
  /* Add composite PASS_DIFFUSE (sums DiffDir + DiffInd via `film_convert_light_path`). */
  {
    PassAccessor::PassAccessInfo diff_all;
    diff_all.type = PASS_DIFFUSE;
    diff_all.mode = PassMode::NOISY;
    diff_all.offset = PASS_UNUSED;
    cases.push_back({diff_all, 4, "Diffuse_composite_4ch"});
  }

  const size_t total_pixels = size_t(width) * size_t(height) + size_t(dest_pixel_offset);
  vector<vector<float>> ref_buffers(cases.size());
  vector<vector<float>> batch_buffers(cases.size());
  vector<PassAccessorCPU::BatchedPass> batch_reqs;
  batch_reqs.reserve(cases.size());

  for (size_t i = 0; i < cases.size(); ++i) {
    const size_t num_floats = total_pixels * size_t(cases[i].num_components);
    ref_buffers[i].assign(num_floats, -999.0f);
    batch_buffers[i].assign(num_floats, -999.0f);

    PassAccessor::Destination ref_dst(ref_buffers[i].data(), cases[i].num_components);
    ref_dst.offset = dest_pixel_offset;
    const PassAccessorCPU accessor(cases[i].info, params.exposure, samples);
    ASSERT_TRUE(accessor.get_render_tile_pixels(&rb, params, ref_dst)) << cases[i].label;

    PassAccessorCPU::BatchedPass bp;
    bp.pass_access_info = cases[i].info;
    bp.exposure = params.exposure;
    bp.num_samples = samples;
    bp.destination = PassAccessor::Destination(batch_buffers[i].data(), cases[i].num_components);
    bp.destination.offset = dest_pixel_offset;
    batch_reqs.push_back(bp);
  }

  ASSERT_TRUE(PassAccessorCPU::bevel_get_render_tile_passes_batched(
      &rb,
      params,
      std::span<const PassAccessorCPU::BatchedPass>(batch_reqs.data(), batch_reqs.size())));

  for (size_t i = 0; i < cases.size(); ++i) {
    const vector<float> &ref = ref_buffers[i];
    const vector<float> &got = batch_buffers[i];
    ASSERT_EQ(ref.size(), got.size()) << cases[i].label;

    double max_abs = 0.0;
    for (size_t k = 0; k < ref.size(); ++k) {
      const double diff = std::abs(double(ref[k]) - double(got[k]));
      if (diff > max_abs) {
        max_abs = diff;
      }
    }
    EXPECT_EQ(max_abs, 0.0) << "Mismatch in pass " << cases[i].label << " (" << width << "x"
                            << height << ")";
    EXPECT_EQ(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)), 0)
        << "Bitwise mismatch in pass " << cases[i].label << " (" << width << "x" << height << ")";
  }
}

class LegacyMockTile : public OutputDriver::Tile {
 public:
  LegacyMockTile(const int2 size, const std::map<std::string, float> &pass_values)
      : OutputDriver::Tile(make_int2(0, 0), size, size, "ViewLayer", ""),
        pass_values_(pass_values)
  {
  }

  bool get_pass_pixels(const string_view pass_name,
                       const int num_channels,
                       float *pixels) const override
  {
    calls++;
    const auto it = pass_values_.find(std::string(pass_name));
    if (it == pass_values_.end() || pixels == nullptr || num_channels <= 0) {
      return false;
    }
    const size_t n = size_t(size.x) * size_t(size.y) * size_t(num_channels);
    for (size_t i = 0; i < n; ++i) {
      pixels[i] = it->second + float(i % size_t(num_channels)) * 0.25f;
    }
    return true;
  }

  bool set_pass_pixels(const string_view /*pass_name*/,
                       const int /*num_channels*/,
                       const float * /*pixels*/) const override
  {
    return false;
  }

  mutable int calls = 0;

 private:
  std::map<std::string, float> pass_values_;
};

}  // namespace

TEST(BevelPassFast, BatchedMatchesSequentialBitIdentical)
{
  /* 300x19 spans across the 256-pixel L2 strip boundary with a 44-pixel partial tail strip. */
  verify_batched_bit_identical(300, 19, 16, 12345);
}

TEST(BevelPassFast, OddAndPartialDimensionsBitIdentical)
{
  verify_batched_bit_identical(1, 1, 4, 101);
  verify_batched_bit_identical(17, 13, 8, 202);
  verify_batched_bit_identical(257, 5, 32, 303);
  /* Non-zero destination pixel offset simulating multi-device horizontal slicing. */
  verify_batched_bit_identical(65, 11, 12, 404, /*dest_pixel_offset=*/65 * 7);
}

TEST(BevelPassFast, OverscanFallbackMatchesSequential)
{
  verify_batched_bit_identical(64,
                               32,
                               10,
                               505,
                               /*dest_pixel_offset=*/0,
                               /*window_x=*/4,
                               /*window_y=*/3,
                               /*window_width=*/50,
                               /*window_height=*/20);
}

TEST(BevelPassFast, NullBufferAndEmptyBatchSafety)
{
  BufferParams params;
  vector<PassAccessorCPU::BatchedPass> empty_batch;
  EXPECT_FALSE(PassAccessorCPU::bevel_get_render_tile_passes_batched(
      nullptr,
      params,
      std::span<const PassAccessorCPU::BatchedPass>(empty_batch.data(), empty_batch.size())));

  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = Device::create(Device::dummy_device(), stats, profiler, true);
  RenderBuffers rb(device.get());
  rb.reset(make_test_buffer_params(8, 8, multi_pass_defs()));
  EXPECT_TRUE(PassAccessorCPU::bevel_get_render_tile_passes_batched(
      &rb,
      rb.params,
      std::span<const PassAccessorCPU::BatchedPass>(empty_batch.data(), empty_batch.size())));
}

TEST(BevelPassFast, OutputDriverTileDefaultGetPassesFallback)
{
  const int2 tile_size = make_int2(4, 3);
  LegacyMockTile tile(tile_size, {{"Combined", 1.0f}, {"Depth", 5.0f}});

  vector<float> combined(size_t(tile_size.x) * tile_size.y * 4, 0.0f);
  vector<float> depth(size_t(tile_size.x) * tile_size.y * 1, 0.0f);
  vector<float> missing(size_t(tile_size.x) * tile_size.y * 3, 7.0f);

  OutputDriver::Tile::PassRequest reqs[3] = {
      {"Combined", 4, combined.data(), false},
      {"Depth", 1, depth.data(), false},
      {"NonExistentPass", 3, missing.data(), true},
  };

  tile.get_passes_pixels(reqs);

  EXPECT_EQ(tile.calls, 3);
  EXPECT_TRUE(reqs[0].ok);
  EXPECT_TRUE(reqs[1].ok);
  EXPECT_FALSE(reqs[2].ok);
  EXPECT_FLOAT_EQ(combined[0], 1.0f);
  EXPECT_FLOAT_EQ(combined[1], 1.25f);
  EXPECT_FLOAT_EQ(combined[2], 1.5f);
  EXPECT_FLOAT_EQ(combined[3], 1.75f);
  EXPECT_FLOAT_EQ(depth[0], 5.0f);
}

TEST(BevelPassFast, OIDNPersistentCacheKeyAndDevicePolicy)
{
  /* Default DenoiseParams must keep persistent OIDN cache disabled (Stock mode safe). */
  const DenoiseParams default_params;
  EXPECT_FALSE(default_params.bevel_oidn_persistent_cache);

#ifdef WITH_OPENIMAGEDENOISE
  /* Strictly CUDA / OptiX / HIP ONLY — never SYCL (`DEVICE_ONEAPI`) or Metal (`DEVICE_METAL`). */
  EXPECT_TRUE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_CUDA));
  EXPECT_TRUE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_OPTIX));
  EXPECT_TRUE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_HIP));

  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_ONEAPI));
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_METAL));
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_CPU));
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_MULTI));
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_NONE));
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_is_cacheable_device_type(DEVICE_DUMMY));

  OIDNDenoiserGPU::BevelCacheKey base;
  base.device_type = DEVICE_OPTIX;
  base.device_num = 0;
  base.device_id = "CUDA_NVIDIA_RTX_0000:01:00";
  base.quality = DENOISER_QUALITY_HIGH;
  base.use_albedo = true;
  base.use_normal = true;
  base.max_mem = 768;
  base.custom_weights_id = "";

  OIDNDenoiserGPU::BevelCacheKey same = base;
  EXPECT_EQ(base, same);

  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.device_type = DEVICE_CUDA;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.device_num = 1;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.device_id = "CUDA_NVIDIA_RTX_0000:02:00";
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.quality = DENOISER_QUALITY_BALANCED;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.use_albedo = false;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.use_normal = false;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.max_mem = 384;
    EXPECT_NE(base, diff);
  }
  {
    OIDNDenoiserGPU::BevelCacheKey diff = base;
    diff.custom_weights_id = "/tmp/custom.tza";
    EXPECT_NE(base, diff);
  }

  /* Eviction and shutdown calls must be safe and leave the cache empty. */
  OIDNDenoiserGPU::bevel_clear_persistent_cache(false);
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_has_persistent_cache_entry());
  OIDNDenoiserGPU::bevel_clear_persistent_cache(true);
  EXPECT_FALSE(OIDNDenoiserGPU::bevel_has_persistent_cache_entry());
#endif
}

CCL_NAMESPACE_END
