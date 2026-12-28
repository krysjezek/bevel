/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-4 -- temporal records, manifest and window. Records are written from small
 * synthetic render buffers into a fresh temporary directory, which each test removes. */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
#include <chrono> /* BEVEL: BV-B5-7 */
#include <memory> /* BEVEL: BV-B5-7 */
#include <thread> /* BEVEL: BV-B5-7 */

#include <gtest/gtest.h>

#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>

#include "device/denoise.h"
#include "device/device.h"
#include "integrator/bevel_temporal_record.h"
#include "integrator/bevel_temporal_stable.h"
#include "session/buffers.h"
#include "session/tile.h"

#include "util/path.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/simd.h" /* BEVEL: BV-B5-7 */

CCL_NAMESPACE_BEGIN

namespace {

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  float uniform(float lo, float hi)
  {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return float(lo + (hi - lo) * (double(s >> 11) * (1.0 / 9007199254740992.0)));
  }
};

struct PassSpec {
  PassType type;
  PassMode mode;
  const char *name;
};

/* Passes of a typical bake: both Combined slots, the blend and denoiser inputs, adaptive
 * sampling. */
const vector<PassSpec> &gate_passes()
{
  static const vector<PassSpec> passes = {
      {PASS_COMBINED, PassMode::DENOISED, "Combined"},
      {PASS_COMBINED, PassMode::NOISY, "Noisy Image"},
      {PASS_DEPTH, PassMode::NOISY, "Depth"},
      {PASS_MOTION, PassMode::NOISY, "Vector"},
      {PASS_MOTION_WEIGHT, PassMode::NOISY, "Motion Weight"},
      {PASS_DENOISING_ALBEDO, PassMode::NOISY, "Denoising Albedo"},
      {PASS_DENOISING_NORMAL, PassMode::NOISY, "Denoising Normal"},
      {PASS_DENOISING_DEPTH, PassMode::NOISY, "Denoising Depth"},
      {PASS_SAMPLE_COUNT, PassMode::NOISY, "Sample Count"},
      {PASS_ADAPTIVE_AUX_BUFFER, PassMode::NOISY, "Adaptive Aux Buffer"},
  };
  return passes;
}

bool is_float_pass(const PassType type)
{
  return type == PASS_DEPTH || type == PASS_DENOISING_DEPTH || type == PASS_POSITION ||
         type == PASS_OBJECT_ID || type == PASS_MATERIAL_ID || type == PASS_CRYPTOMATTE ||
         type == PASS_SAMPLE_COUNT;
}

BufferParams make_params(const int w, const int h, const vector<PassSpec> &specs)
{
  BufferParams p;
  p.width = w;
  p.height = h;
  p.window_width = w;
  p.window_height = h;
  p.full_width = w;
  p.full_height = h;
  p.layer = ustring("View Layer");
  p.view = ustring("");
  int offset = 0;
  for (const PassSpec &s : specs) {
    BufferPass pass;
    pass.type = s.type;
    pass.mode = s.mode;
    pass.name = ustring(s.name);
    pass.offset = offset;
    offset += pass.get_info().num_components;
    p.passes.push_back(pass);
  }
  p.update_passes();
  return p;
}

/* A host-only render buffer. */
class TestBuffers {
 public:
  TestBuffers(const int w, const int h, const vector<PassSpec> &specs)
  {
    device_ = Device::create(Device::dummy_device(), stats_, profiler_, true);
    buffers_ = make_unique<RenderBuffers>(device_.get());
    buffers_->reset(make_params(w, h, specs));
  }

  RenderBuffers &buffers()
  {
    return *buffers_;
  }

  float *pixel(const int x, const int y)
  {
    const BufferParams &p = buffers_->params;
    return buffers_->buffer.data() + (int64_t(y) * p.width + x) * p.pass_stride;
  }

  /* Fills every pass with plausible values that are not half-representable. */
  void fill(const int samples, const uint64_t seed)
  {
    Rng rng(seed);
    const BufferParams &p = buffers_->params;
    for (int y = 0; y < p.height; y++) {
      for (int x = 0; x < p.width; x++) {
        float *px = pixel(x, y);
        for (const BufferPass &pass : p.passes) {
          const int n = pass.get_info().num_components;
          for (int c = 0; c < n; c++) {
            float v;
            switch (pass.type) {
              case PASS_SAMPLE_COUNT: {
                /* The kernel stores the count as uint bits. */
                const uint count = uint(samples);
                std::memcpy(&v, &count, sizeof(v));
                break;
              }
              case PASS_MOTION_WEIGHT:
                v = float(samples);
                break;
              case PASS_DEPTH:
              case PASS_DENOISING_DEPTH:
                v = rng.uniform(1.0f, 20.0f);
                break;
              case PASS_MOTION:
                v = rng.uniform(-3.0f, 3.0f) * float(samples);
                break;
              default:
                v = rng.uniform(0.01f, 2.0f) * float(samples);
                break;
            }
            px[pass.offset + c] = v;
          }
        }
      }
    }
  }

 private:
  Stats stats_;
  Profiler profiler_;
  unique_ptr<Device> device_;
  unique_ptr<RenderBuffers> buffers_;
};

class TempDir {
 public:
  TempDir()
  {
    path_ = path_join(OIIO::Filesystem::temp_directory_path(),
                      "bevel_record_test_" + OIIO::Filesystem::unique_path());
    path_create_directories(path_join(path_, "x"));
  }
  ~TempDir()
  {
    std::string err;
    OIIO::Filesystem::remove_all(path_, err);
  }
  const string &path() const
  {
    return path_;
  }

 private:
  string path_;
};

BevelTemporalRecordInfo make_info(const int frame,
                                  const int samples,
                                  const string &camera = "Camera",
                                  const string &hash = "h1")
{
  BevelTemporalRecordInfo info;
  info.frame = frame;
  info.layer = "View Layer";
  info.view = "";
  info.camera = camera;
  info.settings_hash = hash;
  info.complete = true;
  info.samples = samples;
  return info;
}

vector<float> make_share(const int w, const int h, const uint64_t seed)
{
  Rng rng(seed);
  vector<float> share(size_t(w) * h);
  for (float &v : share) {
    v = rng.uniform(0.0f, 1.0f);
  }
  return share;
}

/* Channel formats of part 0, by channel name. */
map<string, OIIO::TypeDesc> channel_formats(const string &path)
{
  map<string, OIIO::TypeDesc> formats;
  auto in = OIIO::ImageInput::open(path);
  EXPECT_TRUE(in);
  if (!in) {
    return formats;
  }
  const OIIO::ImageSpec &spec = in->spec();
  for (int c = 0; c < spec.nchannels; c++) {
    formats[spec.channelnames[c]] = spec.channelformat(c);
  }
  return formats;
}

/* Reads a record back with the stock reader. */
bool stock_read(const string &path, TestBuffers &out, DenoiseParams &dp)
{
  TileManager tile_manager;
  return tile_manager.read_full_buffer_from_disk(path, &out.buffers(), &dp);
}

/* Writes a one-frame record for the cache tests: valid content unless `black`. */
void write_cache_record(const string &dir,
                        const int frame,
                        const string &camera,
                        const string &hash = "h1",
                        const bool black = false)
{
  TestBuffers tb(8, 8, gate_passes());
  tb.fill(4, uint64_t(frame) + 100);
  if (black) {
    const BufferPass *pass = tb.buffers().params.find_pass(PASS_COMBINED, PassMode::DENOISED);
    for (int y = 0; y < 8; y++) {
      for (int x = 0; x < 8; x++) {
        float *px = tb.pixel(x, y) + pass->offset;
        px[0] = px[1] = px[2] = 0.0f;
      }
    }
  }
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      bevel_temporal_record_path(dir, "View Layer", "", frame),
      tb.buffers(),
      DenoiseParams(),
      {},
      make_info(frame, 4, camera, hash),
      &error))
      << error;
}

vector<int> range_vec(const int a, const int b)
{
  vector<int> v;
  for (int i = a; i <= b; i++) {
    v.push_back(i);
  }
  return v;
}

}  // namespace

TEST(BevelTemporalRecord, RoundTripHalfAndFloat)
{
  TempDir dir;
  const int w = 16, h = 12;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(16, 1);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 5);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), make_share(w, h, 2), make_info(5, 16), &error))
      << error;

  /* Channel formats: FLOAT list FLOAT, the rest HALF. */
  const map<string, OIIO::TypeDesc> formats = channel_formats(path);
  ASSERT_FALSE(formats.empty());
  for (const auto &[name, format] : formats) {
    const bool want_float = name.find("Depth") != string::npos ||
                            name.find("Sample Count") != string::npos;
    EXPECT_EQ(format, want_float ? OIIO::TypeDesc::FLOAT : OIIO::TypeDesc::HALF) << name;
  }

  TestBuffers back(1, 1, gate_passes());
  DenoiseParams dp;
  ASSERT_TRUE(stock_read(path, back, dp));
  ASSERT_EQ(back.buffers().params.pass_stride, tb.buffers().params.pass_stride);
  for (const BufferPass &pass : tb.buffers().params.passes) {
    const int n = pass.get_info().num_components;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < n; c++) {
          const float in = tb.pixel(x, y)[pass.offset + c];
          const float got = back.pixel(x, y)[pass.offset + c];
          const float want = is_float_pass(pass.type) ? in : bevel_half_round(in);
          ASSERT_EQ(got, want) << pass.name << " x " << x << " y " << y << " c " << c;
        }
      }
    }
  }
}

TEST(BevelTemporalRecord, ReadableByStockReader)
{
  TempDir dir;
  const int w = 10, h = 7;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(8, 3);
  tb.buffers().params.exposure = 1.5f;
  DenoiseParams dp;
  dp.use = true;
  dp.type = DENOISER_OPENIMAGEDENOISE;
  dp.prefilter = DENOISER_PREFILTER_ACCURATE;
  dp.quality = DENOISER_QUALITY_BALANCED;
  dp.passes = DENOISER_PASS_ALBEDO;
  dp.temporally_stable = true;
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 9);
  string error;
  ASSERT_TRUE(
      bevel_temporal_record_write(path, tb.buffers(), dp, {}, make_info(9, 8), &error))
      << error;

  TestBuffers back(1, 1, {{PASS_COMBINED, PassMode::NOISY, "x"}});
  DenoiseParams dp_back;
  ASSERT_TRUE(stock_read(path, back, dp_back));

  const BufferParams &a = tb.buffers().params;
  const BufferParams &b = back.buffers().params;
  EXPECT_EQ(b.width, w);
  EXPECT_EQ(b.height, h);
  EXPECT_EQ(b.exposure, 1.5f);
  EXPECT_EQ(b.layer, a.layer);
  ASSERT_EQ(b.passes.size(), a.passes.size());
  for (size_t i = 0; i < a.passes.size(); i++) {
    /* Field by field: an empty light group reads back as `ustring("")`, not `ustring()`. */
    EXPECT_EQ(a.passes[i].type, b.passes[i].type);
    EXPECT_EQ(a.passes[i].mode, b.passes[i].mode);
    EXPECT_EQ(a.passes[i].name, b.passes[i].name);
    EXPECT_EQ(a.passes[i].include_albedo, b.passes[i].include_albedo);
    EXPECT_EQ(a.passes[i].lightgroup.string(), b.passes[i].lightgroup.string());
    EXPECT_EQ(a.passes[i].offset, b.passes[i].offset);
  }
  for (const BufferPass &pass : a.passes) {
    const int n = pass.get_info().num_components;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < n; c++) {
          const float in = tb.pixel(x, y)[pass.offset + c];
          const float want = is_float_pass(pass.type) ? in : bevel_half_round(in);
          ASSERT_EQ(back.pixel(x, y)[pass.offset + c], want) << pass.name;
        }
      }
    }
  }
  EXPECT_EQ(dp_back.use, true);
  EXPECT_EQ(dp_back.type, DENOISER_OPENIMAGEDENOISE);
  EXPECT_EQ(dp_back.prefilter, DENOISER_PREFILTER_ACCURATE);
  EXPECT_EQ(dp_back.quality, DENOISER_QUALITY_BALANCED);
  EXPECT_EQ(dp_back.passes, DENOISER_PASS_ALBEDO);
  EXPECT_EQ(dp_back.temporally_stable, true);

  BevelTemporalRecordInfo info;
  ASSERT_TRUE(bevel_temporal_record_read_info(path, info, &error)) << error;
  EXPECT_EQ(info.frame, 9);
  EXPECT_EQ(info.layer, "View Layer");
  EXPECT_EQ(info.view, "");
  EXPECT_EQ(info.camera, "Camera");
  EXPECT_EQ(info.settings_hash, "h1");
  EXPECT_TRUE(info.complete);
  EXPECT_EQ(info.samples, 8);
  EXPECT_TRUE(info.metadata.empty());
}

/* BEVEL: BV-B3-7 -- render-result metadata (cryptomatte) kept in the record header. */
TEST(BevelTemporalRecord, MetadataRoundTrip)
{
  TempDir dir;
  TestBuffers tb(8, 8, gate_passes());
  tb.fill(4, 4);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 3);
  BevelTemporalRecordInfo info = make_info(3, 4);
  info.metadata = {
      {"cryptomatte/f2fcad2/name", "View Layer.CryptoObject"},
      {"cryptomatte/f2fcad2/manifest", "{\"Cube\":\"5e2d5f00\",\"L\\u00e4mp\":\"00000001\"}"},
      {"cryptomatte/f2fcad2/hash", "MurmurHash3_32"},
  };
  string error;
  ASSERT_TRUE(
      bevel_temporal_record_write(path, tb.buffers(), DenoiseParams(), {}, info, &error))
      << error;
  BevelTemporalRecordInfo back;
  ASSERT_TRUE(bevel_temporal_record_read_info(path, back, &error)) << error;
  map<string, string> want(info.metadata.begin(), info.metadata.end());
  map<string, string> got(back.metadata.begin(), back.metadata.end());
  EXPECT_EQ(got, want);
}

TEST(BevelTemporalRecord, HasBothCombinedSlots)
{
  TempDir dir;
  const int w = 8, h = 8;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(4, 4);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), {}, make_info(1, 4), &error))
      << error;

  TestBuffers back(1, 1, gate_passes());
  DenoiseParams dp;
  ASSERT_TRUE(stock_read(path, back, dp));
  const BufferParams &p = back.buffers().params;
  const BufferPass *noisy = p.find_pass(PASS_COMBINED, PassMode::NOISY);
  const BufferPass *denoised = p.find_pass(PASS_COMBINED, PassMode::DENOISED);
  ASSERT_NE(noisy, nullptr);
  ASSERT_NE(denoised, nullptr);
  ASSERT_NE(noisy->offset, denoised->offset);
  int differ = 0;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      for (int c = 0; c < 4; c++) {
        const float n = back.pixel(x, y)[noisy->offset + c];
        const float d = back.pixel(x, y)[denoised->offset + c];
        EXPECT_EQ(n, bevel_half_round(tb.pixel(x, y)[noisy->offset + c]));
        EXPECT_EQ(d, bevel_half_round(tb.pixel(x, y)[denoised->offset + c]));
        differ += (n != d);
      }
    }
  }
  EXPECT_GT(differ, w * h * 3);
}

TEST(BevelTemporalRecord, StableViewMatchesFinalised)
{
  TempDir dir;
  const int w = 9, h = 6, samples = 4;
  /* No sample count pass: the accessor divides by the record's sample count. */
  const vector<PassSpec> specs = {
      {PASS_COMBINED, PassMode::DENOISED, "Combined"},
      {PASS_COMBINED, PassMode::NOISY, "Noisy Image"},
      {PASS_DEPTH, PassMode::NOISY, "Depth"},
      {PASS_MOTION, PassMode::NOISY, "Vector"},
      {PASS_MOTION_WEIGHT, PassMode::NOISY, "Motion Weight"},
  };
  TestBuffers tb(w, h, specs);
  tb.fill(samples, 5);
  const vector<float> share = make_share(w, h, 6);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 3);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), share, make_info(3, samples), &error))
      << error;

  BevelStableFrame f;
  ASSERT_TRUE(bevel_temporal_record_read_stable(path, f, &error)) << error;
  EXPECT_EQ(f.frame, 3);
  ASSERT_EQ(f.colour.width, w);
  ASSERT_EQ(f.colour.height, h);
  ASSERT_EQ(f.colour.channels, 3);
  ASSERT_EQ(f.vector.channels, 4);
  ASSERT_EQ(f.depth.channels, 1);
  ASSERT_EQ(f.share.channels, 1);

  const BufferParams &p = tb.buffers().params;
  const int o_col = p.get_pass_offset(PASS_COMBINED, PassMode::DENOISED);
  const int o_vec = p.get_pass_offset(PASS_MOTION);
  const int o_z = p.get_pass_offset(PASS_DEPTH);
  const float inv = 1.0f / float(samples);
  for (int y = 0; y < h; y++) {
    /* Top row first: output row y is buffer row h - 1 - y. */
    const int by = h - 1 - y;
    for (int x = 0; x < w; x++) {
      const float *px = tb.pixel(x, by);
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < 3; c++) {
        ASSERT_EQ(f.colour.data[i * 3 + c], bevel_half_round(bevel_half_round(px[o_col + c]) * inv));
      }
      for (int c = 0; c < 4; c++) {
        ASSERT_EQ(f.vector.data[i * 4 + c], bevel_half_round(bevel_half_round(px[o_vec + c]) * inv));
      }
      ASSERT_EQ(f.depth.data[i], px[o_z]);
      ASSERT_EQ(f.share.data[i], bevel_half_round(share[size_t(by) * w + x]));
    }
  }
}

/* One half ulp at x (subnormal spacing 2^-24 below 2^-14). */
float half_ulp(const float x)
{
  const float a = std::fabs(x);
  if (a < 6.103515625e-05f) {
    return 5.9604644775390625e-08f;
  }
  return std::ldexp(1.0f, std::ilogb(a) - 10);
}

/* Records hold N x v as half, so a non-power-of-two N gives half(half(N v) / N): within one half
 * ulp of half(v), not equal. Depth is FLOAT and exact. */
TEST(BevelTemporalRecord, StableViewWithinHalfUlpOfTstable)
{
  for (const int samples : {3, 37}) {
    TempDir dir;
    const int w = 16, h = 12;
    const vector<PassSpec> specs = {
        {PASS_COMBINED, PassMode::DENOISED, "Combined"},
        {PASS_DEPTH, PassMode::NOISY, "Depth"},
        {PASS_MOTION, PassMode::NOISY, "Vector"},
        {PASS_MOTION_WEIGHT, PassMode::NOISY, "Motion Weight"},
    };
    TestBuffers tb(w, h, specs);
    tb.fill(samples, 20 + samples);
    const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
    string error;
    ASSERT_TRUE(bevel_temporal_record_write(
        path, tb.buffers(), DenoiseParams(), {}, make_info(1, samples), &error))
        << error;
    BevelStableFrame f;
    ASSERT_TRUE(bevel_temporal_record_read_stable(path, f, &error)) << error;

    const BufferParams &p = tb.buffers().params;
    const int o_col = p.get_pass_offset(PASS_COMBINED, PassMode::DENOISED);
    const int o_vec = p.get_pass_offset(PASS_MOTION);
    const int o_z = p.get_pass_offset(PASS_DEPTH);
    const float n = float(samples);
    int inexact = 0;
    for (int y = 0; y < h; y++) {
      const int by = h - 1 - y;
      for (int x = 0; x < w; x++) {
        const float *px = tb.pixel(x, by);
        const size_t i = size_t(y) * w + x;
        auto check = [&](const float got, const float accumulated) {
          const float want = bevel_half_round(accumulated / n);
          const float tol = std::max(half_ulp(want), half_ulp(got));
          EXPECT_LE(std::fabs(got - want), tol)
              << "N " << samples << " x " << x << " y " << y << " got " << got << " want "
              << want;
          inexact += (got != want);
        };
        for (int c = 0; c < 3; c++) {
          check(f.colour.data[i * 3 + c], px[o_col + c]);
        }
        for (int c = 0; c < 4; c++) {
          check(f.vector.data[i * 4 + c], px[o_vec + c]);
        }
        ASSERT_EQ(f.depth.data[i], px[o_z]);
      }
    }
    std::cout << "N " << samples << ": " << inexact << " of " << w * h * 7
              << " colour/vector values differ from half(v) by 1 ulp\n";
  }
}

TEST(BevelTemporalRecord, OverflowChannelStoredFloat)
{
  TempDir dir;
  TestBuffers tb(8, 8, gate_passes());
  tb.fill(4, 7);
  const int o = tb.buffers().params.get_pass_offset(PASS_COMBINED, PassMode::NOISY);
  tb.pixel(3, 2)[o + 0] = 1.0e6f + 0.25f;
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 2);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), {}, make_info(2, 4), &error))
      << error;

  const map<string, OIIO::TypeDesc> formats = channel_formats(path);
  int float_noisy = 0, half_noisy = 0;
  for (const auto &[name, format] : formats) {
    if (name.find("Noisy Image.R") != string::npos) {
      EXPECT_EQ(format, OIIO::TypeDesc::FLOAT);
      float_noisy++;
    }
    if (name.find("Noisy Image.G") != string::npos) {
      EXPECT_EQ(format, OIIO::TypeDesc::HALF);
      half_noisy++;
    }
  }
  EXPECT_EQ(float_noisy, 1);
  EXPECT_EQ(half_noisy, 1);

  TestBuffers back(1, 1, gate_passes());
  DenoiseParams dp;
  ASSERT_TRUE(stock_read(path, back, dp));
  EXPECT_EQ(back.pixel(3, 2)[o + 0], 1.0e6f + 0.25f);
  EXPECT_EQ(back.pixel(0, 0)[o + 0], tb.pixel(0, 0)[o + 0]);
  EXPECT_EQ(back.pixel(0, 0)[o + 1], bevel_half_round(tb.pixel(0, 0)[o + 1]));
}

TEST(BevelTemporalRecord, AtomicWrite)
{
  TempDir dir;
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 4);
  ASSERT_EQ(path.substr(path.size() - 4), ".exr");
  const string stale = path.substr(0, path.size() - 4) + ".deadbeef.tmp.exr";
  ASSERT_TRUE(path_write_text(stale, "truncated by a crash"));
  OIIO::Filesystem::last_write_time(stale, std::time(nullptr) - 3600);

  write_cache_record(dir.path(), 4, "Camera");

  std::vector<std::string> files;
  OIIO::Filesystem::get_directory_entries(dir.path(), files);
  ASSERT_EQ(files.size(), 1u);
  EXPECT_EQ(path_filename(files[0]), path_filename(path));

  /* A failed rename (the target is a directory) leaves no temporary file. */
  const string blocked = path_join(dir.path(), "blocked.exr");
  ASSERT_TRUE(path_create_directories(path_join(blocked, "x")));
  TestBuffers tb(4, 4, gate_passes());
  tb.fill(4, 9);
  string error;
  EXPECT_FALSE(bevel_temporal_record_write(
      blocked, tb.buffers(), DenoiseParams(), {}, make_info(4, 4), &error));
  EXPECT_FALSE(error.empty());
  files.clear();
  OIIO::Filesystem::get_directory_entries(dir.path(), files);
  EXPECT_EQ(files.size(), 2u);

  /* A share of the wrong size is refused before anything is written. */
  EXPECT_FALSE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), vector<float>(3, 0.0f), make_info(4, 4), &error));
  EXPECT_NE(error.find("share"), string::npos) << error;
}

TEST(BevelTemporalRecord, InvalidRecordIsCut)
{
  BevelStableFrame f;
  f.frame = 1;
  f.colour.width = 4;
  f.colour.height = 4;
  f.colour.channels = 3;
  f.colour.data.assign(48, 0.5f);
  f.vector = f.colour;
  f.vector.channels = 4;
  f.vector.data.assign(64, 0.0f);
  BevelTemporalRecordInfo info = make_info(1, 16);
  string reason;
  EXPECT_TRUE(bevel_temporal_record_validate(f, info, &reason)) << reason;

  BevelTemporalRecordInfo incomplete = info;
  incomplete.complete = false;
  EXPECT_FALSE(bevel_temporal_record_validate(f, incomplete, &reason));
  EXPECT_NE(reason.find("incomplete"), string::npos) << reason;

  BevelTemporalRecordInfo no_samples = info;
  no_samples.samples = 0;
  EXPECT_FALSE(bevel_temporal_record_validate(f, no_samples, &reason));
  EXPECT_NE(reason.find("samples"), string::npos) << reason;

  BevelStableFrame nan = f;
  nan.colour.data[17] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(bevel_temporal_record_validate(nan, info, &reason));
  EXPECT_NE(reason.find("NaN"), string::npos) << reason;

  BevelStableFrame black = f;
  black.colour.data.assign(48, 0.0f);
  EXPECT_FALSE(bevel_temporal_record_validate(black, info, &reason));
  EXPECT_NE(reason.find("black"), string::npos) << reason;

  /* BEVEL: BV-B5-7: below the smallest normal half (2^-14) is black: a denoised fade to black
   * holds half subnormals; one pixel at 2^-14 is lit. */
  BevelStableFrame faint = f;
  faint.colour.data.assign(48, 5.36e-7f);
  faint.colour.data[5] = -3e-5f;
  EXPECT_FALSE(bevel_temporal_record_validate(faint, info, &reason));
  EXPECT_NE(reason.find("black"), string::npos) << reason;
  faint.colour.data[7] = 6.103515625e-05f;
  EXPECT_TRUE(bevel_temporal_record_validate(faint, info, &reason)) << reason;
}

TEST(BevelTemporalRecord, WindowTruncatesAtRangeEnds)
{
  TempDir dir;
  for (int f = 1; f <= 12; f++) {
    write_cache_record(dir.path(), f, "Camera");
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.window(11, 3, 1, 12), range_vec(8, 12));
  EXPECT_EQ(cache.window(2, 3, 1, 12), range_vec(1, 5));
  EXPECT_EQ(cache.window(6, 3, 1, 12), range_vec(3, 9));
  EXPECT_EQ(cache.window(6, 0, 1, 12), range_vec(6, 6));
  /* Outside the range, nothing. */
  EXPECT_TRUE(cache.window(13, 3, 1, 12).empty());
}

TEST(BevelTemporalRecord, WindowTruncatesAtCameraChange)
{
  TempDir dir;
  for (int f = 1; f <= 16; f++) {
    write_cache_record(dir.path(), f, f < 10 ? "A" : "B");
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.window(9, 3, 1, 16), range_vec(6, 9));
  EXPECT_EQ(cache.window(10, 3, 1, 16), range_vec(10, 13));
}

TEST(BevelTemporalRecord, WindowTruncatesAtInvalidRecord)
{
  TempDir dir;
  for (int f = 1; f <= 9; f++) {
    write_cache_record(dir.path(), f, "Camera", "h1", f == 7);
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.window(5, 3, 1, 9), range_vec(2, 6));
  EXPECT_TRUE(cache.window(7, 3, 1, 9).empty());
  EXPECT_EQ(cache.stable_view(7), nullptr);
  EXPECT_EQ(cache.window(8, 3, 1, 9), range_vec(8, 9));
}

TEST(BevelTemporalRecord, MissingListsHalo)
{
  TempDir dir;
  for (int f = 7; f <= 10; f++) {
    write_cache_record(dir.path(), f, "Camera");
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.missing(10, 3, 1, 20), (vector<int>{11, 12, 13}));
  EXPECT_EQ(cache.missing(10, 3, 1, 12), (vector<int>{11, 12}));
  EXPECT_TRUE(cache.missing(8, 1, 1, 20).empty());
  EXPECT_EQ(cache.window(10, 3, 1, 20), range_vec(7, 10));
}

TEST(BevelTemporalRecord, MissingListsInvalidRecords)
{
  TempDir dir;
  for (int f = 7; f <= 12; f++) {
    TestBuffers tb(8, 8, gate_passes());
    tb.fill(4, uint64_t(f) + 100);
    BevelTemporalRecordInfo info = make_info(f, 4);
    if (f == 11) {
      info.complete = false;
    }
    if (f == 12) {
      info.samples = 0;
    }
    string error;
    ASSERT_TRUE(bevel_temporal_record_write(bevel_temporal_record_path(dir.path(), "View Layer", "", f),
                                            tb.buffers(),
                                            DenoiseParams(),
                                            {},
                                            info,
                                            &error))
        << error;
  }
  write_cache_record(dir.path(), 6, "Camera", "h1", true);
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.missing(10, 3, 1, 20), (vector<int>{11, 12, 13}));
  /* Frame 6 is all black: re-baked once a window has found it invalid. */
  EXPECT_EQ(cache.missing(8, 2, 1, 20), (vector<int>{}));
  EXPECT_EQ(cache.window(8, 2, 1, 20), range_vec(7, 10));
  EXPECT_EQ(cache.window(7, 1, 1, 20), range_vec(7, 8));
  EXPECT_EQ(cache.missing(8, 2, 1, 20), (vector<int>{6}));
}

TEST(BevelTemporalRecord, StaleHashIgnored)
{
  TempDir dir;
  for (int f = 1; f <= 6; f++) {
    write_cache_record(dir.path(), f, "Camera", f == 4 ? "old" : "h1");
  }
  /* Another view layer's record of frame 4 is not this cache's. */
  {
    TestBuffers tb(8, 8, gate_passes());
    tb.fill(4, 50);
    BevelTemporalRecordInfo info = make_info(4, 4);
    info.layer = "Other";
    string error;
    ASSERT_TRUE(bevel_temporal_record_write(
        bevel_temporal_record_path(dir.path(), "Other", "", 4),
        tb.buffers(), DenoiseParams(), {}, info, &error))
        << error;
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  EXPECT_EQ(cache.missing(4, 2, 1, 6), (vector<int>{4}));
  EXPECT_EQ(cache.window(2, 3, 1, 6), range_vec(1, 3));
  EXPECT_EQ(cache.window(5, 3, 1, 6), range_vec(5, 6));
  EXPECT_TRUE(cache.window(4, 3, 1, 6).empty());
  EXPECT_EQ(cache.stable_view(4), nullptr);
  EXPECT_EQ(cache.record_path(4), "");

  BevelTemporalCache old(dir.path(), "View Layer", "", "old");
  EXPECT_EQ(old.window(4, 3, 1, 6), range_vec(4, 4));
}

TEST(BevelTemporalRecord, StableViewCacheAndRelease)
{
  TempDir dir;
  for (int f = 1; f <= 5; f++) {
    write_cache_record(dir.path(), f, "Camera");
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  ASSERT_EQ(cache.window(3, 1, 1, 5), range_vec(2, 4));
  const BevelStableFrame *a = cache.stable_view(3);
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->frame, 3);
  EXPECT_EQ(a->colour.width, 8);
  EXPECT_EQ(cache.stable_view(3), a);
  cache.release_before(5);
  const BevelStableFrame *b = cache.stable_view(3);
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(b->frame, 3);
}

TEST(BevelTemporalRecord, DeletableAfterReplay)
{
  TempDir dir;
  for (int f = 1; f <= 12; f++) {
    write_cache_record(dir.path(), f, "Camera");
  }
  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  vector<string> want;
  for (int f = 1; f <= 7; f++) {
    want.push_back(bevel_temporal_record_path(dir.path(), "View Layer", "", f));
  }
  EXPECT_EQ(cache.deletable(10, 3), want);
  EXPECT_TRUE(cache.deletable(3, 3).empty());
}

TEST(BevelTemporalRecord, BytesPerPixelBudget)
{
  TempDir dir;
  const int w = 32, h = 32;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(64, 11);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), make_share(w, h, 12), make_info(1, 64), &error))
      << error;
  const size_t bytes = bevel_temporal_record_pixel_bytes(path);
  const size_t zip = path_file_size(path);
  std::cout << "record: " << bytes << " B/px uncompressed, " << double(zip) / (w * h)
            << " B/px zip\n";
  EXPECT_GT(bytes, 0u);
  EXPECT_LE(bytes, 60u);
}

TEST(BevelTemporalRecord, RecordPathEncoding)
{
  const string a = bevel_temporal_record_path("d", "View Layer", "left", 7);
  EXPECT_EQ(path_filename(a), "View_20Layer.left.000007.exr");
  EXPECT_NE(bevel_temporal_record_path("d", "a b", "", 1),
            bevel_temporal_record_path("d", "a_20b", "", 1));
  EXPECT_NE(bevel_temporal_record_path("d", "a.b", "", 1),
            bevel_temporal_record_path("d", "a", "b", 1));
}

TEST(BevelTemporalRecord, SettingsHash)
{
  BevelTemporalHashInputs in;
  in.width = 1920;
  in.height = 1080;
  in.samples = 128;
  in.passes = {"Combined", "Vector"};
  in.cameras = {{1, "A"}, {2, "A"}};
  in.mode = "STABLE";
  in.radius = 3;
  in.bevel_props = {{"bevel_temporal_mode", "STABLE"}, {"bevel_mode", "BEVEL"}};
  const string h0 = bevel_temporal_settings_hash(in);
  EXPECT_EQ(h0.size(), 32u);
  EXPECT_EQ(bevel_temporal_settings_hash(in), h0);

  auto changed = [&](auto mutate) {
    BevelTemporalHashInputs c = in;
    mutate(c);
    return bevel_temporal_settings_hash(c) != h0;
  };
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.samples = 64; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.width = 1280; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.border_max_x = 0.5f; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.adaptive_threshold = 0.01f; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.seed = 2; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.denoise.quality = DENOISER_QUALITY_FAST; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.passes.push_back("Depth"); }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.cameras[2] = "B"; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.mode = "ACCUMULATE"; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.radius = 2; }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) { c.bevel_props["bevel_mode"] = "STOCK"; }));
  EXPECT_FALSE(changed([](BevelTemporalHashInputs &c) {
    c.bevel_props["bevel_temporal_cache_dir"] = "/tmp/x";
    c.bevel_props["bevel_temporal_chunk"] = "2";
    c.bevel_props["bevel_temporal_keep_cache"] = "True";
  }));
  /* Only those three are excluded: another prop with "cache" in its name still counts. */
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) {
    c.bevel_props["bevel_guiding_cache_size"] = "64";
  }));
  EXPECT_TRUE(changed([](BevelTemporalHashInputs &c) {
    c.bevel_props["bevel_keep_highlights"] = "True";
  }));
}

TEST(BevelTemporalRecord, ManifestRoundTrip)
{
  TempDir dir;
  BevelTemporalManifest m;
  m.settings_hash = "0123456789abcdef0123456789abcdef";
  m.blend_path = "C:\\scenes\\shot \"a\"\\\xC3\xA9t\xC3\xA9.blend";
  m.blend_mtime = 1765300000;
  m.frame_start = -2;
  m.frame_end = 40;
  m.build_hash = "0123456789ab";
  m.frame_status = {{-2, "complete"}, {3, "failed"}, {40, "complete"}};
  m.records = {{"View Layer", ""}, {"Second \"x\"", "left"}};
  m.scene = "Shot \"A\"";
  const string path = bevel_temporal_manifest_file(dir.path());
  EXPECT_EQ(path_filename(path), "manifest.json");
  string error;
  ASSERT_TRUE(bevel_temporal_manifest_write(path, m, &error)) << error;

  BevelTemporalManifest r;
  ASSERT_TRUE(bevel_temporal_manifest_read(path, r, &error)) << error;
  EXPECT_EQ(r.settings_hash, m.settings_hash);
  EXPECT_EQ(r.blend_path, m.blend_path);
  EXPECT_EQ(r.blend_mtime, m.blend_mtime);
  EXPECT_EQ(r.frame_start, m.frame_start);
  EXPECT_EQ(r.frame_end, m.frame_end);
  EXPECT_EQ(r.build_hash, m.build_hash);
  EXPECT_EQ(r.frame_status, m.frame_status);
  EXPECT_EQ(r.records, m.records);
  EXPECT_EQ(r.scene, m.scene);
  /* BV-B3-7: the marker key. */
  string text;
  ASSERT_TRUE(path_read_text(path, text));
  EXPECT_NE(text.find("\"bevel_temporal_manifest\": 1"), string::npos);

  std::vector<std::string> files;
  OIIO::Filesystem::get_directory_entries(dir.path(), files);
  EXPECT_EQ(files.size(), 1u);

  ASSERT_TRUE(path_write_text(path, "{\"settings_hash\": "));
  EXPECT_FALSE(bevel_temporal_manifest_read(path, r, &error));
  EXPECT_FALSE(error.empty());
}

/* BV-B3-7: the run marker: optional, written only with a run id, and finished only by its run. */
TEST(BevelTemporalRecord, ManifestRunMarker)
{
  TempDir dir;
  const string path = bevel_temporal_manifest_file(dir.path());
  string error;
  BevelTemporalManifest m;
  m.settings_hash = "h";
  m.blend_path = "shot.blend";
  m.scene = "Scene";
  m.frame_end = 3;
  m.frame_status = {{1, "complete"}};
  ASSERT_TRUE(bevel_temporal_manifest_write(path, m, &error)) << error;
  string text;
  ASSERT_TRUE(path_read_text(path, text));
  EXPECT_EQ(text.find("\"run\""), string::npos);
  BevelTemporalManifest r;
  ASSERT_TRUE(bevel_temporal_manifest_read(path, r, &error)) << error;
  EXPECT_EQ(r.run_id, "");
  EXPECT_FALSE(r.run_finished);
  /* Without a marker nothing is finished. */
  EXPECT_FALSE(bevel_temporal_manifest_finish(path, "run-a", &error));

  m.run_id = "run-a";
  ASSERT_TRUE(bevel_temporal_manifest_write(path, m, &error)) << error;
  ASSERT_TRUE(path_read_text(path, text));
  EXPECT_NE(text.find("\"run\": {\"id\": \"run-a\", \"finished\": false}"), string::npos);
  ASSERT_TRUE(bevel_temporal_manifest_read(path, r, &error)) << error;
  EXPECT_EQ(r.run_id, "run-a");
  EXPECT_FALSE(r.run_finished);

  /* Another run's marker is left alone. */
  EXPECT_FALSE(bevel_temporal_manifest_finish(path, "run-b", &error));
  ASSERT_TRUE(bevel_temporal_manifest_read(path, r, &error)) << error;
  EXPECT_FALSE(r.run_finished);

  ASSERT_TRUE(bevel_temporal_manifest_finish(path, "run-a", &error)) << error;
  ASSERT_TRUE(bevel_temporal_manifest_read(path, r, &error)) << error;
  EXPECT_EQ(r.run_id, "run-a");
  EXPECT_TRUE(r.run_finished);
  EXPECT_EQ(r.frame_status, m.frame_status);
  EXPECT_EQ(r.settings_hash, m.settings_hash);

  /* An invalid marker makes the manifest unreadable. */
  ASSERT_TRUE(path_write_text(
      path,
      "{\"version\": 1, \"settings_hash\": \"h\", \"blend_path\": \"\", \"blend_mtime\": 0, "
      "\"frame_start\": 0, \"frame_end\": 0, \"build_hash\": \"\", \"run\": {\"id\": 3}}"));
  EXPECT_FALSE(bevel_temporal_manifest_read(path, r, &error));
}

/* BV-B3-7: farm bakes each write their own range manifest; the replay reads their union. */
TEST(BevelTemporalRecord, ManifestUnion)
{
  TempDir dir;
  string error;
  BevelTemporalManifest m;
  EXPECT_FALSE(bevel_temporal_manifest_read_union(dir.path(), "h", m, &error));

  BevelTemporalManifest a;
  a.settings_hash = "h";
  a.blend_path = "shot.blend";
  a.scene = "Scene";
  a.frame_end = 12;
  a.records = {{"ViewLayer", ""}};
  a.frame_status = {{1, "complete"}, {2, "complete"}, {7, "failed: x"}};
  BevelTemporalManifest b = a;
  b.records = {{"ViewLayer", ""}, {"Second", ""}};
  b.frame_status = {{6, "complete"}, {7, "complete"}, {8, "incomplete"}};
  BevelTemporalManifest stale = a;
  stale.settings_hash = "old";
  stale.frame_status = {{3, "complete"}};
  const string range_a = bevel_temporal_manifest_range_file(dir.path(), 1, 7);
  const string range_b = bevel_temporal_manifest_range_file(dir.path(), 6, 12);
  EXPECT_EQ(path_filename(range_a), "manifest_1_7.json");
  ASSERT_TRUE(bevel_temporal_manifest_write(range_a, a, &error)) << error;
  ASSERT_TRUE(bevel_temporal_manifest_write(range_b, b, &error)) << error;
  ASSERT_TRUE(bevel_temporal_manifest_write(
      bevel_temporal_manifest_range_file(dir.path(), -4, -1), stale, &error))
      << error;
  /* Not manifests: other spellings. */
  ASSERT_TRUE(path_write_text(path_join(dir.path(), "manifest_01_2.json"), "x"));
  ASSERT_TRUE(path_write_text(path_join(dir.path(), "manifest_1.json"), "x"));
  ASSERT_TRUE(path_write_text(path_join(dir.path(), "manifest_1_7.json.abcd1234.tmp"), "x"));

  EXPECT_EQ(bevel_temporal_manifest_files(dir.path()).size(), 3u);
  ASSERT_TRUE(bevel_temporal_manifest_read_union(dir.path(), "h", m, &error)) << error;
  EXPECT_EQ(m.settings_hash, "h");
  EXPECT_EQ(m.scene, "Scene");
  const map<int, string> expected = {
      {1, "complete"}, {2, "complete"}, {6, "complete"}, {7, "complete"}, {8, "incomplete"}};
  EXPECT_EQ(m.frame_status, expected);
  EXPECT_EQ(m.records.size(), 2u);

  /* None of the hash: the first manifest, whose hash tells the caller the cache is stale. */
  ASSERT_TRUE(bevel_temporal_manifest_read_union(dir.path(), "new", m, &error)) << error;
  EXPECT_NE(m.settings_hash, "new");

  /* manifest.json comes first; an unreadable manifest fails the union. */
  EXPECT_EQ(path_filename(bevel_temporal_manifest_files(dir.path())[0]), "manifest_-4_-1.json");
  ASSERT_TRUE(path_write_text(bevel_temporal_manifest_file(dir.path()), "{"));
  EXPECT_EQ(path_filename(bevel_temporal_manifest_files(dir.path())[0]), "manifest.json");
  EXPECT_FALSE(bevel_temporal_manifest_read_union(dir.path(), "h", m, &error));
}

/* BEVEL: BV-B5-7 begin -- a record holding half subnormals (|v| < 2^-14) decodes to
 * the same values with or without flush-to-zero / denormals-are-zero on the reading thread, and
 * with OIIO decoding on one thread or on its pool (a multi-chunk record). The overlap worker and
 * the replay must decode alike whatever thread they run on. */
namespace {

/* The thread's FTZ/DAZ mode, off (x86 only; elsewhere a no-op). */
void float_mode_off()
{
#  if defined(__x86_64__) || defined(_M_X64)
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
#  endif
}

/* The denoised Combined and the Vector pass of a decoded record (the records' reader, in the stock
 * layout), then the stable view's colour, decoded on a new thread in the given float mode. */
vector<float> denormal_read(const string &path, const bool flush_to_zero, const int oiio_threads)
{
  vector<float> values;
  std::thread([&] {
    float_mode_off();
    std::unique_ptr<ScopedFlushToZero> ftz;
    if (flush_to_zero) {
      ftz = std::make_unique<ScopedFlushToZero>();
    }
    int old_threads = 0;
    OIIO::getattribute("threads", old_threads);
    OIIO::attribute("threads", oiio_threads);
    TestBuffers back(1, 1, gate_passes());
    DenoiseParams dp;
    const bool ok = bevel_read_full_buffer_from_disk(path, &back.buffers(), &dp);
    OIIO::attribute("threads", old_threads);
    EXPECT_TRUE(ok);
    if (!ok) {
      return;
    }
    const BufferParams &p = back.buffers().params;
    const int o_col = p.get_pass_offset(PASS_COMBINED, PassMode::DENOISED);
    const int o_vec = p.get_pass_offset(PASS_MOTION);
    for (int y = 0; y < p.height; y++) {
      for (int x = 0; x < p.width; x++) {
        const float *px = back.pixel(x, y);
        values.insert(values.end(), px + o_col, px + o_col + 4);
        values.insert(values.end(), px + o_vec, px + o_vec + 4);
      }
    }
    /* The Bevel decode path too (stable view: denoised colour, finalised). */
    BevelStableFrame f;
    string error;
    EXPECT_TRUE(bevel_temporal_record_read_stable(path, f, &error)) << error;
    values.insert(values.end(), f.colour.data.begin(), f.colour.data.end());
    /* The part 1 share plane (a separate single-channel read). */
    values.insert(values.end(), f.share.data.begin(), f.share.data.end());
  }).join();
  return values;
}

}  // namespace

TEST(BevelTemporalRecord, HalfSubnormalsDecodeAlikeInEveryFloatMode)
{
  TempDir dir;
  /* 1024 x 64: many ZIP chunks, so OIIO / OpenEXR may decode them on its pool threads. */
  const int w = 1024, h = 64;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(1, 9);
  const BufferParams &p = tb.buffers().params;
  const int o_col = p.get_pass_offset(PASS_COMBINED, PassMode::DENOISED);
  const int o_vec = p.get_pass_offset(PASS_MOTION);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      float *px = tb.pixel(x, y);
      /* Half subnormals (1e-6, 3e-5), a half normal, and 0. */
      const float v = (x % 4 == 0) ? 1e-6f : (x % 4 == 1) ? 3e-5f : (x % 4 == 2) ? 0.25f : 0.0f;
      px[o_col + 0] = px[o_col + 1] = px[o_col + 2] = v;
      px[o_col + 3] = 1.0f;
      px[o_vec + 0] = px[o_vec + 1] = v;
      px[o_vec + 2] = px[o_vec + 3] = -v;
    }
  }
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 2);
  string error;
  /* Part 1 too: a share plane of half subnormals. */
  vector<float> share(size_t(w) * h);
  for (size_t i = 0; i < share.size(); i++) {
    share[i] = (i % 2) ? 2e-6f : 0.5f;
  }
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), share, make_info(2, 1), &error))
      << error;

  const vector<float> reference = denormal_read(path, false, 1);
  ASSERT_EQ(reference.back(), bevel_half_round(2e-6f));
  ASSERT_FALSE(reference.empty());
  /* The subnormals survive the round trip: nothing is flushed on the reference read. */
  EXPECT_EQ(reference[0], bevel_half_round(1e-6f));
  EXPECT_EQ(reference[8], bevel_half_round(3e-5f));
  for (const bool ftz : {false, true}) {
    for (const int threads : {1, 0, 8}) {
      const vector<float> got = denormal_read(path, ftz, threads);
      ASSERT_EQ(got.size(), reference.size());
      size_t differ = 0, first = got.size();
      for (size_t i = 0; i < got.size(); i++) {
        if (std::memcmp(&got[i], &reference[i], sizeof(float)) != 0) {
          differ++;
          first = std::min(first, i);
        }
      }
      EXPECT_EQ(differ, 0) << "flush to zero " << ftz << ", OIIO threads " << threads << ": "
                           << differ << " values differ, first at " << first << " ("
                           << (first < got.size() ? got[first] : 0.0f) << " vs "
                           << (first < got.size() ? reference[first] : 0.0f) << ")";
    }
  }
}
/* BEVEL: BV-B5-7 end */

/* BEVEL: BV-B5-7 begin -- half Inf and NaN decode exactly (Cycles' `half_to_float`
 * maps them to finite values), so a record holding them is still a cut. */
TEST(BevelTemporalRecord, HalfInfAndNanDecodeExactlyAndCut)
{
  TempDir dir;
  const int w = 16, h = 8;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(1, 11);
  const BufferParams &p = tb.buffers().params;
  const int o_col = p.get_pass_offset(PASS_COMBINED, PassMode::DENOISED);
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  tb.pixel(1, 1)[o_col + 0] = inf;
  tb.pixel(2, 1)[o_col + 1] = -inf;
  tb.pixel(3, 1)[o_col + 2] = nan;
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 4);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), {}, make_info(4, 1), &error))
      << error;
  /* The writer keeps the channel HALF (its range check skips non-finite values). */
  int combined_channels = 0;
  for (const auto &[name, format] : channel_formats(path)) {
    if (name.find("Combined") != string::npos) {
      combined_channels++;
      EXPECT_EQ(format, OIIO::TypeDesc::HALF) << name;
    }
  }
  EXPECT_GT(combined_channels, 0);

  /* Bit for bit what OIIO's own conversion gives (exact for Inf and NaN). */
  TestBuffers stock(1, 1, gate_passes());
  TestBuffers exact(1, 1, gate_passes());
  DenoiseParams dp;
  ASSERT_TRUE(stock_read(path, stock, dp));
  ASSERT_TRUE(bevel_read_full_buffer_from_disk(path, &exact.buffers(), &dp));
  const BufferParams &bp = exact.buffers().params;
  ASSERT_EQ(stock.buffers().buffer.size(), exact.buffers().buffer.size());
  for (int y = 0; y < bp.height; y++) {
    for (int x = 0; x < bp.width; x++) {
      for (int c = 0; c < bp.pass_stride; c++) {
        const float a = stock.pixel(x, y)[c], e = exact.pixel(x, y)[c];
        ASSERT_EQ(std::memcmp(&a, &e, sizeof(float)), 0) << "x " << x << " y " << y << " c " << c;
      }
    }
  }
  EXPECT_EQ(exact.pixel(1, 1)[o_col + 0], inf);
  EXPECT_EQ(exact.pixel(2, 1)[o_col + 1], -inf);
  EXPECT_TRUE(std::isnan(exact.pixel(3, 1)[o_col + 2]));

  /* The record is a cut. */
  BevelStableFrame f;
  ASSERT_TRUE(bevel_temporal_record_read_stable(path, f, &error)) << error;
  string reason;
  EXPECT_FALSE(bevel_temporal_record_validate(f, make_info(4, 1), &reason));
  EXPECT_NE(reason.find("NaN or infinite"), string::npos) << reason;
}

/* The exact reader applies the calling thread's record decode cap by default (the
 * overlap worker's; `read_record_buffers` passes it too), an explicit 0 lifts it. */
TEST(BevelTemporalRecord, ExactReaderHonoursDecodeCap)
{
  TempDir dir;
  write_cache_record(dir.path(), 1, "Camera");
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  TestBuffers back(1, 1, gate_passes());
  DenoiseParams dp;
  bevel_temporal_record_set_decode_threads(3);
  ASSERT_TRUE(bevel_read_full_buffer_from_disk(path, &back.buffers(), &dp));
  EXPECT_EQ(bevel_read_image_exact_threads(), 3);
  BevelStableFrame f;
  string error;
  ASSERT_TRUE(bevel_temporal_record_read_stable(path, f, &error)) << error;
  EXPECT_EQ(bevel_read_image_exact_threads(), 3);
  ASSERT_TRUE(bevel_read_full_buffer_from_disk(path, &back.buffers(), &dp, 0));
  EXPECT_EQ(bevel_read_image_exact_threads(), 0);
  bevel_temporal_record_set_decode_threads(0);
  ASSERT_TRUE(bevel_read_full_buffer_from_disk(path, &back.buffers(), &dp));
  EXPECT_EQ(bevel_read_image_exact_threads(), 0);
}

/* Not run by default (--gtest_also_run_disabled_tests): one 4K record, stock decode vs the exact
 * reader, wall time per read. */
TEST(BevelTemporalRecord, DISABLED_ExactReaderTiming4K)
{
  TempDir dir;
  const int w = 3840, h = 2160;
  TestBuffers tb(w, h, gate_passes());
  tb.fill(16, 13);
  const string path = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  string error;
  ASSERT_TRUE(bevel_temporal_record_write(
      path, tb.buffers(), DenoiseParams(), make_share(w, h, 14), make_info(1, 16), &error))
      << error;
  auto time_reads = [&](const bool exact) {
    double best = 1e30;
    for (int i = 0; i < 5; i++) {
      TestBuffers back(1, 1, gate_passes());
      DenoiseParams dp;
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = exact ? bevel_read_full_buffer_from_disk(path, &back.buffers(), &dp) :
                              stock_read(path, back, dp);
      const auto t1 = std::chrono::steady_clock::now();
      EXPECT_TRUE(ok);
      best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
  };
  const double stock_s = time_reads(false);
  const double exact_s = time_reads(true);
  std::cout << "4K record decode, best of 5: stock " << stock_s << " s, exact " << exact_s
            << " s (" << channel_formats(path).size() << " channels)" << std::endl;
}
/* BEVEL: BV-B5-7 end */

TEST(BevelTemporalRecord, DofHeaderRoundTripAndAbsentDefault)
{
  TempDir dir;
  TestBuffers tb(16, 12, gate_passes());
  tb.fill(4, 99);
  string error;

  /* Default (DoF off = 0): attributes are omitted from the EXR header and read back as 0. */
  const string path_off = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  ASSERT_TRUE(bevel_temporal_record_write(
      path_off, tb.buffers(), DenoiseParams(), {}, make_info(1, 4), &error))
      << error;
  {
    auto in = OIIO::ImageInput::open(path_off);
    ASSERT_TRUE(in);
    EXPECT_EQ(in->spec().find_attribute("bevel.temporal.dof_focus_distance"), nullptr);
    EXPECT_EQ(in->spec().find_attribute("bevel.temporal.dof_coc_scale"), nullptr);
  }
  BevelTemporalRecordInfo read_off;
  ASSERT_TRUE(bevel_temporal_record_read_info(path_off, read_off, &error)) << error;
  EXPECT_FLOAT_EQ(read_off.dof_focus_distance, 0.0f);
  EXPECT_FLOAT_EQ(read_off.dof_coc_scale, 0.0f);

  /* DoF on: attributes are persisted and round-tripped through header reader & cache. */
  const string path_on = bevel_temporal_record_path(dir.path(), "View Layer", "", 2);
  BevelTemporalRecordInfo info_on = make_info(2, 4);
  info_on.dof_focus_distance = 2.75f;
  info_on.dof_coc_scale = 34.25f;
  ASSERT_TRUE(bevel_temporal_record_write(
      path_on, tb.buffers(), DenoiseParams(), {}, info_on, &error))
      << error;
  BevelTemporalRecordInfo read_on;
  ASSERT_TRUE(bevel_temporal_record_read_info(path_on, read_on, &error)) << error;
  EXPECT_FLOAT_EQ(read_on.dof_focus_distance, 2.75f);
  EXPECT_FLOAT_EQ(read_on.dof_coc_scale, 34.25f);

  BevelTemporalCache cache(dir.path(), "View Layer", "", "h1");
  ASSERT_NE(cache.record_info(2), nullptr);
  EXPECT_FLOAT_EQ(cache.record_info(2)->dof_focus_distance, 2.75f);
  EXPECT_FLOAT_EQ(cache.record_info(2)->dof_coc_scale, 34.25f);
}

TEST(BevelTemporalRecord, MotionBlurHeaderRoundTripAndSettingsHash)
{
  TempDir dir;
  TestBuffers tb(16, 12, gate_passes());
  tb.fill(4, 107);
  string error;

  /* Default (motion blur off = 0): attribute is omitted from EXR header and reads back as 0. */
  const string path_off = bevel_temporal_record_path(dir.path(), "View Layer", "", 1);
  ASSERT_TRUE(bevel_temporal_record_write(
      path_off, tb.buffers(), DenoiseParams(), {}, make_info(1, 4), &error))
      << error;
  {
    auto in = OIIO::ImageInput::open(path_off);
    ASSERT_TRUE(in);
    EXPECT_EQ(in->spec().find_attribute("bevel.temporal.motion_shutter_time"), nullptr);
  }
  BevelTemporalRecordInfo read_off;
  ASSERT_TRUE(bevel_temporal_record_read_info(path_off, read_off, &error)) << error;
  EXPECT_FLOAT_EQ(read_off.motion_shutter_time, 0.0f);

  /* Motion blur on: attribute is persisted and round-tripped through header, stable, and accum. */
  const string path_on = bevel_temporal_record_path(dir.path(), "View Layer", "", 2);
  BevelTemporalRecordInfo info_on = make_info(2, 4);
  info_on.motion_shutter_time = 0.5f;
  vector<float> back_z(size_t(16) * 12, 0.0f);
  ASSERT_TRUE(bevel_temporal_record_write(
      path_on, tb.buffers(), DenoiseParams(), {}, info_on, &error, back_z))
      << error;
  BevelTemporalRecordInfo read_on;
  ASSERT_TRUE(bevel_temporal_record_read_info(path_on, read_on, &error)) << error;
  EXPECT_FLOAT_EQ(read_on.motion_shutter_time, 0.5f);

  BevelStableFrame stable_frame;
  ASSERT_TRUE(bevel_temporal_record_read_stable(path_on, stable_frame, &error)) << error;
  EXPECT_FLOAT_EQ(stable_frame.motion_shutter_time, 0.5f);

  BevelAccumFrame accum_frame;
  ASSERT_TRUE(bevel_temporal_record_read_accum(path_on, accum_frame, &error)) << error;
  EXPECT_FLOAT_EQ(accum_frame.motion_shutter_time, 0.5f);

  /* Settings hash: unchanged when use_motion_blur is false; invalidates when motion blur
   * settings change while enabled. */
  BevelTemporalHashInputs base;
  base.width = 640;
  base.height = 360;
  base.samples = 32;
  base.mode = "BOTH";
  base.radius = 3;
  const string h_off = bevel_temporal_settings_hash(base);
  BevelTemporalHashInputs off_with_shutter = base;
  off_with_shutter.motion_blur_shutter = 0.75f;
  EXPECT_EQ(bevel_temporal_settings_hash(off_with_shutter), h_off);

  BevelTemporalHashInputs mb = base;
  mb.use_motion_blur = true;
  mb.motion_blur_shutter = 0.5f;
  const string h_mb = bevel_temporal_settings_hash(mb);
  EXPECT_NE(h_mb, h_off);
  BevelTemporalHashInputs mb_shutter = mb;
  mb_shutter.motion_blur_shutter = 0.25f;
  EXPECT_NE(bevel_temporal_settings_hash(mb_shutter), h_mb);
  BevelTemporalHashInputs mb_pos = mb;
  mb_pos.motion_blur_position = 1;
  EXPECT_NE(bevel_temporal_settings_hash(mb_pos), h_mb);
  BevelTemporalHashInputs mb_roll = mb;
  mb_roll.rolling_shutter_type = 1;
  EXPECT_NE(bevel_temporal_settings_hash(mb_roll), h_mb);
}

CCL_NAMESPACE_END
