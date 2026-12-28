/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-8 -- temporal ACCUMULATE core tests. */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

#include "integrator/bevel_temporal_accum.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  double next()
  {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return double(s >> 11) * (1.0 / 9007199254740992.0);
  }
  float uniform(float lo, float hi)
  {
    return float(lo + (hi - lo) * next());
  }
  double gauss()
  {
    const double u1 = std::max(next(), 1e-300), u2 = next();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
  }
};

BevelImage make_image(int w, int h, int ch, float value = 0.0f)
{
  BevelImage img;
  img.width = w;
  img.height = h;
  img.channels = ch;
  img.data.assign(size_t(w) * h * ch, value);
  return img;
}

float at(const BevelImage &img, int x, int y, int c)
{
  return img.data[(size_t(y) * img.width + x) * img.channels + c];
}

BevelImage random_image(int w, int h, int ch, uint64_t seed, float lo, float hi)
{
  Rng rng(seed);
  BevelImage img = make_image(w, h, ch);
  for (float &v : img.data) {
    v = rng.uniform(lo, hi);
  }
  return img;
}

/* Smooth analytic pattern with structure at the 8 x 8 block scale structure_match sees. */
float pattern(double x, double y, int c)
{
  return float(0.5 + 0.3 * std::sin(0.17 * x + 0.3) * std::cos(0.13 * y) +
               0.15 * std::sin(0.09 * (x + y)) + 0.05 * c);
}

/* Random value per 8 x 8 block: unrelated structure. */
BevelImage blocks_image(int w, int h, uint64_t seed)
{
  Rng rng(seed);
  const int bw = (w + 7) / 8, bh = (h + 7) / 8;
  vector<float> blocks(size_t(bw) * bh);
  for (float &b : blocks) {
    b = rng.uniform(0.1f, 3.0f);
  }
  BevelImage img = make_image(w, h, 3);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      for (int c = 0; c < 3; c++) {
        img.data[(size_t(y) * w + x) * 3 + c] = blocks[size_t(y / 8) * bw + x / 8];
      }
    }
  }
  return img;
}

struct Seq {
  int w = 0, h = 0, centre = 0;
  vector<BevelAccumFrame> frames;

  map<int, const BevelAccumFrame *> window() const
  {
    map<int, const BevelAccumFrame *> m;
    for (const BevelAccumFrame &f : frames) {
      m[f.frame] = &f;
    }
    return m;
  }
  BevelAccumFrame &frame(int f)
  {
    for (BevelAccumFrame &fr : frames) {
      if (fr.frame == f) {
        return fr;
      }
    }
    return frames.front();
  }
};

/* Frames first..last of content translating by (vx, vy) px per frame (x right, y down): guide is
 * the moving pattern, Vector is consistent, noisy 0.5, albedo 1, depth 10, back_z 0. */
Seq make_seq(int w, int h, int first, int last, int centre, float vx, float vy)
{
  Seq s;
  s.w = w;
  s.h = h;
  s.centre = centre;
  for (int f = first; f <= last; f++) {
    BevelAccumFrame fr;
    fr.frame = f;
    fr.noisy = make_image(w, h, 3, 0.5f);
    fr.albedo = make_image(w, h, 3, 1.0f);
    fr.guide = make_image(w, h, 3);
    const double ox = double(vx) * (f - centre), oy = double(vy) * (f - centre);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < 3; c++) {
          fr.guide.data[(size_t(y) * w + x) * 3 + c] = pattern(x - ox, y - oy, c);
        }
      }
    }
    fr.vector = make_image(w, h, 4);
    for (size_t i = 0; i < size_t(w) * h; i++) {
      fr.vector.data[i * 4 + 0] = -vx;
      fr.vector.data[i * 4 + 1] = vy;
      fr.vector.data[i * 4 + 2] = -vx;
      fr.vector.data[i * 4 + 3] = vy;
    }
    fr.depth.assign(size_t(w) * h, 10.0f);
    fr.back_z.assign(size_t(w) * h, 0.0f);
    s.frames.push_back(fr);
  }
  return s;
}

BevelImage run_ok(const Seq &s, const BevelAccumParams &p, BevelAccumStats *stats = nullptr)
{
  BevelImage out;
  string error;
  EXPECT_TRUE(bevel_temporal_accumulate(s.window(), s.centre, p, out, stats, &error)) << error;
  return out;
}

/* Per-pixel total weight (centre included): centre noisy 1, neighbours 0, albedo 1, so the
 * output is 1 / total. */
vector<float> total_weight(Seq s, const BevelAccumParams &p, BevelAccumStats *stats = nullptr)
{
  for (BevelAccumFrame &f : s.frames) {
    std::fill(f.albedo.data.begin(), f.albedo.data.end(), 1.0f);
    std::fill(f.noisy.data.begin(), f.noisy.data.end(), f.frame == s.centre ? 1.0f : 0.0f);
  }
  const BevelImage out = run_ok(s, p, stats);
  vector<float> wt(size_t(s.w) * s.h, 0.0f);
  for (size_t i = 0; i < wt.size() && !out.data.empty(); i++) {
    wt[i] = 1.0f / out.data[i * 3];
  }
  return wt;
}

float weight_at(const vector<float> &wt, const Seq &s, int x, int y)
{
  return wt[size_t(y) * s.w + x];
}

/* Mean and variance of channel c over the pixels at least `m` from the border. */
void interior_stats(const BevelImage &img, int c, int m, double &mean, double &var)
{
  double sum = 0.0, sum2 = 0.0;
  size_t n = 0;
  for (int y = m; y < img.height - m; y++) {
    for (int x = m; x < img.width - m; x++) {
      const double v = at(img, x, y, c);
      sum += v;
      sum2 += v * v;
      n++;
    }
  }
  mean = sum / double(n);
  var = sum2 / double(n) - mean * mean;
}

double correlation(const BevelImage &a, const BevelImage &b, int c, int m)
{
  double ma, va, mb, vb;
  interior_stats(a, c, m, ma, va);
  interior_stats(b, c, m, mb, vb);
  double cov = 0.0;
  size_t n = 0;
  for (int y = m; y < a.height - m; y++) {
    for (int x = m; x < a.width - m; x++) {
      cov += (at(a, x, y, c) - ma) * (at(b, x, y, c) - mb);
      n++;
    }
  }
  return (cov / double(n)) / std::sqrt(va * vb);
}

/* Zero motion, 7 frames (0..6, centre 3) of independent per-pixel noise from gen. */
template<typename G> Seq static_noise_seq(int w, int h, uint64_t seed, G gen)
{
  Seq s = make_seq(w, h, 0, 6, 3, 0.0f, 0.0f);
  Rng rng(seed);
  for (BevelAccumFrame &f : s.frames) {
    for (float &v : f.noisy.data) {
      v = gen(rng);
    }
  }
  return s;
}

}  // namespace

TEST(BevelTemporalAccum, GuideWeightRamp)
{
  const float tau = 0.2f;
  EXPECT_FLOAT_EQ(bevel_accum_guide_weight(0.0f, tau), 1.0f);
  EXPECT_FLOAT_EQ(bevel_accum_guide_weight(tau, tau), 1.0f);
  EXPECT_NEAR(bevel_accum_guide_weight(1.5f * tau, tau), 0.5f, 1e-6f);
  EXPECT_FLOAT_EQ(bevel_accum_guide_weight(2.0f * tau, tau), 0.0f);
  EXPECT_FLOAT_EQ(bevel_accum_guide_weight(5.0f * tau, tau), 0.0f);
  EXPECT_FLOAT_EQ(bevel_accum_guide_weight(std::numeric_limits<float>::quiet_NaN(), tau), 0.0f);
}

TEST(BevelTemporalAccum, StaticNoiseGainIsUniform)
{
  const int w = 128, h = 128;
  Seq s = static_noise_seq(w, h, 11, [](Rng &r) { return float(0.5 + 0.1 * r.gauss()); });
  BevelAccumParams p;
  BevelAccumStats st;
  const BevelImage out = run_ok(s, p, &st);
  double in_mean = 0.0, in_var = 0.0;
  for (const BevelAccumFrame &f : s.frames) {
    double m, v;
    interior_stats(f.noisy, 0, p.margin, m, v);
    in_mean += m / 7.0;
    in_var += v / 7.0;
  }
  for (int c = 0; c < 3; c++) {
    double m, v;
    interior_stats(out, c, p.margin, m, v);
    EXPECT_NEAR(v / (in_var / 7.0), 1.0, 0.05) << "channel " << c;
  }
  /* Inside the margin every pixel takes all 7 frames, outside only the centre. */
  const double inner = double(w - 2 * p.margin) * double(h - 2 * p.margin);
  const double expect = (inner * 7.0 + (double(w) * h - inner)) / (double(w) * h);
  EXPECT_NEAR(st.mean_weight, expect, 1e-4);
  const vector<float> wt = total_weight(s, p);
  EXPECT_NEAR(weight_at(wt, s, p.margin, p.margin), 7.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, w - 1 - p.margin, h / 2), 7.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, p.margin - 1, h / 2), 1.0f, 1e-4f);
  EXPECT_TRUE(st.cut_at.empty());
}

TEST(BevelTemporalAccum, MeanPreserved)
{
  Seq s = static_noise_seq(128, 128, 12, [](Rng &r) { return float(0.5 + 0.1 * r.gauss()); });
  BevelAccumParams p;
  const BevelImage out = run_ok(s, p);
  for (int c = 0; c < 3; c++) {
    double m, v;
    interior_stats(out, c, p.margin, m, v);
    EXPECT_LT(std::fabs(m - 0.5), 0.002) << "channel " << c;
  }
}

TEST(BevelTemporalAccum, HeavyTailedMeanPreserved)
{
  Seq s = static_noise_seq(128, 128, 13, [](Rng &r) { return float(std::exp(1.5 * r.gauss())); });
  BevelAccumParams p;
  const BevelImage out = run_ok(s, p);
  for (int c = 0; c < 3; c++) {
    double in_mean = 0.0;
    for (const BevelAccumFrame &f : s.frames) {
      double m, v;
      interior_stats(f.noisy, c, p.margin, m, v);
      in_mean += m / 7.0;
    }
    double m, v;
    interior_stats(out, c, p.margin, m, v);
    EXPECT_NEAR(m / in_mean, 1.0, 0.01) << "channel " << c;
  }
}

TEST(BevelTemporalAccum, DemodKeepsCentreTexture)
{
  const int w = 96, h = 96;
  const float vx = 0.5f;
  Seq s = make_seq(w, h, 0, 6, 3, vx, 0.0f);
  Rng rng(21);
  for (BevelAccumFrame &f : s.frames) {
    const double ox = double(vx) * (f.frame - s.centre);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const int cx = int(std::floor(x + 0.5 - ox));
        const float alb = ((cx + y) & 1) ? 0.8f : 0.2f;
        const float light = float(1.0 + 0.05 * rng.gauss());
        for (int c = 0; c < 3; c++) {
          const size_t i = (size_t(y) * w + x) * 3 + c;
          f.albedo.data[i] = alb;
          f.noisy.data[i] = alb * light;
        }
      }
    }
  }
  const BevelImage out = run_ok(s, BevelAccumParams());
  const BevelImage &albedo_t = s.frame(s.centre).albedo;
  EXPECT_GE(correlation(out, albedo_t, 0, 8), 0.99);
}

TEST(BevelTemporalAccum, DarkAlbedoUndemodulated)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  for (BevelAccumFrame &f : s.frames) {
    std::fill(f.noisy.data.begin(), f.noisy.data.end(), 0.1f * float(f.frame + 1));
    std::fill(f.albedo.data.begin(), f.albedo.data.end(), f.frame == s.centre ? 0.01f : 0.04f);
  }
  BevelAccumStats st;
  const BevelImage out = run_ok(s, BevelAccumParams(), &st);
  for (int c = 0; c < 3; c++) {
    EXPECT_NEAR(at(out, 32, 32, c), 0.4f, 1e-6f);
  }
  EXPECT_EQ(st.dark_pixels, 64 * 64);
}

TEST(BevelTemporalAccum, NearestKeepsNoiseWhite)
{
  const int w = 128, h = 128;
  Seq s = make_seq(w, h, 0, 6, 3, 0.37f, 0.0f);
  Rng rng(31);
  for (BevelAccumFrame &f : s.frames) {
    for (float &v : f.noisy.data) {
      v = float(0.5 + 0.1 * rng.gauss());
    }
  }
  BevelAccumStats st;
  const BevelImage out = run_ok(s, BevelAccumParams(), &st);
  EXPECT_GT(st.mean_weight, 6.0f);
  const int m = 8;
  double mean, var;
  interior_stats(out, 0, m, mean, var);
  double lag = 0.0;
  size_t n = 0;
  for (int y = m; y < h - m; y++) {
    for (int x = m; x < w - m - 1; x++) {
      lag += (at(out, x, y, 0) - mean) * (at(out, x + 1, y, 0) - mean);
      n++;
    }
  }
  EXPECT_LT((lag / double(n)) / var, 0.05);
}

TEST(BevelTemporalAccum, DollyAcceptedByPredictedDepth)
{
  /* Static image, depth shrinking by 0.2 (about 2 %) per frame. */
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  for (BevelAccumFrame &f : s.frames) {
    std::fill(f.depth.begin(), f.depth.end(), 9.0f - 0.2f * float(f.frame - s.centre));
    std::fill(f.back_z.begin(), f.back_z.end(), 0.2f);
  }
  const BevelAccumParams p;
  EXPECT_NEAR(weight_at(total_weight(s, p), s, 32, 32), 7.0f, 1e-4f);
  for (BevelAccumFrame &f : s.frames) {
    std::fill(f.back_z.begin(), f.back_z.end(), 0.0f);
  }
  EXPECT_LE(weight_at(total_weight(s, p), s, 32, 32), 3.0f);
}

TEST(BevelTemporalAccum, ForwardHopUsesLandingBackZ)
{
  /* Uneven depth steps: a forward hop predicted with the centre's back_z would miss by 5 %. */
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  const float z[7] = {12.0f, 11.5f, 10.5f, 10.0f, 9.0f, 8.5f, 7.5f};
  for (BevelAccumFrame &f : s.frames) {
    std::fill(f.depth.begin(), f.depth.end(), z[f.frame]);
    std::fill(f.back_z.begin(), f.back_z.end(), f.frame > 0 ? z[f.frame - 1] - z[f.frame] : 0.5f);
  }
  EXPECT_NEAR(weight_at(total_weight(s, BevelAccumParams()), s, 32, 32), 7.0f, 1e-4f);
}

TEST(BevelTemporalAccum, DisocclusionRejectedCumulative)
{
  /* Frame 2 has an occluder in a patch; frame 1 behind it matches again through frame 2's
   * back_z, but the walk stays rejected. */
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  BevelAccumFrame &f2 = s.frame(2);
  for (int y = 20; y < 40; y++) {
    for (int x = 20; x < 40; x++) {
      f2.depth[size_t(y) * 64 + x] = 5.0f;
      f2.back_z[size_t(y) * 64 + x] = 5.0f;
    }
  }
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  EXPECT_NEAR(weight_at(wt, s, 30, 30), 4.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, 10, 50), 7.0f, 1e-4f);
  /* Only the first backward hop fails the depth test; the second passes but stays dead. */
  EXPECT_EQ(st.side[0].rejected_depth, 400);
  EXPECT_EQ(st.side[1].rejected_depth, 0);
  const int64_t border = 64 * 64 - 60 * 60;
  EXPECT_EQ(st.side[0].rejected_bounds, 3 * border);
  EXPECT_EQ(st.side[0].hops, 3 * 64 * 64);
  EXPECT_EQ(st.side[0].alive, 3 * (60 * 60 - 400));
  EXPECT_EQ(st.side[0].rejected_flow, 0);
}

TEST(BevelTemporalAccum, LightingChangeRejected)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  for (BevelAccumFrame &f : s.frames) {
    if (f.frame > s.centre) {
      for (float &v : f.guide.data) {
        v *= 2.0f;
      }
    }
  }
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  EXPECT_TRUE(st.cut_at.empty());
  EXPECT_NEAR(weight_at(wt, s, 32, 32), 4.0f, 1e-4f);
  EXPECT_EQ(st.side[1].guide_zero, st.side[1].alive);
  EXPECT_GT(st.side[1].alive, 0);
  EXPECT_EQ(st.side[0].guide_zero, 0);
}

TEST(BevelTemporalAccum, PartialGuideWeightCounted)
{
  /* Guide x1.4 on the right half from t+1 on: log 1.4 ~ 0.33 lies in (tau, 2 tau). */
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  for (BevelAccumFrame &f : s.frames) {
    if (f.frame > s.centre) {
      for (int y = 0; y < 64; y++) {
        for (int x = 32; x < 64; x++) {
          for (int c = 0; c < 3; c++) {
            f.guide.data[(size_t(y) * 64 + x) * 3 + c] *= 1.4f;
          }
        }
      }
    }
  }
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  ASSERT_TRUE(st.cut_at.empty());
  EXPECT_GT(st.side[1].guide_partial, 3 * 25 * 60);
  const float w_right = weight_at(wt, s, 48, 32) - 4.0f; /* 3 forward hops, equal guide weight */
  EXPECT_GT(w_right, 0.3f);
  EXPECT_LT(w_right, 2.7f);
}

TEST(BevelTemporalAccum, NaNVectorRejected)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  BevelAccumFrame &f3 = s.frame(3);
  f3.vector.data[(size_t(30) * 64 + 30) * 4 + 2] = std::numeric_limits<float>::quiet_NaN();
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  EXPECT_NEAR(weight_at(wt, s, 30, 30), 4.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, 10, 50), 7.0f, 1e-4f);
  EXPECT_GT(st.side[1].rejected_flow, 0);
}

TEST(BevelTemporalAccum, NaNDepthRejected)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  BevelAccumFrame &f4 = s.frame(4);
  for (int y = 20; y < 40; y++) {
    for (int x = 20; x < 40; x++) {
      f4.depth[size_t(y) * 64 + x] = std::numeric_limits<float>::quiet_NaN();
    }
  }
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  EXPECT_NEAR(weight_at(wt, s, 30, 30), 4.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, 10, 50), 7.0f, 1e-4f);
  EXPECT_GE(st.side[1].rejected_depth, 400);
}

TEST(BevelTemporalAccum, GlossShareBlocksBlend)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  int seed = 40;
  for (BevelAccumFrame &f : s.frames) {
    f.noisy = random_image(64, 64, 3, seed++, 0.0f, 2.0f);
    std::fill(f.albedo.data.begin(), f.albedo.data.end(), 0.5f);
  }
  s.frame(s.centre).share = make_image(64, 64, 1, 0.8f);
  BevelAccumStats st;
  const BevelImage out = run_ok(s, BevelAccumParams(), &st);
  EXPECT_EQ(out.data, s.frame(s.centre).noisy.data);
  EXPECT_EQ(st.gated_pixels, 64 * 64);
}

TEST(BevelTemporalAccum, ForwardBackwardInconsistentRejected)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  BevelAccumFrame &f4 = s.frame(4);
  for (int y = 20; y < 40; y++) {
    for (int x = 20; x < 40; x++) {
      f4.vector.data[(size_t(y) * 64 + x) * 4 + 0] = 3.0f; /* backward points 3 px away */
    }
  }
  const vector<float> wt = total_weight(s, BevelAccumParams());
  EXPECT_NEAR(weight_at(wt, s, 30, 30), 4.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, 10, 50), 7.0f, 1e-4f);
}

TEST(BevelTemporalAccum, OutOfBoundsRejected)
{
  const int w = 64;
  Seq s = make_seq(w, 64, 0, 6, 3, 3.0f, 0.0f);
  const vector<float> wt = total_weight(s, BevelAccumParams());
  EXPECT_NEAR(weight_at(wt, s, 32, 32), 7.0f, 1e-4f);
  EXPECT_NEAR(weight_at(wt, s, w - 4, 32), 4.0f, 1e-4f); /* right hops leave the image */
  EXPECT_NEAR(weight_at(wt, s, 4, 32), 4.0f, 1e-4f);     /* left hops leave the image */
}

TEST(BevelTemporalAccum, SideBreaksAtStructureCut)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  s.frame(5).guide = blocks_image(64, 64, 50);
  BevelAccumStats st;
  const vector<float> wt = total_weight(s, BevelAccumParams(), &st);
  EXPECT_EQ(st.cut_at, vector<int>({5}));
  EXPECT_NEAR(weight_at(wt, s, 32, 32), 5.0f, 1e-4f);
}

TEST(BevelTemporalAccum, RadiusZeroIsIdentity)
{
  Seq s = make_seq(64, 64, 0, 6, 3, 0.0f, 0.0f);
  int seed = 60;
  for (BevelAccumFrame &f : s.frames) {
    f.noisy = random_image(64, 64, 3, seed++, 0.0f, 2.0f);
    f.albedo = random_image(64, 64, 3, seed++, 0.0f, 1.0f);
  }
  BevelAccumParams p;
  p.radius = 0;
  BevelAccumStats st;
  const BevelImage out = run_ok(s, p, &st);
  ASSERT_EQ(out.data.size(), s.frame(3).noisy.data.size());
  EXPECT_EQ(
      std::memcmp(out.data.data(), s.frame(3).noisy.data.data(), out.data.size() * sizeof(float)),
      0);
  EXPECT_TRUE(st.cut_at.empty());
  EXPECT_FLOAT_EQ(st.mean_weight, 1.0f);
}

TEST(BevelTemporalAccum, RejectsBadInput)
{
  Seq s = make_seq(64, 64, 0, 2, 1, 0.0f, 0.0f);
  BevelImage out;
  string error;
  EXPECT_FALSE(bevel_temporal_accumulate(s.window(), 9, BevelAccumParams(), out, nullptr, &error));
  EXPECT_FALSE(error.empty());
  s.frame(2).back_z.resize(10);
  error.clear();
  EXPECT_FALSE(bevel_temporal_accumulate(s.window(), 1, BevelAccumParams(), out, nullptr, &error));
  EXPECT_NE(error.find("back_z"), string::npos);
}

TEST(BevelTemporalAccum, Deterministic)
{
  const int w = 96, h = 64;
  Seq s = make_seq(w, h, 100, 106, 103, 0.37f, -0.21f);
  int seed = 200;
  for (BevelAccumFrame &f : s.frames) {
    f.noisy = random_image(w, h, 3, seed++, 0.0f, 2.0f);
    f.albedo = random_image(w, h, 3, seed++, 0.0f, 1.0f);
    const BevelImage jitter = random_image(w, h, 4, seed++, -0.6f, 0.6f);
    for (size_t i = 0; i < f.vector.data.size(); i++) {
      f.vector.data[i] += jitter.data[i];
    }
    const BevelImage z = random_image(w, h, 1, seed++, 9.9f, 10.1f);
    f.depth = z.data;
    const BevelImage bz = random_image(w, h, 1, seed++, -0.1f, 0.1f);
    f.back_z = bz.data;
  }
  s.frame(103).share = random_image(w, h, 1, 400, 0.0f, 1.0f);
  BevelAccumParams p;
  BevelImage out1, out16;
  BevelAccumStats s1, s16;
  const map<int, const BevelAccumFrame *> win = s.window();
  tbb::task_arena(1).execute(
      [&] { EXPECT_TRUE(bevel_temporal_accumulate(win, 103, p, out1, &s1, nullptr)); });
  tbb::task_arena(16).execute(
      [&] { EXPECT_TRUE(bevel_temporal_accumulate(win, 103, p, out16, &s16, nullptr)); });
  ASSERT_EQ(out1.data.size(), out16.data.size());
  EXPECT_EQ(std::memcmp(out1.data.data(), out16.data.data(), out1.data.size() * sizeof(float)), 0);
  EXPECT_EQ(s1.cut_at, s16.cut_at);
  EXPECT_EQ(std::memcmp(&s1.mean_weight, &s16.mean_weight, sizeof(float)), 0);
  EXPECT_GT(s1.mean_weight, 1.0f);
}

TEST(BevelTemporalAccum, DofInFocusBitIdentityAndDeepBokehRelaxed)
{
  const int w = 64, h = 64;
  /* Case 1: All-in-focus scene with DoF enabled is bit-identical to DoF disabled. */
  {
    Seq s = make_seq(w, h, 0, 6, 3, 0.0f, 0.0f);
    for (BevelAccumFrame &f : s.frames) {
      std::fill(f.depth.begin(), f.depth.end(), 2.0f);
      f.noisy = random_image(w, h, 3, 500 + f.frame, 0.1f, 2.0f);
    }
    BevelAccumParams p_off;
    BevelAccumParams p_on;
    p_on.dof_focus_distance = 2.0f;
    p_on.dof_coc_scale = 30.0f;
    BevelAccumStats s_off, s_on;
    const BevelImage out_off = run_ok(s, p_off, &s_off);
    const BevelImage out_on = run_ok(s, p_on, &s_on);
    ASSERT_EQ(out_off.data.size(), out_on.data.size());
    EXPECT_EQ(
        std::memcmp(out_off.data.data(), out_on.data.data(), out_off.data.size() * sizeof(float)),
        0);
    EXPECT_EQ(std::memcmp(&s_off.mean_weight, &s_on.mean_weight, sizeof(float)), 0);
  }

  /* Case 2: Left half in-focus (z = 2 m), right half deep bokeh (z = 10 m, coc = 24 px).
   * Neighbour guide has a ~0.48 log jump (rejected at tau = 0.2, strongly accepted at relaxed
   * tau = 0.6) plus 1.8 px forward-backward flow inconsistency (rejected at flow_tol = 1.0,
   * accepted at relaxed flow_tol = 3.5). Sharp left half must stay strictly rejected. */
  {
    Seq s = make_seq(w, h, 0, 6, 3, 0.0f, 0.0f);
    for (BevelAccumFrame &f : s.frames) {
      for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
          f.depth[size_t(y) * w + x] = (x < w / 2) ? 2.0f : 10.0f;
        }
      }
      if (f.frame != s.centre) {
        for (float &v : f.guide.data) {
          v *= 1.62f; /* log(1.62) ~ 0.48 > 2 * 0.2 */
        }
        for (size_t i = 0; i < size_t(w) * h; i++) {
          f.vector.data[i * 4 + 0] = (f.frame > s.centre) ? 1.8f : 0.0f;
          f.vector.data[i * 4 + 2] = (f.frame < s.centre) ? -1.8f : 0.0f;
        }
      }
    }
    BevelAccumParams p_off;
    BevelAccumParams p_on;
    p_on.dof_focus_distance = 2.0f;
    p_on.dof_coc_scale = 30.0f;
    const vector<float> wt_off = total_weight(s, p_off);
    const vector<float> wt_on = total_weight(s, p_on);
    /* Both halves rejected when DoF is off. */
    EXPECT_NEAR(weight_at(wt_off, s, 16, 32), 1.0f, 1e-4f);
    EXPECT_NEAR(weight_at(wt_off, s, 48, 32), 1.0f, 1e-4f);
    /* With DoF on: in-focus left half stays rejected, deep bokeh right half strongly averages. */
    EXPECT_NEAR(weight_at(wt_on, s, 16, 32), 1.0f, 1e-4f);
    EXPECT_GT(weight_at(wt_on, s, 48, 32), 5.0f);
  }
}

TEST(BevelTemporalAccum, FocusPullPerFrameCoCRejection)
{
  /* Subject at z = 2.0 m on left half, background at z = 200.0 m on right half.
   * Focus pulls across frames: neighbours have D = 8.0 m (subject deeply blurred, coc = 90 px)
   * while centre frame has D = 2.0 m (subject newly in focus, coc = 0 px).
   * Even with identical guides, per-frame CoC rejection must reject the blurred neighbours on
   * the newly focused left half (weight ~ 1.0, centre only), while still averaging static-focus
   * frames cleanly. */
  const int w = 64, h = 64;
  Seq s = make_seq(w, h, 0, 4, 2, 0.0f, 0.0f);
  for (BevelAccumFrame &f : s.frames) {
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        f.depth[size_t(y) * w + x] = (x < w / 2) ? 2.0f : 200.0f;
      }
    }
    f.dof_coc_scale = 30.0f;
    f.dof_focus_distance = (f.frame == s.centre) ? 2.0f : 8.0f;
  }

  BevelAccumParams p;
  p.radius = 2;
  p.dof_focus_distance = 2.0f;
  p.dof_coc_scale = 30.0f;

  const vector<float> wt_pull = total_weight(s, p);
  /* Newly focused subject (left half): blurred neighbours rejected -> total weight stays ~1.0. */
  EXPECT_NEAR(weight_at(wt_pull, s, 16, 32), 1.0f, 1e-3f);

  /* Reverse direction: centre is blurred (D=8m), neighbours are sharp (D=2m).
   * Must ALSO reject sharp neighbours instead of relaxing tolerances! */
  for (BevelAccumFrame &f : s.frames) {
    f.dof_focus_distance = (f.frame == s.centre) ? 8.0f : 2.0f;
  }
  p.dof_focus_distance = 8.0f;
  const vector<float> wt_rev = total_weight(s, p);
  EXPECT_NEAR(weight_at(wt_rev, s, 16, 32), 1.0f, 1e-3f);

  /* Static focus (all frames D=2m): left half averages all 5 frames cleanly. */
  for (BevelAccumFrame &f : s.frames) {
    f.dof_focus_distance = 2.0f;
  }
  p.dof_focus_distance = 2.0f;
  const vector<float> wt_static = total_weight(s, p);
  EXPECT_GT(weight_at(wt_static, s, 16, 32), 4.5f);
}

TEST(BevelTemporalAccum, MotionBlurZeroDiffBypassAndPairwiseGating)
{
  const int w = 64, h = 64;
  /* Case 1: motion_shutter_time == 0.0f is bit-identical to default params. */
  {
    Seq s = make_seq(w, h, 0, 4, 2, 0.0f, 0.0f);
    for (BevelAccumFrame &f : s.frames) {
      f.noisy = random_image(w, h, 3, 700 + f.frame, 0.1f, 2.0f);
    }
    BevelAccumParams p_off;
    p_off.radius = 2;
    BevelAccumParams p_zero = p_off;
    p_zero.motion_shutter_time = 0.0f;
    BevelAccumStats s_off, s_zero;
    const BevelImage out_off = run_ok(s, p_off, &s_off);
    const BevelImage out_zero = run_ok(s, p_zero, &s_zero);
    EXPECT_EQ(
        std::memcmp(out_off.data.data(), out_zero.data.data(), out_off.data.size() * sizeof(float)),
        0);
    EXPECT_EQ(std::memcmp(&s_off.mean_weight, &s_zero.mean_weight, sizeof(float)), 0);
  }

  /* Case 2: Left region static, right hero patch fast-moving on centre, middle patch has a streak
   * only on hop-1 backward neighbour (frame 1). */
  {
    Seq s = make_seq(w, h, 0, 4, 2, 0.0f, 0.0f);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const size_t i = size_t(y) * w + x;
        if (x >= 48 && x <= 55 && y >= 24 && y <= 40) {
          /* Fast forward streak on centre frame (v = 20 px/frame -> L_0 = 10 px at shutter 0.5). */
          s.frames[2].vector.data[i * 4 + 2] = 20.0f;
        }
        if (x >= 24 && x <= 32 && y >= 24 && y <= 40) {
          /* Streak only on frame 1 (hop 1 backward): must reject BOTH hop 1 (frame 1) AND
           * cumulative hop 2 (frame 0), while forward hops (frames 3, 4) still blend! */
          s.frames[1].vector.data[i * 4 + 0] = 20.0f;
        }
      }
    }

    BevelAccumParams p_mb;
    p_mb.radius = 2;
    p_mb.motion_shutter_time = 0.5f;
    const vector<float> wt = total_weight(s, p_mb);

    /* Truly static left pixel (x=10, y=32): centre + 4 neighbours = 5.0. */
    EXPECT_GT(weight_at(wt, s, 10, 32), 4.5f);
    /* Fast-moving centre pixel (x=52, y=32) and 2-px halo (x=46, y=32): centre only = 1.0. */
    EXPECT_NEAR(weight_at(wt, s, 52, 32), 1.0f, 1e-4f);
    EXPECT_NEAR(weight_at(wt, s, 46, 32), 1.0f, 1e-4f);
    /* Middle pixel (x=28, y=32): backward side cumulatively gated to 0, forward side contributes 2
     * -> total weight ~ 3.0. */
    EXPECT_NEAR(weight_at(wt, s, 28, 32), 3.0f, 0.15f);

    /* Thread-count determinism with motion blur active. */
    BevelImage out1, out16;
    tbb::task_arena(1).execute([&] { out1 = run_ok(s, p_mb); });
    tbb::task_arena(16).execute([&] { out16 = run_ok(s, p_mb); });
    EXPECT_EQ(std::memcmp(out1.data.data(), out16.data.data(), out1.data.size() * sizeof(float)), 0);
  }
}

CCL_NAMESPACE_END
