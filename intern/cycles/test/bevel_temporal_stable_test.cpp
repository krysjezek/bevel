/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-1 -- temporal STABLE core. Each building block is checked against a scalar
 * reference written here from the formula. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

#include "integrator/bevel_temporal_stable.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr double kPi = 3.14159265358979323846;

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

float &at(BevelImage &img, int x, int y, int c)
{
  return img.data[(size_t(y) * img.width + x) * img.channels + c];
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

/* Random value per 8x8 block plus fine noise: structure at the scale structure_match sees. */
BevelImage structured_image(int w, int h, uint64_t seed)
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
      const float b = blocks[size_t(y / 8) * bw + x / 8];
      for (int c = 0; c < 3; c++) {
        at(img, x, y, c) = b * (0.8f + 0.2f * c) + rng.uniform(0.0f, 0.1f);
      }
    }
  }
  return img;
}

BevelImage scaled(const BevelImage &img, float s)
{
  BevelImage out = img;
  for (float &v : out.data) {
    v *= s;
  }
  return out;
}

double sinc(double x)
{
  return x == 0.0 ? 1.0 : std::sin(kPi * x) / (kPi * x);
}

/* Normalised Lanczos-3 weights for taps -2..3 at fraction t. */
void ref_weights(double t, double wt[6])
{
  double sum = 0.0;
  for (int i = 0; i < 6; i++) {
    const double d = t - (i - 2);
    wt[i] = sinc(d) * sinc(d / 3.0);
    sum += wt[i];
  }
  for (int i = 0; i < 6; i++) {
    wt[i] /= sum;
  }
}

/* Scalar Lanczos-3 warp: H pass then V pass, clamps [3, size - 4.001], 256 bins. */
BevelImage ref_warp_fast(const BevelImage &img, const vector<float> &fx, const vector<float> &fy)
{
  const int w = img.width, h = img.height, ch = img.channels;
  vector<double> mid(size_t(w) * h * ch);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const float sx = std::min(std::max(float(x) + fx[size_t(y) * w + x], 3.0f),
                                float(w - 4.001));
      const int x0 = int(std::floor(sx));
      const int bin = int((sx - std::floor(sx)) * 256.0f);
      double wt[6];
      ref_weights((bin + 0.5) / 256.0, wt);
      for (int c = 0; c < ch; c++) {
        double acc = 0.0;
        for (int i = 0; i < 6; i++) {
          acc += at(img, x0 + i - 2, y, c) * wt[i];
        }
        mid[(size_t(y) * w + x) * ch + c] = acc;
      }
    }
  }
  BevelImage out = make_image(w, h, ch);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const float sy = std::min(std::max(float(y) + fy[size_t(y) * w + x], 3.0f),
                                float(h - 4.001));
      const int y0 = int(std::floor(sy));
      const int bin = int((sy - std::floor(sy)) * 256.0f);
      double wt[6];
      ref_weights((bin + 0.5) / 256.0, wt);
      for (int c = 0; c < ch; c++) {
        double acc = 0.0;
        for (int i = 0; i < 6; i++) {
          acc += mid[(size_t(y0 + i - 2) * w + x) * ch + c] * wt[i];
        }
        at(out, x, y, c) = float(std::max(acc, 0.0));
      }
    }
  }
  return out;
}

double ref_bilinear(const BevelImage &img, float px, float py, int c)
{
  const int w = img.width, h = img.height;
  const double sx = std::min(std::max(double(px), 0.0), double(float(w - 1.001)));
  const double sy = std::min(std::max(double(py), 0.0), double(float(h - 1.001)));
  const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
  const double tx = sx - x0, ty = sy - y0;
  return (at(img, x0, y0, c) * (1 - tx) + at(img, x0 + 1, y0, c) * tx) * (1 - ty) +
         (at(img, x0, y0 + 1, c) * (1 - tx) + at(img, x0 + 1, y0 + 1, c) * tx) * ty;
}

vector<float> random_flow(int w, int h, uint64_t seed, float lo, float hi)
{
  Rng rng(seed);
  vector<float> f(size_t(w) * h);
  for (float &v : f) {
    v = rng.uniform(lo, hi);
  }
  return f;
}

float encode(float x, float eps)
{
  return std::log(std::max(x, 0.0f) + eps);
}

float decode(float x, float eps)
{
  return std::max(std::exp(x) - eps, 0.0f);
}

BevelStableFrame make_frame(int f, const BevelImage &colour)
{
  BevelStableFrame fr;
  fr.frame = f;
  fr.colour = colour;
  fr.vector = make_image(colour.width, colour.height, 4, 0.0f);
  return fr;
}

/* Weights pinned to 1 by a huge tau; keeps only bounds, depth and the share gate. */
BevelStableParams pinned_params(int radius)
{
  BevelStableParams p;
  p.radius = radius;
  p.tau = 1e6f;
  return p;
}

bool run(const vector<const BevelStableFrame *> &frames,
         int centre,
         const BevelStableParams &p,
         BevelImage &out,
         BevelStableStats *stats = nullptr)
{
  map<int, const BevelStableFrame *> window;
  for (const BevelStableFrame *f : frames) {
    window[f->frame] = f;
  }
  string error;
  const bool ok = bevel_temporal_stable(window, centre, p, out, stats, &error);
  EXPECT_TRUE(ok) << error;
  return ok;
}

void expect_close_rel(float got, float want, float tol, const char *what, int x, int y, int c)
{
  EXPECT_LE(std::fabs(got - want), tol * std::max(1.0f, std::fabs(want)))
      << what << " at (" << x << "," << y << "," << c << "): got " << got << " want " << want;
}

}  // namespace

TEST(BevelTemporalStable, LutRowsNormalised)
{
  const float *lut = bevel_stable_lut();
  for (int b = 0; b < 256; b++) {
    double sum = 0.0;
    for (int i = 0; i < 6; i++) {
      sum += lut[b * 6 + i];
    }
    EXPECT_NEAR(sum, 1.0, 1e-6) << "row " << b;
  }
  double wt[6];
  ref_weights(0.5 / 256.0, wt);
  for (int i = 0; i < 6; i++) {
    EXPECT_NEAR(lut[i], wt[i], 1e-6) << "tap " << i;
  }
}

TEST(BevelTemporalStable, HalfRound)
{
  EXPECT_EQ(bevel_half_round(1.0f), 1.0f);
  EXPECT_EQ(bevel_half_round(0.1f), 0.0999755859375f);
  EXPECT_EQ(bevel_half_round(-2.5f), -2.5f);
  EXPECT_EQ(bevel_half_round(65504.0f), 65504.0f);
  EXPECT_EQ(bevel_half_round(65519.0f), 65504.0f);
  EXPECT_TRUE(std::isinf(bevel_half_round(65520.0f)));
  /* Ties go to the even mantissa. */
  EXPECT_EQ(bevel_half_round(1.0f + std::ldexp(1.0f, -11)), 1.0f);
  EXPECT_EQ(bevel_half_round(1.0f + 3.0f * std::ldexp(1.0f, -11)), 1.0f + std::ldexp(1.0f, -9));
  /* Subnormal halves. */
  EXPECT_EQ(bevel_half_round(std::ldexp(1.0f, -24)), std::ldexp(1.0f, -24));
  EXPECT_EQ(bevel_half_round(std::ldexp(1.0f, -25)), 0.0f);
  EXPECT_EQ(bevel_half_round(3.0f * std::ldexp(1.0f, -25)), std::ldexp(1.0f, -23));
  EXPECT_EQ(bevel_half_round(std::ldexp(1023.0f, -24)), std::ldexp(1023.0f, -24));
}

TEST(BevelTemporalStable, WarpFastMatchesScalar)
{
  const int w = 37, h = 23;
  const BevelImage img = random_image(w, h, 3, 1, 0.0f, 1.0f);
  const vector<float> fx = random_flow(w, h, 2, -5.0f, 5.0f);
  const vector<float> fy = random_flow(w, h, 3, -5.0f, 5.0f);
  BevelImage out;
  bevel_stable_warp_fast(img, fx, fy, out);
  ASSERT_EQ(out.width, w);
  ASSERT_EQ(out.height, h);
  ASSERT_EQ(out.channels, 3);
  const BevelImage ref = ref_warp_fast(img, fx, fy);
  float max_abs = 0.0f;
  for (size_t i = 0; i < out.data.size(); i++) {
    max_abs = std::max(max_abs, std::fabs(out.data[i] - ref.data[i]));
    EXPECT_GE(out.data[i], 0.0f);
  }
  EXPECT_LE(max_abs, 1e-5f);
}

TEST(BevelTemporalStable, WarpBilinearMatchesScalar)
{
  const int w = 37, h = 23;
  const BevelImage img = random_image(w, h, 3, 4, -1.0f, 2.0f);
  const vector<float> fx = random_flow(w, h, 5, -6.0f, 6.0f);
  const vector<float> fy = random_flow(w, h, 6, -6.0f, 6.0f);
  BevelImage out;
  bevel_stable_warp_bilinear(img, fx, fy, out);
  ASSERT_EQ(out.data.size(), img.data.size());
  double max_abs = 0.0;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < 3; c++) {
        const double ref = ref_bilinear(
            img, float(x) + fx[i], float(y) + fy[i], c);
        max_abs = std::max(max_abs, std::fabs(at(out, x, y, c) - ref));
      }
    }
  }
  EXPECT_LE(max_abs, 1e-6);
}

TEST(BevelTemporalStable, BoxBlurEdgePad)
{
  {
    const BevelImage img = make_image(11, 9, 2, 0.3f);
    BevelImage out;
    bevel_stable_box_blur(img, 3, out);
    ASSERT_EQ(out.data.size(), img.data.size());
    for (size_t i = 0; i < out.data.size(); i++) {
      EXPECT_EQ(out.data[i], 0.3f);
    }
  }
  const int w = 7, h = 5, r = 2;
  BevelImage ramp = make_image(w, h, 1);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      at(ramp, x, y, 0) = 0.1f * x + 0.37f * y + 0.01f * x * y;
    }
  }
  BevelImage out;
  bevel_stable_box_blur(ramp, r, out);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      double sum = 0.0;
      for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
          sum += at(ramp, std::clamp(x + dx, 0, w - 1), std::clamp(y + dy, 0, h - 1), 0);
        }
      }
      EXPECT_NEAR(at(out, x, y, 0), sum / 25.0, 1e-6) << x << "," << y;
    }
  }
}

TEST(BevelTemporalStable, ShadeWeight)
{
  const int w = 16, h = 16;
  BevelImage d_t = make_image(w, h, 3);
  for (int i = 0; i < w * h; i++) {
    d_t.data[i * 3 + 0] = 0.2f;
    d_t.data[i * 3 + 1] = 0.3f;
    d_t.data[i * 3 + 2] = 0.4f;
  }
  vector<float> wt;
  bevel_stable_shade_weight(d_t, d_t, 0.05f, wt);
  ASSERT_EQ(wt.size(), size_t(w * h));
  for (float v : wt) {
    EXPECT_EQ(v, 1.0f);
  }
  BevelImage d_k = d_t;
  const float blue = float(std::expm1(std::log1p(0.4) + 0.15));
  for (int i = 0; i < w * h; i++) {
    d_k.data[i * 3 + 2] = blue;
  }
  bevel_stable_shade_weight(d_t, d_k, 0.05f, wt);
  for (float v : wt) {
    EXPECT_NEAR(v, std::exp(-1.0), 1e-5);
  }
}

TEST(BevelTemporalStable, DepthWeightGrow)
{
  vector<float> out;
  {
    const int w = 12, h = 9;
    const vector<float> z(size_t(w) * h, 3.0f);
    bevel_stable_depth_weight(z, z, w, h, 0.1f, 2, out);
    for (float v : out) {
      EXPECT_NEAR(v, 1.0f, 1e-6f);
    }
  }
  {
    /* Half plane: the neighbour sees an occluder at half the depth for x < 10. */
    const int w = 20, h = 12;
    const vector<float> z_t(size_t(w) * h, 10.0f);
    vector<float> z_k = z_t;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < 10; x++) {
        z_k[size_t(y) * w + x] = 5.0f;
      }
    }
    bevel_stable_depth_weight(z_t, z_k, w, h, 0.1f, 2, out);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const float v = out[size_t(y) * w + x];
        if (x < 12) {
          EXPECT_NEAR(v, 0.0f, 1e-6f) << x << "," << y;
        }
        else {
          EXPECT_NEAR(v, 1.0f, 1e-6f) << x << "," << y;
        }
      }
    }
  }
  {
    /* One occluded pixel: its 24 neighbours lose a fifth. */
    const int w = 17, h = 13, cx = 8, cy = 6;
    const vector<float> z_t(size_t(w) * h, 2.0f);
    vector<float> z_k = z_t;
    z_k[size_t(cy) * w + cx] = 1.0f;
    bevel_stable_depth_weight(z_t, z_k, w, h, 0.1f, 2, out);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const float v = out[size_t(y) * w + x];
        const int d = std::max(std::abs(x - cx), std::abs(y - cy));
        if (d == 0) {
          EXPECT_NEAR(v, 0.0f, 1e-6f);
        }
        else if (d <= 2) {
          EXPECT_NEAR(v, 0.8f, 1e-5f) << x << "," << y;
        }
        else {
          EXPECT_NEAR(v, 1.0f, 1e-6f) << x << "," << y;
        }
      }
    }
  }
}

TEST(BevelTemporalStable, StructureMatch)
{
  const BevelImage a = structured_image(96, 64, 7);
  EXPECT_NEAR(bevel_stable_structure_match(a, a), 1.0f, 1e-6f);
  BevelImage rot = a;
  for (int y = 0; y < a.height; y++) {
    for (int x = 0; x < a.width; x++) {
      for (int c = 0; c < 3; c++) {
        at(rot, x, y, c) = at(a, a.width - 1 - x, a.height - 1 - y, c);
      }
    }
  }
  EXPECT_LT(bevel_stable_structure_match(a, rot), 0.5f);
  const BevelImage c1 = make_image(96, 64, 3, 0.3f);
  const BevelImage c2 = make_image(96, 64, 3, 0.7f);
  EXPECT_EQ(bevel_stable_structure_match(c1, c2), 0.0f);
  EXPECT_EQ(bevel_stable_structure_match(c1, a), 0.0f);
}

TEST(BevelTemporalStable, Share)
{
  const int w = 13, h = 11;
  const BevelImage combined = make_image(w, h, 4, 0.4f);
  const BevelImage gdi = make_image(w, h, 3, 0.1f);
  const BevelImage gc = make_image(w, h, 3, 1.0f);
  const BevelImage tdi = make_image(w, h, 3, 0.0f);
  const BevelImage tc = make_image(w, h, 3, 0.5f);
  BevelImage share;
  bevel_stable_share(combined, &gdi, &gdi, &gc, &tdi, &tdi, &tc, share);
  ASSERT_EQ(share.width, w);
  ASSERT_EQ(share.height, h);
  ASSERT_EQ(share.channels, 1);
  for (float v : share.data) {
    EXPECT_NEAR(v, 0.5f, 1e-6f);
  }
  bevel_stable_share(combined, nullptr, &gdi, &gc, &tdi, &tdi, &tc, share);
  EXPECT_TRUE(share.empty());

  /* No share = keep 1, which is what a share of 0 gives. */
  const BevelImage c = structured_image(64, 48, 11);
  BevelStableFrame f0 = make_frame(10, c), f1 = make_frame(11, scaled(c, 1.05f));
  BevelImage out_none, out_zero;
  ASSERT_TRUE(run({&f0, &f1}, 10, pinned_params(1), out_none));
  f0.share = make_image(64, 48, 1, 0.0f);
  ASSERT_TRUE(run({&f0, &f1}, 10, pinned_params(1), out_zero));
  EXPECT_EQ(out_none.data, out_zero.data);
}

TEST(BevelTemporalStable, StepFlowConvention)
{
  const int w = 5, h = 4;
  BevelImage v = make_image(w, h, 4);
  for (int i = 0; i < w * h; i++) {
    for (int c = 0; c < 4; c++) {
      v.data[i * 4 + c] = 0.5f * i + c + 1.0f;
    }
  }
  vector<float> fx, fy;
  bevel_stable_step_flow(v, -1, fx, fy);
  for (int i = 0; i < w * h; i++) {
    EXPECT_EQ(fx[i], v.data[i * 4 + 0]);
    EXPECT_EQ(fy[i], -v.data[i * 4 + 1]);
  }
  bevel_stable_step_flow(v, 1, fx, fy);
  for (int i = 0; i < w * h; i++) {
    EXPECT_EQ(fx[i], -v.data[i * 4 + 2]);
    EXPECT_EQ(fy[i], v.data[i * 4 + 3]);
  }
}

TEST(BevelTemporalStable, ChainedFlowTwoHops)
{
  const int w = 21, h = 17;
  const size_t n = size_t(w) * h;
  {
    vector<float> fx(n, 1.25f), fy(n, -0.5f);
    const vector<float> vx(n, 0.75f), vy(n, 2.0f);
    bevel_stable_chain_flow(vx, vy, w, h, fx, fy);
    for (size_t i = 0; i < n; i++) {
      EXPECT_NEAR(fx[i], 2.0f, 1e-6f);
      EXPECT_NEAR(fy[i], 1.5f, 1e-6f);
    }
  }
  vector<float> fx = random_flow(w, h, 21, -3.0f, 3.0f);
  vector<float> fy = random_flow(w, h, 22, -3.0f, 3.0f);
  const vector<float> vx = random_flow(w, h, 23, -2.0f, 2.0f);
  const vector<float> vy = random_flow(w, h, 24, -2.0f, 2.0f);
  BevelImage hop = make_image(w, h, 2);
  for (size_t i = 0; i < n; i++) {
    hop.data[i * 2 + 0] = vx[i];
    hop.data[i * 2 + 1] = vy[i];
  }
  const vector<float> fx0 = fx, fy0 = fy;
  bevel_stable_chain_flow(vx, vy, w, h, fx, fy);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float px = float(x) + fx0[i], py = float(y) + fy0[i];
      EXPECT_NEAR(fx[i], fx0[i] + ref_bilinear(hop, px, py, 0), 1e-5);
      EXPECT_NEAR(fy[i], fy0[i] + ref_bilinear(hop, px, py, 1), 1e-5);
    }
  }
}

TEST(BevelTemporalStable, OutputFormula)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 31);
  BevelStableFrame fa = make_frame(4, scaled(c, 1.1f));
  BevelStableFrame ft = make_frame(5, c);
  BevelStableFrame fb = make_frame(6, scaled(c, 0.9f));
  ft.depth = make_image(w, h, 1, 4.0f);
  fa.depth = ft.depth;
  fb.depth = ft.depth;
  const float share_value = 0.25f + 0.5f * 0.35f;
  ft.share = make_image(w, h, 1, share_value);
  BevelStableParams p = pinned_params(1);
  BevelImage out;
  BevelStableStats stats;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 5, p, out, &stats));
  EXPECT_TRUE(stats.cut_at.empty());

  const vector<float> zero(size_t(w) * h, 0.0f);
  BevelImage wa, wb;
  bevel_stable_warp_fast(fa.colour, zero, zero, wa);
  bevel_stable_warp_fast(fb.colour, zero, zero, wb);
  const float keep = 1.0f - std::min(std::max((share_value - 0.25f) / (0.6f - 0.25f), 0.0f), 1.0f);
  EXPECT_NEAR(keep, 0.5f, 1e-6f);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const bool inside = x >= 2 && x <= w - 3 && y >= 2 && y <= h - 3;
      const float wt = inside ? 1.0f : 0.0f;
      for (int ch = 0; ch < 3; ch++) {
        const float e_t = encode(at(c, x, y, ch), 0.01f);
        const float e_a = encode(at(wa, x, y, ch), 0.01f);
        const float e_b = encode(at(wb, x, y, ch), 0.01f);
        const float want = decode((e_t + e_a * wt * keep + e_b * wt * keep) /
                                      (1.0f + (wt + wt) * keep),
                                  0.01f);
        expect_close_rel(at(out, x, y, ch), want, 1e-6f, "out", x, y, ch);
      }
    }
  }
}

TEST(BevelTemporalStable, SideBreaksAtStructureCut)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 41);
  const BevelImage other = structured_image(w, h, 999);
  ASSERT_LT(bevel_stable_structure_match(c, other), 0.5f);
  BevelStableFrame f0 = make_frame(20, c);
  BevelStableFrame f1 = make_frame(21, scaled(c, 1.05f));
  BevelStableFrame f2 = make_frame(22, other);
  BevelStableFrame f3 = make_frame(23, c);
  BevelImage out;
  BevelStableStats stats;
  ASSERT_TRUE(run({&f0, &f1, &f2, &f3}, 20, pinned_params(3), out, &stats));
  ASSERT_EQ(stats.cut_at.size(), 1u);
  EXPECT_EQ(stats.cut_at[0], 22);

  BevelImage only1;
  ASSERT_TRUE(run({&f0, &f1}, 20, pinned_params(3), only1));
  EXPECT_EQ(out.data, only1.data);
}

TEST(BevelTemporalStable, SideBreaksAtMissingFrame)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 51);
  BevelStableFrame f0 = make_frame(30, c);
  BevelStableFrame f1 = make_frame(31, scaled(c, 1.05f));
  BevelStableFrame f3 = make_frame(33, c);
  BevelImage out;
  BevelStableStats stats;
  ASSERT_TRUE(run({&f0, &f1, &f3}, 30, pinned_params(3), out, &stats));
  EXPECT_TRUE(stats.cut_at.empty());
  BevelImage only1;
  ASSERT_TRUE(run({&f0, &f1}, 30, pinned_params(3), only1));
  EXPECT_EQ(out.data, only1.data);
}

TEST(BevelTemporalStable, SeenIsCumulative)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 61);
  BevelStableFrame f0 = make_frame(40, c);
  BevelStableFrame f1 = make_frame(41, scaled(c, 1.05f));
  BevelStableFrame f2 = make_frame(42, scaled(c, 1.1f));
  f0.depth = make_image(w, h, 1, 10.0f);
  f2.depth = f0.depth;
  f1.depth = f0.depth;
  /* Frame 41 sees an occluder over [10, 30) x [10, 30); frame 42 sees the surface again. */
  for (int y = 10; y < 30; y++) {
    for (int x = 10; x < 30; x++) {
      at(f1.depth, x, y, 0) = 5.0f;
    }
  }
  BevelImage out;
  ASSERT_TRUE(run({&f0, &f1, &f2}, 40, pinned_params(2), out));
  /* Inside the occluder: neither neighbour counts, the centre round-trips. */
  for (int ch = 0; ch < 3; ch++) {
    expect_close_rel(at(out, 20, 20, ch), at(c, 20, 20, ch), 1e-5f, "occluded", 20, 20, ch);
  }
  /* Far from it: both count. */
  const vector<float> zero(size_t(w) * h, 0.0f);
  BevelImage w1, w2;
  bevel_stable_warp_fast(f1.colour, zero, zero, w1);
  bevel_stable_warp_fast(f2.colour, zero, zero, w2);
  for (int ch = 0; ch < 3; ch++) {
    const float want = decode((encode(at(c, 50, 30, ch), 0.01f) +
                               encode(at(w1, 50, 30, ch), 0.01f) +
                               encode(at(w2, 50, 30, ch), 0.01f)) /
                                  3.0f,
                              0.01f);
    expect_close_rel(at(out, 50, 30, ch), want, 1e-5f, "visible", 50, 30, ch);
  }
}

TEST(BevelTemporalStable, OutOfBoundsZero)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 71);
  /* Frame t-1 holds frame t's content three pixels to the right; back flow +3 aligns it. */
  BevelImage prev = make_image(w, h, 3);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      for (int ch = 0; ch < 3; ch++) {
        at(prev, x, y, ch) = at(c, std::max(x - 3, 0), y, ch);
      }
    }
  }
  BevelStableFrame fp = make_frame(49, prev);
  BevelStableFrame ft = make_frame(50, c);
  for (int i = 0; i < w * h; i++) {
    ft.vector.data[i * 4 + 0] = 3.0f;
  }
  BevelImage out;
  ASSERT_TRUE(run({&fp, &ft}, 50, pinned_params(1), out));
  const int y = 20;
  /* x + 3 > w - 3: out of bounds, the centre round-trips. */
  for (int x = w - 5; x < w; x++) {
    for (int ch = 0; ch < 3; ch++) {
      expect_close_rel(at(out, x, y, ch), at(c, x, y, ch), 1e-5f, "outside", x, y, ch);
    }
  }
  /* x = w - 6 lands exactly on the margin: still in bounds, so it blends. */
  vector<float> fx(size_t(w) * h, 3.0f), fy(size_t(w) * h, 0.0f);
  BevelImage warped;
  bevel_stable_warp_fast(prev, fx, fy, warped);
  const int x = w - 6;
  for (int ch = 0; ch < 3; ch++) {
    const float want = decode(
        (encode(at(c, x, y, ch), 0.01f) + encode(at(warped, x, y, ch), 0.01f)) / 2.0f, 0.01f);
    expect_close_rel(at(out, x, y, ch), want, 1e-5f, "margin", x, y, ch);
  }
}

TEST(BevelTemporalStable, RadiusZeroIsIdentityToLogRoundTrip)
{
  const BevelImage c = random_image(40, 30, 3, 81, 0.0f, 10.0f);
  BevelStableFrame f = make_frame(1, c);
  BevelImage out;
  BevelStableStats stats;
  ASSERT_TRUE(run({&f}, 1, pinned_params(0), out, &stats));
  for (size_t i = 0; i < c.data.size(); i++) {
    EXPECT_LE(std::fabs(out.data[i] - c.data[i]), 1e-6f * std::max(1.0f, c.data[i])) << i;
  }
  EXPECT_EQ(stats.mean_weight, 0.0f);
}

TEST(BevelTemporalStable, NoDepthSkipsTest)
{
  const int w = 64, h = 48;
  const BevelImage c = structured_image(w, h, 91);
  BevelStableFrame f0 = make_frame(60, c);
  BevelStableFrame f1 = make_frame(61, scaled(c, 1.05f));
  BevelImage none, centre_only, both;
  ASSERT_TRUE(run({&f0, &f1}, 60, pinned_params(1), none));
  f0.depth = make_image(w, h, 1, 10.0f);
  ASSERT_TRUE(run({&f0, &f1}, 60, pinned_params(1), centre_only));
  EXPECT_EQ(none.data, centre_only.data);
  f1.depth = make_image(w, h, 1, 5.0f);
  ASSERT_TRUE(run({&f0, &f1}, 60, pinned_params(1), both));
  /* With both depths the occluder rejects the neighbour: the centre round-trips. */
  EXPECT_NE(none.data, both.data);
  expect_close_rel(at(both, 30, 20, 0), at(c, 30, 20, 0), 1e-5f, "rejected", 30, 20, 0);
  /* Neighbour depth without centre depth also skips the test. */
  f0.depth = BevelImage();
  BevelImage neighbour_only;
  ASSERT_TRUE(run({&f0, &f1}, 60, pinned_params(1), neighbour_only));
  EXPECT_EQ(none.data, neighbour_only.data);
}

TEST(BevelTemporalStable, Deterministic)
{
  const int w = 96, h = 64;
  vector<BevelStableFrame> frames;
  for (int f = 0; f < 7; f++) {
    BevelStableFrame fr = make_frame(100 + f, scaled(structured_image(w, h, 5), 1.0f + 0.03f * f));
    fr.vector = random_image(w, h, 4, 200 + f, -1.5f, 1.5f);
    fr.depth = random_image(w, h, 1, 300 + f, 9.5f, 10.5f);
    for (float &v : fr.colour.data) {
      v = bevel_half_round(v);
    }
    frames.push_back(fr);
  }
  frames[3].share = random_image(w, h, 1, 400, 0.0f, 1.0f);
  vector<const BevelStableFrame *> ptrs;
  for (const BevelStableFrame &f : frames) {
    ptrs.push_back(&f);
  }
  BevelStableParams p;
  p.radius = 3;
  BevelImage out1, out16;
  BevelStableStats s1, s16;
  tbb::task_arena(1).execute([&] { run(ptrs, 103, p, out1, &s1); });
  tbb::task_arena(16).execute([&] { run(ptrs, 103, p, out16, &s16); });
  ASSERT_EQ(out1.data.size(), out16.data.size());
  EXPECT_EQ(std::memcmp(out1.data.data(), out16.data.data(), out1.data.size() * sizeof(float)),
            0);
  EXPECT_EQ(s1.cut_at, s16.cut_at);
  EXPECT_EQ(std::memcmp(&s1.mean_weight, &s16.mean_weight, sizeof(float)), 0);
  EXPECT_GT(s1.mean_weight, 0.0f);
}

TEST(BevelTemporalStable, DofBlurThinLensAndAntiBleed)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  /* Disabled or invalid inputs return 0. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(10.0f, 10.0f, 2.0f, 0.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(10.0f, 10.0f, 0.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(10.0f, 10.0f, 2.0f, -5.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(0.0f, 10.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(-1.0f, 10.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(nan, 10.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(10.0f, inf, 2.0f, 30.0f), 0.0f);
  /* In-focus pair returns 0. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(2.0f, 2.0f, 2.0f, 30.0f), 0.0f);
  /* Anti-bleed guard: sharp foreground paired with blurred background or sky returns 0. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(2.0f, 10.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(10.0f, 2.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(2.0f, 1e10f, 2.0f, 30.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(1e10f, 2.0f, 2.0f, 30.0f), 0.0f);
  /* Sky sentinel (1e10 and FLT_MAX): coc = coc_scale. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(1e10f, 1e10f, 2.0f, 30.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(std::numeric_limits<float>::max(),
                                          std::numeric_limits<float>::max(),
                                          2.0f,
                                          6.5f),
                  0.5f);
  /* Smooth ramp: coc = coc_scale * |z - focus| / z = 20 * |4 - 2| / 4 = 10 -> (10 - 1.5)/10. */
  EXPECT_NEAR(bevel_temporal_dof_blur(4.0f, 4.0f, 2.0f, 20.0f), 0.85f, 1e-6f);
  /* coc_min threshold at 1.5 px. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(4.0f, 4.0f, 2.0f, 3.0f), 0.0f);
}

TEST(BevelTemporalStable, DofInFocusBitIdentityAndDeepBokehBlotchAveraged)
{
  const int w = 64, h = 48;
  const BevelImage base = structured_image(w, h, 77);
  /* Simulate an OIDN blotch (~0.12 log1p jump) on the centre frame relative to neighbours. */
  BevelImage blotched = base;
  for (float &v : blotched.data) {
    v = float(std::expm1(std::log1p(std::max(v, 0.0f)) + 0.12));
  }
  BevelStableFrame fa = make_frame(9, base);
  BevelStableFrame ft = make_frame(10, blotched);
  BevelStableFrame fb = make_frame(11, base);

  /* Case 1: All in-focus pixels (z == focus_dist): DoF enabled must be bit-identical to off. */
  fa.depth = make_image(w, h, 1, 2.0f);
  ft.depth = fa.depth;
  fb.depth = fa.depth;
  BevelStableParams p_off;
  p_off.radius = 1;
  BevelStableParams p_on = p_off;
  p_on.dof_focus_distance = 2.0f;
  p_on.dof_coc_scale = 30.0f;

  BevelImage out_off, out_in_focus;
  BevelStableStats st_off, st_in_focus;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_off, out_off, &st_off));
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_on, out_in_focus, &st_in_focus));
  ASSERT_EQ(out_off.data.size(), out_in_focus.data.size());
  EXPECT_EQ(std::memcmp(out_off.data.data(),
                        out_in_focus.data.data(),
                        out_off.data.size() * sizeof(float)),
            0);
  EXPECT_EQ(std::memcmp(&st_off.mean_weight, &st_in_focus.mean_weight, sizeof(float)), 0);

  /* Case 2: Deep bokeh (z = 10 m, focus = 2 m, coc = 24 px -> blur = 1.0):
   * With DoF off, 0.12 log1p jump vs tau=0.05 is rejected (exp(-5.76) ~ 0.003).
   * With DoF on, tau relaxes to 0.225 (exp(-0.284) ~ 0.75) so neighbours strongly average it. */
  fa.depth = make_image(w, h, 1, 10.0f);
  ft.depth = fa.depth;
  fb.depth = fa.depth;
  BevelImage out_bokeh_off, out_bokeh_on;
  BevelStableStats st_bokeh_off, st_bokeh_on;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_off, out_bokeh_off, &st_bokeh_off));
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_on, out_bokeh_on, &st_bokeh_on));
  EXPECT_LT(st_bokeh_off.mean_weight, 0.05f);
  EXPECT_GT(st_bokeh_on.mean_weight, 1.2f);
  /* Interior pixel moves much closer to the true base radiance when DoF relaxation is active. */
  const float err_off = std::fabs(at(out_bokeh_off, 32, 24, 1) - at(base, 32, 24, 1));
  const float err_on = std::fabs(at(out_bokeh_on, 32, 24, 1) - at(base, 32, 24, 1));
  EXPECT_LT(err_on, err_off * 0.55f);

  /* Case 3: Thread-count determinism with DoF active. */
  BevelImage out1, out16;
  tbb::task_arena(1).execute([&] { run({&fa, &ft, &fb}, 10, p_on, out1); });
  tbb::task_arena(16).execute([&] { run({&fa, &ft, &fb}, 10, p_on, out16); });
  EXPECT_EQ(std::memcmp(out1.data.data(), out16.data.data(), out1.data.size() * sizeof(float)), 0);
}

TEST(BevelTemporalStable, FocusPullPerFrameCoCRejection)
{
  /* Direct per-frame CoC helper checks:
   * - Centre blurred (D=10m, z=2m -> coc=120px) vs neighbour sharp (D=2m, z=2m -> coc=0px):
   *   blur must be 0 (no relaxation) and focus weight must strongly reject (< 1e-3). */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(2.0f, 10.0f, 30.0f, 2.0f, 2.0f, 30.0f), 0.0f);
  EXPECT_LT(bevel_temporal_dof_focus_weight(2.0f, 10.0f, 30.0f, 2.0f, 2.0f, 30.0f), 1e-3f);
  /* Symmetric: centre newly focused (D=2m, z=2m) vs blurred neighbour (D=10m, z=2m). */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_blur(2.0f, 2.0f, 30.0f, 2.0f, 10.0f, 30.0f), 0.0f);
  EXPECT_LT(bevel_temporal_dof_focus_weight(2.0f, 2.0f, 30.0f, 2.0f, 10.0f, 30.0f), 1e-3f);
  /* Static focus (same D & coc_scale): focus weight is exact 1.0. */
  EXPECT_FLOAT_EQ(bevel_temporal_dof_focus_weight(10.0f, 2.0f, 30.0f, 10.0f, 2.0f, 30.0f), 1.0f);

  /* End-to-end STABLE focus pull: subject at z = 2.0 m comes into focus at frame 10 (D = 2.0 m),
   * while neighbours 9 and 11 are focused at D = 8.0 m (blurred bokeh on subject). Neighbour
   * colours match centre closely (simulating low-contrast bokeh bleed), yet per-frame focus-pull
   * CoC rejection must prevent them from blending into the newly focused centre frame. */
  const int w = 64, h = 64;
  const BevelImage sharp_subj = structured_image(w, h, 7);
  BevelImage soft_nb = sharp_subj;
  for (float &v : soft_nb.data) {
    v *= 1.02f; /* Within tau=0.05 if focus-pull CoC rejection were absent. */
  }
  BevelStableFrame fa = make_frame(9, soft_nb);
  BevelStableFrame ft = make_frame(10, sharp_subj);
  BevelStableFrame fb = make_frame(11, soft_nb);
  fa.depth = make_image(w, h, 1, 2.0f);
  ft.depth = fa.depth;
  fb.depth = fa.depth;

  /* Frame 10 is sharp on subject (D=2m), neighbours are pulled away (D=8m). */
  fa.dof_focus_distance = 8.0f;
  fa.dof_coc_scale = 30.0f;
  ft.dof_focus_distance = 2.0f;
  ft.dof_coc_scale = 30.0f;
  fb.dof_focus_distance = 8.0f;
  fb.dof_coc_scale = 30.0f;

  BevelStableParams p;
  p.radius = 1;
  p.dof_focus_distance = 2.0f;
  p.dof_coc_scale = 30.0f;

  BevelImage out_pull;
  BevelStableStats st_pull;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p, out_pull, &st_pull));
  EXPECT_LT(st_pull.mean_weight, 0.01f);

  /* Contrast with static focus (all frames focused at D=2m): neighbours blend strongly. */
  fa.dof_focus_distance = 2.0f;
  fb.dof_focus_distance = 2.0f;
  BevelImage out_static;
  BevelStableStats st_static;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p, out_static, &st_static));
  EXPECT_GT(st_static.mean_weight, 1.5f);
}

TEST(BevelTemporalStable, MotionBlurWeightAndDilation)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  /* Hermite smoothstep in [1.0, 6.0]: <= 1 -> 1.0, >= 6 -> 0.0, midpoint 3.5 -> 0.5,
   * non-finite -> 0.0. */
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(0.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(1.0f), 1.0f);
  EXPECT_NEAR(bevel_temporal_motion_blur_weight(3.5f), 0.5f, 1e-6f);
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(6.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(25.0f), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(nan), 0.0f);
  EXPECT_FLOAT_EQ(bevel_temporal_motion_blur_weight(inf), 0.0f);
  EXPECT_GT(bevel_temporal_motion_blur_weight(2.0f), bevel_temporal_motion_blur_weight(4.0f));

  /* Separable 5x5 (grow_px = 2) max-dilation around a single moving pixel. */
  const int w = 16, h = 16;
  BevelImage vec = make_image(w, h, 4, 0.0f);
  at(vec, 8, 8, 0) = 12.0f; /* |v_b| = 12 px/frame, shutter 0.5 -> L_0 = 6.0 px. */
  vector<float> streak;
  bevel_temporal_motion_blur_map(vec, 0.5f, 2, streak);
  ASSERT_EQ(streak.size(), size_t(w) * h);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const bool inside = (std::abs(x - 8) <= 2 && std::abs(y - 8) <= 2);
      EXPECT_FLOAT_EQ(streak[size_t(y) * w + x], inside ? 6.0f : 0.0f) << x << "," << y;
    }
  }

  /* Shutter 0 produces all zeros; non-finite vectors map to FLT_MAX. */
  bevel_temporal_motion_blur_map(vec, 0.0f, 2, streak);
  for (const float v : streak) {
    EXPECT_FLOAT_EQ(v, 0.0f);
  }
  at(vec, 4, 4, 2) = nan;
  bevel_temporal_motion_blur_map(vec, 0.5f, 1, streak);
  EXPECT_EQ(streak[size_t(4) * w + 4], std::numeric_limits<float>::max());
  EXPECT_EQ(streak[size_t(5) * w + 5], std::numeric_limits<float>::max());
}

TEST(BevelTemporalStable, MotionBlurZeroDiffBypassAndHaloGating)
{
  const int w = 64, h = 48;
  const BevelImage base = structured_image(w, h, 123);
  const BevelImage nb = scaled(base, 1.03f);

  BevelStableFrame fa = make_frame(9, nb);
  BevelStableFrame ft = make_frame(10, base);
  BevelStableFrame fb = make_frame(11, nb);

  /* Right half moves fast (20 px/frame) on centre frame; left half is static (0 px/frame). */
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      if (x >= 40) {
        at(ft.vector, x, y, 0) = 0.0f;
        at(ft.vector, x, y, 2) = 20.0f; /* forward speed 20 px/frame -> L_0 = 10 px at shutter 0.5 */
      }
      /* Neighbour fa has a streak patch on the left at x in [12..16] (tests pairwise max!). */
      if (x >= 12 && x <= 16 && y >= 18 && y <= 28) {
        at(fa.vector, x, y, 0) = 20.0f;
      }
    }
  }

  /* Case 1: motion_shutter_time == 0.0f must be bit-identical to default params. */
  BevelStableParams p_off;
  p_off.radius = 1;
  BevelStableParams p_zero = p_off;
  p_zero.motion_shutter_time = 0.0f;
  BevelImage out_off, out_zero;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_off, out_off));
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_zero, out_zero));
  EXPECT_EQ(std::memcmp(out_off.data.data(), out_zero.data.data(), out_off.data.size() * sizeof(float)),
            0);

  /* Case 2: motion_shutter_time = 0.5f gates the moving streak AND its 2-px halo AND static pixels
   * whose neighbour has a streak, while preserving full blending on truly static pixels. */
  BevelStableParams p_mb = p_off;
  p_mb.motion_shutter_time = 0.5f;
  BevelImage out_mb;
  BevelStableStats st_mb;
  ASSERT_TRUE(run({&fa, &ft, &fb}, 10, p_mb, out_mb, &st_mb));
  EXPECT_GT(st_mb.mean_weight, 0.2f);

  /* Inside moving streak (x=48, y=24) and 2-px halo (x=38, y=24): round-trips to centre. */
  for (int x : {38, 48}) {
    for (int c = 0; c < 3; c++) {
      expect_close_rel(at(out_mb, x, 24, c), at(base, x, 24, c), 1e-5f, "mb_gated", x, 24, c);
    }
  }
  /* Static pixel far from both streaks (x=28, y=24): blends with neighbours (moves away from base). */
  EXPECT_GT(std::fabs(at(out_mb, 28, 24, 1) - at(base, 28, 24, 1)), 1e-3f);

  /* Pairwise neighbour check: at (14, 24), fa has a streak (rejected), fb is static (accepted).
   * So out_mb moves half as far from base as a two-sided static pixel. */
  const float d_one_side = std::fabs(at(out_mb, 14, 24, 1) - at(base, 14, 24, 1));
  const float d_two_side = std::fabs(at(out_off, 14, 24, 1) - at(base, 14, 24, 1));
  EXPECT_GT(d_one_side, 1e-4f);
  EXPECT_LT(d_one_side, d_two_side * 0.85f);

  /* Case 3: Thread-count determinism with motion blur active. */
  BevelImage out1, out16;
  tbb::task_arena(1).execute([&] { run({&fa, &ft, &fb}, 10, p_mb, out1); });
  tbb::task_arena(16).execute([&] { run({&fa, &ft, &fb}, 10, p_mb, out16); });
  EXPECT_EQ(std::memcmp(out1.data.data(), out16.data.data(), out1.data.size() * sizeof(float)), 0);
}

CCL_NAMESPACE_END
