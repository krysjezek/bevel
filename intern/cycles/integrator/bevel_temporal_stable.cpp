/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-1 -- temporal STABLE core.
 *
 * Arithmetic follows the reference float32 pipeline step by step: per-pixel maths in float,
 * box-blur prefix sums and bilinear interpolation in double, products kept as separate
 * statements so the compiler cannot fuse them with the following addition. */

#include "integrator/bevel_temporal_stable.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr int kLutBins = 256;
constexpr int kLutTaps = 6;

template<typename F> void bevel_rows(const int h, const F &f)
{
  parallel_for(blocked_range<int>(0, h), [&](const blocked_range<int> &r) {
    for (int y = r.begin(); y < r.end(); y++) {
      f(y);
    }
  });
}

/* Clamp in the order max-then-min; a NaN coordinate lands on the low bound. */
inline float bevel_clip(const float v, const float lo, const float hi)
{
  const float a = (v > lo) ? v : lo;
  return (a < hi) ? a : hi;
}

/* Bit-level finite test: fast-math builds may fold std::isfinite away. */
inline bool dof_is_finite(const float v)
{
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  return (u & 0x7f800000u) != 0x7f800000u;
}

inline bool dof_coc_px(const float z,
                       const float focus_dist,
                       const float coc_scale,
                       float &coc_out)
{
  if (!dof_is_finite(z) || z <= 0.0f) {
    return false;
  }
  if (z >= 1e9f) {
    /* Cycles sky/background sentinel (1e10 / FLT_MAX): infinity limit |z - D_f| / z -> 1. */
    coc_out = coc_scale;
  }
  else {
    coc_out = coc_scale * std::fabs(z - focus_dist) / std::max(z, 1e-4f);
  }
  return true;
}

inline int bevel_clampi(const int v, const int lo, const int hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

inline float sample_max_2x2(const vector<float> &field,
                            const int w,
                            const int h,
                            const float qx,
                            const float qy)
{
  if (!dof_is_finite(qx) || !dof_is_finite(qy)) {
    return std::numeric_limits<float>::max();
  }
  const int x0 = bevel_clampi(int(std::floor(qx)), 0, w - 1);
  const int y0 = bevel_clampi(int(std::floor(qy)), 0, h - 1);
  const int x1 = std::min(x0 + 1, w - 1);
  const int y1 = std::min(y0 + 1, h - 1);
  const float m0 = std::max(field[size_t(y0) * w + x0], field[size_t(y0) * w + x1]);
  const float m1 = std::max(field[size_t(y1) * w + x0], field[size_t(y1) * w + x1]);
  return std::max(m0, m1);
}

inline float bevel_encode(const float x, const float eps)
{
  return (eps != 0.0f) ? std::log(std::max(x, 0.0f) + eps) : x;
}

inline float bevel_decode(const float x, const float eps)
{
  return (eps != 0.0f) ? std::max(std::exp(x) - eps, 0.0f) : x;
}

void bevel_image_alloc(BevelImage &img, const int w, const int h, const int ch)
{
  img.width = w;
  img.height = h;
  img.channels = ch;
  img.data.assign(size_t(w) * size_t(h) * size_t(ch), 0.0f);
}

BevelImage bevel_image_wrap(const vector<float> &data, const int w, const int h)
{
  BevelImage img;
  img.width = w;
  img.height = h;
  img.channels = 1;
  img.data = data;
  return img;
}

void bevel_stable_shade_weight_impl(const BevelImage &d_t,
                                    const BevelImage &d_k,
                                    const float tau,
                                    const vector<float> *blur,
                                    vector<float> &w)
{
  const int width = d_t.width, height = d_t.height, ch = d_t.channels;
  const size_t n = size_t(width) * height;
  vector<float> diff(n);
  bevel_rows(height, [&](const int y) {
    for (int x = 0; x < width; x++) {
      const size_t i = size_t(y) * width + x;
      float m = 0.0f;
      for (int c = 0; c < ch; c++) {
        const float lt = std::log1p(std::max(d_t.data[i * ch + c], 0.0f));
        const float lk = std::log1p(std::max(d_k.data[i * ch + c], 0.0f));
        m += std::fabs(lk - lt);
      }
      diff[i] = m / float(ch);
    }
  });
  BevelImage blurred;
  bevel_stable_box_blur(bevel_image_wrap(diff, width, height), 2, blurred);
  w.resize(n);
  bevel_rows(height, [&](const int y) {
    for (int x = 0; x < width; x++) {
      const size_t i = size_t(y) * width + x;
      const float tau_i = (blur != nullptr && (*blur)[i] > 0.0f) ?
                              tau * (1.0f + 3.5f * (*blur)[i]) :
                              tau;
      const float q = blurred.data[i] / tau_i;
      const float q2 = q * q;
      w[i] = std::exp(-q2);
    }
  });
}

void bevel_stable_depth_weight_impl(const vector<float> &z_t,
                                    const vector<float> &z_k,
                                    const int w,
                                    const int h,
                                    const float z_tau,
                                    const int grow,
                                    const vector<float> *blur,
                                    vector<float> &out)
{
  const size_t n = size_t(w) * h;
  vector<float> wt(n), miss(n);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float b = (blur != nullptr) ? (*blur)[i] : 0.0f;
      const float z_tau_i = (b > 0.0f) ? z_tau * (1.0f + 2.5f * b) : z_tau;
      const float rel = std::fabs(z_k[i] - z_t[i]) / std::max(z_t[i], 1e-4f);
      const float q = rel / z_tau_i;
      const float q2 = q * q;
      wt[i] = std::exp(-q2);
      /* Only grow rejection from sharp / in-focus pixels (blur == 0) so sharp foreground edges
       * keep their full grow halo while deep bokeh avoids 5x grow amplification of mild depth
       * jitter. */
      const float m = 1.0f - wt[i];
      miss[i] = (b > 0.0f) ? (1.0f - b) * m : m;
    }
  });
  BevelImage reject;
  bevel_stable_box_blur(bevel_image_wrap(miss, w, h), grow, reject);
  const float span = float(2 * grow + 1);
  out.resize(n);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float grown = reject.data[i] * span;
      const float keep = std::min(std::max(1.0f - grown, 0.0f), 1.0f);
      out[i] = keep * wt[i];
    }
  });
}

/* Coarse structure of an image: 8 x 8 block means of the channel-mean log1p, minus their box-r8
 * blur. */
void bevel_coarse_detail(const BevelImage &x, vector<float> &fine)
{
  const int w = x.width, ch = x.channels;
  const int bw = x.width / 8, bh = x.height / 8;
  BevelImage low;
  bevel_image_alloc(low, bw, bh, 1);
  bevel_rows(bh, [&](const int by) {
    for (int bx = 0; bx < bw; bx++) {
      double sum = 0.0;
      for (int y = by * 8; y < by * 8 + 8; y++) {
        for (int xx = bx * 8; xx < bx * 8 + 8; xx++) {
          const float *px = &x.data[(size_t(y) * w + xx) * ch];
          float m = 0.0f;
          for (int c = 0; c < ch; c++) {
            m += std::log1p(std::max(px[c], 0.0f));
          }
          m /= float(ch);
          sum += double(m);
        }
      }
      low.data[size_t(by) * bw + bx] = float(sum / 64.0);
    }
  });
  BevelImage blur;
  bevel_stable_box_blur(low, 8, blur);
  fine.resize(low.data.size());
  for (size_t i = 0; i < fine.size(); i++) {
    fine[i] = low.data[i] - blur.data[i];
  }
}

void bevel_in_bounds(const vector<float> &fx,
                     const vector<float> &fy,
                     const int w,
                     const int h,
                     const int margin,
                     vector<float> &out)
{
  out.resize(size_t(w) * h);
  const float x_hi = float(w - 1 - margin), y_hi = float(h - 1 - margin), lo = float(margin);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float sx = float(x) + fx[i];
      const float sy = float(y) + fy[i];
      out[i] = (sx >= lo && sx <= x_hi && sy >= lo && sy <= y_hi) ? 1.0f : 0.0f;
    }
  });
}

/* One side of the window, walking away from the centre one frame at a time. */
void bevel_stable_side(const map<int, const BevelStableFrame *> &window,
                       const int centre,
                       const int step,
                       const BevelStableParams &p,
                       vector<float> &total,
                       vector<float> &weight,
                       BevelStableStats *stats)
{
  const BevelStableFrame *cur = window.at(centre);
  const int w = cur->colour.width, h = cur->colour.height;
  const size_t n = size_t(w) * h;
  total.assign(n * 3, 0.0f);
  weight.assign(n, 0.0f);

  vector<float> fx, fy, seen, wt, ib, dw, vx, vy, blur;
  bool have_seen = false;
  BevelImage dk, zk;
  bool window_has_frame_dof = false;
  for (const auto &entry : window) {
    const BevelStableFrame *f = entry.second;
    if (f != nullptr && f->dof_focus_distance > 0.0f && f->dof_coc_scale > 0.0f) {
      window_has_frame_dof = true;
      break;
    }
  }
  const bool dof_enabled = window_has_frame_dof ||
                           (p.dof_coc_scale > 0.0f && p.dof_focus_distance > 0.0f);
  const float fd_t = window_has_frame_dof ? cur->dof_focus_distance : p.dof_focus_distance;
  const float cs_t = window_has_frame_dof ? cur->dof_coc_scale : p.dof_coc_scale;
  bool window_has_frame_mb = false;
  for (const auto &entry : window) {
    const BevelStableFrame *f = entry.second;
    if (f != nullptr && f->motion_shutter_time > 0.0f) {
      window_has_frame_mb = true;
      break;
    }
  }
  const bool use_mb = window_has_frame_mb || (p.motion_shutter_time > 0.0f);
  const float mb_shutter_t = window_has_frame_mb ? cur->motion_shutter_time :
                                                   p.motion_shutter_time;
  vector<float> streak_t, streak_k, mb_keep;
  if (use_mb) {
    bevel_temporal_motion_blur_map(cur->vector, mb_shutter_t, p.motion_blur_grow, streak_t);
    mb_keep.assign(n, 1.0f);
  }
  for (int i = 1; i <= p.radius; i++) {
    const int k = centre + i * step;
    const auto it = window.find(k);
    if (it == window.end() || it->second == nullptr) {
      break;
    }
    const BevelStableFrame *fk = it->second;
    const BevelStableFrame *prev = window.at(k - step);
    if (i == 1) {
      bevel_stable_step_flow(prev->vector, step, fx, fy);
    }
    else {
      bevel_stable_step_flow(prev->vector, step, vx, vy);
      bevel_stable_chain_flow(vx, vy, w, h, fx, fy);
    }
    bevel_stable_warp_fast(fk->colour, fx, fy, dk);
    if (bevel_stable_structure_match(cur->colour, dk) < p.min_structure) {
      if (stats) {
        stats->cut_at.push_back(k);
      }
      break;
    }
    const float fd_k = window_has_frame_dof ? fk->dof_focus_distance : p.dof_focus_distance;
    const float cs_k = window_has_frame_dof ? fk->dof_coc_scale : p.dof_coc_scale;
    const bool focus_changed = (fd_t != fd_k || cs_t != cs_k);
    const bool use_dof = dof_enabled && !cur->depth.empty() && !fk->depth.empty();
    if (use_dof) {
      bevel_stable_warp_fast(fk->depth, fx, fy, zk);
      blur.resize(n);
      bevel_rows(h, [&](const int y) {
        for (int x = 0; x < w; x++) {
          const size_t j = size_t(y) * w + x;
          blur[j] = bevel_temporal_dof_blur(
              cur->depth.data[j], fd_t, cs_t, zk.data[j], fd_k, cs_k);
        }
      });
      bevel_stable_shade_weight_impl(cur->colour, dk, p.tau, &blur, wt);
      if (focus_changed) {
        bevel_rows(h, [&](const int y) {
          for (int x = 0; x < w; x++) {
            const size_t j = size_t(y) * w + x;
            wt[j] = wt[j] * bevel_temporal_dof_focus_weight(
                                cur->depth.data[j], fd_t, cs_t, zk.data[j], fd_k, cs_k);
          }
        });
      }
    }
    else {
      bevel_stable_shade_weight(cur->colour, dk, p.tau, wt);
    }
    bevel_in_bounds(fx, fy, w, h, p.margin, ib);
    for (size_t j = 0; j < n; j++) {
      wt[j] = wt[j] * ib[j];
    }
    if (use_mb) {
      const float mb_shutter_k = window_has_frame_mb ? fk->motion_shutter_time :
                                                       p.motion_shutter_time;
      bevel_temporal_motion_blur_map(fk->vector, mb_shutter_k, p.motion_blur_grow, streak_k);
      bevel_rows(h, [&](const int y) {
        for (int x = 0; x < w; x++) {
          const size_t j = size_t(y) * w + x;
          const float sk = sample_max_2x2(streak_k, w, h, float(x) + fx[j], float(y) + fy[j]);
          const float s_pair = std::max(streak_t[j], sk);
          const float w_mb = bevel_temporal_motion_blur_weight(
              s_pair, p.motion_blur_low, p.motion_blur_high);
          mb_keep[j] = std::min(mb_keep[j], w_mb);
          wt[j] = wt[j] * mb_keep[j];
        }
      });
    }
    if (p.z_tau > 0.0f && !cur->depth.empty() && !fk->depth.empty()) {
      if (use_dof) {
        bevel_stable_depth_weight_impl(
            cur->depth.data, zk.data, w, h, p.z_tau, p.z_grow, &blur, dw);
      }
      else {
        bevel_stable_warp_fast(fk->depth, fx, fy, zk);
        bevel_stable_depth_weight(cur->depth.data, zk.data, w, h, p.z_tau, p.z_grow, dw);
      }
      if (!have_seen) {
        seen = dw;
        have_seen = true;
      }
      else {
        for (size_t j = 0; j < n; j++) {
          seen[j] = std::min(seen[j], dw[j]);
        }
      }
      for (size_t j = 0; j < n; j++) {
        wt[j] = wt[j] * seen[j];
      }
    }
    bevel_rows(h, [&](const int y) {
      for (int x = 0; x < w; x++) {
        const size_t j = size_t(y) * w + x;
        for (int c = 0; c < 3; c++) {
          const float contrib = bevel_encode(dk.data[j * 3 + c], p.log_eps) * wt[j];
          total[j * 3 + c] += contrib;
        }
        weight[j] += wt[j];
      }
    });
  }
}

bool bevel_check_image(const BevelImage &img,
                       const int w,
                       const int h,
                       const int ch,
                       const bool optional,
                       const char *what,
                       const int frame,
                       string *error)
{
  if (optional && img.empty() && img.data.empty()) {
    return true;
  }
  if (img.width != w || img.height != h || img.channels != ch ||
      img.data.size() != size_t(w) * h * ch)
  {
    if (error) {
      *error = string("frame ") + std::to_string(frame) + ": " + what + " is " +
               std::to_string(img.width) + "x" + std::to_string(img.height) + "x" +
               std::to_string(img.channels) + ", expected " + std::to_string(w) + "x" +
               std::to_string(h) + "x" + std::to_string(ch);
    }
    return false;
  }
  return true;
}

}  // namespace

const float *bevel_stable_lut()
{
  struct Lut {
    float v[kLutBins * kLutTaps];
    Lut()
    {
      constexpr double pi = 3.14159265358979323846;
      auto sinc = [](const double x) { return x == 0.0 ? 1.0 : std::sin(pi * x) / (pi * x); };
      for (int b = 0; b < kLutBins; b++) {
        const double t = (b + 0.5) / kLutBins;
        double row[kLutTaps], sum = 0.0;
        for (int i = 0; i < kLutTaps; i++) {
          const double d = t - double(i - 2);
          row[i] = sinc(d) * sinc(d / 3.0);
          sum += row[i];
        }
        for (int i = 0; i < kLutTaps; i++) {
          v[b * kLutTaps + i] = float(row[i] / sum);
        }
      }
    }
  };
  static const Lut lut;
  return lut.v;
}

float bevel_half_round(const float x)
{
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = u & 0x80000000u;
  const uint32_t a = u & 0x7fffffffu;
  float r;
  if (a >= 0x7f800000u) {
    return x; /* Inf and NaN pass through. */
  }
  if (a >= 0x477ff000u) {
    /* 65520 and above round to infinity. */
    r = std::numeric_limits<float>::infinity();
  }
  else if (a < 0x38800000u) {
    /* Below 2^-14: half subnormals are multiples of 2^-24; nearbyint rounds ties to even. */
    float m;
    std::memcpy(&m, &a, sizeof(m));
    r = std::ldexp(std::nearbyint(std::ldexp(m, 24)), -24);
  }
  else {
    /* Normal: keep 10 mantissa bits, round to nearest even (a carry moves the exponent up). */
    const uint32_t rem = a & 0x1fffu;
    uint32_t t = a & ~0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (t & 0x2000u))) {
      t += 0x2000u;
    }
    std::memcpy(&r, &t, sizeof(r));
  }
  uint32_t ru;
  std::memcpy(&ru, &r, sizeof(ru));
  ru |= sign;
  std::memcpy(&r, &ru, sizeof(r));
  return r;
}

float bevel_temporal_dof_blur(const float z_a,
                              const float z_b,
                              const float focus_dist,
                              const float coc_scale)
{
  return bevel_temporal_dof_blur(z_a, focus_dist, coc_scale, z_b, focus_dist, coc_scale);
}

float bevel_temporal_dof_blur(const float z_a,
                              const float focus_dist_a,
                              const float coc_scale_a,
                              const float z_b,
                              const float focus_dist_b,
                              const float coc_scale_b)
{
  if (!dof_is_finite(focus_dist_a) || !dof_is_finite(coc_scale_a) || coc_scale_a <= 0.0f ||
      focus_dist_a <= 0.0f || !dof_is_finite(focus_dist_b) || !dof_is_finite(coc_scale_b) ||
      coc_scale_b <= 0.0f || focus_dist_b <= 0.0f)
  {
    return 0.0f;
  }
  float coc_a = 0.0f;
  float coc_b = 0.0f;
  if (!dof_coc_px(z_a, focus_dist_a, coc_scale_a, coc_a) ||
      !dof_coc_px(z_b, focus_dist_b, coc_scale_b, coc_b))
  {
    return 0.0f;
  }
  const float coc_min = std::min(coc_a, coc_b);
  if (coc_min <= 1.5f) {
    return 0.0f;
  }
  float blur = std::min(std::max((coc_min - 1.5f) / 10.0f, 0.0f), 1.0f);
  if (focus_dist_a != focus_dist_b || coc_scale_a != coc_scale_b) {
    const float dcoc = std::fabs(coc_a - coc_b);
    if (dcoc > 0.5f) {
      const float q = (dcoc - 0.5f) / 1.5f;
      blur *= std::exp(-(q * q));
    }
  }
  return blur;
}

float bevel_temporal_dof_focus_weight(const float z_a,
                                      const float focus_dist_a,
                                      const float coc_scale_a,
                                      const float z_b,
                                      const float focus_dist_b,
                                      const float coc_scale_b)
{
  if (focus_dist_a == focus_dist_b && coc_scale_a == coc_scale_b) {
    return 1.0f;
  }
  auto frame_coc = [](const float z, const float fd, const float cs, float &out) -> bool {
    if (!dof_is_finite(fd) || !dof_is_finite(cs) || fd <= 0.0f || cs <= 0.0f) {
      out = 0.0f;
      return dof_is_finite(z) && z > 0.0f;
    }
    return dof_coc_px(z, fd, cs, out);
  };
  float coc_a = 0.0f;
  float coc_b = 0.0f;
  if (!frame_coc(z_a, focus_dist_a, coc_scale_a, coc_a) ||
      !frame_coc(z_b, focus_dist_b, coc_scale_b, coc_b))
  {
    return 1.0f;
  }
  const float dcoc = std::fabs(coc_a - coc_b);
  if (dcoc <= 0.5f) {
    return 1.0f;
  }
  const float q = (dcoc - 0.5f) / 1.5f;
  return std::exp(-(q * q));
}

float bevel_temporal_motion_blur_weight(const float streak_px,
                                        const float streak_low,
                                        const float streak_high)
{
  if (!dof_is_finite(streak_px)) {
    return 0.0f;
  }
  if (streak_px <= streak_low) {
    return 1.0f;
  }
  if (streak_high <= streak_low || streak_px >= streak_high) {
    return 0.0f;
  }
  const float u = (streak_px - streak_low) / (streak_high - streak_low);
  return 1.0f - (u * u) * (3.0f - 2.0f * u);
}

void bevel_temporal_motion_blur_map(const BevelImage &vec,
                                    const float motion_shutter_time,
                                    const int grow_px,
                                    vector<float> &out_streak_px)
{
  const int w = vec.width, h = vec.height, ch = vec.channels;
  if (vec.empty() || ch < 4 || !dof_is_finite(motion_shutter_time) || motion_shutter_time <= 0.0f)
  {
    out_streak_px.assign(size_t(std::max(w, 0)) * std::max(h, 0), 0.0f);
    return;
  }
  const size_t n = size_t(w) * h;
  vector<float> raw(n);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float v0 = vec.data[i * ch + 0];
      const float v1 = vec.data[i * ch + 1];
      const float v2 = vec.data[i * ch + 2];
      const float v3 = vec.data[i * ch + 3];
      if (!dof_is_finite(v0) || !dof_is_finite(v1) || !dof_is_finite(v2) || !dof_is_finite(v3)) {
        raw[i] = std::numeric_limits<float>::max();
        continue;
      }
      const float lb = std::hypot(v0, v1);
      const float lf = std::hypot(v2, v3);
      const float streak = motion_shutter_time * std::max(lb, lf);
      raw[i] = dof_is_finite(streak) ? streak : std::numeric_limits<float>::max();
    }
  });
  if (grow_px <= 0) {
    out_streak_px = std::move(raw);
    return;
  }
  vector<float> tmp(n);
  bevel_rows(h, [&](const int y) {
    const float *src = raw.data() + size_t(y) * w;
    float *dst = tmp.data() + size_t(y) * w;
    for (int x = 0; x < w; x++) {
      const int x0 = std::max(x - grow_px, 0);
      const int x1 = std::min(x + grow_px, w - 1);
      float m = src[x0];
      for (int xx = x0 + 1; xx <= x1; xx++) {
        m = std::max(m, src[xx]);
      }
      dst[x] = m;
    }
  });
  out_streak_px.resize(n);
  bevel_rows(h, [&](const int y) {
    const int y0 = std::max(y - grow_px, 0);
    const int y1 = std::min(y + grow_px, h - 1);
    float *dst = out_streak_px.data() + size_t(y) * w;
    for (int x = 0; x < w; x++) {
      float m = tmp[size_t(y0) * w + x];
      for (int yy = y0 + 1; yy <= y1; yy++) {
        m = std::max(m, tmp[size_t(yy) * w + x]);
      }
      dst[x] = m;
    }
  });
}

void bevel_stable_warp_fast(const BevelImage &img,
                            const vector<float> &fx,
                            const vector<float> &fy,
                            BevelImage &out)
{
  const int w = img.width, h = img.height, ch = img.channels;
  BevelImage res;
  bevel_image_alloc(res, w, h, ch);
  if (img.empty()) {
    out = std::move(res);
    return;
  }
  const float *lut = bevel_stable_lut();
  const float x_hi = float(w - 4.001), y_hi = float(h - 4.001);

  vector<float> mid(res.data.size());
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const float sx = bevel_clip(float(x) + fx[size_t(y) * w + x], 3.0f, x_hi);
      const int x0 = int(sx);
      const float *wt = lut + int((sx - float(x0)) * float(kLutBins)) * kLutTaps;
      for (int c = 0; c < ch; c++) {
        float acc = 0.0f;
        for (int i = 0; i < kLutTaps; i++) {
          const int xi = bevel_clampi(x0 + i - 2, 0, w - 1);
          const float term = img.data[(size_t(y) * w + xi) * ch + c] * wt[i];
          acc += term;
        }
        mid[(size_t(y) * w + x) * ch + c] = acc;
      }
    }
  });
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const float sy = bevel_clip(float(y) + fy[size_t(y) * w + x], 3.0f, y_hi);
      const int y0 = int(sy);
      const float *wt = lut + int((sy - float(y0)) * float(kLutBins)) * kLutTaps;
      for (int c = 0; c < ch; c++) {
        float acc = 0.0f;
        for (int i = 0; i < kLutTaps; i++) {
          const int yi = bevel_clampi(y0 + i - 2, 0, h - 1);
          const float term = mid[(size_t(yi) * w + x) * ch + c] * wt[i];
          acc += term;
        }
        res.data[(size_t(y) * w + x) * ch + c] = std::max(acc, 0.0f);
      }
    }
  });
  out = std::move(res);
}

void bevel_stable_warp_bilinear(const BevelImage &img,
                                const vector<float> &fx,
                                const vector<float> &fy,
                                BevelImage &out)
{
  const int w = img.width, h = img.height, ch = img.channels;
  BevelImage res;
  bevel_image_alloc(res, w, h, ch);
  if (img.empty()) {
    out = std::move(res);
    return;
  }
  const float x_hi = float(w - 1.001), y_hi = float(h - 1.001);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float sx = bevel_clip(float(x) + fx[i], 0.0f, x_hi);
      const float sy = bevel_clip(float(y) + fy[i], 0.0f, y_hi);
      const int x0 = bevel_clampi(int(sx), 0, std::max(w - 2, 0));
      const int y0 = bevel_clampi(int(sy), 0, std::max(h - 2, 0));
      const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
      const double tx = double(sx) - double(x0), ty = double(sy) - double(y0);
      for (int c = 0; c < ch; c++) {
        const double p00 = img.data[(size_t(y0) * w + x0) * ch + c];
        const double p10 = img.data[(size_t(y0) * w + x1) * ch + c];
        const double p01 = img.data[(size_t(y1) * w + x0) * ch + c];
        const double p11 = img.data[(size_t(y1) * w + x1) * ch + c];
        const double top = p00 * (1.0 - tx) + p10 * tx;
        const double bottom = p01 * (1.0 - tx) + p11 * tx;
        res.data[i * ch + c] = float(top * (1.0 - ty) + bottom * ty);
      }
    }
  });
  out = std::move(res);
}

void bevel_stable_box_blur(const BevelImage &img, const int r, BevelImage &out)
{
  const int w = img.width, h = img.height, ch = img.channels;
  BevelImage res;
  bevel_image_alloc(res, w, h, ch);
  if (img.empty() || r < 0) {
    if (r < 0) {
      res = img;
    }
    out = std::move(res);
    return;
  }
  const int k = 2 * r + 1;
  const int pw = w + 2 * r + 1, ph = h + 2 * r + 1;
  const double kk = double(k) * double(k);
  vector<double> s(size_t(pw) * ph);
  for (int c = 0; c < ch; c++) {
    /* Edge-padded copy: r + 1 rows/columns before, r after. */
    bevel_rows(ph, [&](const int i) {
      const int sy = bevel_clampi(i - (r + 1), 0, h - 1);
      for (int j = 0; j < pw; j++) {
        const int sx = bevel_clampi(j - (r + 1), 0, w - 1);
        s[size_t(i) * pw + j] = double(img.data[(size_t(sy) * w + sx) * ch + c]);
      }
    });
    /* Running sum down the columns, then along the rows. */
    parallel_for(blocked_range<int>(0, pw), [&](const blocked_range<int> &cols) {
      for (int i = 1; i < ph; i++) {
        double *row = &s[size_t(i) * pw];
        const double *above = &s[size_t(i - 1) * pw];
        for (int j = cols.begin(); j < cols.end(); j++) {
          row[j] = above[j] + row[j];
        }
      }
    });
    bevel_rows(ph, [&](const int i) {
      double *row = &s[size_t(i) * pw];
      for (int j = 1; j < pw; j++) {
        row[j] = row[j - 1] + row[j];
      }
    });
    bevel_rows(h, [&](const int y) {
      const double *top = &s[size_t(y) * pw];
      const double *bottom = &s[size_t(y + k) * pw];
      for (int x = 0; x < w; x++) {
        const double sum = bottom[x + k] - top[x + k] - bottom[x] + top[x];
        res.data[(size_t(y) * w + x) * ch + c] = float(sum / kk);
      }
    });
  }
  out = std::move(res);
}

float bevel_stable_structure_match(const BevelImage &a, const BevelImage &b)
{
  if (a.width != b.width || a.height != b.height || a.width < 8 || a.height < 8 || a.empty() ||
      b.empty())
  {
    return 0.0f;
  }
  vector<float> fa, fb;
  bevel_coarse_detail(a, fa);
  bevel_coarse_detail(b, fb);
  double sab = 0.0, saa = 0.0, sbb = 0.0;
  for (size_t i = 0; i < fa.size(); i++) {
    sab += double(fa[i]) * double(fb[i]);
    saa += double(fa[i]) * double(fa[i]);
    sbb += double(fb[i]) * double(fb[i]);
  }
  return float(sab / (std::sqrt(saa * sbb) + 1e-12));
}

void bevel_stable_shade_weight(const BevelImage &d_t,
                               const BevelImage &d_k,
                               const float tau,
                               vector<float> &w)
{
  bevel_stable_shade_weight_impl(d_t, d_k, tau, nullptr, w);
}

void bevel_stable_depth_weight(const vector<float> &z_t,
                               const vector<float> &z_k,
                               const int w,
                               const int h,
                               const float z_tau,
                               const int grow,
                               vector<float> &out)
{
  bevel_stable_depth_weight_impl(z_t, z_k, w, h, z_tau, grow, nullptr, out);
}

void bevel_stable_share(const BevelImage &combined,
                        const BevelImage *gd,
                        const BevelImage *gi,
                        const BevelImage *gc,
                        const BevelImage *td,
                        const BevelImage *ti,
                        const BevelImage *tc,
                        BevelImage &share)
{
  const BevelImage *passes[6] = {gd, gi, gc, td, ti, tc};
  const int w = combined.width, h = combined.height;
  bool ok = !combined.empty() && combined.channels >= 3;
  for (const BevelImage *pass : passes) {
    ok = ok && pass != nullptr && pass->width == w && pass->height == h && pass->channels >= 3;
  }
  if (!ok) {
    share = BevelImage();
    return;
  }
  const size_t n = size_t(w) * h;
  vector<float> ratio(n);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      auto px = [i](const BevelImage *img, const int c) {
        return img->data[i * img->channels + c];
      };
      float moving = 0.0f, total = 0.0f;
      for (int c = 0; c < 3; c++) {
        const float glossy = (px(gd, c) + px(gi, c)) * px(gc, c);
        const float trans = (px(td, c) + px(ti, c)) * px(tc, c);
        moving += glossy + trans;
        total += std::max(combined.data[i * combined.channels + c], 1e-4f);
      }
      const float v = (moving / 3.0f) / (total / 3.0f);
      ratio[i] = std::min(std::max(v, 0.0f), 1.0f);
    }
  });
  bevel_stable_box_blur(bevel_image_wrap(ratio, w, h), 4, share);
}

void bevel_stable_step_flow(const BevelImage &vec,
                            const int step,
                            vector<float> &fx,
                            vector<float> &fy)
{
  const size_t n = size_t(vec.width) * vec.height;
  fx.resize(n);
  fy.resize(n);
  const int ch = vec.channels;
  for (size_t i = 0; i < n; i++) {
    if (step < 0) {
      fx[i] = vec.data[i * ch + 0];
      fy[i] = -vec.data[i * ch + 1];
    }
    else {
      fx[i] = -vec.data[i * ch + 2];
      fy[i] = vec.data[i * ch + 3];
    }
  }
}

void bevel_stable_chain_flow(const vector<float> &vx,
                             const vector<float> &vy,
                             const int w,
                             const int h,
                             vector<float> &fx,
                             vector<float> &fy)
{
  BevelImage hop;
  bevel_image_alloc(hop, w, h, 2);
  for (size_t i = 0; i < size_t(w) * h; i++) {
    hop.data[i * 2 + 0] = vx[i];
    hop.data[i * 2 + 1] = vy[i];
  }
  BevelImage s;
  bevel_stable_warp_bilinear(hop, fx, fy, s);
  for (size_t i = 0; i < size_t(w) * h; i++) {
    fx[i] = fx[i] + s.data[i * 2 + 0];
    fy[i] = fy[i] + s.data[i * 2 + 1];
  }
}

bool bevel_temporal_stable(const map<int, const BevelStableFrame *> &window,
                           const int centre,
                           const BevelStableParams &p,
                           BevelImage &out_rgb,
                           BevelStableStats *stats,
                           string *error)
{
  if (stats) {
    *stats = BevelStableStats();
  }
  const auto it = window.find(centre);
  if (it == window.end() || it->second == nullptr) {
    if (error) {
      *error = "centre frame " + std::to_string(centre) + " is not in the window";
    }
    return false;
  }
  if (p.radius < 0) {
    if (error) {
      *error = "negative radius";
    }
    return false;
  }
  const BevelStableFrame *cur = it->second;
  const int w = cur->colour.width, h = cur->colour.height;
  if (w < 8 || h < 8) {
    if (error) {
      *error = "frame " + std::to_string(centre) + " is smaller than 8 x 8";
    }
    return false;
  }
  for (const auto &entry : window) {
    const BevelStableFrame *f = entry.second;
    if (f == nullptr) {
      continue;
    }
    if (!bevel_check_image(f->colour, w, h, 3, false, "colour", entry.first, error) ||
        !bevel_check_image(f->vector, w, h, 4, false, "vector", entry.first, error) ||
        !bevel_check_image(f->share, w, h, 1, true, "share", entry.first, error) ||
        !bevel_check_image(f->depth, w, h, 1, true, "depth", entry.first, error))
    {
      return false;
    }
  }

  const size_t n = size_t(w) * h;
  vector<float> a_total, a_weight, b_total, b_weight;
  bevel_stable_side(window, centre, -1, p, a_total, a_weight, stats);
  bevel_stable_side(window, centre, +1, p, b_total, b_weight, stats);

  const bool have_share = !cur->share.empty();
  const float gloss_span = p.gloss_high - p.gloss_low;
  vector<float> keep(n, 1.0f);
  if (have_share) {
    bevel_rows(h, [&](const int y) {
      for (int x = 0; x < w; x++) {
        const size_t i = size_t(y) * w + x;
        const float g = (cur->share.data[i] - p.gloss_low) / gloss_span;
        keep[i] = 1.0f - std::min(std::max(g, 0.0f), 1.0f);
      }
    });
  }

  BevelImage res;
  bevel_image_alloc(res, w, h, 3);
  bevel_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float kp = keep[i];
      const float wsum = a_weight[i] + b_weight[i];
      const float wk = wsum * kp;
      const float den = 1.0f + wk;
      for (int c = 0; c < 3; c++) {
        const float e = bevel_encode(cur->colour.data[i * 3 + c], p.log_eps);
        const float ak = a_total[i * 3 + c] * kp;
        const float bk = b_total[i * 3 + c] * kp;
        const float num = (e + ak) + bk;
        res.data[i * 3 + c] = bevel_decode(num / den, p.log_eps);
      }
    }
  });

  if (stats) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
      sum += double((a_weight[i] + b_weight[i]) * keep[i]);
    }
    stats->mean_weight = float(sum / double(n));
  }
  out_rgb = std::move(res);
  return true;
}

CCL_NAMESPACE_END
