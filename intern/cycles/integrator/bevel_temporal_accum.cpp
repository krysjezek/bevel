/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-8 -- temporal ACCUMULATE core.
 *
 * Bilinear lookups promote to double (the fractional offsets are float64), so the walk positions,
 * the forward-backward, bounds and depth tests and the guide difference run in double; the
 * gathered radiance, the weights and the final blend are float. Products are kept as separate
 * statements
 * so the compiler cannot fuse them with the following addition. Builds with reciprocal math
 * (GCC/clang `-freciprocal-math`) may turn the divisions into reciprocal multiplies, which moves
 * results by ulps against MSVC; the prototype equivalence bound absorbs that. */

#include "integrator/bevel_temporal_accum.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Rec.709 luma, float like the prototype's table. */
constexpr float kLuma[3] = {0.2126f, 0.7152f, 0.0722f};

template<typename F> void accum_rows(const int h, const F &f)
{
  parallel_for(blocked_range<int>(0, h), [&](const blocked_range<int> &r) {
    for (int y = r.begin(); y < r.end(); y++) {
      f(y);
    }
  });
}

/* NaN test on the bits: fast-math builds may fold `v != v` and std::isnan away. */
inline bool accum_is_nan(const double v)
{
  uint64_t u;
  std::memcpy(&u, &v, sizeof(u));
  return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
}

inline bool accum_is_finite(const double v)
{
  uint64_t u;
  std::memcpy(&u, &v, sizeof(u));
  return (u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

inline float accum_sample_max_2x2(const vector<float> &field,
                                  const int w,
                                  const int h,
                                  const double qx,
                                  const double qy)
{
  if (!accum_is_finite(qx) || !accum_is_finite(qy)) {
    return std::numeric_limits<float>::max();
  }
  const int x0 = std::min(std::max(int(std::floor(qx)), 0), w - 1);
  const int y0 = std::min(std::max(int(std::floor(qy)), 0), h - 1);
  const int x1 = std::min(x0 + 1, w - 1);
  const int y1 = std::min(y0 + 1, h - 1);
  const float m0 = std::max(field[size_t(y0) * w + x0], field[size_t(y0) * w + x1]);
  const float m1 = std::max(field[size_t(y1) * w + x0], field[size_t(y1) * w + x1]);
  return std::max(m0, m1);
}

/* np.clip; a NaN position lands on the low bound. */
inline double accum_clip(const double v, const double lo, const double hi)
{
  if (accum_is_nan(v)) {
    return lo;
  }
  const double a = (v > lo) ? v : lo;
  return (a < hi) ? a : hi;
}

/* Bilinear lookup at an absolute position, clamped to [0, size - 1] with x1 = min(x0 + 1,
 * size - 1), computed in double. Writes `ch` channels into out. */
inline void accum_bilinear(
    const float *data, const int w, const int h, const int ch, double px, double py, double *out)
{
  const double sx = accum_clip(px, 0.0, double(w) - 1.0);
  const double sy = accum_clip(py, 0.0, double(h) - 1.0);
  const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
  const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
  const double tx = sx - double(x0), ty = sy - double(y0);
  const double ux = 1.0 - tx, uy = 1.0 - ty;
  for (int c = 0; c < ch; c++) {
    const double p00 = data[(size_t(y0) * w + x0) * ch + c];
    const double p10 = data[(size_t(y0) * w + x1) * ch + c];
    const double p01 = data[(size_t(y1) * w + x0) * ch + c];
    const double p11 = data[(size_t(y1) * w + x1) * ch + c];
    const double a0 = p00 * ux, a1 = p10 * tx;
    const double b0 = p01 * ux, b1 = p11 * tx;
    const double top = a0 + a1, bottom = b0 + b1;
    const double t0 = top * uy, t1 = bottom * ty;
    out[c] = t0 + t1;
  }
}

/* Nearest pixel index of an absolute position: round half to even, clamped into the image. */
inline size_t accum_nearest(const double px, const double py, const int w, const int h)
{
  const double rx = std::nearbyint(px), ry = std::nearbyint(py);
  const int x = int(accum_clip(rx, 0.0, double(w) - 1.0));
  const int y = int(accum_clip(ry, 0.0, double(h) - 1.0));
  return size_t(y) * w + x;
}

double accum_guide_weight(const double d, const double tau)
{
  const double v = 2.0 - d / tau;
  if (accum_is_nan(v)) {
    return 0.0;
  }
  return std::min(std::max(v, 0.0), 1.0);
}

bool accum_check_image(const BevelImage &img,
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

bool accum_check_plane(
    const vector<float> &v, const size_t n, const char *what, const int frame, string *error)
{
  if (v.size() != n) {
    if (error) {
      *error = string("frame ") + std::to_string(frame) + ": " + what + " has " +
               std::to_string(v.size()) + " values, expected " + std::to_string(n);
    }
    return false;
  }
  return true;
}

/* One side of the window: per pixel a chained hop walk away from the centre. Adds the weighted
 * demodulated ("d") and raw neighbour radiance into side_d / side_raw and the weights into
 * side_w. */
void accum_side(const map<int, const BevelAccumFrame *> &window,
                const int centre,
                const int step,
                const BevelAccumParams &p,
                const vector<float> &log_guide_t,
                const vector<float> &keep,
                vector<float> &side_d,
                vector<float> &side_raw,
                vector<float> &side_w,
                BevelAccumStats *stats)
{
  const BevelAccumFrame *ft = window.at(centre);
  const int w = ft->noisy.width, h = ft->noisy.height;
  const size_t n = size_t(w) * h;
  side_d.assign(n * 3, 0.0f);
  side_raw.assign(n * 3, 0.0f);
  side_w.assign(n, 0.0f);

  vector<double> px(n), py(n), nx(n), ny(n);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      px[size_t(y) * w + x] = double(x);
      py[size_t(y) * w + x] = double(y);
    }
  }
  vector<uint8_t> alive(n, 1), fails(n), guide_class(n);
  BevelImage gk;
  gk.width = w;
  gk.height = h;
  gk.channels = 3;
  gk.data.resize(n * 3);
  BevelImage ldiff;
  ldiff.width = w;
  ldiff.height = h;
  ldiff.channels = 1;
  ldiff.data.resize(n);
  BevelImage dimg;

  const double flow_tol = p.flow_tol, z_tol = p.z_tol, log_eps = p.log_eps;
  const double lo = double(p.margin);
  const double x_hi = double(w - 1 - p.margin), y_hi = double(h - 1 - p.margin);
  bool window_has_frame_dof = false;
  for (const auto &entry : window) {
    const BevelAccumFrame *f = entry.second;
    if (f != nullptr && f->dof_focus_distance > 0.0f && f->dof_coc_scale > 0.0f) {
      window_has_frame_dof = true;
      break;
    }
  }
  const bool use_dof = window_has_frame_dof ||
                       (p.dof_coc_scale > 0.0f && p.dof_focus_distance > 0.0f);
  const float fd_t = window_has_frame_dof ? ft->dof_focus_distance : p.dof_focus_distance;
  const float cs_t = window_has_frame_dof ? ft->dof_coc_scale : p.dof_coc_scale;
  vector<float> blur_px;
  vector<float> focus_w_px;
  if (use_dof) {
    blur_px.resize(n);
    focus_w_px.resize(n, 1.0f);
  }
  bool window_has_frame_mb = false;
  for (const auto &entry : window) {
    const BevelAccumFrame *f = entry.second;
    if (f != nullptr && f->motion_shutter_time > 0.0f) {
      window_has_frame_mb = true;
      break;
    }
  }
  const bool use_mb = window_has_frame_mb || (p.motion_shutter_time > 0.0f);
  const float mb_shutter_t = window_has_frame_mb ? ft->motion_shutter_time :
                                                   p.motion_shutter_time;
  vector<float> streak_t, streak_k, mb_keep;
  if (use_mb) {
    bevel_temporal_motion_blur_map(ft->vector, mb_shutter_t, p.motion_blur_grow, streak_t);
    mb_keep.assign(n, 1.0f);
  }

  int c = centre;
  for (int r = 1; r <= p.radius; r++) {
    const int k = c + step;
    const auto it = window.find(k);
    if (it == window.end() || it->second == nullptr) {
      break;
    }
    const BevelAccumFrame *fc = window.at(c);
    const BevelAccumFrame *fk = it->second;
    const float fd_c = window_has_frame_dof ? fc->dof_focus_distance : p.dof_focus_distance;
    const float cs_c = window_has_frame_dof ? fc->dof_coc_scale : p.dof_coc_scale;
    const float fd_k = window_has_frame_dof ? fk->dof_focus_distance : p.dof_focus_distance;
    const float cs_k = window_has_frame_dof ? fk->dof_coc_scale : p.dof_coc_scale;
    const bool focus_changed = (fd_t != fd_k || cs_t != cs_k);
    if (use_mb) {
      const float mb_shutter_k = window_has_frame_mb ? fk->motion_shutter_time :
                                                       p.motion_shutter_time;
      bevel_temporal_motion_blur_map(fk->vector, mb_shutter_k, p.motion_blur_grow, streak_k);
    }

    /* Hop: vectors, forward-backward, bounds and predicted depth; warped guide. */
    accum_rows(h, [&](const int y) {
      for (int x = 0; x < w; x++) {
        const size_t i = size_t(y) * w + x;
        const double ox = px[i], oy = py[i];
        double v[4], vk[4];
        accum_bilinear(fc->vector.data.data(), w, h, 4, ox, oy, v);
        const double dx = (step < 0) ? v[0] : -v[2];
        const double dy = (step < 0) ? -v[1] : v[3];
        const double qx = ox + dx, qy = oy + dy;
        accum_bilinear(fk->vector.data.data(), w, h, 4, qx, qy, vk);
        const double bx = (step < 0) ? -vk[2] : vk[0];
        const double by = (step < 0) ? vk[3] : -vk[1];
        const double ex = (qx + bx) - ox, ey = (qy + by) - oy;
        /* NaN fails every test, also under fast-math (bit-level NaN check first). */
        const double fe = std::hypot(ex, ey);
        const bool inb = !accum_is_nan(qx) && !accum_is_nan(qy) && (qx >= lo) && (qx <= x_hi) &&
                         (qy >= lo) && (qy <= y_hi);
        double zc, zk, bz;
        accum_bilinear(fc->depth.data(), w, h, 1, ox, oy, &zc);
        accum_bilinear(fk->depth.data(), w, h, 1, qx, qy, &zk);
        double zp;
        if (step < 0) {
          accum_bilinear(fc->back_z.data(), w, h, 1, ox, oy, &bz);
          zp = zc + bz;
        }
        else {
          accum_bilinear(fk->back_z.data(), w, h, 1, qx, qy, &bz);
          zp = zc - bz;
        }
        const double rel = std::fabs(zk - zp) / std::max(zp, 1e-3);
        double flow_tol_px = flow_tol;
        double z_tol_px = z_tol;
        if (use_dof) {
          const float hop_blur = bevel_temporal_dof_blur(
              float(zc), fd_c, cs_c, float(zk), fd_k, cs_k);
          blur_px[i] = focus_changed ?
                           bevel_temporal_dof_blur(
                               ft->depth[i], fd_t, cs_t, float(zk), fd_k, cs_k) :
                           hop_blur;
          if (focus_changed) {
            focus_w_px[i] = bevel_temporal_dof_focus_weight(
                ft->depth[i], fd_t, cs_t, float(zk), fd_k, cs_k);
          }
          if (hop_blur > 0.0f) {
            flow_tol_px = flow_tol * (1.0 + 2.5 * double(hop_blur));
            z_tol_px = z_tol * (1.0 + 3.0 * double(hop_blur));
          }
        }
        const bool fb = !accum_is_nan(fe) && fe <= flow_tol_px;
        const bool dep = !accum_is_nan(zp) && !accum_is_nan(rel) && rel <= z_tol_px;
        alive[i] = uint8_t(alive[i] && fb && inb && dep);
        fails[i] = uint8_t((fb ? 0 : 1) | (inb ? 0 : 2) | (dep ? 0 : 4));

        double g[3];
        accum_bilinear(fk->guide.data.data(), w, h, 3, qx, qy, g);
        double diff = 0.0;
        for (int ci = 0; ci < 3; ci++) {
          gk.data[i * 3 + ci] = float(g[ci]);
          const double lg = std::log(std::max(g[ci], 0.0) + log_eps);
          const double term = std::fabs(double(log_guide_t[i * 3 + ci]) - lg) * double(kLuma[ci]);
          diff += term;
        }
        ldiff.data[i] = float(diff);
        if (use_mb) {
          const float sk = accum_sample_max_2x2(streak_k, w, h, qx, qy);
          const float s_pair = std::max(streak_t[i], sk);
          const float w_mb = bevel_temporal_motion_blur_weight(
              s_pair, p.motion_blur_low, p.motion_blur_high);
          mb_keep[i] = std::min(mb_keep[i], w_mb);
        }
        nx[i] = qx;
        ny[i] = qy;
      }
    });

    if (bevel_stable_structure_match(ft->guide, gk) < p.min_structure) {
      if (stats) {
        stats->cut_at.push_back(k);
      }
      break;
    }

    /* Weights and the nearest gather of frame k's radiance. */
    bevel_stable_box_blur(ldiff, 1, dimg);
    const float *nk = fk->noisy.data.data();
    const float *ak = fk->albedo.data.data();
    accum_rows(h, [&](const int y) {
      for (int x = 0; x < w; x++) {
        const size_t i = size_t(y) * w + x;
        const double tau_px = (use_dof && blur_px[i] > 0.0f) ?
                                  double(p.tau) * (1.0 + 2.0 * double(blur_px[i])) :
                                  double(p.tau);
        const double wg = accum_guide_weight(double(dimg.data[i]), tau_px);
        const double wf = (use_dof && focus_changed) ? double(focus_w_px[i]) : 1.0;
        const double wm = use_mb ? double(mb_keep[i]) : 1.0;
        const double wa = alive[i] ? (wg * wf * wm) : 0.0;
        guide_class[i] = uint8_t(wg <= 0.0 ? 2 : (wg < 1.0 ? 1 : 0));
        const double wkd = wa * double(keep[i]);
        const float wt = float(wkd);
        const size_t j = accum_nearest(nx[i], ny[i], w, h);
        for (int ci = 0; ci < 3; ci++) {
          const float raw = nk[j * 3 + ci];
          const float d = raw / std::max(ak[j * 3 + ci], p.albedo_min);
          const float td = d * wt;
          const float tr = raw * wt;
          side_d[i * 3 + ci] += td;
          side_raw[i * 3 + ci] += tr;
        }
        side_w[i] += wt;
        px[i] = nx[i];
        py[i] = ny[i];
      }
    });
    if (stats) {
      BevelAccumSideCounts &sc = stats->side[step < 0 ? 0 : 1];
      for (size_t i = 0; i < n; i++) {
        sc.hops++;
        sc.rejected_flow += fails[i] & 1;
        sc.rejected_bounds += (fails[i] >> 1) & 1;
        sc.rejected_depth += (fails[i] >> 2) & 1;
        if (alive[i]) {
          sc.alive++;
          sc.guide_partial += guide_class[i] == 1;
          sc.guide_zero += guide_class[i] == 2;
        }
      }
    }
    c = k;
  }
}

}  // namespace

float bevel_accum_guide_weight(const float d, const float tau)
{
  return float(accum_guide_weight(double(d), double(tau)));
}

bool bevel_temporal_accumulate(const map<int, const BevelAccumFrame *> &window,
                               const int centre,
                               const BevelAccumParams &p,
                               BevelImage &out_noisy_rgb,
                               BevelAccumStats *stats,
                               string *error)
{
  if (stats) {
    *stats = BevelAccumStats();
  }
  const auto it = window.find(centre);
  if (it == window.end() || it->second == nullptr) {
    if (error) {
      *error = "centre frame " + std::to_string(centre) + " is not in the window";
    }
    return false;
  }
  if (p.radius < 0 || !(p.tau > 0.0f)) {
    if (error) {
      *error = "need radius >= 0 and tau > 0";
    }
    return false;
  }
  const BevelAccumFrame *ft = it->second;
  const int w = ft->noisy.width, h = ft->noisy.height;
  if (w < 8 || h < 8) {
    if (error) {
      *error = "frame " + std::to_string(centre) + " is smaller than 8 x 8";
    }
    return false;
  }
  const size_t n = size_t(w) * h;
  for (const auto &entry : window) {
    const BevelAccumFrame *f = entry.second;
    if (f == nullptr) {
      continue;
    }
    if (!accum_check_image(f->noisy, w, h, 3, false, "noisy", entry.first, error) ||
        !accum_check_image(f->guide, w, h, 3, false, "guide", entry.first, error) ||
        !accum_check_image(f->albedo, w, h, 3, false, "albedo", entry.first, error) ||
        !accum_check_image(f->vector, w, h, 4, false, "vector", entry.first, error) ||
        !accum_check_image(f->share, w, h, 1, true, "share", entry.first, error) ||
        !accum_check_plane(f->depth, n, "depth", entry.first, error) ||
        !accum_check_plane(f->back_z, n, "back_z", entry.first, error))
    {
      return false;
    }
  }

  if (p.radius == 0) {
    out_noisy_rgb = ft->noisy;
    if (stats) {
      stats->mean_weight = 1.0f;
    }
    return true;
  }

  /* Centre log guide (float, like the prototype) and the reflective-share gate. */
  vector<float> log_guide_t(n * 3);
  vector<float> keep(n, 1.0f);
  const bool have_share = !ft->share.empty();
  /* The span of the decimal settings, rounded to 6 decimals first: 0.6f - 0.25f is 0.35000002
   * but the prototype divides by float32(0.35). */
  const float gloss_span = float(std::round((double(p.gloss_high) - double(p.gloss_low)) * 1e6) /
                                 1e6);
  accum_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < 3; c++) {
        log_guide_t[i * 3 + c] = std::log(std::max(ft->guide.data[i * 3 + c], 0.0f) + p.log_eps);
      }
      if (have_share) {
        const float g = (ft->share.data[i] - p.gloss_low) / gloss_span;
        keep[i] = 1.0f - std::min(std::max(g, 0.0f), 1.0f);
      }
    }
  });

  vector<float> l_d, l_raw, l_w, r_d, r_raw, r_w;
  accum_side(window, centre, -1, p, log_guide_t, keep, l_d, l_raw, l_w, stats);
  accum_side(window, centre, +1, p, log_guide_t, keep, r_d, r_raw, r_w, stats);

  BevelImage res;
  res.width = w;
  res.height = h;
  res.channels = 3;
  res.data.assign(n * 3, 0.0f);
  vector<float> wtot(n);
  vector<uint8_t> dark_px(n);
  const float *nt = ft->noisy.data.data();
  const float *at = ft->albedo.data.data();
  accum_rows(h, [&](const int y) {
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float den = 1.0f + (l_w[i] + r_w[i]);
      wtot[i] = den;
      const float l0 = at[i * 3 + 0] * kLuma[0];
      const float l1 = at[i * 3 + 1] * kLuma[1];
      const float l2 = at[i * 3 + 2] * kLuma[2];
      const bool dark = ((l0 + l1) + l2) < p.albedo_min;
      dark_px[i] = uint8_t(dark);
      for (int c = 0; c < 3; c++) {
        const size_t j = i * 3 + c;
        if (dark) {
          res.data[j] = (nt[j] + (l_raw[j] + r_raw[j])) / den;
        }
        else {
          const float alb = std::max(at[j], p.albedo_min);
          const float d = nt[j] / alb;
          const float acc = (d + (l_d[j] + r_d[j])) / den;
          res.data[j] = acc * alb;
        }
      }
    }
  });

  if (stats) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
      sum += double(wtot[i]);
    }
    stats->mean_weight = float(sum / double(n));
    for (size_t i = 0; i < n; i++) {
      stats->dark_pixels += dark_px[i];
      stats->gated_pixels += (keep[i] < 1.0f) ? 1 : 0;
    }
  }
  out_noisy_rgb = std::move(res);
  return true;
}

CCL_NAMESPACE_END
