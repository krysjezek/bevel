/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-1 -- temporal STABLE core.
 *
 * Averages a denoised frame with its motion-compensated neighbours in log space. Pure host
 * maths with no scene or device state, so it can be unit tested. Every image is top row first,
 * row major, interleaved float channels: `data[(y * width + x) * channels + c]`. The warp clamps
 * and weight-table binning are not symmetric under a vertical flip, so callers holding Cycles'
 * bottom-row-first buffers flip them on load and back on store.
 *
 * Image operations run `parallel_for` over rows inside the caller's TBB arena; every result is
 * independent of how rows are partitioned, so the output does not depend on the thread count. */

#pragma once

#include "util/map.h"
#include "util/string.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

struct BevelImage {
  int width = 0, height = 0, channels = 0;
  vector<float> data;

  bool empty() const
  {
    return width <= 0 || height <= 0 || channels <= 0;
  }
};

/* One recorded frame. */
struct BevelStableFrame {
  int frame = 0;
  BevelImage colour; /* RGB, half-quantised denoised Combined. */
  BevelImage vector; /* 4 channels, half-quantised Vector pass. */
  BevelImage share;  /* 1 channel half-quantised reflective share, or empty = none. */
  BevelImage depth;  /* 1 channel float Z, or empty = none. */
  /* Per-frame thin-lens DoF parameters recorded for this frame (0 = unset / fallback to params). */
  float dof_focus_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  /* Per-frame shutter duration for shutter-blur confidence gating (0 = off / fallback to params). */
  float motion_shutter_time = 0.0f;
};

struct BevelStableParams {
  int radius = 3;
  float tau = 0.05f;
  float log_eps = 0.01f;
  float z_tau = 0.1f;
  int z_grow = 2;
  float min_structure = 0.5f;
  float gloss_low = 0.25f, gloss_high = 0.6f;
  int margin = 2;
  /* Thin-lens Depth of Field CoC parameters (Potmesil & Chakravarty 1981); 0 disables DoF
   * relaxation for bit-identity on non-DoF scenes. */
  float dof_focus_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  /* Shutter-blur confidence gating: 0 disables gating for exact 0-diff on non-motion-blur scenes. */
  float motion_shutter_time = 0.0f;
  float motion_blur_low = 1.0f;
  float motion_blur_high = 6.0f;
  int motion_blur_grow = 2;
};

struct BevelStableStats {
  /* Frames at which a side stopped because the warped neighbour's structure did not match. */
  vector<int> cut_at;
  /* Mean over pixels of the neighbours' total weight after the reflective-share gate. */
  float mean_weight = 0.0f;
};

/* window: frame number -> frame, already truncated at camera cuts and missing records. The
 * centre must exist. Writes the RGB result into out_rgb. Returns false and sets error on
 * mismatched or too small (< 8 px) inputs. */
bool bevel_temporal_stable(const map<int, const BevelStableFrame *> &window,
                           int centre,
                           const BevelStableParams &p,
                           BevelImage &out_rgb,
                           BevelStableStats *stats,
                           string *error);

/* Building blocks, exposed for tests. */

/* Lanczos-3 resampling at (x + fx, y + fy) as a horizontal then a vertical 6-tap pass through
 * the weight table, clamped to [3, size - 4.001], output clamped at zero. */
void bevel_stable_warp_fast(const BevelImage &img,
                            const vector<float> &fx,
                            const vector<float> &fy,
                            BevelImage &out);
/* Bilinear resampling at (x + fx, y + fy), clamped to [0, size - 1.001], computed in double. */
void bevel_stable_warp_bilinear(const BevelImage &img,
                                const vector<float> &fx,
                                const vector<float> &fy,
                                BevelImage &out);
/* (2r + 1)^2 box mean with edge padding, through double precision prefix sums. */
void bevel_stable_box_blur(const BevelImage &img, int r, BevelImage &out);
/* Normalised correlation of coarse (8 x 8 block) log structure; 0 for structureless images. */
float bevel_stable_structure_match(const BevelImage &a, const BevelImage &b);
/* exp(-(d / tau)^2) with d the box-r2 blurred channel mean of |log1p(d_k) - log1p(d_t)|. */
void bevel_stable_shade_weight(const BevelImage &d_t,
                               const BevelImage &d_k,
                               float tau,
                               vector<float> &w);
/* Depth agreement exp(-(rel / z_tau)^2), with the rejection grown by `grow` pixels. */
void bevel_stable_depth_weight(const vector<float> &z_t,
                               const vector<float> &z_k,
                               int w,
                               int h,
                               float z_tau,
                               int grow,
                               vector<float> &out);
/* Share of each pixel's light that is reflected or refracted, box-r4 blurred, 1 channel. Leaves
 * share empty when any pass is missing. Not half-quantised (the recorder does that). */
void bevel_stable_share(const BevelImage &combined,
                        const BevelImage *gd,
                        const BevelImage *gi,
                        const BevelImage *gc,
                        const BevelImage *td,
                        const BevelImage *ti,
                        const BevelImage *tc,
                        BevelImage &share);
/* Flow of one hop from a frame's Vector pass: step < 0 is (v0, -v1), step > 0 is (-v2, v3). */
void bevel_stable_step_flow(const BevelImage &vec, int step, vector<float> &fx, vector<float> &fy);
/* Chains one more hop (vx, vy) onto (fx, fy): f += bilinear(v) sampled at (x + fx, y + fy). */
void bevel_stable_chain_flow(const vector<float> &vx,
                             const vector<float> &vy,
                             int w,
                             int h,
                             vector<float> &fx,
                             vector<float> &fy);
/* 256 x 6 Lanczos-3 weight table: taps -2..3, bin centre (i + 0.5) / 256, rows normalised. */
const float *bevel_stable_lut();
/* float -> IEEE half (round to nearest even) -> float. */
float bevel_half_round(float x);
/* Classic 1981 thin-lens CoC blur factor in [0, 1] for a pixel pair (z_a, z_b). Returns 0 when
 * DoF is off, either depth is invalid, or either pixel is in focus (coc_min <= 1.5 px), guarding
 * sharp foreground edges against bleeding into blurred background bokeh. */
float bevel_temporal_dof_blur(float z_a, float z_b, float focus_dist, float coc_scale);
/* Per-frame overload: evaluates each pixel against its own frame's focus plane and attenuates
 * tolerance relaxation when the CoC changes during a focus pull. */
float bevel_temporal_dof_blur(float z_a,
                              float focus_dist_a,
                              float coc_scale_a,
                              float z_b,
                              float focus_dist_b,
                              float coc_scale_b);
/* Focus-pull CoC agreement weight in [0, 1]: returns exact 1.0 when focus parameters match, and
 * smoothly rejects neighbours whose CoC differs noticeably from the centre frame during a focus
 * pull so newly focused subjects never ghost or blur from out-of-focus neighbours. */
float bevel_temporal_dof_focus_weight(float z_a,
                                      float focus_dist_a,
                                      float coc_scale_a,
                                      float z_b,
                                      float focus_dist_b,
                                      float coc_scale_b);
/* Smooth C1 Hermite shutter-blur confidence weight in [0, 1]. Returns 1.0 when streak_px <=
 * streak_low, 0.0 when streak_px >= streak_high (or non-finite), and smoothstep in between. */
float bevel_temporal_motion_blur_weight(float streak_px,
                                        float streak_low = 1.0f,
                                        float streak_high = 6.0f);
/* Per-pixel shutter streak length L_0 = motion_shutter_time * max(||v_b||_2, ||v_f||_2),
 * max-dilated over a separable (2 * grow_px + 1)^2 window into out_streak_px. */
void bevel_temporal_motion_blur_map(const BevelImage &vec,
                                    float motion_shutter_time,
                                    int grow_px,
                                    vector<float> &out_streak_px);

CCL_NAMESPACE_END
