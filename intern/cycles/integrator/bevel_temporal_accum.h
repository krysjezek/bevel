/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-8 -- temporal ACCUMULATE core.
 *
 * The measured pre-denoise blend: each frame's noisy radiance is averaged with its
 * motion-compensated neighbours before the stock denoiser runs on the centre frame's own
 * Albedo/Normal. Pure host maths with no scene or device state. Images are top row first, row
 * major, interleaved float channels, like the STABLE core (`bevel_temporal_stable.h`).
 *
 * Per side, every pixel walks a chain of hops along the Vector pass (bilinear vector lookups).
 * A hop survives a forward-backward check, an in-bounds margin and a predicted-depth test (all
 * cumulative along the walk); a frame whose warped guide no longer matches the centre's structure
 * stops the side. The surviving hops are weighted by a guide agreement ramp and the reflective
 * share gate and the demodulated noisy radiance is gathered with nearest sampling. */

#pragma once

#include <cstdint>

#include "integrator/bevel_temporal_stable.h"

#include "util/map.h"
#include "util/string.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

/* One recorded frame: top row first, finalised, half-rounded like the record. */
struct BevelAccumFrame {
  int frame = 0;
  BevelImage noisy, guide, albedo; /* RGB: Noisy Image, denoised Combined, Denoising Albedo. */
  BevelImage vector;               /* 4 channels: Vector. */
  /* Z pass, Denoising Backward Motion .z (qualified: the member above hides the type). */
  ccl::vector<float> depth, back_z;
  /* 1 channel reflective share, or empty = none (keep 1). */
  BevelImage share;
  /* Per-frame thin-lens DoF parameters recorded for this frame (0 = unset / fallback to params). */
  float dof_focus_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  /* Per-frame shutter duration for shutter-blur confidence gating (0 = off / fallback to params). */
  float motion_shutter_time = 0.0f;
};

struct BevelAccumParams {
  int radius = 3;
  float tau = 0.2f;
  float log_eps = 0.01f;
  float z_tol = 0.02f;
  float flow_tol = 1.0f;
  int margin = 2;
  float albedo_min = 0.02f;
  float min_structure = 0.5f;
  float gloss_low = 0.25f, gloss_high = 0.6f;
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

/* Pixel-hop counts of one side's walk (hops stopped by a structure cut are not counted). */
struct BevelAccumSideCounts {
  int64_t hops = 0;            /* pixel-hops evaluated */
  int64_t rejected_flow = 0;   /* this hop failed the forward-backward check */
  int64_t rejected_bounds = 0; /* this hop landed outside the margin */
  int64_t rejected_depth = 0;  /* this hop failed the predicted-depth test */
  int64_t alive = 0;           /* still alive after this hop (all hops so far passed) */
  int64_t guide_partial = 0;   /* alive with a guide weight strictly between 0 and 1 */
  int64_t guide_zero = 0;      /* alive with a guide weight of 0 */
};

struct BevelAccumStats {
  /* Frames at which a side stopped because the warped guide's structure did not match. */
  vector<int> cut_at;
  /* Mean over pixels of the total weight, centre (1) included; STABLE's mean_weight counts
   * the neighbours only. */
  float mean_weight = 0.0f;
  /* Walk counts per side: [0] backward, [1] forward. */
  BevelAccumSideCounts side[2];
  /* Centre pixels accumulated undemodulated (dark albedo) / with the share gate below 1. */
  int64_t dark_pixels = 0;
  int64_t gated_pixels = 0;
};

/* window: frame number -> frame, already truncated at camera cuts and missing records. The
 * centre must exist. Writes the accumulated noisy RGB into out_noisy_rgb. Returns false and sets
 * error on mismatched or too small (< 8 px) inputs. Radius 0 returns the centre's noisy RGB. */
bool bevel_temporal_accumulate(const map<int, const BevelAccumFrame *> &window,
                               int centre,
                               const BevelAccumParams &p,
                               BevelImage &out_noisy_rgb,
                               BevelAccumStats *stats,
                               string *error);

/* Guide agreement ramp clamp(2 - d / tau, 0, 1); NaN -> 0. */
float bevel_accum_guide_weight(float d, float tau);

CCL_NAMESPACE_END
