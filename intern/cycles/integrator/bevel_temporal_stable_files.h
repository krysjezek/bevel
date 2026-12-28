/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-2 -- file-level driver for the temporal STABLE blend.
 *
 * Runs the temporal STABLE core over a sequence of multilayer EXRs: every frame is read once into
 * half-quantised denoised Combined RGB and Vector, half-quantised reflective share from the six
 * Glossy/Transmission light passes, and float Depth. Each output frame is the blend of its window,
 * written as a linear float RGB EXR with zip compression. OIIO reads and writes scanlines top row
 * first, which matches the core's convention, so nothing is flipped. */

#pragma once

#include "integrator/bevel_temporal_stable.h"

#include "util/map.h"
#include "util/string.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

/* Every pass of a Blender multilayer EXR (single part or multipart), grouped like lab.read_exr:
 * a channel `a.b.Pass.X` belongs to pass `Pass` (a name without a dot to `rgba`), channels keep
 * the file's order except Combined, which is ordered R, G, B, A. A pass found in a later part
 * replaces an earlier one. */
bool bevel_exr_read_passes(const string &path, map<string, BevelImage> &passes, string *error);

/* One recorded frame from a multilayer EXR. Combined (first 3
 * channels) and Vector (4 channels) are required. The share is left empty unless all six light
 * passes are present; depth is empty without a Depth pass. A one-channel `bevel_share` pass (as
 * `bevel_temporal_record_stable_exr` writes) is taken as the share itself, half-rounded. */
bool bevel_stable_frame_from_exr(const string &path,
                                 int frame,
                                 BevelStableFrame &out,
                                 string *error);

/* BEVEL: BV-B3-6 -- the decoded view of a temporal record (`bevel_temporal_record_read_stable`:
 * colour, vector, depth and share) as a float EXR that `bevel_stable_frame_from_exr` reads back
 * unchanged: passes Combined (R, G, B), Vector, Depth and bevel_share, top row first. Lets this
 * driver run on exactly the inputs a temporal replay blends. */
bool bevel_temporal_record_stable_exr(const string &record, const string &path, string *error);

/* Linear float RGB EXR, zip compression. */
bool bevel_exr_write_rgb(const string &path, const BevelImage &rgb, string *error);

/* A frame pattern holds exactly one integer conversion `%d` / `%<width>d` / `%0<width>d`
 * (`%%` is a literal percent sign). */
bool bevel_frame_pattern_valid(const string &pattern, string *error);
/* `pattern % frame` as Python formats it. The pattern must be valid. */
string bevel_frame_path(const string &pattern, int frame);

struct BevelStableFilesResult {
  /* Output frames written. */
  int frames = 0;
  /* Wall seconds of the whole run (reading, blending, writing) and per output frame. */
  double seconds = 0.0;
  double seconds_per_frame = 0.0;
  /* Per output frame: the frames at which a side stopped on a structure mismatch. */
  map<int, vector<int>> cuts;
  /* Input frames read, and how many of them had all six light passes. */
  int frames_read = 0;
  int frames_with_share = 0;
  /* Output frames skipped because their own EXR is missing. */
  vector<int> missing;
  /* Threads available to the blend (TaskScheduler::max_concurrency()). */
  int threads = 0;
};

/* Reads `pattern % f` for f in [first - radius, last + radius] (missing files skipped), blends
 * every frame of first..last whose EXR exists over its window:
 * lo = max(c <= t) else t - radius, hi = min(c - 1 > t) else t + radius over the camera `cuts`,
 * frames max(t - radius, lo)..min(t + radius, hi) -- and writes
 * `<out_dir>/<file name of pattern % t, extension .exr>`. Each input is read once (frames that
 * left every later window are released). Returns false with an error on an invalid pattern, an
 * unreadable input or a failed write. */
bool bevel_temporal_stable_files(const string &pattern,
                                 int first,
                                 int last,
                                 const string &out_dir,
                                 const BevelStableParams &params,
                                 const vector<int> &cuts,
                                 BevelStableFilesResult &result,
                                 string *error);

CCL_NAMESPACE_END
