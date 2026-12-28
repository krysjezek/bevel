/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-4 -- temporal records, manifest and the camera-aware window.
 *
 * The bake writes one record per (frame, layer, view): the frame's final render buffers after its
 * own denoise, in the stock full-buffer file layout that `TileManager` writes and
 * `TileManager::read_full_buffer_from_disk` reads (channel order, buffer, pass and denoise
 * metadata), with half-float channels. Both Combined slots (NOISY and DENOISED) are kept, so one
 * record serves every blend mode.
 *
 * File layout: a two-part OpenEXR, zip compressed.
 *  - Part 0 ("cycles"): the stock full-buffer image plus `bevel.temporal.*` attributes holding
 *    `BevelTemporalRecordInfo`. Stock reads only this part, so it sees exactly the stock layout.
 *  - Part 1 ("bevel"): HALF channels the stock layout has no place for, each present only when
 *    the bake computed it: `bevel_share`, the reflective share (gloss gate input), and
 *    (BV-B3-9) `bevel_back_z`, the finalised Denoising Backward Motion .z (ACCUMULATE's depth
 *    prediction). It is a separate part because the stock reader reads all channels of part 0
 *    straight into the render buffer.
 *
 * Pixels are stored as Cycles holds them: bottom row first, accumulated (not divided by the
 * sample count). Readers that need the top-row-first, finalised STABLE view use
 * `bevel_temporal_record_read_stable`. */

#pragma once

#include "integrator/bevel_temporal_accum.h"
#include "integrator/bevel_temporal_stable.h"

#include "util/list.h"
#include "util/map.h"
#include "util/set.h"
#include "util/string.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#include "device/denoise.h"

CCL_NAMESPACE_BEGIN

class RenderBuffers;

struct BevelTemporalRecordInfo {
  int frame = 0;
  string layer, view, camera;
  string settings_hash;
  /* The frame rendered to the end (not cancelled, no error). */
  bool complete = false;
  int samples = 0;
  /* Per-frame thin-lens DoF parameters of the active camera (0 when DoF is off). */
  float dof_focus_distance = 0.0f;
  float dof_coc_scale = 0.0f;
  /* Per-frame shutter duration for motion blur (0 when motion blur is off). */
  float motion_shutter_time = 0.0f;
  /* BV-B3-7: render-result metadata of the frame's view layer that the replay must restore
   * (cryptomatte name, hash, conversion and manifest), as (key, value) pairs. Stored as string
   * attributes `bevel.temporal.metadata.<key>` of part 0. */
  vector<std::pair<string, string>> metadata;
};

/* Stock full-buffer layout and metadata (session/tile.cpp) + part 1; HALF except FLOAT list
 * (Depth, Denoising Depth, Position, IndexOB, IndexMA, Crypto*, sample count); a HALF channel whose
 * frame max exceeds 60000 is written FLOAT for that frame. zip; temp file + rename.
 *
 * `share` and `back_z` are width * height values in buffer order (bottom row first), or empty for
 * none; they are stored half-rounded. A stale temporary file of the same record (older than ten
 * minutes) is removed after a successful write. */
bool bevel_temporal_record_write(const string &path,
                                 const RenderBuffers &buffers,
                                 const DenoiseParams &dp,
                                 const vector<float> &share,
                                 const BevelTemporalRecordInfo &info,
                                 string *error,
                                 const vector<float> &back_z = {});
/* Reads only the header. */
bool bevel_temporal_record_read_info(const string &path,
                                     BevelTemporalRecordInfo &info,
                                     string *error);
/* Finalised (per-sample) pixels via stock PassAccessorCPU, flipped to top-row-first and
 * half-rounded: colour = RGB of the denoised pass the output reads as Combined (the Shadow Catcher
 * Matte when the scene has a shadow catcher, with the approximate shadow and background exactly
 * as the output applies them; else Combined) (half), vector = Vector (half), depth = Depth
 * (float, empty without a Depth pass), share = bevel_share (half, empty without one).
 *
 * Precision: the record stores the accumulated value (N x per-sample) as half, so colour and vector
 * are half(half(N * v) / N), which can differ from half(v) by up to 1 half ulp when N is
 * not a power of two. Accepted: storing these passes in full precision would break the 60 B/px
 * record budget. Depth is stored FLOAT and is exact. */
bool bevel_temporal_record_read_stable(const string &path, BevelStableFrame &frame, string *error);
/* BEVEL: BV-B3-9 -- ACCUMULATE's view of a record, finalised and flipped like
 * `bevel_temporal_record_read_stable` (half-rounded except depth): guide = that function's colour
 * (the denoised pass the output reads as Combined, as the output shows it); noisy = the NOISY slot
 * of the same pass read plainly (no approximate shadow catcher), the slot the replay writes the
 * accumulation back into; albedo = Denoising Albedo; vector = Vector; depth = Depth (float);
 * back_z = `bevel_back_z`; share = `bevel_share` (empty without one). Fails when a pass or
 * `bevel_back_z` is missing (a record baked before BV-B3-9). */
bool bevel_temporal_record_read_accum(const string &path, BevelAccumFrame &frame, string *error);
/* BEVEL: BV-B3-10 -- what `bevel_temporal_record_read_stable` builds from a record, built from
 * render buffers of a record (as the stock reader reads them, possibly changed since: BOTH's
 * accumulated and denoised view of a record), with the record's `info` (frame, samples) and its
 * `bevel_share` plane (buffer order, as stored; empty for none). `path` names the record in
 * errors. `bevel_temporal_record_read_stable` is this function on the record as read, so the two
 * cannot drift. */
bool bevel_temporal_stable_frame_from_buffers(const RenderBuffers &buffers,
                                              const BevelTemporalRecordInfo &info,
                                              const vector<float> &share,
                                              const string &path,
                                              BevelStableFrame &frame,
                                              string *error);
/* BEVEL: BV-B3-10 -- the record's `bevel_share` plane (part 1), buffer order; empty when the
 * record has none. */
bool bevel_temporal_record_read_share(const string &path, vector<float> &share, string *error);
/* A record is unusable (a cut) when incomplete, without samples, empty, or when its colour holds a
 * NaN / infinity or is all black. Sets `reason` when false. */
bool bevel_temporal_record_validate(const BevelStableFrame &f,
                                    const BevelTemporalRecordInfo &info,
                                    string *reason);
/* BEVEL: BV-B3-9 -- the same test on the guide (the colour) and vector, and the noisy image
 * must be finite too. */
bool bevel_temporal_record_validate(const BevelAccumFrame &f,
                                    const BevelTemporalRecordInfo &info,
                                    string *reason);
/* `<cache_dir>/<layer>.<view>.<frame, 6 digits>.exr`; layer and view are encoded so any name maps
 * to a distinct, portable file name. */
string bevel_temporal_record_path(const string &cache_dir,
                                  const string &layer,
                                  const string &view,
                                  int frame);
/* Uncompressed bytes per pixel of a record file, summed over its channels in their stored formats
 * (both parts). 0 when the file cannot be read. */
size_t bevel_temporal_record_pixel_bytes(const string &path);

/* BEVEL: BV-B5-7: the number of threads record and full-buffer decodes on the calling thread use
 * (0: OIIO's default). The temporal overlap worker caps its decodes with it. */
void bevel_temporal_record_set_decode_threads(int threads);
int bevel_temporal_record_decode_threads();

/* The records of one (layer, view) with one settings hash. Records of another hash, unreadable
 * files and temporary files are ignored. A cache decodes either the STABLE view of its records or
 * (`accumulate`, BV-B3-9) the ACCUMULATE view; the other view's accessor returns nullptr. */
class BevelTemporalCache {
 public:
  /* BEVEL: BV-B5-7: `scan` false: the folder is not scanned (the overlap worker adds the frames
   * it may use with `bevel_refresh`). */
  BevelTemporalCache(const string &dir,
                     const string &layer,
                     const string &view,
                     const string &hash,
                     bool accumulate = false,
                     bool scan = true);

  /* Contiguous frames around `frame` within [frame - radius, frame + radius] and the range; ends at
   * range ends, camera change, invalid (missing, incomplete or failing validation) records. Empty
   * when `frame` itself is unusable. Decodes the frames it accepts (kept for `stable_view`). */
  vector<int> window(int frame, int radius, int range_start, int range_end) const;
  /* Frames of [frame - radius, frame + radius] within the range to (re-)bake: no record, a record
   * that is incomplete or has no samples, or one already found invalid on decode. */
  vector<int> missing(int frame, int radius, int range_start, int range_end) const;
  /* LRU of 2R+2 decoded frames (R of the last `window` call, 3 before). nullptr when the record
   * is missing or invalid. The pointer stays valid until the frame is evicted or released. */
  const BevelStableFrame *stable_view(int frame);
  /* BV-B3-9: as `stable_view`, for a cache of the ACCUMULATE view. */
  const BevelAccumFrame *accum_view(int frame);
  /* Drops decoded frames before `frame`. */
  void release_before(int frame);
  /* Record paths no later window needs once frames up to `replayed_upto` are replayed. */
  vector<string> deletable(int replayed_upto, int radius) const;

  /* Path of the record of `frame`, or "" when there is none. */
  string record_path(int frame) const;
  /* BEVEL: BV-B3-10 -- header of the record of `frame`, or nullptr when there is none. */
  const BevelTemporalRecordInfo *record_info(int frame) const;
  /* BEVEL: BV-B5-7: reads the headers of records written or replaced since the cache was made
   * (the overlap worker reads the cache while the bake writes it): every record of the folder,
   * or with `frames` only those frames' records, and nothing else is opened. A record whose
   * file changed is read again and its decoded data dropped. */
  void bevel_refresh(const set<int> *frames = nullptr);

 private:
  struct Record {
    string path;
    BevelTemporalRecordInfo info;
    /* BEVEL: BV-B5-7: the file as read (`bevel_refresh` reads a changed file again). */
    int64_t mtime = 0;
    uint64_t size = 0;
  };
  /* BEVEL: BV-B5-7: (re)reads the header of `frame`'s record at `path` when it is new or
   * changed. */
  void bevel_refresh_record(int frame, const string &path);

  /* One decoded record: the view of the cache's kind. */
  struct Decoded {
    unique_ptr<BevelStableFrame> stable;
    unique_ptr<BevelAccumFrame> accum;
  };

  bool usable_header(int frame) const;
  const Decoded *decode(int frame) const;

  string dir_, layer_, view_, hash_;
  bool accumulate_ = false;
  map<int, Record> records_;

  /* Decoding cache; logically const. */
  mutable map<int, Decoded> decoded_;
  mutable list<int> lru_;
  mutable set<int> invalid_;
  mutable size_t capacity_ = 8;
};

/* Inputs of the settings hash, filled by the bake from the scene. */
struct BevelTemporalHashInputs {
  /* Render size in pixels (after the resolution percentage). */
  int width = 0, height = 0;
  bool use_border = false, use_crop_to_border = false;
  float border_min_x = 0.0f, border_min_y = 0.0f, border_max_x = 1.0f, border_max_y = 1.0f;
  int samples = 0;
  bool use_adaptive_sampling = false;
  float adaptive_threshold = 0.0f;
  int adaptive_min_samples = 0;
  int seed = 0;
  DenoiseParams denoise;
  /* Render passes of the record. */
  vector<string> passes;
  /* Active camera name per frame. */
  map<int, string> cameras;
  string mode;
  int radius = 0;
  /* Motion blur settings (appended to the hash only when use_motion_blur is true). */
  bool use_motion_blur = false;
  float motion_blur_shutter = 0.0f;
  int motion_blur_position = 0;
  int rolling_shutter_type = 0;
  float rolling_shutter_duration = 0.0f;
  /* Every `scene.cycles.bevel_*` property as name -> value text. `bevel_temporal_cache_dir`,
   * `bevel_temporal_chunk`, `bevel_temporal_keep_cache` and (BV-B5-7) `bevel_temporal_overlap`
   * are left out of the hash. */
  map<string, string> bevel_props;
};

/* MD5 (hex) of a canonical text of the inputs. */
string bevel_temporal_settings_hash(const BevelTemporalHashInputs &in);

/* `manifest.json` beside the records. */
struct BevelTemporalManifest {
  string settings_hash;
  string blend_path;
  int64_t blend_mtime = 0;
  int frame_start = 0, frame_end = 0;
  string build_hash;
  /* Frame -> status text (e.g. "complete", "failed"). */
  map<int, string> frame_status;
  /* BV-B3-7: every (view layer, view) the bake writes records of, so cleanup deletes exactly the
   * records the cache owns. Written with the key "bevel_temporal_manifest" that marks the file as
   * a temporal cache manifest. */
  vector<std::pair<string, string>> records;
  /* BV-B3-7: the scene the cache belongs to (with `blend_path`); "" in a manifest written before
   * it was recorded. */
  string scene;
  /* BV-B3-7: the run marker, written as `"run": {"id": ..., "finished": ...}` when `run_id` is
   * set. A bake writes its run id with `run_finished` false into every manifest it updates; the
   * operator sets `run_finished` once the whole run succeeded (`bevel_temporal_manifest_finish`).
   * Only a manifest of an unfinished run is resumed; a finished one is baked again. "" / false in
   * a manifest without a marker. */
  string run_id;
  bool run_finished = false;
};

string bevel_temporal_manifest_file(const string &cache_dir);
/* BV-B3-7: the manifest of a farm bake of frames [first, last]:
 * `<cache_dir>/manifest_<first>_<last>.json`. Each farm bake writes only its own, so concurrent
 * farm bakes into one cache never rewrite each other's manifest. */
string bevel_temporal_manifest_range_file(const string &cache_dir, int first, int last);
/* BV-B3-7: every manifest of a cache folder: `manifest.json` (when present) first, then the
 * range manifests, in name order. */
vector<string> bevel_temporal_manifest_files(const string &cache_dir);
/* Written to a temporary file, then renamed. */
bool bevel_temporal_manifest_write(const string &path,
                                   const BevelTemporalManifest &m,
                                   string *error);
bool bevel_temporal_manifest_read(const string &path, BevelTemporalManifest &m, string *error);
/* BV-B3-7: marks the manifest at `path` finished when its run marker is `run_id`'s. False (with
 * `error`) when it cannot be read or written, or carries another run's marker. */
bool bevel_temporal_manifest_finish(const string &path, const string &run_id, string *error);
/* BV-B3-7: the union of the cache folder's manifests of `settings_hash` (manifests of another
 * hash are left out): a frame is "complete" when any of them calls it so (else it has the first
 * status found), the (layer, view) list is the union; the other fields are the first such
 * manifest's. With none of `settings_hash`, `m` is the first manifest read (so its other hash
 * tells the caller the cache is stale). False, with `error`, when the folder holds no manifest
 * or one cannot be read. */
bool bevel_temporal_manifest_read_union(const string &cache_dir,
                                        const string &settings_hash,
                                        BevelTemporalManifest &m,
                                        string *error);

CCL_NAMESPACE_END
