/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-6 -- temporal replay stage. */

#include "blender/bevel_temporal_replay.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <chrono> /* BEVEL: BV-B5-7 */
#include <memory> /* BEVEL: BV-B5-7 */
#include <thread> /* BEVEL: BV-B5-7 */

#include "BKE_main.hh"
#include "DNA_scene_types.h"
#include "RE_engine.h"
#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "device/cpu/device.h" /* BEVEL: BV-B5-7 */
#include "device/device.h"

#include "integrator/bevel_temporal_accum.h"
#include "integrator/bevel_temporal_record.h"
#include "integrator/bevel_temporal_stable.h"
#include "integrator/pass_accessor_cpu.h"

#include "scene/pass.h"

#include "session/buffers.h"
#include "session/session.h"
#include "session/tile.h"

#include "blender/bevel_temporal_bake.h"
#include "blender/bevel_temporal_overlap.h" /* BEVEL: BV-B5-7 */
#include "blender/bevel_temporal_session.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

#include "util/image.h"
#include "util/log.h"
#include "util/path.h"
#include "util/system.h"
#include "util/time.h"
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

namespace {

/* U+2014 EM DASH, spelled out so the source stays ASCII. */
const char *const DASH = " \xe2\x80\x94 ";

void set_error(string *error, const string &message)
{
  if (error) {
    *error = message;
  }
}

string frames_text(const vector<int> &frames)
{
  string text = "[";
  for (size_t i = 0; i < frames.size(); i++) {
    text += (i ? ", " : "") + to_string(frames[i]);
  }
  return text + "]";
}

/* --------------------------------------------------------------------
 * Process-wide record caches of the current stage.
 */

/* BV-B3-9: `bevel_temporal_replay_fail_denoiser_for_test`. */
std::atomic<bool> g_fail_denoiser_for_test = false;

thread_mutex g_caches_mutex;
uint64_t g_caches_generation = 0;
map<string, unique_ptr<BevelTemporalCache>> g_caches;
/* BV-B3-10 */
map<string, unique_ptr<BevelFusedCache>> g_fused_caches;

/* Drops the caches of an earlier stage; with `g_caches_mutex` held. */
void check_stage_generation()
{
  const uint64_t generation = bevel_temporal_stage_generation();
  if (generation != g_caches_generation) {
    g_caches.clear();
    g_fused_caches.clear();
    g_caches_generation = generation;
  }
}

string cache_key(const string &dir, const string &layer, const string &view, const string &hash)
{
  return dir + '\n' + layer + '\n' + view + '\n' + hash;
}

/* The cache of (dir, layer, view, hash) of the current stage; created on first use. Replays run
 * on one render thread at a time, so the returned cache is used without the lock. */
BevelTemporalCache &stage_cache(const string &dir,
                                const string &layer,
                                const string &view,
                                const string &hash,
                                const bool accumulate)
{
  const thread_scoped_lock lock(g_caches_mutex);
  check_stage_generation();
  const string key = cache_key(dir, layer, view, hash) + '\n' + (accumulate ? "A" : "S");
  unique_ptr<BevelTemporalCache> &cache = g_caches[key];
  if (!cache) {
    cache = make_unique<BevelTemporalCache>(dir, layer, view, hash, accumulate);
  }
  return *cache;
}

/* BV-B3-10: the accumulated views of BOTH of (dir, layer, view, hash) of the current stage, with
 * the same lifetime and use as `stage_cache`. */
BevelFusedCache &stage_fused_cache(const string &dir,
                                   const string &layer,
                                   const string &view,
                                   const string &hash)
{
  const thread_scoped_lock lock(g_caches_mutex);
  check_stage_generation();
  unique_ptr<BevelFusedCache> &cache = g_fused_caches[cache_key(dir, layer, view, hash)];
  if (!cache) {
    cache = make_unique<BevelFusedCache>();
  }
  return *cache;
}

/* --------------------------------------------------------------------
 * Writing the replayed frame.
 */

/* `rgb` (finalised, top row first) and the raw `transparency` (buffer order) into the slot of
 * `target`, read plainly: the raw RGB is `rgb` divided by the per-pixel scale the stock reader
 * applies (1 / samples, the sample count pass and the exposure), measured by reading back a unit
 * image through the accessor `PathTraceTile::get_pass_pixels` uses. */
bool write_slot(RenderBuffers &buffers,
                const BufferPass &target,
                const BevelImage &rgb,
                const vector<float> &transparency,
                string *error)
{
  const BufferParams &params = buffers.params;
  const int w = params.width, h = params.height;
  const size_t n = size_t(w) * h;
  vector<float> pixels(n * 4);
  for (size_t i = 0; i < n; i++) {
    pixels[i * 4 + 0] = 1.0f;
    pixels[i * 4 + 1] = 1.0f;
    pixels[i * 4 + 2] = 1.0f;
    pixels[i * 4 + 3] = transparency[i];
  }

  const PassAccessor::PassAccessInfo access_info(target);
  PassAccessorCPU accessor(access_info, params.exposure, params.samples);
  vector<float> scale(n * 4);
  if (!accessor.set_render_tile_pixels(&buffers, PassAccessor::Source(pixels.data(), 4)) ||
      !accessor.get_render_tile_pixels(&buffers, PassAccessor::Destination(scale.data(), 4)))
  {
    set_error(error, "cannot access the Combined slot of the temporal record");
    return false;
  }

  /* Buffer rows are bottom first, the blend's top first. */
  for (int y = 0; y < h; y++) {
    const float *src = rgb.data.data() + size_t(h - 1 - y) * w * 3;
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < 3; c++) {
        const float s = scale[i * 4 + c];
        pixels[i * 4 + c] = (s != 0.0f) ? src[x * 3 + c] / s : 0.0f;
      }
    }
  }
  accessor.set_render_tile_pixels(&buffers, PassAccessor::Source(pixels.data(), 4));
  return true;
}

/* STABLE: `rgb` (top row first) into the NOISY slot of the pass the output reads as Combined
 * (`BufferParams::get_actual_display_pass`: the Shadow Catcher Matte when the scene has a shadow
 * catcher, else Combined), with the alpha the bake's output showed for the centre frame.
 *
 * The output reads that slot plainly (RGB x scale, alpha from transparency, `write_slot`): the
 * approximate shadow catcher is switched off in the written file, since the blend already holds
 * the shadow and background exactly as the bake's output showed them
 * (`bevel_temporal_record_read_stable`). Without the approximation the shown alpha is the
 * raw transparency of the denoised slot, copied as is; with it, the transparency is rebuilt from
 * the alpha the output showed. */
bool write_stable_combined(RenderBuffers &buffers, const BevelImage &rgb, string *error)
{
  BufferParams &params = buffers.params;
  const int w = params.width, h = params.height;
  if (params.window_x != 0 || params.window_y != 0 || params.window_width != w ||
      params.window_height != h)
  {
    set_error(error, "temporal record has a partial window");
    return false;
  }
  if (rgb.width != w || rgb.height != h || rgb.channels != 3) {
    set_error(error, "temporal blend size does not match the record");
    return false;
  }
  const BufferPass *shown = params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED);
  const BufferPass *target = params.get_actual_display_pass(PASS_COMBINED, PassMode::NOISY);
  if (shown == nullptr || shown->offset == PASS_UNUSED || target == nullptr ||
      target->offset == PASS_UNUSED || shown->type != target->type)
  {
    set_error(error, "temporal record lacks a Combined slot");
    return false;
  }

  const size_t n = size_t(w) * h;
  const float *buffer = buffers.buffer.data();
  const size_t stride = params.pass_stride;
  vector<float> transparency(n);
  const bool approximate = params.use_approximate_shadow_catcher &&
                           shown->type == PASS_SHADOW_CATCHER_MATTE;
  if (!approximate) {
    for (size_t i = 0; i < n; i++) {
      transparency[i] = buffer[i * stride + shown->offset + 3];
    }
  }
  else {
    /* The alpha the bake's output showed, as `PathTraceTile::get_pass_pixels` reads it. */
    PassAccessor::PassAccessInfo shown_info(*shown);
    shown_info.use_approximate_shadow_catcher = true;
    shown_info.use_approximate_shadow_catcher_background = !params.use_transparent_background;
    const PassAccessorCPU shown_accessor(shown_info, params.exposure, params.samples);
    vector<float> rgba(n * 4);
    if (!shown_accessor.get_render_tile_pixels(&buffers,
                                               PassAccessor::Destination(rgba.data(), 4)))
    {
      set_error(error, "cannot read the shadow catcher matte of the temporal record");
      return false;
    }
    /* Per-pixel scale of the transparency (`film_get_scale`). */
    const int count_offset = params.get_pass_offset(PASS_SAMPLE_COUNT);
    for (size_t i = 0; i < n; i++) {
      float scale = params.samples > 0 ? 1.0f / params.samples : 0.0f;
      if (count_offset != PASS_UNUSED) {
        uint count;
        memcpy(&count, buffer + i * stride + count_offset, sizeof(count));
        scale = count ? 1.0f / count : 0.0f;
      }
      transparency[i] = scale > 0.0f ? (1.0f - rgba[i * 4 + 3]) / scale : 0.0f;
    }
  }
  params.use_approximate_shadow_catcher = false;
  return write_slot(buffers, *target, rgb, transparency, error);
}

/* BV-B3-7: the frame as baked: the DENOISED slot of the pass the output reads as Combined is
 * copied into its NOISY slot (raw values, same scale), which the output reads once denoising is
 * off. */
bool write_unblended_combined(RenderBuffers &buffers, string *error)
{
  const BufferParams &params = buffers.params;
  const BufferPass *shown = params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED);
  const BufferPass *target = params.get_actual_display_pass(PASS_COMBINED, PassMode::NOISY);
  if (shown == nullptr || shown->offset == PASS_UNUSED || target == nullptr ||
      target->offset == PASS_UNUSED || shown->type != target->type)
  {
    set_error(error, "temporal record lacks a Combined slot");
    return false;
  }
  const size_t n = size_t(params.width) * params.height;
  const size_t stride = params.pass_stride;
  float *buffer = buffers.buffer.data();
  for (size_t i = 0; i < n; i++) {
    std::copy_n(buffer + i * stride + shown->offset, 4, buffer + i * stride + target->offset);
  }
  return true;
}

/* BV-B3-9: appends a Sample Count pass holding `params.samples` when the buffers have none.
 * `Session::process_full_buffer_from_disk` denoises with a sample count of 0 and relies on the
 * pass stock full-buffer files (tiled renders) always carry; an untiled record has none. The
 * output reads the same values through it (1 / count == 1 / samples). */
void ensure_sample_count_pass(RenderBuffers &buffers)
{
  const BufferParams old_params = buffers.params;
  if (old_params.get_pass_offset(PASS_SAMPLE_COUNT) != PASS_UNUSED) {
    return;
  }
  BufferParams params = old_params;
  BufferPass count;
  count.type = PASS_SAMPLE_COUNT;
  count.mode = PassMode::NOISY;
  count.offset = old_params.pass_stride;
  params.passes.push_back(count);
  params.update_passes();

  const vector<float> old_data(buffers.buffer.data(),
                               buffers.buffer.data() + buffers.buffer.size());
  buffers.reset(params);
  const size_t n = size_t(params.width) * params.height;
  const size_t old_stride = old_params.pass_stride, stride = params.pass_stride;
  const float samples = __uint_as_float(uint(params.samples));
  float *data = buffers.buffer.data();
  for (size_t i = 0; i < n; i++) {
    std::copy_n(old_data.data() + i * old_stride, old_stride, data + i * stride);
    data[i * stride + count.offset] = samples;
  }
}

/* BV-B3-9 ACCUMULATE: `rgb` (finalised, top row first) into the NOISY slot of the pass the output
 * reads as Combined, read plainly as `bevel_temporal_record_read_accum` read it, with the slot's
 * own transparency. The approximate shadow catcher stays as recorded: the stock denoise and output
 * treat the slot as they treat any render's. */
bool write_accumulated_noisy(RenderBuffers &buffers, const BevelImage &rgb, string *error)
{
  const BufferParams &params = buffers.params;
  const int w = params.width, h = params.height;
  if (params.window_x != 0 || params.window_y != 0 || params.window_width != w ||
      params.window_height != h)
  {
    set_error(error, "temporal record has a partial window");
    return false;
  }
  if (rgb.width != w || rgb.height != h || rgb.channels != 3) {
    set_error(error, "temporal accumulation size does not match the record");
    return false;
  }
  const BufferPass *target = params.get_actual_display_pass(PASS_COMBINED, PassMode::NOISY);
  if (target == nullptr || target->offset == PASS_UNUSED) {
    set_error(error, "temporal record lacks a noisy Combined slot");
    return false;
  }
  const size_t n = size_t(w) * h;
  const size_t stride = params.pass_stride;
  const float *buffer = buffers.buffer.data();
  vector<float> transparency(n);
  for (size_t i = 0; i < n; i++) {
    transparency[i] = buffer[i * stride + target->offset + 3];
  }
  return write_slot(buffers, *target, rgb, transparency, error);
}

/* Replayed frames of one Blender frame held in memory until `render_frame_finish`; the views past
 * it go through temporary files (BV-B3-5). One 4K frame with the usual passes is ~1.6 GB. */
constexpr size_t REPLAY_MEMORY_BUDGET = size_t(6) << 30;

/* A stock full-buffer file (FLOAT, the layout `TileManager::read_full_buffer_from_disk` reads),
 * uncompressed: it is read back once, right away. */
bool write_full_buffer_file(const string &path,
                            const RenderBuffers &buffers,
                            const DenoiseParams &denoise_params,
                            string *error)
{
  ImageSpec spec;
  if (!bevel_full_buffer_image_spec(&spec, buffers.params, denoise_params)) {
    set_error(error, "cannot describe the replayed frame's buffers");
    return false;
  }
  spec.attribute("compression", "none");
  unique_ptr<ImageOutput> out = ImageOutput::create(path);
  if (!out) {
    set_error(error, "cannot create " + path + ": " + OIIO::geterror());
    return false;
  }
  if (!out->open(path, spec)) {
    set_error(error, "cannot open " + path + ": " + out->geterror());
    return false;
  }
  bool ok = out->write_image(TypeDesc::FLOAT, buffers.buffer.data());
  if (!ok) {
    set_error(error, "cannot write " + path + ": " + out->geterror());
  }
  if (!out->close() && ok) {
    set_error(error, "cannot close " + path + ": " + out->geterror());
    ok = false;
  }
  if (!ok) {
    path_remove(path);
  }
  return ok;
}

string temp_file_path(const string &temp_dir)
{
  static std::atomic<uint64_t> counter = 0;
  return path_join(temp_dir,
                   "bevel-temporal-replay-" + to_string(system_self_process_id()) + "-" +
                       to_string(counter.fetch_add(1)) + ".exr");
}

/* --------------------------------------------------------------------
 * Windows over the baked records, and BOTH's accumulated views (BV-B3-10).
 */

/* What one replayed view needs while it runs. */
struct ReplayContext {
  /* BEVEL: BV-B5-7: the host device records are read on and the Session whose denoiser BOTH
   * uses (the replay's own), in place of the BlenderSession. nullptr in the overlap worker, which
   * has `denoise` and `cancelled` instead. */
  Device *host_device;
  Session *cycles_session;
  const BevelTemporalReplayLayer &l;
  const string &layer;
  const BevelTemporalManifest &manifest;
  /* BEVEL: BV-B5-7: the overlap worker's denoise (`bevel_temporal_replay_denoise` on a session
   * that serves it) and cancel. */
  const BevelReplayDenoiseFn *denoise = nullptr;
  const std::function<bool()> *cancelled = nullptr;

  bool is_cancelled() const
  {
    return (cancelled && *cancelled) ? (*cancelled)() : cycles_session->progress.get_cancel();
  }

  /* Frame `k` is complete in the manifest (the union of the cache's manifests). */
  bool baked(const int k) const
  {
    const auto it = manifest.frame_status.find(k);
    return it != manifest.frame_status.end() && it->second == "complete";
  }
};

/* The window of baked records around `frame` (`BevelTemporalCache::window`, ended at frames the
 * manifest does not call complete) as [lo, hi], decoded into `window` (STABLE) or, when given,
 * `accum_window` (a cache of the ACCUMULATE view). `unblended` is set, and nothing decoded, when
 * `frame` is baked but its record is a cut (BV-B3-7). False, with `error`, when the frame has no
 * usable record or a record cannot be decoded. */
bool record_window(const ReplayContext &c,
                   BevelTemporalCache &cache,
                   const int frame,
                   map<int, const BevelStableFrame *> *window,
                   map<int, const BevelAccumFrame *> *accum_window,
                   bool *unblended,
                   int *lo,
                   int *hi,
                   string *error)
{
  const vector<int> frames = c.baked(frame) ? cache.window(frame,
                                                           c.l.radius,
                                                           c.l.frame_start,
                                                           c.l.frame_end) :
                                              vector<int>();
  *unblended = frames.empty() && c.baked(frame) && !cache.record_path(frame).empty();
  *lo = *hi = frame;
  if (frames.empty() && !*unblended) {
    set_error(error,
              "frame " + to_string(frame) + " of view layer " + c.layer +
                  " has no usable temporal record" + DASH + "bake again");
    return false;
  }
  if (*unblended) {
    return true;
  }
  while (*lo > frames.front() && c.baked(*lo - 1)) {
    (*lo)--;
  }
  while (*hi < frames.back() && c.baked(*hi + 1)) {
    (*hi)++;
  }
  for (int k = *lo; k <= *hi; k++) {
    const bool decoded = accum_window ? ((*accum_window)[k] = cache.accum_view(k)) != nullptr :
                                        ((*window)[k] = cache.stable_view(k)) != nullptr;
    if (!decoded) {
      set_error(error, "temporal record of frame " + to_string(k) + " cannot be decoded");
      return false;
    }
  }
  return true;
}

/* Record `path` in the stock layout, on the host device `render_frame_finish` processes
 * replayed frames on (BV-B3-5). */
bool read_record_buffers(Device *host_device,
                         const string &path,
                         unique_ptr<RenderBuffers> &buffers,
                         DenoiseParams &denoise_params,
                         string *error)
{
  buffers = make_unique<RenderBuffers>(host_device);
  /* BEVEL: BV-B5-7: decoded alike on every thread, as the overlap worker decodes it, with the
   * worker's decode-thread cap on its thread (0, OIIO's default, on the replay's). */
  if (!bevel_read_full_buffer_from_disk(
          path, buffers.get(), &denoise_params, bevel_temporal_record_decode_threads()))
  {
    set_error(error, "cannot read the temporal record " + path);
    return false;
  }
  return true;
}

/* BV-B3-9 ACCUMULATE: the blend of `accum_window` into the NOISY slot of the pass the output reads
 * as Combined of `buffers` (the record of `frame`), ready for the denoiser of `denoise_params`,
 * which is created when the session has none: the replayed view never started its session, and
 * without a denoiser the accumulation would be written undenoised as the final frame, so the
 * frame fails instead. */
/* BEVEL: BV-B5-7 begin: split into the blend and its write. */
bool accumulate_rgb(const ReplayContext &c,
                    const map<int, const BevelAccumFrame *> &accum_window,
                    const int frame,
                    const BevelTemporalRecordInfo *centre_info,
                    BevelImage &rgb,
                    string *error)
{
  BevelAccumParams params;
  params.radius = c.l.radius;
  if (centre_info != nullptr) {
    params.dof_focus_distance = centre_info->dof_focus_distance;
    params.dof_coc_scale = centre_info->dof_coc_scale;
    params.motion_shutter_time = centre_info->motion_shutter_time;
  }
  string accum_error;
  if (!bevel_temporal_accumulate(accum_window, frame, params, rgb, nullptr, &accum_error)) {
    set_error(error, "temporal accumulation of frame " + to_string(frame) + ": " + accum_error);
    return false;
  }
  return true;
}

bool write_accumulated(Session *cycles_session,
                       const BevelImage &rgb,
                       const int frame,
                       RenderBuffers &buffers,
                       const DenoiseParams &denoise_params,
                       string *error)
{
  ensure_sample_count_pass(buffers);
  if (!write_accumulated_noisy(buffers, rgb, error)) {
    return false;
  }
  if (!denoise_params.use) {
    set_error(error, "temporal record of frame " + to_string(frame) + " has denoising off");
    return false;
  }
  /* BV-B5-7: without a session (the overlap worker) the serving session makes sure of it. */
  if (cycles_session == nullptr) {
    return true;
  }
  string denoiser_error = "denoiser disabled by the test hook";
  if (g_fail_denoiser_for_test ||
      !cycles_session->bevel_ensure_denoiser(denoise_params, &denoiser_error))
  {
    set_error(error,
              "cannot create the denoiser for the temporal replay of frame " + to_string(frame) +
                  ": " + denoiser_error);
    return false;
  }
  return true;
}

bool accumulate_buffers(const ReplayContext &c,
                        const map<int, const BevelAccumFrame *> &accum_window,
                        const int frame,
                        const BevelTemporalRecordInfo *centre_info,
                        RenderBuffers &buffers,
                        const DenoiseParams &denoise_params,
                        string *error)
{
  BevelImage rgb;
  return accumulate_rgb(c, accum_window, frame, centre_info, rgb, error) &&
         write_accumulated(c.cycles_session, rgb, frame, buffers, denoise_params, error);
}
/* BEVEL: BV-B5-7 end */

/* BV-B3-10: computes BOTH's accumulated view of frame `k` (baked, with a complete record): what
 * the old ACCUMULATE stage's record of k held, without the record:
 *  - the ACCUMULATE blend of k's raw window into k's buffers, denoised in place with the record's
 *    denoise parameters by the session's denoiser (a cut k stays as baked, undenoised, as the
 *    old stage wrote it);
 *  - the STABLE view of those buffers (`bevel_temporal_stable_frame_from_buffers`, exactly as
 *    `bevel_temporal_record_read_stable` reads a record), nullptr when it is a cut;
 *  - the raw values of every DENOISED-mode pass of those buffers.
 * False, with `error`, when the view cannot be made (a record cannot be read or decoded, the
 * accumulation or the denoiser fails). */
/* BEVEL: BV-B5-7 begin: `compute_fused_view` in three parts (prepare, denoise, finish), so the
 * overlap worker can denoise the views of a window in one batch. */
struct PreparedView {
  int k = 0;
  bool unblended = false;
  int lo = 0, hi = 0;
  string path;
  unique_ptr<RenderBuffers> buffers;
  DenoiseParams denoise_params;
};

/* The window, the record's buffers and, unless k is a cut, the accumulation in them. */
bool prepare_fused_view(const ReplayContext &c,
                        BevelTemporalCache &raw,
                        const int k,
                        PreparedView &p,
                        string *error)
{
  p.k = k;
  map<int, const BevelAccumFrame *> accum_window;
  if (!record_window(c, raw, k, nullptr, &accum_window, &p.unblended, &p.lo, &p.hi, error)) {
    return false;
  }
  p.path = raw.record_path(k);
  if (!read_record_buffers(c.host_device, p.path, p.buffers, p.denoise_params, error)) {
    return false;
  }
  if (!p.unblended && !accumulate_buffers(c,
                                          accum_window,
                                          k,
                                          raw.record_info(k),
                                          *p.buffers,
                                          p.denoise_params,
                                          error))
  {
    return false;
  }
  return true;
}

/* Sets `error` for a failed denoise of view `k` (empty when cancelled). */
bool denoise_failed(const ReplayContext &c, const int k, const string &denoise_error, string *error)
{
  /* A cancel is not an error: the caller stops the view loop as a cancelled render does. */
  set_error(error,
            c.is_cancelled()       ? string() :
            !denoise_error.empty() ? denoise_error :
                                     "the denoiser failed on the accumulation of frame " +
                                         to_string(k));
  return false;
}

bool finish_fused_view(const ReplayContext &c,
                       BevelTemporalCache &raw,
                       PreparedView &p,
                       BevelFusedFrame &view,
                       string *error);

bool compute_fused_view(const ReplayContext &c,
                        BevelTemporalCache &raw,
                        const int k,
                        BevelFusedFrame &view,
                        string *error)
{
  PreparedView p;
  if (!prepare_fused_view(c, raw, k, p, error)) {
    return false;
  }
  if (!p.unblended) {
    /* The overlap worker's denoise runs on a session that serves it. */
    string denoise_error;
    const bool denoised = c.denoise ?
                              (*c.denoise)(*p.buffers, p.denoise_params, &denoise_error) :
                              c.cycles_session->bevel_denoise_full_buffer(*p.buffers,
                                                                          p.denoise_params);
    if (!denoised) {
      return denoise_failed(c, k, denoise_error, error);
    }
  }
  return finish_fused_view(c, raw, p, view, error);
}

/* The DENOISED-mode passes and the STABLE view of the denoised buffers. */
bool finish_fused_view(const ReplayContext &c,
                       BevelTemporalCache &raw,
                       PreparedView &p,
                       BevelFusedFrame &view,
                       string *error)
{
  const int k = p.k;
  const bool unblended = p.unblended;
  const int lo = p.lo, hi = p.hi;
  const string &path = p.path;
  unique_ptr<RenderBuffers> &buffers = p.buffers;
  /* BEVEL: BV-B5-7 end */

  const BufferParams &params = buffers->params;
  const size_t n = size_t(params.width) * params.height;
  const size_t stride = params.pass_stride;
  const float *data = buffers->buffer.data();
  for (const BufferPass &pass : params.passes) {
    if (pass.mode != PassMode::DENOISED || pass.offset == PASS_UNUSED) {
      continue;
    }
    BevelFusedPass kept;
    kept.type = pass.type;
    kept.components = pass.get_info().num_components;
    kept.data.resize(n * kept.components);
    for (size_t i = 0; i < n; i++) {
      std::copy_n(data + i * stride + pass.offset,
                  kept.components,
                  kept.data.data() + i * kept.components);
    }
    view.denoised.push_back(std::move(kept));
  }

  vector<float> share;
  if (!bevel_temporal_record_read_share(path, share, error)) {
    return false;
  }
  const BevelTemporalRecordInfo &info = *raw.record_info(k);
  view.stable = make_unique<BevelStableFrame>();
  string reason;
  if (!bevel_temporal_stable_frame_from_buffers(
          *buffers, info, share, path, *view.stable, &reason) ||
      !bevel_temporal_record_validate(*view.stable, info, &reason))
  {
    LOG_WARNING << "Bevel temporal: the accumulated view of " << path << " is a cut: " << reason;
    view.stable.reset();
  }
  LOG_INFO << "Bevel temporal replay: accumulated view of frame " << k << " of " << c.layer
           << (unblended ? " (a cut, as baked)" : "") << " from frames " << lo << ".." << hi;
  return true;
}

/* BV-B3-10: BOTH's accumulated view of `k` from `fused`, computed on first use. False with an
 * empty `error` when the render is cancelled (before or while the view is computed). */
bool fused_view(const ReplayContext &c,
                BevelTemporalCache &raw,
                BevelFusedCache &fused,
                const int k,
                const BevelFusedFrame **out,
                string *error)
{
  *out = fused.find(k);
  if (*out) {
    return true;
  }
  if (c.is_cancelled()) {
    set_error(error, "");
    return false;
  }
  unique_ptr<BevelFusedFrame> view = make_unique<BevelFusedFrame>();
  if (!compute_fused_view(c, raw, k, *view, error)) {
    return false;
  }
  *out = fused.insert(k, std::move(view));
  return true;
}

/* BV-B3-10: the STABLE window of BOTH over the accumulated views around `frame`, by the rules of
 * `BevelTemporalCache::window` (range, radius, the camera of `frame`'s record), a frame being
 * complete when it is baked complete (manifest and record header) and its accumulated view is
 * valid. `centre` is `frame`'s view; `window` is left empty when that view is a cut. Views are
 * computed lazily, outwards from `frame`, so nothing past the window's ends is computed. */
bool fused_window(const ReplayContext &c,
                  BevelTemporalCache &raw,
                  BevelFusedCache &fused,
                  const int frame,
                  const BevelFusedFrame **centre,
                  map<int, const BevelStableFrame *> &window,
                  string *error)
{
  auto usable = [&](const int k) {
    const BevelTemporalRecordInfo *info = raw.record_info(k);
    return k >= c.l.frame_start && k <= c.l.frame_end && c.baked(k) && info != nullptr &&
           info->complete && info->samples > 0;
  };
  if (!usable(frame)) {
    set_error(error,
              "frame " + to_string(frame) + " of view layer " + c.layer +
                  " has no usable temporal record" + DASH + "bake again");
    return false;
  }
  /* The 2R + 1 views of a window never evict each other. */
  fused.set_capacity(size_t(2 * std::max(c.l.radius, 0) + 2));
  if (!fused_view(c, raw, fused, frame, centre, error)) {
    return false;
  }
  if (!(*centre)->stable) {
    return true;
  }
  window[frame] = (*centre)->stable.get();
  const string camera = raw.record_info(frame)->camera;
  bool failed = false;
  auto accept = [&](const int k) {
    if (failed || !usable(k) || raw.record_info(k)->camera != camera) {
      return false;
    }
    const BevelFusedFrame *view = nullptr;
    if (!fused_view(c, raw, fused, k, &view, error)) {
      failed = true;
      return false;
    }
    if (!view->stable) {
      return false;
    }
    window[k] = view->stable.get();
    return true;
  };
  for (int k = frame - 1; k >= frame - c.l.radius && accept(k); k--) {
  }
  for (int k = frame + 1; k <= frame + c.l.radius && accept(k); k++) {
  }
  return !failed;
}

/* BV-B3-10: copies the kept DENOISED-mode passes of `view` into the passes of the same type of
 * `buffers` (the frame's record as baked), as the old ACCUMULATE record of the frame held them. */
bool copy_denoised_passes(const vector<BevelFusedPass> &denoised,
                          RenderBuffers &buffers,
                          string *error)
{
  const BufferParams &params = buffers.params;
  const size_t n = size_t(params.width) * params.height;
  const size_t stride = params.pass_stride;
  float *data = buffers.buffer.data();
  for (const BufferPass &pass : params.passes) {
    if (pass.mode != PassMode::DENOISED || pass.offset == PASS_UNUSED) {
      continue;
    }
    const BevelFusedPass *from = nullptr;
    for (const BevelFusedPass &kept : denoised) {
      if (kept.type == pass.type) {
        from = &kept;
        break;
      }
    }
    const int components = pass.get_info().num_components;
    if (from == nullptr || from->components != components ||
        from->data.size() != n * components)
    {
      set_error(error,
                string("the accumulated view lacks the denoised ") +
                    pass_type_as_string(pass.type) + " pass of the temporal record");
      return false;
    }
    for (size_t i = 0; i < n; i++) {
      std::copy_n(
          from->data.data() + i * components, components, data + i * stride + pass.offset);
    }
  }
  return true;
}

/* BEVEL: BV-B5-7 begin */
/* The replay's computation of output `frame`, factored out of `bevel_temporal_replay_view`
 * (behaviour unchanged): the window, decoded (in BOTH over the accumulated views, which are made
 * and denoised here) and its blend. What is written into the frame's record buffers is left to
 * `apply_result`. */
bool replay_compute(const ReplayContext &c,
                    BevelTemporalCache &cache,
                    BevelFusedCache *fused,
                    const int frame,
                    const BevelTemporalMode mode,
                    BevelReplayResult &out,
                    string *error)
{
  const bool both = (mode == BEVEL_TEMPORAL_BOTH);
  const bool accumulate = (mode != BEVEL_TEMPORAL_STABLE);
  out = BevelReplayResult();
  out.lo = out.hi = frame;
  out.settings_hash = c.l.settings_hash;
  out.mode = int(mode);
  map<int, const BevelStableFrame *> window;
  map<int, const BevelAccumFrame *> accum_window;
  if (both) {
    const BevelFusedFrame *centre = nullptr;
    if (!fused_window(c, cache, *fused, frame, &centre, window, error)) {
      return false;
    }
    /* As the old STABLE stage did with a cut ACCUMULATE record: written as accumulated,
     * unblended. */
    out.unblended = window.empty();
    if (!out.unblended) {
      out.lo = window.begin()->first;
      out.hi = window.rbegin()->first;
    }
    /* In BOTH the frame's DENOISED slots are those of its accumulated view (M9: by reference,
     * valid until the view cache is released after the frame is written). */
    out.denoised_ref = &centre->denoised;
  }
  else if (!record_window(c,
                          cache,
                          frame,
                          &window,
                          accumulate ? &accum_window : nullptr,
                          &out.unblended,
                          &out.lo,
                          &out.hi,
                          error))
  {
    return false;
  }

  if (out.unblended) {
    return true;
  }
  if (accumulate && !both) {
    return accumulate_rgb(c, accum_window, frame, cache.record_info(frame), out.rgb, error);
  }
  BevelStableParams params;
  params.radius = c.l.radius;
  if (const BevelTemporalRecordInfo *info = cache.record_info(frame)) {
    params.dof_focus_distance = info->dof_focus_distance;
    params.dof_coc_scale = info->dof_coc_scale;
    params.motion_shutter_time = info->motion_shutter_time;
  }
  string blend_error;
  if (!bevel_temporal_stable(window, frame, params, out.rgb, nullptr, &blend_error)) {
    set_error(error, "temporal blend of frame " + to_string(frame) + ": " + blend_error);
    return false;
  }
  return true;
}

/* Writes `result` into the record buffers of `frame` as the replay always has. */
bool apply_result(Session &cycles_session,
                  const BevelReplayResult &result,
                  const int frame,
                  const string &layer,
                  const BevelTemporalMode mode,
                  RenderBuffers &buffers,
                  DenoiseParams &denoise_params,
                  string *error)
{
  const bool both = (mode == BEVEL_TEMPORAL_BOTH);
  const bool accumulate = (mode != BEVEL_TEMPORAL_STABLE);
  /* BV-B3-10: in BOTH the frame's DENOISED slots are those of its accumulated view. */
  if (both && !copy_denoised_passes(result.denoised_passes(), buffers, error)) {
    return false;
  }
  if (result.unblended) {
    if (!write_unblended_combined(buffers, error)) {
      return false;
    }
    LOG_INFO << "Bevel temporal replay: frame " << frame << " of " << layer
             << " is a cut, written as " << (both ? "accumulated" : "baked");
    /* The stock path must not denoise it again. */
    denoise_params.use = false;
    return true;
  }
  if (accumulate && !both) {
    /* BV-B3-9: the stock path denoises the accumulation with the record's denoise parameters. */
    return write_accumulated(&cycles_session, result.rgb, frame, buffers, denoise_params, error);
  }
  if (!write_stable_combined(buffers, result.rgb, error)) {
    return false;
  }
  /* The stock path must not denoise the blend again. */
  denoise_params.use = false;
  return true;
}
/* BEVEL: BV-B5-7 end */

}  // namespace

/* BEVEL: BV-B5-7 begin */
bool bevel_temporal_replay_compute(const BevelReplayCompute &ctx,
                                   BevelTemporalCache &raw,
                                   BevelFusedCache *fused,
                                   const int frame,
                                   const BevelTemporalMode mode,
                                   BevelReplayResult &out,
                                   string *error)
{
  const ReplayContext c{ctx.host_device,
                        ctx.denoise_session,
                        *ctx.layer,
                        ctx.layer->layer,
                        *ctx.manifest,
                        ctx.denoise ? &ctx.denoise : nullptr,
                        ctx.cancelled ? &ctx.cancelled : nullptr};
  return replay_compute(c, raw, fused, frame, mode, out, error);
}

bool bevel_temporal_replay_prefetch(const BevelReplayCompute &ctx,
                                    BevelTemporalCache &raw,
                                    BevelFusedCache &fused,
                                    const int frame,
                                    string *error)
{
  const ReplayContext c{ctx.host_device,
                        ctx.denoise_session,
                        *ctx.layer,
                        ctx.layer->layer,
                        *ctx.manifest,
                        ctx.denoise ? &ctx.denoise : nullptr,
                        ctx.cancelled ? &ctx.cancelled : nullptr};
  const BevelTemporalReplayLayer &l = *ctx.layer;
  /* As `fused_window`'s `usable`. */
  auto usable = [&](const int k) {
    const BevelTemporalRecordInfo *info = raw.record_info(k);
    return k >= l.frame_start && k <= l.frame_end && c.baked(k) && info != nullptr &&
           info->complete && info->samples > 0;
  };
  fused.set_capacity(size_t(2 * std::max(l.radius, 0) + 2));
  vector<PreparedView> todo;
  for (int k = frame - l.radius; k <= frame + l.radius; k++) {
    if (!usable(k) || fused.find(k)) {
      continue;
    }
    PreparedView p;
    if (!prepare_fused_view(c, raw, k, p, error)) {
      return false;
    }
    todo.push_back(std::move(p));
  }
  vector<std::pair<RenderBuffers *, const DenoiseParams *>> batch;
  for (PreparedView &p : todo) {
    if (!p.unblended) {
      batch.emplace_back(p.buffers.get(), &p.denoise_params);
    }
  }
  if (!batch.empty()) {
    string denoise_error;
    if (!ctx.denoise_many(batch, &denoise_error)) {
      return denoise_failed(c, todo.front().k, denoise_error, error);
    }
  }
  for (PreparedView &p : todo) {
    unique_ptr<BevelFusedFrame> view = make_unique<BevelFusedFrame>();
    if (!finish_fused_view(c, raw, p, *view, error)) {
      return false;
    }
    p.buffers.reset();
    fused.insert(p.k, std::move(view));
  }
  return true;
}

bool bevel_temporal_replay_denoise(Session &session,
                                   RenderBuffers &buffers,
                                   const DenoiseParams &denoise_params,
                                   string *error)
{
  string denoiser_error = "denoiser disabled by the test hook";
  if (g_fail_denoiser_for_test || !session.bevel_ensure_denoiser(denoise_params, &denoiser_error))
  {
    set_error(error, "cannot create the denoiser for the temporal replay: " + denoiser_error);
    return false;
  }
  if (!session.bevel_denoise_full_buffer(buffers, denoise_params)) {
    set_error(error,
              session.progress.get_cancel() ? string() :
                                              "the denoiser failed on an accumulated view");
    return false;
  }
  return true;
}
/* BEVEL: BV-B5-7 end */

void bevel_temporal_replay_fail_denoiser_for_test(const bool fail)
{
  g_fail_denoiser_for_test = fail;
}

void bevel_temporal_replay_release()
{
  const thread_scoped_lock lock(g_caches_mutex);
  g_caches.clear();
  g_fused_caches.clear();
}

const char *bevel_temporal_mode_name(const BevelTemporalMode mode)
{
  switch (mode) {
    case BEVEL_TEMPORAL_ACCUMULATE:
      return "ACCUMULATE";
    case BEVEL_TEMPORAL_BOTH:
      return "BOTH";
    case BEVEL_TEMPORAL_STABLE:
    default:
      return "STABLE";
  }
}

/* --------------------------------------------------------------------
 * Replay state.
 */

bool BevelTemporalReplay::setup_layer(BlenderSession &session,
                                      blender::ViewLayer &b_view_layer,
                                      const SessionParams &session_params,
                                      BevelTemporalMode *mode)
{
  const string name = b_view_layer.name;
  {
    const thread_scoped_lock lock(mutex_);
    layers_.erase(name);
  }

  /* Fast path for every render outside a replay. */
  if (bevel_temporal_stage() != BEVEL_TEMPORAL_REPLAY) {
    return false;
  }

  /* BEVEL: BV-B5-7: the overlap worker's denoises queued since the bake ended. */
  if (session.session) {
    bevel_temporal_overlap_serve(*session.session, false);
  }

  /* A replayed layer skips `sync_data`, which records the activation for everything else. */
  const BevelTemporalInputs inputs = session.sync->bevel_temporal_inputs(
      b_view_layer, session.background, session_params.denoise_device);
  if (!bevel_temporal_sync_activation(inputs) || inputs.stage != BEVEL_TEMPORAL_REPLAY) {
    return false;
  }

  blender::Scene &b_scene = *session.b_scene;
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  BevelTemporalReplayLayer layer;
  layer.layer = name;
  layer.manifest_path = string(bevel_temporal_manifest_path());
  layer.cache_dir = path_dirname(layer.manifest_path);
  layer.blend_path = blender::BKE_main_blendfile_path(session.b_data);
  layer.scene = b_scene.id.name + 2;
  const string mode_name = get_enum_identifier(cscene, "bevel_temporal_mode");
  layer.mode = (mode_name == "ACCUMULATE") ? BEVEL_TEMPORAL_ACCUMULATE :
               (mode_name == "BOTH")       ? BEVEL_TEMPORAL_BOTH :
                                             BEVEL_TEMPORAL_STABLE;
  layer.radius = get_int(cscene, "bevel_temporal_radius");
  layer.frame_start = b_scene.r.sfra;
  layer.frame_end = b_scene.r.efra;
  layer.temp_dir = session_params.temp_dir;

  /* The bake's hashes, recomputed from the current scene. */
  BevelTemporalHashInputs h;
  bevel_temporal_hash_inputs(b_scene, b_view_layer, session.background, session_params, h);
  const DenoiseParams scene_denoise = bevel_temporal_scene_denoise(
      b_scene, session.background, session_params);
  bevel_temporal_layer_hashes(h,
                              session_params.samples,
                              scene_denoise,
                              bevel_temporal_record_passes(session.scene),
                              layer.manifest_hash,
                              layer.settings_hash,
                              (b_scene.r.mode & blender::R_MBLUR) != 0);

  *mode = layer.mode;
  const thread_scoped_lock lock(mutex_);
  layers_[name] = std::move(layer);
  return true;
}

bool BevelTemporalReplay::find_layer(const string &layer, BevelTemporalReplayLayer &out) const
{
  const thread_scoped_lock lock(mutex_);
  const auto it = layers_.find(layer);
  if (it == layers_.end()) {
    return false;
  }
  out = it->second;
  return true;
}

void BevelTemporalReplay::set_metadata(const string &layer,
                                       const int samples,
                                       const vector<std::pair<string, string>> &metadata)
{
  const thread_scoped_lock lock(mutex_);
  const auto it = layers_.find(layer);
  if (it != layers_.end()) {
    it->second.samples = samples;
    it->second.metadata = metadata;
  }
}

void BevelTemporalReplay::stamp_metadata(BlenderSession &session, const string &layer) const
{
  BevelTemporalReplayLayer l;
  if (!find_layer(layer, l)) {
    return;
  }
  blender::RenderResult *b_rr = RE_engine_get_result(&session.b_engine);
  if (b_rr == nullptr) {
    return;
  }
  const string prefix = "cycles." + layer + ".";
  render_add_metadata(*b_rr, prefix + "samples", to_string(l.samples));
  for (const auto &[key, value] : l.metadata) {
    render_add_metadata(*b_rr, key, value);
  }
  double total_time;
  double render_time;
  session.session->progress.get_time(total_time, render_time);
  render_add_metadata(*b_rr, prefix + "total_time", time_human_readable_from_seconds(total_time));
  render_add_metadata(
      *b_rr, prefix + "render_time", time_human_readable_from_seconds(render_time));
  render_add_metadata(*b_rr,
                      prefix + "synchronization_time",
                      time_human_readable_from_seconds(total_time - render_time));
}

/* --------------------------------------------------------------------
 * Replay of one view.
 */

bool bevel_temporal_replay_view(BlenderSession &session,
                                Session &cycles_session,
                                const string &layer,
                                const string &view,
                                const int frame,
                                const BevelTemporalMode mode,
                                string *error)
{
  BevelTemporalReplayLayer l;
  if (!session.bevel_temporal_replay_ || !session.bevel_temporal_replay_->find_layer(layer, l)) {
    set_error(error, "temporal replay of view layer " + layer + " was not set up");
    return false;
  }
  /* BV-B3-9: ACCUMULATE. BV-B3-10: BOTH accumulates the frames it blends. */
  const bool both = (mode == BEVEL_TEMPORAL_BOTH);
  const bool accumulate = (mode != BEVEL_TEMPORAL_STABLE);
  cycles_session.progress.set_status("Temporal replay", "Frame " + to_string(frame));

  /* The cache must come from the current scene and settings. BV-B3-7: the union of the cache's
   * manifests (`manifest.json` and the farm bakes' range manifests). */
  BevelTemporalManifest manifest;
  string read_error;
  if (l.manifest_path.empty() ||
      !bevel_temporal_manifest_read_union(l.cache_dir, l.manifest_hash, manifest, &read_error))
  {
    set_error(error,
              "no temporal cache at " + l.manifest_path + DASH + "bake first" +
                  (read_error.empty() ? string() : " (" + read_error + ")"));
    return false;
  }
  if (manifest.blend_path != l.blend_path || manifest.scene != l.scene) {
    auto owner = [](const string &blend, const string &scene) {
      return (blend.empty() ? string("an unsaved file") : blend) + ", scene \"" + scene + "\"";
    };
    set_error(error,
              "temporal cache at " + l.cache_dir + " belongs to " +
                  owner(manifest.blend_path, manifest.scene) + ", not " +
                  owner(l.blend_path, l.scene) + DASH +
                  "bake again or choose another cache folder");
    return false;
  }
  if (manifest.settings_hash != l.manifest_hash) {
    set_error(error,
              string("temporal cache is from different settings or an older scene") + DASH +
                  "bake again");
    return false;
  }
  const ReplayContext c{session.bevel_host_device(), &cycles_session, l, layer, manifest};

  BevelTemporalCache &cache = stage_cache(
      l.cache_dir, layer, view, l.settings_hash, accumulate);

  if (bevel_temporal_farm()) {
    /* Every frame of the halo must have been baked; in BOTH (BV-B3-10) 2R, the raw windows of the
     * accumulated views it blends. A baked record that turns out to be a cut (black or NaN) is
     * not missing: it ends the window as it would outside farm mode. */
    const int halo = both ? 2 * l.radius : l.radius;
    vector<int> missing;
    for (int k = std::max(l.frame_start, frame - halo); k <= std::min(l.frame_end, frame + halo);
         k++)
    {
      if (!c.baked(k) || cache.record_path(k).empty()) {
        missing.push_back(k);
      }
    }
    if (!missing.empty()) {
      set_error(error,
                "temporal cache misses frames " + frames_text(missing) + " of view layer " +
                    layer + " for frame " + to_string(frame) + DASH + "bake them first");
      return false;
    }
  }

  /* BEVEL: BV-B5-7 begin: the computation, unless the overlap worker made it during the bake. */
  BevelFusedCache *fused = both ? &stage_fused_cache(l.cache_dir, layer, view, l.settings_hash) :
                                  nullptr;
  BevelReplayResult result;
  const BevelOverlapServeFn serve = [&](RenderBuffers &b, const DenoiseParams &p, string *e) {
    return bevel_temporal_replay_denoise(cycles_session, b, p, e);
  };
  if (!BevelTemporalOverlap::get().take(layer,
                                        view,
                                        frame,
                                        l.settings_hash,
                                        int(mode),
                                        serve,
                                        &cycles_session.progress,
                                        result) &&
      !replay_compute(c, cache, fused, frame, mode, result, error))
  {
    return false;
  }
  const int lo = result.lo, hi = result.hi;
  /* BEVEL: BV-B5-7 end */

  /* Frame t's buffers. */
  unique_ptr<RenderBuffers> held;
  DenoiseParams denoise_params;
  const string record = cache.record_path(frame);
  if (!read_record_buffers(session.bevel_host_device(), record, held, denoise_params, error)) {
    return false;
  }
  RenderBuffers &buffers = *held;

  /* BV-B3-7: the cryptomatte metadata of the bake's output, restored after the view loop. */
  BevelTemporalRecordInfo info;
  if (bevel_temporal_record_read_info(record, info, nullptr)) {
    session.bevel_temporal_replay_->set_metadata(layer, info.samples, info.metadata);
  }

  /* BEVEL: BV-B5-7 */
  if (!apply_result(cycles_session, result, frame, layer, mode, buffers, denoise_params, error)) {
    return false;
  }

  /* BV-B3-5: handed over in memory (a temporary file cost ~10 s per 4K frame to write and read
   * back); past the budget, as a stock full-buffer file. */
  const size_t frame_bytes = buffers.buffer.size() * sizeof(float);
  if (session.bevel_full_buffer_bytes() + frame_bytes <= REPLAY_MEMORY_BUDGET) {
    session.bevel_full_buffer_ready(std::move(held), denoise_params);
  }
  else {
    const string path = temp_file_path(l.temp_dir);
    if (!write_full_buffer_file(path, buffers, denoise_params, error)) {
      return false;
    }
    session.full_buffer_written(path);
  }
  cache.release_before(frame - l.radius);
  if (fused) {
    fused->release_before(frame - l.radius);
  }
  LOG_INFO << "Bevel temporal replay: frame " << frame << " of " << layer << " ("
           << bevel_temporal_mode_name(mode) << ") from frames " << lo << ".." << hi;
  return true;
}

/* --------------------------------------------------------------------
 * BEVEL: BV-B5-7 begin: the temporal overlap worker's production glue.
 */

namespace {

/* What the production computation keeps for one run. */
struct OverlapState {
  thread_mutex mutex;
  /* Every view layer seen in the bake's records (each has its own record hash). */
  map<string, BevelTemporalReplayLayer> layers;
  /* The union of the cache's manifests, as last read. */
  BevelTemporalManifest manifest;
  /* C1: frames whose records this run's writer wrote (`bevel_temporal_overlap_frame_baked`),
   * and the frames the worker may open: those of them the manifest calls complete, or, once the
   * bake has finished, every complete frame. */
  set<int> written, allowed;
  string cache_dir, manifest_hash;
  int threads = BEVEL_TEMPORAL_OVERLAP_THREADS;

  /* Worker thread only. */
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> host_device;
  map<string, unique_ptr<BevelTemporalCache>> raw;
  map<string, unique_ptr<BevelFusedCache>> fused;
};

BevelTemporalMode overlap_mode(const string &name)
{
  return (name == "ACCUMULATE") ? BEVEL_TEMPORAL_ACCUMULATE :
         (name == "BOTH")       ? BEVEL_TEMPORAL_BOTH :
                                  BEVEL_TEMPORAL_STABLE;
}

BevelTemporalReplayLayer overlap_layer(const BevelTemporalBakeLayer &b)
{
  BevelTemporalReplayLayer l;
  l.layer = b.layer;
  l.manifest_path = b.manifest_path;
  l.cache_dir = b.cache_dir;
  l.blend_path = b.blend_path;
  l.scene = b.scene;
  l.manifest_hash = b.manifest_hash;
  l.settings_hash = b.settings_hash;
  l.mode = overlap_mode(b.hash_inputs.mode);
  l.radius = b.hash_inputs.radius;
  l.frame_start = b.frame_start;
  l.frame_end = b.frame_end;
  return l;
}

bool overlap_compute(OverlapState &state,
                     const BevelOverlapJob &job,
                     BevelOverlapEnv &env,
                     BevelReplayResult &out,
                     string *error)
{
  BevelTemporalReplayLayer l;
  BevelTemporalManifest manifest;
  set<int> allowed;
  {
    const thread_scoped_lock lock(state.mutex);
    const auto it = state.layers.find(job.layer);
    if (it == state.layers.end()) {
      set_error(error, "view layer " + job.layer + " has no temporal record yet");
      return false;
    }
    l = it->second;
    manifest = state.manifest;
    allowed = state.allowed;
  }
  /* The manifest the computation sees calls only the allowed frames complete (C1). */
  for (auto &[frame, status] : manifest.frame_status) {
    if (status == "complete" && allowed.count(frame) == 0) {
      status = "incomplete";
    }
  }
  if (bevel_temporal_overlap_test_fail_frame() == job.frame) {
    set_error(error, "injected failure at frame " + to_string(job.frame) + " (test hook)");
    return false;
  }
  if (!state.host_device) {
    vector<DeviceInfo> cpu_devices;
    device_cpu_info(cpu_devices);
    state.host_device = device_cpu_create(cpu_devices[0], state.stats, state.profiler, true);
  }
  /* M12: the decode cap for this computation only. */
  struct DecodeThreads {
    explicit DecodeThreads(const int n)
    {
      bevel_temporal_record_set_decode_threads(n);
    }
    ~DecodeThreads()
    {
      bevel_temporal_record_set_decode_threads(0);
    }
  } decode_threads(state.threads);
  const string pk = job.layer + '\n' + job.view;
  unique_ptr<BevelTemporalCache> &cache = state.raw[pk];
  if (!cache) {
    /* C1: no folder scan; only the allowed frames' records are ever opened. */
    cache = make_unique<BevelTemporalCache>(l.cache_dir,
                                            job.layer,
                                            job.view,
                                            l.settings_hash,
                                            l.mode != BEVEL_TEMPORAL_STABLE,
                                            false);
  }
  cache->bevel_refresh(&allowed);
  unique_ptr<BevelFusedCache> &fused = state.fused[pk];
  if (!fused && l.mode == BEVEL_TEMPORAL_BOTH) {
    fused = make_unique<BevelFusedCache>();
  }
  BevelReplayCompute ctx;
  ctx.host_device = state.host_device.get();
  ctx.layer = &l;
  ctx.manifest = &manifest;
  ctx.denoise = [&env](RenderBuffers &buffers, const DenoiseParams &params, string *err) {
    vector<std::pair<RenderBuffers *, const DenoiseParams *>> batch = {{&buffers, &params}};
    return env.denoise_many(batch, err);
  };
  ctx.denoise_many = [&env](vector<std::pair<RenderBuffers *, const DenoiseParams *>> &batch,
                            string *err) { return env.denoise_many(batch, err); };
  ctx.cancelled = [&env] { return env.cancelled(); };
  /* BOTH: the window's missing views first, their denoises in one batch (one bake frame end
   * serves them all). */
  const bool ok = (!fused ||
                   bevel_temporal_replay_prefetch(ctx, *cache, *fused, job.frame, error)) &&
                  bevel_temporal_replay_compute(
                      ctx, *cache, fused.get(), job.frame, l.mode, out, error);
  /* The result outlives the view cache: own the centre's passes (M9 keeps the replay copy-free). */
  if (out.denoised_ref) {
    out.denoised = *out.denoised_ref;
    out.denoised_ref = nullptr;
  }
  cache->release_before(job.frame - l.radius);
  if (fused) {
    fused->release_before(job.frame - l.radius);
  }
  return ok;
}

}  // namespace

void bevel_temporal_overlap_frame_baked(const BevelTemporalBakeLayer &layer)
{
  BevelTemporalOverlap &overlap = BevelTemporalOverlap::get();
  if (!overlap.armed()) {
    return;
  }
  static thread_mutex start_mutex;
  static std::shared_ptr<OverlapState> state;
  const thread_scoped_lock start_lock(start_mutex);
  if (!overlap.started()) {
    state = std::make_shared<OverlapState>();
    state->cache_dir = layer.cache_dir;
    state->manifest_hash = layer.manifest_hash;
    state->layers[layer.layer] = overlap_layer(layer);

    BevelOverlapSetup setup;
    size_t budget = 0;
    overlap.armed_range(
        setup.output_first, setup.output_last, setup.bake_first, setup.bake_last, budget);
    const BevelTemporalReplayLayer &l = state->layers[layer.layer];
    setup.reach = (l.mode == BEVEL_TEMPORAL_BOTH) ? 2 * l.radius : l.radius;
    setup.pairs = layer.expected;
    setup.spill_dir = path_join(layer.cache_dir, "_overlap");
    setup.budget = budget;
    setup.threads = state->threads;
    const std::shared_ptr<OverlapState> st = state;
    setup.compute = [st](const BevelOverlapJob &job,
                         BevelOverlapEnv &env,
                         BevelReplayResult &out,
                         string *error) { return overlap_compute(*st, job, env, out, error); };
    setup.read_baked = [st](set<int> &baked, const bool bake_finished) {
      if (const int delay = bevel_temporal_overlap_test_read_delay_ms()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
      }
      BevelTemporalManifest m;
      bool ok = false;
      /* Not while the bake's writer replaces a manifest (Windows refuses the rename). */
      bevel_temporal_bake_exclusive([&] {
        ok = bevel_temporal_manifest_read_union(st->cache_dir, st->manifest_hash, m, nullptr);
      });
      if (!ok) {
        return false;
      }
      const thread_scoped_lock lock(st->mutex);
      /* C1: during the bake only frames this run wrote count: an earlier run's "complete"
       * frames may be stale and may still be deleted or replaced by this bake. */
      for (const auto &[frame, status] : m.frame_status) {
        if (status == "complete" && (bake_finished || st->written.count(frame))) {
          baked.insert(frame);
        }
      }
      st->allowed = baked;
      st->manifest = std::move(m);
      return true;
    };
    setup.release = [st] {
      st->raw.clear();
      st->fused.clear();
      st->host_device.reset();
    };
    overlap.start(setup);
  }
  else if (state) {
    const thread_scoped_lock lock(state->mutex);
    if (state->layers.count(layer.layer) == 0) {
      state->layers[layer.layer] = overlap_layer(layer);
    }
  }
  if (state) {
    const thread_scoped_lock lock(state->mutex);
    state->written.insert(layer.frame);
  }
  overlap.notify_baked();
}

void bevel_temporal_overlap_serve(Session &session, const bool bake)
{
  /* The serve's denoise releases the enlarged path-state pool like any full-frame denoise: the
   * worker's buffers are on the host, so the denoiser copies them to the device, and the pool's
   * reserve does not hold that copy. */
  BevelTemporalOverlap::get().serve(
      [&session](RenderBuffers &buffers, const DenoiseParams &params, string *error) {
        return bevel_temporal_replay_denoise(session, buffers, params, error);
      },
      bake);
}
/* BEVEL: BV-B5-7 end */

CCL_NAMESPACE_END
