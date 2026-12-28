/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-5 -- temporal bake stage. */

#include "blender/bevel_temporal_bake.h"
#include "blender/bevel_temporal_replay.h" /* BEVEL: BV-B5-7 */

#include <algorithm>
#include <atomic> /* BEVEL: BV-B5-7 */
#include <cmath>
#include <deque>
#include <functional>
#include <limits> /* BEVEL: BV-B5-7 */

#include "BKE_anim_data.hh"
#include "BKE_blender_version.h"
#include "BKE_camera.h"
#include "BKE_main.hh"
#include "BKE_scene.hh"
#include "DNA_camera_types.h"
#include "DNA_scene_types.h"
#include "RNA_access.hh"
#include "RE_engine.h"
#include "RE_pipeline.h"
#include "RNA_prototypes.hh"

#include "device/device.h"

#include "integrator/bevel_temporal_stable.h"
#include "integrator/pass_accessor_cpu.h"

#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "session/buffers.h"
#include "session/session.h"

#include "blender/bevel_temporal_session.h"
#include "blender/sync.h"
#include "blender/util.h"

#include "util/log.h"
#include "util/murmurhash.h"
#include "util/path.h"
#include "util/profiling.h"
#include "util/set.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

/* BEVEL: BV-B5-7 test hook (`bevel_temporal_bake_poison_for_test`): the record of this frame gets
 * NaN, +Inf and -Inf in its denoised Combined (the renderer itself never writes non-finite
 * values: the film clamps them). 0: none. */
std::atomic<int> g_poison_frame = 0;

void poison_denoised_combined(RenderBuffers &buffers)
{
  const BufferParams &params = buffers.params;
  const BufferPass *pass = params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED);
  if (pass == nullptr || pass->offset == PASS_UNUSED || params.width * params.height < 3) {
    return;
  }
  float *buffer = buffers.buffer.data();
  const size_t stride = params.pass_stride;
  buffer[0 * stride + pass->offset + 0] = std::numeric_limits<float>::quiet_NaN();
  buffer[1 * stride + pass->offset + 1] = std::numeric_limits<float>::infinity();
  buffer[2 * stride + pass->offset + 2] = -std::numeric_limits<float>::infinity();
}

/* --------------------------------------------------------------------
 * Scene inputs.
 */

/* "<object>|<camera data>"; empty without a camera. */
string camera_name(const blender::Object *b_ob)
{
  if (b_ob == nullptr) {
    return "";
  }
  string name = string(b_ob->id.name + 2) + "|";
  if (b_ob->data != nullptr) {
    name += b_ob->data->name + 2;
  }
  return name;
}

/* Render camera of every frame of the scene range, timeline markers included. */
map<int, string> scene_cameras(blender::Scene &b_scene)
{
  map<int, string> cameras;
  for (int frame = b_scene.r.sfra; frame <= b_scene.r.efra; frame++) {
    const int time = int(blender::BKE_scene_frame_to_ctime(&b_scene, frame));
    blender::Object *b_ob = blender::BKE_scene_camera_switch_find(&b_scene, time);
    cameras[frame] = camera_name(b_ob ? b_ob : b_scene.camera);
  }
  return cameras;
}

string float_text(const float v)
{
  return string_printf("%.9g", double(v));
}

/* Every `scene.cycles.bevel_*` property as text. */
map<string, string> bevel_props(blender::PointerRNA &cscene)
{
  map<string, string> props;
  blender::CollectionPropertyIterator iter{};
  for (blender::RNA_property_collection_begin(
           &cscene, blender::RNA_struct_iterator_property(cscene.type), &iter);
       iter.valid;
       blender::RNA_property_collection_next(&iter))
  {
    blender::PropertyRNA *prop = static_cast<blender::PropertyRNA *>(iter.ptr.data);
    const string name = blender::RNA_property_identifier(prop);
    if (!string_startswith(name, "bevel_")) {
      continue;
    }
    if (blender::RNA_property_array_check(prop)) {
      /* No array properties among the Bevel settings; listed by name so a new one is noticed. */
      props[name] = "array";
      continue;
    }
    string value;
    switch (blender::RNA_property_type(prop)) {
      case blender::PROP_BOOLEAN:
        value = blender::RNA_property_boolean_get(&cscene, prop) ? "1" : "0";
        break;
      case blender::PROP_INT:
        value = to_string(blender::RNA_property_int_get(&cscene, prop));
        break;
      case blender::PROP_FLOAT:
        value = float_text(blender::RNA_property_float_get(&cscene, prop));
        break;
      case blender::PROP_ENUM: {
        const char *identifier = "";
        blender::RNA_property_enum_identifier(
            nullptr, &cscene, prop, blender::RNA_property_enum_get(&cscene, prop), &identifier);
        value = identifier ? identifier : "";
        break;
      }
      case blender::PROP_STRING:
        value = blender::RNA_property_string_get(&cscene, prop);
        break;
      default:
        continue;
    }
    props[name] = value;
  }
  blender::RNA_property_collection_end(&iter);
  /* BEVEL: BV-B10-6 begin */
  /* `bevel_omm` is swept above. Its debug mode override changes the rendered image (probe modes),
   * so records rebake when it changes. Listed only when non-zero, so files that never set it keep
   * their hash. */
  const int cutout_mode = get_int(cscene, "debug_bevel_cutout_mode");
  if (cutout_mode != 0) {
    props["debug_bevel_cutout_mode"] = to_string(cutout_mode);
  }
  /* BEVEL: BV-B10-6 end */
  return props;
}

/* --------------------------------------------------------------------
 * Passes.
 */

struct BakePass {
  PassType type;
  PassMode mode;
  const char *name;
  /* Needed only for part 1 of the record (the share's light passes; BV-B3-9: Denoising Backward
   * Motion for `bevel_back_z`): dropped from part 0. */
  bool dropped;
};

/* Names as Blender's render passes (blender/sync.cpp `get_known_pass_type`). */
const BakePass BAKE_PASSES[] = {
    {PASS_MOTION, PassMode::NOISY, "Vector", false},
    {PASS_DEPTH, PassMode::NOISY, "Depth", false},
    {PASS_DENOISING_ALBEDO, PassMode::NOISY, "Denoising Albedo", false},
    {PASS_DENOISING_NORMAL, PassMode::NOISY, "Denoising Normal", false},
    {PASS_DENOISING_DEPTH, PassMode::NOISY, "Denoising Depth", false},
    {PASS_COMBINED, PassMode::NOISY, "Noisy Image", false},
    {PASS_GLOSSY_DIRECT, PassMode::NOISY, "Glossy Direct", true},
    {PASS_GLOSSY_INDIRECT, PassMode::NOISY, "Glossy Indirect", true},
    {PASS_GLOSSY_COLOR, PassMode::NOISY, "Glossy Color", true},
    {PASS_TRANSMISSION_DIRECT, PassMode::NOISY, "Transmission Direct", true},
    {PASS_TRANSMISSION_INDIRECT, PassMode::NOISY, "Transmission Indirect", true},
    {PASS_TRANSMISSION_COLOR, PassMode::NOISY, "Transmission Color", true},
    /* BV-B3-9 */
    {PASS_DENOISING_BACKWARD_MOTION, PassMode::NOISY, "Denoising Backward Motion", true},
};

/* A scene pass already provides `bp` (light group passes do not count). Modes matter only for
 * passes that can be denoised (Combined). */
bool scene_has_pass(const Scene *scene, const BakePass &bp)
{
  for (const Pass *pass : scene->passes) {
    if (pass->get_type() != bp.type || !pass->get_lightgroup().empty()) {
      continue;
    }
    if (pass->get_info().support_denoise && pass->get_mode() != bp.mode) {
      continue;
    }
    return true;
  }
  return false;
}

string pass_name(const Pass *pass)
{
  return pass->get_name().empty() ? string(pass_type_as_string(pass->get_type())) :
                                    pass->get_name().string();
}

/* --------------------------------------------------------------------
 * Render-result metadata (BV-B3-7).
 */

void add_cryptomatte(vector<std::pair<string, string>> &metadata,
                     const string &name,
                     const string &manifest)
{
  /* The keys `BlenderSession::stamp_view_layer_metadata` writes. */
  const string identifier = string_printf("%08x",
                                          util_murmur_hash3(name.c_str(), name.length(), 0));
  const string prefix = "cryptomatte/" + identifier.substr(0, 7) + "/";
  metadata.emplace_back(prefix + "name", name);
  metadata.emplace_back(prefix + "hash", "MurmurHash3_32");
  metadata.emplace_back(prefix + "conversion", "uint32_to_float32");
  metadata.emplace_back(prefix + "manifest", manifest);
}

/* --------------------------------------------------------------------
 * Record writing (worker thread).
 */

/* Flips rows of an interleaved image in place (bottom row first <-> top row first). */
void flip_rows_in_place(float *data, const int w, const int h, const int ch)
{
  const size_t row = size_t(w) * ch;
  for (int y = 0; y < h / 2; y++) {
    std::swap_ranges(data + size_t(y) * row, data + size_t(y + 1) * row, data + size_t(h - 1 - y) * row);
  }
}

/* Finalised pixels of `pass` as the output driver reads them, top row first. */
bool finalised_top_first(const RenderBuffers &buffers, const BufferPass &pass, BevelImage &img)
{
  const BufferParams &params = buffers.params;
  const int w = params.width, h = params.height, ch = 3;
  PassAccessor::PassAccessInfo access_info(pass);
  access_info.use_approximate_shadow_catcher = params.use_approximate_shadow_catcher;
  access_info.use_approximate_shadow_catcher_background =
      access_info.use_approximate_shadow_catcher && !params.use_transparent_background;
  const PassAccessorCPU accessor(access_info, params.exposure, params.samples);
  img.width = w;
  img.height = h;
  img.channels = ch;
  img.data.resize(size_t(w) * h * ch);
  const PassAccessor::Destination destination(img.data.data(), ch);
  if (!accessor.get_render_tile_pixels(&buffers, destination)) {
    return false;
  }
  flip_rows_in_place(img.data.data(), w, h, ch);
  return true;
}

/* Reflective share (bottom row first), or empty when a pass is missing. The seven finalised
 * images live only inside this call. */
vector<float> frame_share(const RenderBuffers &buffers)
{
  const BufferParams &params = buffers.params;
  if (params.window_x != 0 || params.window_y != 0 || params.window_width != params.width ||
      params.window_height != params.height || params.samples <= 0)
  {
    return {};
  }
  const PassType types[6] = {PASS_GLOSSY_DIRECT,
                             PASS_GLOSSY_INDIRECT,
                             PASS_GLOSSY_COLOR,
                             PASS_TRANSMISSION_DIRECT,
                             PASS_TRANSMISSION_INDIRECT,
                             PASS_TRANSMISSION_COLOR};
  /* The Combined pass the output shows (the shadow catcher matte when there is one). */
  const BufferPass *combined = params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED);
  BevelImage combined_img, light[6];
  if (combined == nullptr || combined->offset == PASS_UNUSED ||
      !finalised_top_first(buffers, *combined, combined_img))
  {
    return {};
  }
  for (int i = 0; i < 6; i++) {
    const BufferPass *pass = params.find_pass(types[i]);
    if (pass == nullptr || pass->offset == PASS_UNUSED ||
        !finalised_top_first(buffers, *pass, light[i]))
    {
      return {};
    }
  }
  BevelImage share;
  bevel_stable_share(
      combined_img, &light[0], &light[1], &light[2], &light[3], &light[4], &light[5], share);
  if (share.empty()) {
    return {};
  }
  flip_rows_in_place(share.data.data(), share.width, share.height, 1);
  return std::move(share.data);
}

/* BV-B3-9: finalised Denoising Backward Motion .z, bottom row first; empty without it. */
vector<float> frame_back_z(const RenderBuffers &buffers)
{
  const BufferParams &params = buffers.params;
  const BufferPass *pass = params.find_pass(PASS_DENOISING_BACKWARD_MOTION);
  if (pass == nullptr || pass->offset == PASS_UNUSED || params.window_x != 0 ||
      params.window_y != 0 || params.window_width != params.width ||
      params.window_height != params.height || params.samples <= 0)
  {
    return {};
  }
  const PassAccessorCPU accessor(
      PassAccessor::PassAccessInfo(*pass), params.exposure, params.samples);
  const size_t n = size_t(params.width) * params.height;
  vector<float> xyz(n * 3);
  if (!accessor.get_render_tile_pixels(&buffers, PassAccessor::Destination(xyz.data(), 3))) {
    return {};
  }
  vector<float> z(n);
  for (size_t i = 0; i < n; i++) {
    z[i] = xyz[i * 3 + 2];
  }
  return z;
}

/* Removes the passes of `types` from `buffers` in place: kept channels are packed to the front of
 * each pixel and the parameters updated; the allocation is not shrunk. Pixel i is read whole
 * before it is written at i * new_stride <= i * old_stride, so nothing unread is overwritten. */
void drop_passes_in_place(RenderBuffers &buffers, const vector<PassType> &types)
{
  const BufferParams sp = buffers.params;
  BufferParams params = sp;
  params.passes.clear();
  vector<std::pair<int, int>> copies; /* (source offset, components) */
  int offset = 0;
  for (const BufferPass &pass : sp.passes) {
    if (std::find(types.begin(), types.end(), pass.type) != types.end()) {
      continue;
    }
    BufferPass kept = pass;
    if (pass.offset != PASS_UNUSED) {
      const int n = pass.get_info().num_components;
      kept.offset = offset;
      copies.emplace_back(pass.offset, n);
      offset += n;
    }
    params.passes.push_back(kept);
  }
  params.update_passes();

  const size_t num_pixels = size_t(sp.width) * sp.height;
  float *data = buffers.buffer.data();
  vector<float> pixel(params.pass_stride);
  for (size_t i = 0; i < num_pixels; i++) {
    const float *px = data + i * sp.pass_stride;
    float *o = pixel.data();
    for (const auto &[from, n] : copies) {
      std::copy_n(px + from, n, o);
      o += n;
    }
    std::copy(pixel.begin(), pixel.end(), data + i * params.pass_stride);
  }
  buffers.params = params;
}

struct BakeJob {
  BevelTemporalBakeLayer layer;
  string view;
  unique_ptr<RenderBuffers> buffers;
};

bool manifest_owned(const string &path,
                    const string &blend_path,
                    const string &scene,
                    string *why);

/* The process-wide record writer: one worker running queued tasks in order, at most one record in
 * memory. Within a run, only the next frame's copy waits for a record to be written; a run's first
 * frame also waits for the queue (`owned`), which the flush ending the previous run has emptied.
 * (BV-B3-5: at 4K a record takes ~10 s to write; a frame start that waited for it added those
 * seconds to every frame.) */
class RecordWriter {
 public:
  static RecordWriter &get()
  {
    static RecordWriter writer;
    return writer;
  }

  Device *host_device()
  {
    return device_.get();
  }

  /* Every queued task has run. */
  void wait_idle()
  {
    thread_scoped_lock lock(mutex_);
    cond_.wait(lock, [this] { return queue_.empty() && !busy_; });
  }

  /* No record is queued or being written: a frame's buffers may be copied. */
  void wait_records_idle()
  {
    thread_scoped_lock lock(mutex_);
    cond_.wait(lock, [this] { return records_ == 0; });
  }

  void enqueue(unique_ptr<BakeJob> job)
  {
    thread_scoped_lock lock(mutex_);
    cond_.wait(lock, [this] { return records_ == 0; });
    Task task;
    task.is_record = true;
    task.record = std::move(job);
    queue_.push_back(std::move(task));
    records_++;
    cond_.notify_all();
  }

  /* Runs `fn` on the worker after every task queued before it, without waiting. */
  void post(std::function<void()> fn)
  {
    const thread_scoped_lock lock(mutex_);
    Task task;
    task.action = std::move(fn);
    queue_.push_back(std::move(task));
    cond_.notify_all();
  }

  void flush()
  {
    wait_idle();
  }

  /* Runs `fn` on the calling thread once every queued task has run and while no task can start,
   * so manifest reads and updates from the render or session thread never race the worker's. */
  template<typename Fn> void exclusive(const Fn &fn)
  {
    {
      thread_scoped_lock lock(mutex_);
      cond_.wait(lock, [this] { return queue_.empty() && !busy_; });
      busy_ = true;
    }
    try {
      fn();
    }
    catch (const std::exception &e) {
      LOG_ERROR << "Bevel temporal bake: cannot update the manifest: " << e.what();
    }
    {
      const thread_scoped_lock lock(mutex_);
      busy_ = false;
      cond_.notify_all();
    }
  }

  /* BV-B3-7: the manifest at `manifest_path` is absent or of this .blend file and scene (see
   * `manifest_owned`). A positive verdict is kept for the rest of the run (`run_id`), so only a
   * run's first frame waits for the worker; the manifest is the run's own from then on. */
  bool owned(const string &manifest_path,
             const string &blend_path,
             const string &scene,
             const string &run_id,
             string *why)
  {
    const string key = run_id + "\n" + manifest_path + "\n" + blend_path + "\n" + scene;
    {
      const thread_scoped_lock lock(mutex_);
      if (!run_id.empty() && owned_key_ == key) {
        return true;
      }
    }
    bool owned = false;
    exclusive([&] { owned = manifest_owned(manifest_path, blend_path, scene, why); });
    const thread_scoped_lock lock(mutex_);
    owned_key_ = owned ? key : string();
    return owned;
  }

  /* Queued: the frame's records left by an earlier bake are removed and an existing manifest no
   * longer calls the frame complete. Runs before the frame's own records, queued after it.
   * BV-B3-7: the cache's ownership is checked again here, on the worker (free: nothing waits for
   * it); a manifest of another file or scene written since the run's first frame leaves the cache
   * untouched and the frame unrecorded. */
  void clear_frame(const BevelTemporalBakeLayer &layer, const int frame)
  {
    const string manifest_path = layer.manifest_path, cache_dir = layer.cache_dir;
    const string blend_path = layer.blend_path, scene = layer.scene;
    const vector<std::pair<string, string>> expected = layer.expected;
    post([this, manifest_path, cache_dir, blend_path, scene, expected, frame] {
      string why;
      if (!manifest_owned(manifest_path, blend_path, scene, &why)) {
        LOG_ERROR << "Bevel temporal bake: the cache " << cache_dir << " is not this scene's ("
                  << why << "), frame " << frame << " is not recorded";
        skip_ = skip_key(manifest_path, frame);
        return;
      }
      skip_.clear();
      for (const auto &[layer_name, view] : expected) {
        const string path = bevel_temporal_record_path(cache_dir, layer_name, view, frame);
        if (path_exists(path)) {
          path_remove(path);
        }
      }
      BevelTemporalManifest m;
      string error;
      if (!path_exists(manifest_path) || !bevel_temporal_manifest_read(manifest_path, m, &error)) {
        return;
      }
      m.frame_status[frame] = "incomplete";
      /* BV-B3-7: a bake is running: the cache is no longer a finished run's. */
      m.run_finished = false;
      if (!bevel_temporal_manifest_write(manifest_path, m, &error)) {
        LOG_ERROR << "Bevel temporal bake: " << error;
      }
    });
  }

  /* Queued: a record of the frame could not be produced. */
  void mark_failed(const BevelTemporalBakeLayer &layer, const string &failure)
  {
    post([this, layer, failure] {
      if (!skipped(layer)) {
        update_manifest(layer, failure);
      }
    });
  }

  ~RecordWriter()
  {
    {
      const thread_scoped_lock lock(mutex_);
      stop_ = true;
      cond_.notify_all();
    }
    worker_.reset();
  }

 private:
  RecordWriter()
  {
    device_ = Device::create(Device::dummy_device(), stats_, profiler_, true);
    worker_ = make_unique<thread>([this] { run(); });
  }

  void run()
  {
    while (true) {
      unique_ptr<BakeJob> job;
      std::function<void()> action;
      bool is_record = false;
      {
        thread_scoped_lock lock(mutex_);
        /* Not while `exclusive` runs on another thread; queued tasks still run after a stop. */
        cond_.wait(lock, [this] { return !busy_ && (!queue_.empty() || stop_); });
        if (queue_.empty()) {
          return;
        }
        job = std::move(queue_.front().record);
        action = std::move(queue_.front().action);
        is_record = queue_.front().is_record;
        queue_.pop_front();
        busy_ = true;
      }
      if (!is_record) {
        try {
          action();
        }
        catch (const std::exception &e) {
          LOG_ERROR << "Bevel temporal bake: cannot update the cache: " << e.what();
        }
        catch (...) {
          LOG_ERROR << "Bevel temporal bake: cannot update the cache";
        }
        const thread_scoped_lock lock(mutex_);
        busy_ = false;
        cond_.notify_all();
        continue;
      }
      /* A failure (out of memory included) costs this record only, never the render. */
      string failure;
      try {
        if (job && !skipped(job->layer)) {
          write(*job);
        }
      }
      catch (const std::exception &e) {
        failure = e.what();
      }
      catch (...) {
        failure = "unknown error";
      }
      if (!failure.empty()) {
        LOG_ERROR << "Bevel temporal bake: frame " << job->layer.frame << " of "
                  << job->layer.layer << " not recorded: " << failure;
        job->buffers.reset();
        try {
          update_manifest(job->layer, failure);
        }
        catch (...) {
          LOG_ERROR << "Bevel temporal bake: cannot update the manifest";
        }
      }
      job.reset();
      {
        const thread_scoped_lock lock(mutex_);
        records_--;
        busy_ = false;
        cond_.notify_all();
      }
    }
  }

  static string skip_key(const string &manifest_path, const int frame)
  {
    return manifest_path + "\n" + to_string(frame);
  }

  /* The frame's cache was found foreign by its `clear_frame`: nothing of it is written. Worker
   * thread only. */
  bool skipped(const BevelTemporalBakeLayer &layer) const
  {
    return !skip_.empty() && skip_ == skip_key(layer.manifest_path, layer.frame);
  }

  void write(BakeJob &job)
  {
    const BevelTemporalBakeLayer &layer = job.layer;
    RenderBuffers &buffers = *job.buffers;

    /* Share and back_z first (they need the light and backward motion passes), then drop those
     * passes in place, so the frame is held once while it is encoded. */
    const vector<float> share = frame_share(buffers);
    const vector<float> back_z = frame_back_z(buffers);
    vector<PassType> dropped = layer.dropped;
    if (layer.denoise.passes & DENOISER_PASS_BACKWARD_MOTION) {
      /* The denoiser reads it (DLSS): the replay's denoise needs it in the record. */
      dropped.erase(std::remove(dropped.begin(), dropped.end(), PASS_DENOISING_BACKWARD_MOTION),
                    dropped.end());
    }
    if (!dropped.empty()) {
      drop_passes_in_place(buffers, dropped);
    }
    /* BEVEL: BV-B5-7 test hook. */
    if (const int poison = g_poison_frame.load()) {
      if (poison == layer.frame) {
        poison_denoised_combined(buffers);
      }
    }

    BevelTemporalRecordInfo info;
    info.frame = layer.frame;
    info.layer = layer.layer;
    info.view = job.view;
    info.camera = layer.camera;
    info.settings_hash = layer.settings_hash;
    info.complete = true;
    info.samples = buffers.params.samples;
    info.dof_focus_distance = layer.dof_focus_distance;
    info.dof_coc_scale = layer.dof_coc_scale;
    info.motion_shutter_time = layer.motion_shutter_time;
    info.metadata = layer.metadata;

    const string path = bevel_temporal_record_path(
        layer.cache_dir, layer.layer, job.view, layer.frame);
    string error;
    const bool ok = bevel_temporal_record_write(
        path, buffers, layer.denoise, share, info, &error, back_z);
    job.buffers.reset();
    if (!ok) {
      LOG_ERROR << "Bevel temporal bake: " << error;
    }
    else {
      LOG_INFO << "Bevel temporal bake: wrote " << path;
    }
    update_manifest(layer, ok ? string() : error);
    /* BEVEL: BV-B5-7: the overlap worker reads the manifest again. */
    bevel_temporal_overlap_frame_baked(layer);
  }

  /* Every record the frame needs is on disk, complete, of this frame. */
  static bool frame_complete(const BevelTemporalBakeLayer &layer)
  {
    for (const auto &[layer_name, view] : layer.expected) {
      const string path = bevel_temporal_record_path(
          layer.cache_dir, layer_name, view, layer.frame);
      BevelTemporalRecordInfo info;
      if (!path_exists(path) || !bevel_temporal_record_read_info(path, info, nullptr) ||
          !info.complete || info.frame != layer.frame || info.samples <= 0)
      {
        return false;
      }
    }
    return !layer.expected.empty();
  }

  /* Frame status: "complete" once every expected (layer, view) record is written, "failed: <why>"
   * after a failed record (kept until the frame completes), else "incomplete". */
  void update_manifest(const BevelTemporalBakeLayer &layer, const string &failure)
  {
    BevelTemporalManifest m;
    string error;
    if (!path_exists(layer.manifest_path) ||
        !bevel_temporal_manifest_read(layer.manifest_path, m, &error) ||
        m.settings_hash != layer.manifest_hash)
    {
      m = BevelTemporalManifest();
    }
    m.settings_hash = layer.manifest_hash;
    m.blend_path = layer.blend_path;
    m.scene = layer.scene;
    m.blend_mtime = layer.blend_mtime;
    m.frame_start = layer.frame_start;
    m.frame_end = layer.frame_end;
    m.build_hash = layer.build_hash;
    /* BV-B3-7: the run marker of the bake writing it. */
    m.run_id = layer.run_id;
    m.run_finished = false;
    for (const auto &record : layer.expected) {
      if (std::find(m.records.begin(), m.records.end(), record) == m.records.end()) {
        m.records.push_back(record);
      }
    }
    string &status = m.frame_status[layer.frame];
    if (!failure.empty()) {
      status = "failed: " + failure;
    }
    else if (frame_complete(layer)) {
      status = "complete";
    }
    else if (!string_startswith(status, "failed")) {
      status = "incomplete";
    }
    if (!bevel_temporal_manifest_write(layer.manifest_path, m, &error)) {
      LOG_ERROR << "Bevel temporal bake: " << error;
    }
  }

  Stats stats_;
  Profiler profiler_;
  unique_ptr<Device> device_;

  thread_mutex mutex_;
  thread_condition_variable cond_;
  /* A record to write (counted in `records_`), or an action. */
  struct Task {
    bool is_record = false;
    unique_ptr<BakeJob> record;
    std::function<void()> action;
  };
  /* `skip_key` of the frame `clear_frame` last found in a foreign cache; worker thread only. */
  string skip_;
  std::deque<Task> queue_;
  /* Records queued or being written. */
  int records_ = 0;
  /* A task or `exclusive` runs. */
  bool busy_ = false;
  /* `owned`: the run, manifest, file and scene last found to own the cache. */
  string owned_key_;
  bool stop_ = false;

  unique_ptr<thread> worker_;
};

/* The writer exists only once a bake has written; flushing never starts it. */
bool g_writer_started = false;
thread_mutex g_writer_mutex;

RecordWriter &writer()
{
  const thread_scoped_lock lock(g_writer_mutex);
  g_writer_started = true;
  return RecordWriter::get();
}

/* `RecordWriter::mark_failed` from the render thread: an allocation failure (likely right after a
 * failed copy) is logged, never thrown into the render. */
void mark_failed_noexcept(RecordWriter &w,
                          const BevelTemporalBakeLayer &layer,
                          const char *failure)
{
  try {
    w.mark_failed(layer, failure);
  }
  catch (const std::exception &e) {
    LOG_ERROR << "Bevel temporal bake: frame " << layer.frame << " of " << layer.layer
              << " not recorded (" << failure << "), the manifest is not updated: " << e.what();
  }
}

/* BV-B3-7: the manifest at `path` is absent, or a temporal manifest of this .blend file and
 * scene. Otherwise (another file or scene, unreadable, not a temporal manifest) `why` says so and
 * the bake must neither delete records nor write the manifest. */
bool manifest_owned(const string &path,
                    const string &blend_path,
                    const string &scene,
                    string *why)
{
  if (!path_exists(path)) {
    return true;
  }
  BevelTemporalManifest m;
  if (!bevel_temporal_manifest_read(path, m, why)) {
    return false;
  }
  if (m.blend_path != blend_path || m.scene != scene) {
    *why = "it belongs to " + (m.blend_path.empty() ? string("an unsaved file") : m.blend_path) +
           ", scene \"" + m.scene + "\"";
    return false;
  }
  return true;
}

}  // namespace

/* --------------------------------------------------------------------
 * BlenderSync.
 */

BevelTemporalInputs BlenderSync::bevel_temporal_inputs(blender::ViewLayer &b_view_layer,
                                                       const bool background,
                                                       const DeviceInfo &denoise_device_info,
                                                       string *camera,
                                                       float *dof_focus_distance,
                                                       float *dof_coc_scale,
                                                       float *motion_shutter_time)
{
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  BevelTemporalInputs in = {};
  in.bevel_mode = (get_enum(cscene, "bevel_mode", 2, 0) == 0);
  in.background = background;
  in.preview = (b_engine->flag & blender::RE_ENGINE_PREVIEW) != 0;
  in.baking = (b_bake_target != nullptr);
  in.animation = (b_engine->flag & blender::RE_ENGINE_ANIMATION) != 0;
  in.frame_step = b_scene->r.frame_step;
  in.stage = bevel_temporal_stage();

  blender::Object *b_camera_ob = get_camera_object(nullptr, nullptr);
  if (in.bevel_mode && background) {
    in.denoise_use =
        get_denoise_params(*b_scene, &b_view_layer, background, denoise_device_info).use;
    in.motion_blur = (b_view_layer.layflag & blender::SCE_LAY_MOTION_BLUR) != 0 &&
                     (b_scene->r.mode & blender::R_MBLUR) != 0;
    blender::ID *b_camera_data = b_camera_ob ? b_camera_ob->data : nullptr;
    in.panorama = b_camera_data && b_camera_data->id_type() == blender::ID_CA &&
                  blender::id_cast<blender::Camera &>(*b_camera_data).type == blender::CAM_PANO;
    blender::PointerRNA view_layer_rna_ptr = RNA_pointer_create_id_subdata(
        b_scene->id, blender::RNA_ViewLayer, &b_view_layer);
    blender::PointerRNA crl = RNA_pointer_get(&view_layer_rna_ptr, "cycles");
    in.shadow_catcher_pass = get_boolean(crl, "use_pass_shadow_catcher");
  }
  if (camera) {
    *camera = camera_name(b_camera_ob);
  }
  if (dof_focus_distance) {
    *dof_focus_distance = 0.0f;
  }
  if (dof_coc_scale) {
    *dof_coc_scale = 0.0f;
  }
  if (motion_shutter_time) {
    *motion_shutter_time = in.motion_blur ? std::max(b_scene->r.motion_blur_shutter, 0.0f) : 0.0f;
  }
  if (dof_focus_distance && dof_coc_scale && b_camera_ob != nullptr &&
      b_camera_ob->data != nullptr && b_camera_ob->data->id_type() == blender::ID_CA)
  {
    const blender::Camera &b_cam = blender::id_cast<const blender::Camera &>(*b_camera_ob->data);
    if (b_cam.type == blender::CAM_PERSP && (b_cam.dof.flag & blender::CAM_DOF_ENABLED) &&
        b_cam.dof.aperture_fstop > 0.0f && b_cam.lens > 0.0f)
    {
      const float focus_dist = blender::BKE_camera_object_dof_distance(b_camera_ob);
      const float f_m = b_cam.lens * 1e-3f;
      if (std::isfinite(focus_dist) && focus_dist > f_m + 1e-4f) {
        const float a_m = f_m / b_cam.dof.aperture_fstop;
        const int rw = render_resolution_x(b_scene->r);
        const int rh = render_resolution_y(b_scene->r);
        float sensor_m = 0.0f;
        float ref_px = 0.0f;
        if (b_cam.sensor_fit == blender::CAMERA_SENSOR_FIT_VERT) {
          sensor_m = b_cam.sensor_y * 1e-3f;
          ref_px = float(rh);
        }
        else if (b_cam.sensor_fit == blender::CAMERA_SENSOR_FIT_HOR) {
          sensor_m = b_cam.sensor_x * 1e-3f;
          ref_px = float(rw);
        }
        else {
          sensor_m = b_cam.sensor_x * 1e-3f;
          ref_px = float(std::max(rw, rh));
        }
        if (sensor_m > 1e-6f && ref_px > 0.0f) {
          const float px_per_m = ref_px / sensor_m;
          const float coc_scale = (f_m / std::max(focus_dist - f_m, 1e-4f)) * a_m * px_per_m;
          if (std::isfinite(coc_scale) && coc_scale > 0.0f) {
            *dof_focus_distance = focus_dist;
            *dof_coc_scale = coc_scale;
          }
        }
      }
    }
  }
  return in;
}

/* --------------------------------------------------------------------
 * Settings hash inputs, shared with the replay.
 */

void bevel_temporal_hash_inputs(blender::Scene &b_scene,
                                blender::ViewLayer &b_view_layer,
                                const bool background,
                                const SessionParams &session_params,
                                BevelTemporalHashInputs &h)
{
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  h = BevelTemporalHashInputs();
  h.width = render_resolution_x(b_scene.r);
  h.height = render_resolution_y(b_scene.r);
  h.use_border = (b_scene.r.mode & blender::R_BORDER) != 0;
  h.use_crop_to_border = (b_scene.r.mode & blender::R_CROP) != 0;
  h.border_min_x = b_scene.r.border.xmin;
  h.border_min_y = b_scene.r.border.ymin;
  h.border_max_x = b_scene.r.border.xmax;
  h.border_max_y = b_scene.r.border.ymax;

  /* The view layer's sample count as `BlenderSession::render` resolves it
   * (`BlenderSync::sync_view_layer`). */
  h.samples = session_params.samples;
  const int use_layer_samples = get_enum(cscene, "use_layer_samples");
  if (use_layer_samples != 2) {
    const int layer_samples = b_view_layer.samples;
    const bool bound = (use_layer_samples == 1);
    if (layer_samples != 0 && (!bound || layer_samples < h.samples)) {
      h.samples = layer_samples;
    }
  }

  h.use_adaptive_sampling = get_boolean(cscene, "use_adaptive_sampling");
  h.adaptive_threshold = get_float(cscene, "adaptive_threshold");
  h.adaptive_min_samples = get_int(cscene, "adaptive_min_samples");
  /* Classic Blender scenes (including official OpenData `classroom/main.blend`) animate
   * `cycles.seed` via an Action FCurve, NLA strip, or `#frame` driver instead of
   * `use_animated_seed`. Hashing the per-frame evaluated seed changes `manifest_hash` every frame
   * and wipes `manifest.json` mid-bake, so use a constant sentinel (-1) when animated. */
  const bool seed_animated = blender::bke::animdata::prop_is_animated(
      b_scene.adt, "cycles.seed", 0);
  h.seed = seed_animated ? -1 : get_int(cscene, "seed");
  h.denoise = BlenderSync::get_denoise_params(
      b_scene, &b_view_layer, background, session_params.denoise_device);
  h.cameras = scene_cameras(b_scene);
  h.mode = get_enum_identifier(cscene, "bevel_temporal_mode");
  h.radius = get_int(cscene, "bevel_temporal_radius");
  const bool scene_mblur = (b_scene.r.mode & blender::R_MBLUR) != 0;
  h.use_motion_blur = scene_mblur && ((b_view_layer.layflag & blender::SCE_LAY_MOTION_BLUR) != 0);
  if (scene_mblur) {
    h.motion_blur_shutter = b_scene.r.motion_blur_shutter;
    h.motion_blur_position = b_scene.r.motion_blur_position;
    h.rolling_shutter_type = get_enum(cscene,
                                      "rolling_shutter_type",
                                      Camera::ROLLING_SHUTTER_NUM_TYPES,
                                      Camera::ROLLING_SHUTTER_NONE);
    h.rolling_shutter_duration = get_float(cscene, "rolling_shutter_duration");
  }
  h.bevel_props = bevel_props(cscene);
}

DenoiseParams bevel_temporal_scene_denoise(blender::Scene &b_scene,
                                           const bool background,
                                           const SessionParams &session_params)
{
  return BlenderSync::get_denoise_params(
      b_scene, nullptr, background, session_params.denoise_device);
}

void bevel_temporal_layer_hashes(const BevelTemporalHashInputs &layer_inputs,
                                 const int scene_samples,
                                 const DenoiseParams &scene_denoise,
                                 const vector<string> &record_passes,
                                 string &manifest_hash,
                                 string &record_hash,
                                 const bool scene_motion_blur)
{
  BevelTemporalHashInputs h = layer_inputs;
  h.passes = record_passes;
  record_hash = bevel_temporal_settings_hash(h);
  h.passes.clear();
  h.samples = scene_samples;
  h.denoise = scene_denoise;
  h.use_motion_blur = scene_motion_blur;
  manifest_hash = bevel_temporal_settings_hash(h);
}

vector<string> bevel_temporal_record_passes(const Scene *scene)
{
  vector<PassType> dropped;
  vector<string> added;
  for (const BakePass &bp : BAKE_PASSES) {
    if (scene_has_pass(scene, bp)) {
      continue;
    }
    if (bp.dropped) {
      dropped.push_back(bp.type);
    }
    else {
      added.push_back(bp.name);
    }
  }
  /* Every pass of a dropped type leaves the record (`drop_passes_in_place`). */
  vector<string> names;
  for (const Pass *pass : scene->passes) {
    if (std::find(dropped.begin(), dropped.end(), pass->get_type()) == dropped.end()) {
      names.push_back(pass_name(pass));
    }
  }
  names.insert(names.end(), added.begin(), added.end());
  return names;
}

/* --------------------------------------------------------------------
 * Bake state.
 */

bool BevelTemporalBake::setup_layer(BlenderSync &sync,
                                    Scene *scene,
                                    blender::RenderEngine &b_engine,
                                    blender::Main &b_data,
                                    blender::Scene &b_scene,
                                    blender::ViewLayer &b_view_layer,
                                    const bool background,
                                    const SessionParams &session_params)
{
  const string name = b_view_layer.name;
  const int frame = b_scene.r.cfra;

  /* BEVEL: BV-MB-TEMPORAL begin */
  if (scene) {
    scene->bevel_temporal_motion_pass = false;
  }
  /* BEVEL: BV-MB-TEMPORAL end */

  bool new_frame;
  {
    const thread_scoped_lock lock(mutex_);
    new_frame = !have_frame_ || frame_ != frame;
    if (new_frame) {
      layers_.clear();
      expected_.clear();
      frame_ = frame;
      have_frame_ = true;
    }
    layers_.erase(name);
  }

  /* Fast path for every render outside a bake. */
  if (bevel_temporal_stage() != BEVEL_TEMPORAL_BAKE) {
    return false;
  }

  BevelTemporalBakeLayer layer;
  const BevelTemporalInputs inputs = sync.bevel_temporal_inputs(b_view_layer,
                                                                background,
                                                                session_params.denoise_device,
                                                                &layer.camera,
                                                                &layer.dof_focus_distance,
                                                                &layer.dof_coc_scale,
                                                                &layer.motion_shutter_time);
  layer.manifest_path = string(bevel_temporal_manifest_path());
  layer.cache_dir = path_dirname(layer.manifest_path);
  layer.run_id = bevel_temporal_run_id();

  /* Entering a frame of a bake run: the frame needs one record per (view layer, view) Blender
   * renders. */
  const bool bake_run = inputs.bevel_mode && inputs.background && inputs.animation &&
                        !inputs.preview && !inputs.baking && !layer.manifest_path.empty();
  if (new_frame && bake_run) {
    vector<std::pair<string, string>> expected;
    if (blender::RenderResult *b_full = RE_engine_get_result(&b_engine)) {
      for (const blender::RenderLayer &b_layer : b_full->layers) {
        for (const blender::RenderView &b_view : b_full->views) {
          expected.emplace_back(b_layer.name, b_view.name);
        }
      }
    }
    const thread_scoped_lock lock(mutex_);
    expected_ = std::move(expected);
    cleared_ = false;
    foreign_ = false;
  }

  if (!bevel_temporal_activation(inputs, nullptr) || inputs.stage != BEVEL_TEMPORAL_BAKE) {
    return false;
  }
  if (layer.manifest_path.empty()) {
    LOG_ERROR << "Bevel temporal bake: no manifest path, nothing is recorded";
    return false;
  }

  layer.blend_path = blender::BKE_main_blendfile_path(&b_data);
  layer.scene = b_scene.id.name + 2;

  /* First baked layer of the frame: records of the frame left by an earlier bake are removed and
   * the frame is marked incomplete, so it counts as complete only once this run has written all
   * of its records. BV-B3-7: only in a cache whose manifest is absent or of this file and scene;
   * a foreign cache is never touched. */
  bool clear, foreign;
  {
    const thread_scoped_lock lock(mutex_);
    layer.expected = expected_;
    clear = !cleared_;
    cleared_ = true;
    foreign = foreign_;
  }
  if (clear) {
    RecordWriter &w = writer();
    string why;
    foreign = !w.owned(layer.manifest_path, layer.blend_path, layer.scene, layer.run_id, &why);
    if (foreign) {
      LOG_ERROR << "Bevel temporal bake: the cache " << layer.cache_dir
                << " is not this scene's (" << why << "), frame " << frame << " is not recorded";
      const thread_scoped_lock lock(mutex_);
      foreign_ = true;
    }
    else {
      /* Queued, not waited for: the previous frame's record may still be being written. */
      try {
        w.clear_frame(layer, frame);
      }
      catch (const std::exception &e) {
        /* Out of memory: no layer of the frame is recorded, the render goes on. */
        LOG_ERROR << "Bevel temporal bake: frame " << frame << " is not recorded: " << e.what();
        const thread_scoped_lock lock(mutex_);
        foreign_ = true;
        return false;
      }
    }
  }
  if (foreign) {
    return false;
  }

  /* BEVEL: BV-MB-TEMPORAL begin */
  if (scene) {
    scene->bevel_temporal_motion_pass = inputs.motion_blur;
  }
  /* BEVEL: BV-MB-TEMPORAL end */

  /* Passes the records and the share need, when the view layer lacks them. */
  layer.record_passes = bevel_temporal_record_passes(scene);
  for (const BakePass &bp : BAKE_PASSES) {
    if (scene_has_pass(scene, bp)) {
      continue;
    }
    Pass *pass = scene->create_node<Pass>();
    pass->set_type(bp.type);
    pass->set_mode(bp.mode);
    pass->set_name(ustring(bp.name));
    if (bp.dropped) {
      layer.dropped.push_back(bp.type);
    }
  }

  layer.layer = name;
  layer.frame = frame;
  layer.frame_start = b_scene.r.sfra;
  layer.frame_end = b_scene.r.efra;
  layer.blend_mtime = layer.blend_path.empty() ? 0 :
                                                 int64_t(path_modified_time(layer.blend_path));
  layer.build_hash = string("Blender ") + blender::BKE_blender_version_string();
  bevel_temporal_hash_inputs(b_scene, b_view_layer, background, session_params, layer.hash_inputs);
  layer.scene_samples = session_params.samples;
  layer.scene_denoise = bevel_temporal_scene_denoise(b_scene, background, session_params);
  layer.scene_motion_blur = (b_scene.r.mode & blender::R_MBLUR) != 0;

  const thread_scoped_lock lock(mutex_);
  layers_[name] = std::move(layer);
  return true;
}

bool BevelTemporalBake::use_bake_driver() const
{
  const thread_scoped_lock lock(mutex_);
  return !layers_.empty();
}

void BevelTemporalBake::capture_view(Scene *scene, const string &layer)
{
  const thread_scoped_lock lock(mutex_);
  auto it = layers_.find(layer);
  if (it == layers_.end() || !it->second.settings_hash.empty()) {
    return;
  }
  BevelTemporalBakeLayer &l = it->second;
  l.denoise = scene->integrator->get_denoise_params();

  bevel_temporal_layer_hashes(l.hash_inputs,
                              l.scene_samples,
                              l.scene_denoise,
                              l.record_passes,
                              l.manifest_hash,
                              l.settings_hash,
                              l.scene_motion_blur);

  /* The cryptomatte metadata the frame's output gets (`stamp_view_layer_metadata`), from the
   * synchronized scene; the replay, which never synchronizes, restores it. */
  l.metadata.clear();
  const int crypto = scene->film->get_cryptomatte_passes();
  if (crypto & CRYPT_OBJECT) {
    add_cryptomatte(l.metadata,
                    layer + ".CryptoObject",
                    scene->object_manager->get_cryptomatte_objects(scene));
  }
  if (crypto & CRYPT_MATERIAL) {
    add_cryptomatte(l.metadata,
                    layer + ".CryptoMaterial",
                    scene->shader_manager->get_cryptomatte_materials(scene));
  }
  if (crypto & CRYPT_ASSET) {
    add_cryptomatte(l.metadata,
                    layer + ".CryptoAsset",
                    scene->object_manager->get_cryptomatte_assets(scene));
  }
}

bool BevelTemporalBake::find_layer(const string &layer, BevelTemporalBakeLayer &out) const
{
  const thread_scoped_lock lock(mutex_);
  auto it = layers_.find(layer);
  if (it == layers_.end() || it->second.settings_hash.empty()) {
    return false;
  }
  out = it->second;
  return true;
}

/* --------------------------------------------------------------------
 * Output driver.
 */

BevelTemporalBakeDriver::BevelTemporalBakeDriver(unique_ptr<OutputDriver> inner,
                                                 Session &session,
                                                 const BevelTemporalBake &bake)
    : inner_(std::move(inner)), session_(session), bake_(bake)
{
}

void BevelTemporalBakeDriver::write_render_tile(const Tile &tile)
{
  inner_->write_render_tile(tile);

  /* Only the final full frame of a render that ran to the end. */
  const bool full_frame = tile.offset.x == 0 && tile.offset.y == 0 &&
                          tile.size.x == tile.full_size.x && tile.size.y == tile.full_size.y;
  /* The stage, not `bevel_temporal_bake_active()`: that one belongs to the sync thread. */
  if (!full_frame || bevel_temporal_stage() != BEVEL_TEMPORAL_BAKE) {
    return;
  }
  unique_ptr<BakeJob> job = make_unique<BakeJob>();
  if (!bake_.find_layer(tile.layer, job->layer)) {
    return;
  }
  job->view = tile.view;
  if (session_.progress.get_cancel() || session_.progress.get_error()) {
    LOG_INFO << "Bevel temporal bake: frame " << job->layer.frame << " of " << tile.layer
             << " not recorded, its render was cancelled or failed";
    return;
  }

  RecordWriter &w = writer();
  /* One copy at a time: the previous frame's record is written first. */
  w.wait_records_idle();
  bool copied = false;
  try {
    job->buffers = make_unique<RenderBuffers>(w.host_device());
    copied = session_.bevel_copy_final_buffers(job->buffers.get());
  }
  catch (const std::exception &e) {
    LOG_ERROR << "Bevel temporal bake: " << e.what();
  }
  if (!copied) {
    LOG_ERROR << "Bevel temporal bake: cannot copy the render buffers of frame "
              << job->layer.frame << ", layer " << tile.layer;
    job->buffers.reset();
    mark_failed_noexcept(w, job->layer, "cannot copy the render buffers");
    return;
  }
  if (job->buffers->params.samples <= 0) {
    job->buffers.reset();
    mark_failed_noexcept(w, job->layer, "no samples rendered");
    return;
  }
  w.enqueue(std::move(job));
}

bool BevelTemporalBakeDriver::update_render_tile(const Tile &tile)
{
  return inner_->update_render_tile(tile);
}

bool BevelTemporalBakeDriver::read_render_tile(const Tile &tile)
{
  return inner_->read_render_tile(tile);
}

void bevel_temporal_bake_flush()
{
  {
    const thread_scoped_lock lock(g_writer_mutex);
    if (!g_writer_started) {
      return;
    }
  }
  RecordWriter::get().flush();
}

/* BEVEL: BV-B5-7 begin */
void bevel_temporal_bake_poison_for_test(const int frame)
{
  g_poison_frame = frame;
}

void bevel_temporal_bake_exclusive(const std::function<void()> &fn)
{
  {
    const thread_scoped_lock lock(g_writer_mutex);
    if (!g_writer_started) {
      fn();
      return;
    }
  }
  RecordWriter::get().exclusive(fn);
}
/* BEVEL: BV-B5-7 end */

CCL_NAMESPACE_END
