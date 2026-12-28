/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-4 -- temporal records, manifest and the camera-aware window. */

#include "integrator/bevel_temporal_record.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem> /* BEVEL: BV-B5-7 */

#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>

#include "device/device.h"
#include "integrator/pass_accessor_cpu.h"
#include "session/buffers.h"
#include "session/tile.h"

#include "util/log.h"
#include "util/md5.h"
#include "util/path.h"
#include "util/profiling.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

const char *ATTR_VERSION = "bevel.temporal.version";
const char *ATTR_FRAME = "bevel.temporal.frame";
const char *ATTR_LAYER = "bevel.temporal.layer";
const char *ATTR_VIEW = "bevel.temporal.view";
const char *ATTR_CAMERA = "bevel.temporal.camera";
const char *ATTR_HASH = "bevel.temporal.settings_hash";
const char *ATTR_COMPLETE = "bevel.temporal.complete";
const char *ATTR_SAMPLES = "bevel.temporal.samples";
const char *ATTR_DOF_FOCUS_DISTANCE = "bevel.temporal.dof_focus_distance";
const char *ATTR_DOF_COC_SCALE = "bevel.temporal.dof_coc_scale";
const char *ATTR_MOTION_SHUTTER_TIME = "bevel.temporal.motion_shutter_time";
/* BV-B3-7: prefix of the render-result metadata attributes. */
const char *ATTR_METADATA_PREFIX = "bevel.temporal.metadata.";
const char *SHARE_CHANNEL = "bevel_share";
/* BV-B3-9: finalised Denoising Backward Motion .z. */
const char *BACK_Z_CHANNEL = "bevel_back_z";
constexpr int RECORD_VERSION = 1;

/* A HALF channel holding a finite value above this is stored FLOAT for the frame. */
constexpr float HALF_LIMIT = 60000.0f;
/* Temporary files of a record older than this are left over from a crash. */
constexpr std::time_t STALE_TMP_SECONDS = 600;

void set_error(string *error, const string &message)
{
  if (error) {
    *error = message;
  }
}

/* Passes kept in full precision: depth and position, integer ids, Cryptomatte hashes and
 * sample counts. */
bool pass_stored_float(const PassType type)
{
  switch (type) {
    case PASS_DEPTH:
    case PASS_DENOISING_DEPTH:
    case PASS_POSITION:
    case PASS_OBJECT_ID:
    case PASS_MATERIAL_ID:
    case PASS_CRYPTOMATTE:
    case PASS_SAMPLE_COUNT:
    case PASS_SHADOW_CATCHER_SAMPLE_COUNT:
    case PASS_VOLUME_MAJORANT_SAMPLE_COUNT:
      return true;
    default:
      return false;
  }
}

/* Letters, digits and '-' stay; every other byte becomes `_XX` (hex), so names never contain
 * the '.' separator and distinct names stay distinct. */
string encode_name(const string &name)
{
  string out;
  for (const unsigned char c : name) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
      out += char(c);
    }
    else {
      out += string_printf("_%02X", unsigned(c));
    }
  }
  return out;
}

string record_prefix(const string &layer, const string &view)
{
  return encode_name(layer) + "." + encode_name(view) + ".";
}

/* `<stem>` of a record path `<stem>.exr`. */
string record_stem(const string &path)
{
  return string_endswith(path, ".exr") ? path.substr(0, path.size() - 4) : path;
}

/* Frame number of a record file name of (layer, view), or false for any other file. */
bool parse_record_name(const string &name, const string &prefix, int *frame)
{
  if (!string_startswith(name, prefix) || !string_endswith(name, ".exr") ||
      name.size() <= prefix.size() + 4)
  {
    return false;
  }
  const string middle = name.substr(prefix.size(), name.size() - prefix.size() - 4);
  size_t i = (middle[0] == '-') ? 1 : 0;
  if (i >= middle.size()) {
    return false;
  }
  for (; i < middle.size(); i++) {
    if (middle[i] < '0' || middle[i] > '9') {
      return false;
    }
  }
  *frame = std::atoi(middle.c_str());
  /* Only the canonical spelling (zero padded) is a record. */
  return string_printf("%06d", *frame) == middle;
}

void remove_stale_temporaries(const string &path)
{
  const string dir = path_dirname(path);
  const string stem = path_filename(record_stem(path)) + ".";
  std::vector<std::string> files;
  if (!OIIO::Filesystem::get_directory_entries(dir.empty() ? "." : dir, files)) {
    return;
  }
  const std::time_t now = std::time(nullptr);
  for (const std::string &file : files) {
    const string name = path_filename(file);
    if (!string_startswith(name, stem) || !string_endswith(name, ".tmp.exr")) {
      continue;
    }
    const string full = path_join(dir, name);
    if (now - OIIO::Filesystem::last_write_time(full) >= STALE_TMP_SECONDS) {
      std::string err;
      OIIO::Filesystem::remove(full, err);
    }
  }
}

bool info_from_spec(const ImageSpec &spec,
                    const string &path,
                    BevelTemporalRecordInfo &info,
                    string *error)
{
  if (spec.get_int_attribute(ATTR_VERSION, 0) != RECORD_VERSION) {
    set_error(error, path + " is not a Bevel temporal record");
    return false;
  }
  info.frame = spec.get_int_attribute(ATTR_FRAME, 0);
  info.layer = spec.get_string_attribute(ATTR_LAYER, "");
  info.view = spec.get_string_attribute(ATTR_VIEW, "");
  info.camera = spec.get_string_attribute(ATTR_CAMERA, "");
  info.settings_hash = spec.get_string_attribute(ATTR_HASH, "");
  info.complete = spec.get_int_attribute(ATTR_COMPLETE, 0) != 0;
  info.samples = spec.get_int_attribute(ATTR_SAMPLES, 0);
  const float dof_fd = spec.get_float_attribute(ATTR_DOF_FOCUS_DISTANCE, 0.0f);
  const float dof_cs = spec.get_float_attribute(ATTR_DOF_COC_SCALE, 0.0f);
  const float mb_shutter = spec.get_float_attribute(ATTR_MOTION_SHUTTER_TIME, 0.0f);
  info.dof_focus_distance = (std::isfinite(dof_fd) && dof_fd > 0.0f) ? dof_fd : 0.0f;
  info.dof_coc_scale = (std::isfinite(dof_cs) && dof_cs > 0.0f) ? dof_cs : 0.0f;
  info.motion_shutter_time = (std::isfinite(mb_shutter) && mb_shutter > 0.0f) ? mb_shutter : 0.0f;
  info.metadata.clear();
  const string prefix = ATTR_METADATA_PREFIX;
  for (const OIIO::ParamValue &attr : spec.extra_attribs) {
    const string name = attr.name().string();
    if (string_startswith(name, prefix) && attr.type() == TypeDesc::STRING) {
      info.metadata.emplace_back(name.substr(prefix.size()), attr.get_string());
    }
  }
  return true;
}

/* Bottom-row-first -> top-row-first. */
void flip_rows(const vector<float> &src, const int w, const int h, const int ch, BevelImage &dst)
{
  dst.width = w;
  dst.height = h;
  dst.channels = ch;
  dst.data.resize(size_t(w) * h * ch);
  const size_t row = size_t(w) * ch;
  for (int y = 0; y < h; y++) {
    std::copy_n(src.data() + size_t(h - 1 - y) * row, row, dst.data.data() + size_t(y) * row);
  }
}

void half_round_all(BevelImage &img)
{
  for (float &v : img.data) {
    v = bevel_half_round(v);
  }
}

}  // namespace

/* --------------------------------------------------------------------
 * Records.
 */

string bevel_temporal_record_path(const string &cache_dir,
                                  const string &layer,
                                  const string &view,
                                  const int frame)
{
  return path_join(cache_dir, record_prefix(layer, view) + string_printf("%06d", frame) + ".exr");
}

bool bevel_temporal_record_write(const string &path,
                                 const RenderBuffers &buffers,
                                 const DenoiseParams &dp,
                                 const vector<float> &share,
                                 const BevelTemporalRecordInfo &info,
                                 string *error,
                                 const vector<float> &back_z)
{
  const BufferParams &params = buffers.params;
  const int w = params.width, h = params.height;
  const float *pixels = buffers.buffer.data();
  if (w <= 0 || h <= 0 || params.pass_stride <= 0 || pixels == nullptr) {
    set_error(error, "temporal record " + path + ": empty render buffers");
    return false;
  }
  const size_t num_pixels = size_t(w) * h;
  if (!share.empty() && share.size() != num_pixels) {
    set_error(error,
              string_printf("temporal record %s: share has %zu values, expected %d x %d",
                            path.c_str(),
                            share.size(),
                            w,
                            h));
    return false;
  }
  /* BV-B3-9 */
  if (!back_z.empty() && back_z.size() != num_pixels) {
    set_error(error,
              string_printf("temporal record %s: back_z has %zu values, expected %d x %d",
                            path.c_str(),
                            back_z.size(),
                            w,
                            h));
    return false;
  }

  ImageSpec spec;
  if (!bevel_full_buffer_image_spec(&spec, params, dp) || spec.nchannels != params.pass_stride) {
    set_error(error, "temporal record " + path + ": cannot describe the render buffers");
    return false;
  }

  /* Per-channel formats: HALF unless the pass is on the FLOAT list or the channel overflows. */
  const int nch = spec.nchannels;
  vector<float> max_abs(nch, 0.0f);
  for (size_t i = 0; i < num_pixels; i++) {
    const float *px = pixels + i * nch;
    for (int c = 0; c < nch; c++) {
      const float a = std::fabs(px[c]);
      if (std::isfinite(a) && a > max_abs[c]) {
        max_abs[c] = a;
      }
    }
  }
  std::vector<TypeDesc> formats(nch, TypeDesc::HALF);
  for (const BufferPass &pass : params.passes) {
    if (pass.offset == PASS_UNUSED) {
      continue;
    }
    const int n = pass.get_info().num_components;
    for (int k = 0; k < n && pass.offset + k < nch; k++) {
      const int c = pass.offset + k;
      if (pass_stored_float(pass.type) || max_abs[c] > HALF_LIMIT) {
        formats[c] = TypeDesc::FLOAT;
      }
    }
  }
  const bool any_half = std::find(formats.begin(), formats.end(), TypeDesc::HALF) !=
                        formats.end();
  spec.set_format(any_half ? TypeDesc::HALF : TypeDesc::FLOAT);
  spec.channelformats = formats;
  spec.attribute("compression", "zip");
  spec.attribute("oiio:subimagename", "cycles");
  spec.attribute(ATTR_VERSION, RECORD_VERSION);
  spec.attribute(ATTR_FRAME, info.frame);
  spec.attribute(ATTR_LAYER, info.layer);
  spec.attribute(ATTR_VIEW, info.view);
  spec.attribute(ATTR_CAMERA, info.camera);
  spec.attribute(ATTR_HASH, info.settings_hash);
  spec.attribute(ATTR_COMPLETE, info.complete ? 1 : 0);
  spec.attribute(ATTR_SAMPLES, info.samples);
  if (std::isfinite(info.dof_focus_distance) && info.dof_focus_distance > 0.0f) {
    spec.attribute(ATTR_DOF_FOCUS_DISTANCE, info.dof_focus_distance);
  }
  if (std::isfinite(info.dof_coc_scale) && info.dof_coc_scale > 0.0f) {
    spec.attribute(ATTR_DOF_COC_SCALE, info.dof_coc_scale);
  }
  if (std::isfinite(info.motion_shutter_time) && info.motion_shutter_time > 0.0f) {
    spec.attribute(ATTR_MOTION_SHUTTER_TIME, info.motion_shutter_time);
  }
  for (const auto &[key, value] : info.metadata) {
    spec.attribute(ATTR_METADATA_PREFIX + key, value);
  }

  /* Part 1: the share and (BV-B3-9) back_z, interleaved. */
  std::vector<std::string> extra_names;
  vector<const vector<float> *> extra_planes;
  if (!share.empty()) {
    extra_names.emplace_back(SHARE_CHANNEL);
    extra_planes.push_back(&share);
  }
  if (!back_z.empty()) {
    extra_names.emplace_back(BACK_Z_CHANNEL);
    extra_planes.push_back(&back_z);
  }
  const int num_extra = int(extra_planes.size());
  vector<float> extra(num_extra ? num_pixels * num_extra : 0);
  for (size_t i = 0; i < extra.size(); i++) {
    extra[i] = (*extra_planes[i % num_extra])[i / num_extra];
  }
  ImageSpec share_spec(w, h, std::max(num_extra, 1), TypeDesc::HALF);
  share_spec.channelnames = extra_names;
  share_spec.attribute("compression", "zip");
  share_spec.attribute("oiio:subimagename", "bevel");
  const ImageSpec specs[2] = {spec, share_spec};
  const int num_parts = num_extra ? 2 : 1;

  /* Creates the directory holding `path`. */
  path_create_directories(path);

  /* Written to a unique temporary file and renamed, so a record is either whole or absent. */
  const string tmp = record_stem(path) + "." + OIIO::Filesystem::unique_path("%%%%%%%%") +
                     ".tmp.exr";
  unique_ptr<ImageOutput> out = ImageOutput::create(tmp);
  if (!out) {
    set_error(error, "temporal record: cannot create " + tmp + ": " + OIIO::geterror());
    return false;
  }
  if (num_parts > 1 && !out->supports("multiimage")) {
    set_error(error, "temporal record: the EXR writer has no multi-part support");
    return false;
  }

  bool ok = out->open(tmp, num_parts, specs);
  string message;
  if (!ok) {
    message = "cannot open " + tmp + ": " + out->geterror();
  }
  if (ok && !out->write_image(TypeDesc::FLOAT, pixels)) {
    message = "cannot write " + tmp + ": " + out->geterror();
    ok = false;
  }
  if (ok && num_parts > 1) {
    if (!out->open(tmp, share_spec, ImageOutput::AppendSubimage) ||
        !out->write_image(TypeDesc::FLOAT, extra.data()))
    {
      message = "cannot write part 1 to " + tmp + ": " + out->geterror();
      ok = false;
    }
  }
  if (!out->close() && ok) {
    message = "cannot save " + tmp + ": " + out->geterror();
    ok = false;
  }
  out.reset();

  std::string rename_error;
  if (ok && !OIIO::Filesystem::rename(tmp, path, rename_error)) {
    message = "cannot move " + tmp + " to " + path + ": " + rename_error;
    ok = false;
  }
  if (!ok) {
    std::string remove_error;
    OIIO::Filesystem::remove(tmp, remove_error);
    set_error(error, "temporal record: " + message);
    return false;
  }

  remove_stale_temporaries(path);
  return true;
}

/* BEVEL: BV-B5-7: `bevel_temporal_record_set_decode_threads`. */
namespace {
thread_local int g_decode_threads = 0;
/* The smallest normal half, 2^-14: a record whose colour stays below it is all black (a cut).
 * Below it a record can only hold half subnormals, so this is what Blender's flush-to-zero render
 * threads already called black. The threshold is absolute, in linear units after exposure: a frame
 * kept entirely under 6.1e-5 to be graded up later in compositing is a cut too (written as baked,
 * not blended). */
constexpr float BEVEL_RECORD_BLACK_LEVEL = 6.103515625e-05f;
}  // namespace

bool bevel_temporal_record_read_info(const string &path,
                                     BevelTemporalRecordInfo &info,
                                     string *error)
{
  unique_ptr<ImageInput> in = ImageInput::open(path);
  if (!in) {
    set_error(error, "cannot open temporal record " + path + ": " + OIIO::geterror());
    return false;
  }
  return info_from_spec(in->spec(), path, info, error);
}

namespace {

/* A record read for decoding: header, the part 1 channels by name (buffer order) and the render
 * buffers through the stock reader on a host-only device. */
struct LoadedRecord {
  BevelTemporalRecordInfo info;
  map<string, vector<float>> extra;
  int extra_width = 0, extra_height = 0;
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device;
  unique_ptr<RenderBuffers> buffers;
  DenoiseParams denoise;
};

bool load_record(const string &path, LoadedRecord &r, string *error)
{
  {
    unique_ptr<ImageInput> in = ImageInput::open(path);
    if (!in) {
      set_error(error, "cannot open temporal record " + path + ": " + OIIO::geterror());
      return false;
    }
    if (!info_from_spec(in->spec(), path, r.info, error)) {
      return false;
    }
    /* BEVEL: BV-B5-7 */
    if (g_decode_threads > 0) {
      in->threads(g_decode_threads);
    }
    if (in->seek_subimage(1, 0)) {
      const ImageSpec &spec = in->spec();
      for (const char *name : {SHARE_CHANNEL, BACK_Z_CHANNEL}) {
        const int c = spec.channelindex(name);
        if (c < 0) {
          continue;
        }
        r.extra_width = spec.width;
        r.extra_height = spec.height;
        vector<float> &plane = r.extra[name];
        plane.resize(size_t(spec.width) * spec.height);
        /* BEVEL: BV-B5-7: the same values on every thread (`bevel_read_image_exact`). */
        if (!bevel_read_image_exact(in.get(), 1, c, c + 1, plane.data(), g_decode_threads)) {
          set_error(error, string("cannot read ") + name + " of " + path + ": " + in->geterror());
          return false;
        }
      }
    }
  }

  r.device = Device::create(Device::dummy_device(), r.stats, r.profiler, true);
  r.buffers = make_unique<RenderBuffers>(r.device.get());
  /* BEVEL: BV-B5-7: the stock layout, decoded alike on every thread. */
  if (!bevel_read_full_buffer_from_disk(path, r.buffers.get(), &r.denoise, g_decode_threads)) {
    set_error(error, "cannot read the render buffers of " + path);
    return false;
  }
  const BufferParams &params = r.buffers->params;
  if (params.window_width <= 0 || params.window_height <= 0) {
    set_error(error, "temporal record " + path + " has an empty window");
    return false;
  }
  if (!r.extra.empty() && (r.extra_width != params.width || r.extra_height != params.height)) {
    set_error(error,
              "temporal record " + path + ": part 1 size does not match the render buffers");
    return false;
  }
  return true;
}

/* Finalised pixels of `pass` exactly as the output driver reads them (path_trace_tile.cpp), with
 * or without the approximate shadow catcher, top row first. */
bool access_buffer_pass(const RenderBuffers &buffers,
                        const int samples,
                        const BufferPass &pass,
                        const int channels,
                        const bool approximate_shadow_catcher,
                        BevelImage &img)
{
  const BufferParams &params = buffers.params;
  const int w = params.window_width, h = params.window_height;
  PassAccessor::PassAccessInfo access_info(pass);
  access_info.use_approximate_shadow_catcher = approximate_shadow_catcher;
  access_info.use_approximate_shadow_catcher_background = approximate_shadow_catcher &&
                                                          !params.use_transparent_background;
  const PassAccessorCPU accessor(access_info, params.exposure, samples);
  vector<float> pixels(size_t(w) * h * channels);
  const PassAccessor::Destination destination(pixels.data(), channels);
  if (!accessor.get_render_tile_pixels(&buffers, destination)) {
    return false;
  }
  flip_rows(pixels, w, h, channels, img);
  return true;
}

bool access_pass(const LoadedRecord &r,
                 const BufferPass &pass,
                 const int channels,
                 const bool approximate_shadow_catcher,
                 BevelImage &img)
{
  return access_buffer_pass(
      *r.buffers, r.info.samples, pass, channels, approximate_shadow_catcher, img);
}

/* A buffer-order plane of the buffers' window (`plane`, empty for none), top row first and
 * half-rounded; empty when absent. */
bool plane_image(const BufferParams &params,
                 const vector<float> &plane,
                 const char *name,
                 const string &path,
                 BevelImage &img,
                 string *error)
{
  img = BevelImage();
  if (plane.empty()) {
    return true;
  }
  const int w = params.window_width, h = params.window_height;
  if (params.window_x != 0 || params.window_y != 0 || w != params.width || h != params.height ||
      plane.size() != size_t(w) * h)
  {
    set_error(error, "temporal record " + path + ": " + name + " does not cover the window");
    return false;
  }
  flip_rows(plane, w, h, 1, img);
  half_round_all(img);
  return true;
}

/* A part 1 plane, top row first and half-rounded; empty when absent. */
bool extra_plane(const LoadedRecord &r,
                 const char *name,
                 const string &path,
                 BevelImage &img,
                 string *error)
{
  const auto it = r.extra.find(name);
  if (it == r.extra.end()) {
    img = BevelImage();
    return true;
  }
  return plane_image(r.buffers->params, it->second, name, path, img, error);
}

}  // namespace

bool bevel_temporal_record_read_stable(const string &path, BevelStableFrame &frame, string *error)
{
  LoadedRecord r;
  if (!load_record(path, r, error)) {
    return false;
  }
  /* BEVEL: BV-B3-10: one code path with the fused BOTH replay. */
  const auto share = r.extra.find(SHARE_CHANNEL);
  return bevel_temporal_stable_frame_from_buffers(
      *r.buffers,
      r.info,
      share == r.extra.end() ? vector<float>() : share->second,
      path,
      frame,
      error);
}

/* BEVEL: BV-B3-10 begin */
bool bevel_temporal_stable_frame_from_buffers(const RenderBuffers &buffers,
                                              const BevelTemporalRecordInfo &info,
                                              const vector<float> &share,
                                              const string &path,
                                              BevelStableFrame &frame,
                                              string *error)
{
  const BufferParams &params = buffers.params;
  if (params.window_width <= 0 || params.window_height <= 0) {
    set_error(error, "temporal record " + path + " has an empty window");
    return false;
  }
  /* The colour the user saw: the pass the output reads as Combined (the shadow catcher matte when
   * there is one, `PathTraceTile::get_pass_pixels`), denoised. */
  const BufferPass *colour_pass = params.get_actual_display_pass(PASS_COMBINED,
                                                                 PassMode::DENOISED);
  const BufferPass *vector_pass = params.find_pass(PASS_MOTION);
  const BufferPass *depth_pass = params.find_pass(PASS_DEPTH);
  if (colour_pass == nullptr || colour_pass->offset == PASS_UNUSED) {
    set_error(error, "temporal record " + path + " has no denoised Combined pass");
    return false;
  }
  if (vector_pass == nullptr || vector_pass->offset == PASS_UNUSED) {
    set_error(error, "temporal record " + path + " has no Vector pass");
    return false;
  }

  const bool approx = params.use_approximate_shadow_catcher;
  frame = BevelStableFrame();
  frame.frame = info.frame;
  frame.dof_focus_distance = info.dof_focus_distance;
  frame.dof_coc_scale = info.dof_coc_scale;
  frame.motion_shutter_time = info.motion_shutter_time;
  if (!access_buffer_pass(buffers, info.samples, *colour_pass, 3, approx, frame.colour) ||
      !access_buffer_pass(buffers, info.samples, *vector_pass, 4, approx, frame.vector))
  {
    set_error(error, "cannot read the passes of " + path);
    return false;
  }
  half_round_all(frame.colour);
  half_round_all(frame.vector);
  if (depth_pass != nullptr && depth_pass->offset != PASS_UNUSED) {
    if (!access_buffer_pass(buffers, info.samples, *depth_pass, 1, approx, frame.depth)) {
      set_error(error, "cannot read the Depth pass of " + path);
      return false;
    }
  }
  return plane_image(params, share, SHARE_CHANNEL, path, frame.share, error);
}

bool bevel_temporal_record_read_share(const string &path, vector<float> &share, string *error)
{
  share.clear();
  unique_ptr<ImageInput> in = ImageInput::open(path);
  if (!in) {
    set_error(error, "cannot open temporal record " + path + ": " + OIIO::geterror());
    return false;
  }
  if (!in->seek_subimage(1, 0)) {
    return true;
  }
  /* BEVEL: BV-B5-7 */
  if (g_decode_threads > 0) {
    in->threads(g_decode_threads);
  }
  const ImageSpec &spec = in->spec();
  const int c = spec.channelindex(SHARE_CHANNEL);
  if (c < 0) {
    return true;
  }
  share.resize(size_t(spec.width) * spec.height);
  if (!bevel_read_image_exact(in.get(), 1, c, c + 1, share.data(), g_decode_threads)) {
    set_error(error,
              string("cannot read ") + SHARE_CHANNEL + " of " + path + ": " + in->geterror());
    share.clear();
    return false;
  }
  return true;
}
/* BEVEL: BV-B3-10 end */

/* BEVEL: BV-B3-9 begin */
bool bevel_temporal_record_read_accum(const string &path, BevelAccumFrame &frame, string *error)
{
  LoadedRecord r;
  if (!load_record(path, r, error)) {
    return false;
  }
  const BufferParams &params = r.buffers->params;
  const BufferPass *guide_pass = params.get_actual_display_pass(PASS_COMBINED,
                                                                PassMode::DENOISED);
  const BufferPass *noisy_pass = params.get_actual_display_pass(PASS_COMBINED, PassMode::NOISY);
  const BufferPass *albedo_pass = params.find_pass(PASS_DENOISING_ALBEDO);
  const BufferPass *vector_pass = params.find_pass(PASS_MOTION);
  const BufferPass *depth_pass = params.find_pass(PASS_DEPTH);
  const struct {
    const BufferPass *pass;
    const char *name;
  } required[] = {{guide_pass, "denoised Combined"},
                  {noisy_pass, "noisy Combined"},
                  {albedo_pass, "Denoising Albedo"},
                  {vector_pass, "Vector"},
                  {depth_pass, "Depth"}};
  for (const auto &req : required) {
    if (req.pass == nullptr || req.pass->offset == PASS_UNUSED) {
      set_error(error, "temporal record " + path + " has no " + req.name + " pass");
      return false;
    }
  }
  if (r.extra.find(BACK_Z_CHANNEL) == r.extra.end()) {
    /* The bake writes it whenever it can read the Denoising Backward Motion pass over the
     * whole buffer window; missing in records of older builds. */
    set_error(error,
              "temporal record " + path + " has no " + BACK_Z_CHANNEL +
                  " (Denoising Backward Motion .z), which ACCUMULATE needs");
    return false;
  }

  const bool approx = params.use_approximate_shadow_catcher;
  frame = BevelAccumFrame();
  frame.frame = r.info.frame;
  frame.dof_focus_distance = r.info.dof_focus_distance;
  frame.dof_coc_scale = r.info.dof_coc_scale;
  frame.motion_shutter_time = r.info.motion_shutter_time;
  BevelImage depth, back_z;
  if (!access_pass(r, *guide_pass, 3, approx, frame.guide) ||
      !access_pass(r, *noisy_pass, 3, false, frame.noisy) ||
      !access_pass(r, *albedo_pass, 3, false, frame.albedo) ||
      !access_pass(r, *vector_pass, 4, false, frame.vector) ||
      !access_pass(r, *depth_pass, 1, false, depth))
  {
    set_error(error, "cannot read the passes of " + path);
    return false;
  }
  half_round_all(frame.guide);
  half_round_all(frame.noisy);
  half_round_all(frame.albedo);
  half_round_all(frame.vector);
  if (!extra_plane(r, BACK_Z_CHANNEL, path, back_z, error) ||
      !extra_plane(r, SHARE_CHANNEL, path, frame.share, error))
  {
    return false;
  }
  frame.depth = std::move(depth.data);
  frame.back_z = std::move(back_z.data);
  return true;
}
/* BEVEL: BV-B3-9 end */

namespace {

bool validate_record(const BevelImage &c,
                     const BevelImage &vector,
                     const BevelImage *noisy,
                     const BevelTemporalRecordInfo &info,
                     string *reason)
{
  if (!info.complete) {
    set_error(reason, "incomplete render");
    return false;
  }
  if (info.samples <= 0) {
    set_error(reason, "no samples");
    return false;
  }
  if (c.empty() || c.data.size() != size_t(c.width) * c.height * c.channels) {
    set_error(reason, "no colour");
    return false;
  }
  bool lit = false;
  for (const float v : c.data) {
    if (!std::isfinite(v)) {
      set_error(reason, "NaN or infinite colour");
      return false;
    }
    /* BEVEL: BV-B5-7: below the smallest normal half is black: a denoised fade to black holds
     * half subnormals (~5e-7), which the decode now keeps on every thread. */
    lit |= (std::fabs(v) >= BEVEL_RECORD_BLACK_LEVEL);
  }
  for (const float v : vector.data) {
    if (!std::isfinite(v)) {
      set_error(reason, "NaN or infinite vector");
      return false;
    }
  }
  /* BV-B3-9 */
  if (noisy) {
    for (const float v : noisy->data) {
      if (!std::isfinite(v)) {
        set_error(reason, "NaN or infinite noisy colour");
        return false;
      }
    }
  }
  if (!lit) {
    set_error(reason, "all black");
    return false;
  }
  if (reason) {
    reason->clear();
  }
  return true;
}

}  // namespace

bool bevel_temporal_record_validate(const BevelStableFrame &f,
                                    const BevelTemporalRecordInfo &info,
                                    string *reason)
{
  return validate_record(f.colour, f.vector, nullptr, info, reason);
}

/* BEVEL: BV-B3-9 begin */
bool bevel_temporal_record_validate(const BevelAccumFrame &f,
                                    const BevelTemporalRecordInfo &info,
                                    string *reason)
{
  return validate_record(f.guide, f.vector, &f.noisy, info, reason);
}
/* BEVEL: BV-B3-9 end */

/* BEVEL: BV-B5-7 begin */
void bevel_temporal_record_set_decode_threads(const int threads)
{
  g_decode_threads = std::max(threads, 0);
}

int bevel_temporal_record_decode_threads()
{
  return g_decode_threads;
}
/* BEVEL: BV-B5-7 end */

size_t bevel_temporal_record_pixel_bytes(const string &path)
{
  unique_ptr<ImageInput> in = ImageInput::open(path);
  if (!in) {
    return 0;
  }
  size_t bytes = 0;
  for (int sub = 0; in->seek_subimage(sub, 0); sub++) {
    bytes += in->spec().pixel_bytes(true);
  }
  return bytes;
}

/* --------------------------------------------------------------------
 * Cache.
 */

BevelTemporalCache::BevelTemporalCache(const string &dir,
                                       const string &layer,
                                       const string &view,
                                       const string &hash,
                                       const bool accumulate,
                                       const bool scan)
    : dir_(dir), layer_(layer), view_(view), hash_(hash), accumulate_(accumulate)
{
  /* BEVEL: BV-B5-7: the scan is `bevel_refresh`. */
  if (scan) {
    bevel_refresh();
  }
}

/* BEVEL: BV-B5-7 begin */
void BevelTemporalCache::bevel_refresh_record(const int frame, const string &path)
{
  std::error_code ec;
  const std::filesystem::path fs = std::filesystem::u8path(path);
  if (!std::filesystem::exists(fs, ec)) {
    /* m2: a record that went away takes its entry and decoded data with it. */
    decoded_.erase(frame);
    lru_.remove(frame);
    invalid_.erase(frame);
    records_.erase(frame);
    return;
  }
  const uint64_t size = std::filesystem::file_size(fs, ec);
  /* m1: the file system's own resolution, not whole seconds. */
  const int64_t mtime = int64_t(
      std::filesystem::last_write_time(fs, ec).time_since_epoch().count());
  const auto known = records_.find(frame);
  if (known != records_.end() && known->second.path == path && known->second.size == size &&
      known->second.mtime == mtime)
  {
    return;
  }
  /* New or replaced: whatever was decoded from the old file goes. */
  decoded_.erase(frame);
  lru_.remove(frame);
  invalid_.erase(frame);
  records_.erase(frame);
  Record record;
  record.path = path;
  record.size = size;
  record.mtime = mtime;
  if (!bevel_temporal_record_read_info(record.path, record.info, nullptr)) {
    return;
  }
  if (record.info.settings_hash != hash_ || record.info.frame != frame ||
      record.info.layer != layer_ || record.info.view != view_)
  {
    return;
  }
  records_[frame] = std::move(record);
}

void BevelTemporalCache::bevel_refresh(const set<int> *frames)
{
  if (frames) {
    for (const int frame : *frames) {
      bevel_refresh_record(frame, bevel_temporal_record_path(dir_, layer_, view_, frame));
    }
    return;
  }
  std::vector<std::string> files;
  if (!OIIO::Filesystem::get_directory_entries(dir_, files)) {
    return;
  }
  const string prefix = record_prefix(layer_, view_);
  for (const std::string &file : files) {
    const string name = path_filename(file);
    int frame = 0;
    if (!parse_record_name(name, prefix, &frame)) {
      continue;
    }
    bevel_refresh_record(frame, path_join(dir_, name));
  }
}
/* BEVEL: BV-B5-7 end */

bool BevelTemporalCache::usable_header(const int frame) const
{
  const auto it = records_.find(frame);
  return it != records_.end() && it->second.info.complete && it->second.info.samples > 0 &&
         invalid_.count(frame) == 0;
}

const BevelTemporalCache::Decoded *BevelTemporalCache::decode(const int frame) const
{
  if (invalid_.count(frame)) {
    return nullptr;
  }
  const auto found = decoded_.find(frame);
  if (found != decoded_.end()) {
    lru_.remove(frame);
    lru_.push_front(frame);
    return &found->second;
  }
  const auto record = records_.find(frame);
  if (record == records_.end()) {
    return nullptr;
  }

  Decoded d;
  string reason;
  bool ok;
  /* BV-B3-9: the view of the cache's kind. */
  if (accumulate_) {
    d.accum = make_unique<BevelAccumFrame>();
    ok = bevel_temporal_record_read_accum(record->second.path, *d.accum, &reason) &&
         bevel_temporal_record_validate(*d.accum, record->second.info, &reason);
  }
  else {
    d.stable = make_unique<BevelStableFrame>();
    ok = bevel_temporal_record_read_stable(record->second.path, *d.stable, &reason) &&
         bevel_temporal_record_validate(*d.stable, record->second.info, &reason);
  }
  if (!ok) {
    LOG_WARNING << "Bevel temporal: record " << record->second.path << " is a cut: " << reason;
    invalid_.insert(frame);
    return nullptr;
  }

  while (!lru_.empty() && decoded_.size() >= capacity_) {
    decoded_.erase(lru_.back());
    lru_.pop_back();
  }
  lru_.push_front(frame);
  return &(decoded_[frame] = std::move(d));
}

vector<int> BevelTemporalCache::window(const int frame,
                                       const int radius,
                                       const int range_start,
                                       const int range_end) const
{
  capacity_ = size_t(2 * std::max(radius, 0) + 2);
  if (frame < range_start || frame > range_end || !usable_header(frame) || !decode(frame)) {
    return {};
  }
  const string &camera = records_.at(frame).info.camera;
  auto accept = [&](const int k) {
    return k >= range_start && k <= range_end && usable_header(k) &&
           records_.at(k).info.camera == camera && decode(k) != nullptr;
  };
  int lo = frame, hi = frame;
  while (lo > frame - radius && accept(lo - 1)) {
    lo--;
  }
  while (hi < frame + radius && accept(hi + 1)) {
    hi++;
  }
  vector<int> result;
  for (int k = lo; k <= hi; k++) {
    result.push_back(k);
  }
  return result;
}

vector<int> BevelTemporalCache::missing(const int frame,
                                        const int radius,
                                        const int range_start,
                                        const int range_end) const
{
  vector<int> result;
  for (int k = std::max(range_start, frame - radius); k <= std::min(range_end, frame + radius);
       k++)
  {
    /* No record, or one that can never join a window: re-bake it. */
    if (!usable_header(k)) {
      result.push_back(k);
    }
  }
  return result;
}

const BevelStableFrame *BevelTemporalCache::stable_view(const int frame)
{
  const Decoded *d = decode(frame);
  return d ? d->stable.get() : nullptr;
}

/* BEVEL: BV-B3-9 begin */
const BevelAccumFrame *BevelTemporalCache::accum_view(const int frame)
{
  const Decoded *d = decode(frame);
  return d ? d->accum.get() : nullptr;
}
/* BEVEL: BV-B3-9 end */

void BevelTemporalCache::release_before(const int frame)
{
  for (auto it = decoded_.begin(); it != decoded_.end() && it->first < frame;) {
    lru_.remove(it->first);
    it = decoded_.erase(it);
  }
}

vector<string> BevelTemporalCache::deletable(const int replayed_upto, const int radius) const
{
  vector<string> result;
  for (const auto &[frame, record] : records_) {
    if (frame <= replayed_upto - radius) {
      result.push_back(record.path);
    }
  }
  return result;
}

string BevelTemporalCache::record_path(const int frame) const
{
  const auto it = records_.find(frame);
  return it == records_.end() ? string() : it->second.path;
}

/* BEVEL: BV-B3-10 begin */
const BevelTemporalRecordInfo *BevelTemporalCache::record_info(const int frame) const
{
  const auto it = records_.find(frame);
  return it == records_.end() ? nullptr : &it->second.info;
}
/* BEVEL: BV-B3-10 end */

/* --------------------------------------------------------------------
 * Settings hash.
 */

namespace {

string float_text(const float v)
{
  return string_printf("%.9g", double(v));
}

string socket_text(const Node &node, const SocketType &socket)
{
  switch (socket.type) {
    case SocketType::BOOLEAN:
      return node.get_bool(socket) ? "1" : "0";
    case SocketType::INT:
      return to_string(node.get_int(socket));
    case SocketType::FLOAT:
      return float_text(node.get_float(socket));
    case SocketType::ENUM:
    case SocketType::STRING:
      return node.get_string(socket).string();
    default:
      return "?";
  }
}

}  // namespace

string bevel_temporal_settings_hash(const BevelTemporalHashInputs &in)
{
  /* One `key=<length>:value` line per input, so no value can imitate another line. */
  string text;
  auto add = [&](const string &key, const string &value) {
    text += key + "=" + to_string(value.size()) + ":" + value + "\n";
  };
  add("width", to_string(in.width));
  add("height", to_string(in.height));
  add("use_border", in.use_border ? "1" : "0");
  add("use_crop_to_border", in.use_crop_to_border ? "1" : "0");
  add("border_min_x", float_text(in.border_min_x));
  add("border_min_y", float_text(in.border_min_y));
  add("border_max_x", float_text(in.border_max_x));
  add("border_max_y", float_text(in.border_max_y));
  add("samples", to_string(in.samples));
  add("use_adaptive_sampling", in.use_adaptive_sampling ? "1" : "0");
  add("adaptive_threshold", float_text(in.adaptive_threshold));
  add("adaptive_min_samples", to_string(in.adaptive_min_samples));
  add("seed", to_string(in.seed));
  /* `DenoiseParams::type` (the denoiser) hides `Node::type`. */
  const Node &denoise = in.denoise;
  for (const SocketType &socket : denoise.type->inputs) {
    add("denoise." + socket.name.string(), socket_text(denoise, socket));
  }
  for (const string &pass : in.passes) {
    add("pass", pass);
  }
  for (const auto &[frame, camera] : in.cameras) {
    add("camera." + to_string(frame), camera);
  }
  add("mode", in.mode);
  add("radius", to_string(in.radius));
  if (in.use_motion_blur) {
    add("use_motion_blur", "1");
    add("motion_blur_shutter", float_text(in.motion_blur_shutter));
    add("motion_blur_position", to_string(in.motion_blur_position));
    add("rolling_shutter_type", to_string(in.rolling_shutter_type));
    add("rolling_shutter_duration", float_text(in.rolling_shutter_duration));
  }
  for (const auto &[name, value] : in.bevel_props) {
    if (name == "bevel_temporal_cache_dir" || name == "bevel_temporal_chunk" ||
        name == "bevel_temporal_keep_cache" ||
        /* BEVEL: BV-B5-7: same result on or off. */
        name == "bevel_temporal_overlap")
    {
      continue;
    }
    add("prop." + name, value);
  }
  return util_md5_string(text);
}

/* --------------------------------------------------------------------
 * Manifest.
 */

namespace {

string json_quote(const string &s)
{
  string out = "\"";
  for (const unsigned char c : s) {
    if (c == '"') {
      out += "\\\"";
    }
    else if (c == '\\') {
      out += "\\\\";
    }
    else if (c < 0x20) {
      out += string_printf("\\u%04x", unsigned(c));
    }
    else {
      out += char(c);
    }
  }
  return out + "\"";
}

/* Just enough JSON for the manifest: objects, arrays, strings, integers, true/false/null. */
struct JsonValue {
  enum Type { NUL, BOOL, NUMBER, STRING, OBJECT, ARRAY } type = NUL;
  bool boolean = false;
  string text; /* STRING value or NUMBER spelling. */
  vector<std::pair<string, JsonValue>> members;
  vector<JsonValue> items;

  const JsonValue *find(const string &key) const
  {
    for (const auto &member : members) {
      if (member.first == key) {
        return &member.second;
      }
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const string &s) : s_(s) {}

  bool parse(JsonValue &v, string *error)
  {
    if (!value(v, 0)) {
      set_error(error, string_printf("invalid JSON at offset %zu", i_));
      return false;
    }
    skip_space();
    if (i_ != s_.size()) {
      set_error(error, string_printf("unexpected text at offset %zu", i_));
      return false;
    }
    return true;
  }

 private:
  void skip_space()
  {
    while (i_ < s_.size() &&
           (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r'))
    {
      i_++;
    }
  }

  bool literal(const char *word)
  {
    const size_t n = strlen(word);
    if (s_.compare(i_, n, word) != 0) {
      return false;
    }
    i_ += n;
    return true;
  }

  static void append_utf8(string &out, const uint32_t cp)
  {
    if (cp < 0x80) {
      out += char(cp);
    }
    else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    }
    else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
    else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }

  bool hex4(uint32_t &cp)
  {
    if (i_ + 4 > s_.size()) {
      return false;
    }
    cp = 0;
    for (int k = 0; k < 4; k++) {
      const char c = s_[i_++];
      cp <<= 4;
      if (c >= '0' && c <= '9') {
        cp |= uint32_t(c - '0');
      }
      else if (c >= 'a' && c <= 'f') {
        cp |= uint32_t(c - 'a' + 10);
      }
      else if (c >= 'A' && c <= 'F') {
        cp |= uint32_t(c - 'A' + 10);
      }
      else {
        return false;
      }
    }
    return true;
  }

  bool string_value(string &out)
  {
    if (i_ >= s_.size() || s_[i_] != '"') {
      return false;
    }
    i_++;
    out.clear();
    while (i_ < s_.size()) {
      const char c = s_[i_++];
      if (c == '"') {
        return true;
      }
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) {
        return false;
      }
      const char e = s_[i_++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out += e;
          break;
        case 'b':
          out += '\b';
          break;
        case 'f':
          out += '\f';
          break;
        case 'n':
          out += '\n';
          break;
        case 'r':
          out += '\r';
          break;
        case 't':
          out += '\t';
          break;
        case 'u': {
          uint32_t cp;
          if (!hex4(cp)) {
            return false;
          }
          if (cp >= 0xD800 && cp < 0xDC00 && s_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            uint32_t lo;
            if (!hex4(lo) || lo < 0xDC00 || lo >= 0xE000) {
              return false;
            }
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          append_utf8(out, cp);
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool value(JsonValue &v, const int depth)
  {
    if (depth > 32) {
      return false;
    }
    skip_space();
    if (i_ >= s_.size()) {
      return false;
    }
    const char c = s_[i_];
    if (c == '{') {
      v.type = JsonValue::OBJECT;
      i_++;
      skip_space();
      if (i_ < s_.size() && s_[i_] == '}') {
        i_++;
        return true;
      }
      while (true) {
        skip_space();
        std::pair<string, JsonValue> member;
        if (!string_value(member.first)) {
          return false;
        }
        skip_space();
        if (i_ >= s_.size() || s_[i_++] != ':') {
          return false;
        }
        if (!value(member.second, depth + 1)) {
          return false;
        }
        v.members.push_back(std::move(member));
        skip_space();
        if (i_ >= s_.size()) {
          return false;
        }
        if (s_[i_] == ',') {
          i_++;
          continue;
        }
        if (s_[i_] == '}') {
          i_++;
          return true;
        }
        return false;
      }
    }
    if (c == '[') {
      v.type = JsonValue::ARRAY;
      i_++;
      skip_space();
      if (i_ < s_.size() && s_[i_] == ']') {
        i_++;
        return true;
      }
      while (true) {
        JsonValue item;
        if (!value(item, depth + 1)) {
          return false;
        }
        v.items.push_back(std::move(item));
        skip_space();
        if (i_ >= s_.size()) {
          return false;
        }
        if (s_[i_] == ',') {
          i_++;
          continue;
        }
        if (s_[i_] == ']') {
          i_++;
          return true;
        }
        return false;
      }
    }
    if (c == '"') {
      v.type = JsonValue::STRING;
      return string_value(v.text);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      v.type = JsonValue::NUMBER;
      const size_t start = i_;
      i_++;
      while (i_ < s_.size() && ((s_[i_] >= '0' && s_[i_] <= '9') || s_[i_] == '.' ||
                                s_[i_] == 'e' || s_[i_] == 'E' || s_[i_] == '+' ||
                                s_[i_] == '-'))
      {
        i_++;
      }
      v.text = s_.substr(start, i_ - start);
      return true;
    }
    if (literal("true")) {
      v.type = JsonValue::BOOL;
      v.boolean = true;
      return true;
    }
    if (literal("false")) {
      v.type = JsonValue::BOOL;
      return true;
    }
    if (literal("null")) {
      v.type = JsonValue::NUL;
      return true;
    }
    return false;
  }

  const string &s_;
  size_t i_ = 0;
};

/* An integer member; false when absent or not an integer. */
bool json_int(const JsonValue &obj, const string &key, int64_t &out)
{
  const JsonValue *v = obj.find(key);
  if (v == nullptr || v->type != JsonValue::NUMBER || v->text.empty()) {
    return false;
  }
  char *end = nullptr;
  const long long value = std::strtoll(v->text.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') {
    return false;
  }
  out = int64_t(value);
  return true;
}

bool json_string(const JsonValue &obj, const string &key, string &out)
{
  const JsonValue *v = obj.find(key);
  if (v == nullptr || v->type != JsonValue::STRING) {
    return false;
  }
  out = v->text;
  return true;
}

constexpr int MANIFEST_VERSION = 1;

}  // namespace

string bevel_temporal_manifest_file(const string &cache_dir)
{
  return path_join(cache_dir, "manifest.json");
}

/* BEVEL: BV-B3-7 begin */
string bevel_temporal_manifest_range_file(const string &cache_dir, const int first, const int last)
{
  return path_join(cache_dir, string_printf("manifest_%d_%d.json", first, last));
}

namespace {

/* `manifest_<first>_<last>.json`, integers in canonical spelling. */
bool is_range_manifest_name(const string &name)
{
  const string prefix = "manifest_", suffix = ".json";
  if (!string_startswith(name, prefix) || !string_endswith(name, suffix)) {
    return false;
  }
  const string middle = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
  const size_t sep = middle.find('_', 1);
  if (sep == string::npos) {
    return false;
  }
  auto canonical = [](const string &s) {
    if (s.empty() || s == "-") {
      return false;
    }
    for (size_t i = (s[0] == '-') ? 1 : 0; i < s.size(); i++) {
      if (s[i] < '0' || s[i] > '9') {
        return false;
      }
    }
    return string_printf("%d", std::atoi(s.c_str())) == s;
  };
  return canonical(middle.substr(0, sep)) && canonical(middle.substr(sep + 1));
}

}  // namespace

vector<string> bevel_temporal_manifest_files(const string &cache_dir)
{
  vector<string> result;
  const string main_file = bevel_temporal_manifest_file(cache_dir);
  if (path_exists(main_file)) {
    result.push_back(main_file);
  }
  std::vector<std::string> files;
  if (!OIIO::Filesystem::get_directory_entries(cache_dir.empty() ? "." : cache_dir, files)) {
    return result;
  }
  vector<string> ranges;
  for (const std::string &file : files) {
    const string name = path_filename(file);
    if (is_range_manifest_name(name)) {
      ranges.push_back(path_join(cache_dir, name));
    }
  }
  std::sort(ranges.begin(), ranges.end());
  result.insert(result.end(), ranges.begin(), ranges.end());
  return result;
}

bool bevel_temporal_manifest_read_union(const string &cache_dir,
                                        const string &settings_hash,
                                        BevelTemporalManifest &m,
                                        string *error)
{
  const vector<string> files = bevel_temporal_manifest_files(cache_dir);
  if (files.empty()) {
    set_error(error, "no temporal manifest in " + cache_dir);
    return false;
  }
  BevelTemporalManifest result;
  bool have_first = false, have_match = false;
  for (const string &file : files) {
    BevelTemporalManifest one;
    if (!bevel_temporal_manifest_read(file, one, error)) {
      return false;
    }
    if (!have_first) {
      result = one;
      have_first = true;
    }
    if (one.settings_hash != settings_hash) {
      continue;
    }
    if (!have_match) {
      result = std::move(one);
      have_match = true;
      continue;
    }
    for (const auto &record : one.records) {
      if (std::find(result.records.begin(), result.records.end(), record) == result.records.end())
      {
        result.records.push_back(record);
      }
    }
    for (const auto &[frame, status] : one.frame_status) {
      const auto it = result.frame_status.find(frame);
      if (it == result.frame_status.end()) {
        result.frame_status[frame] = status;
      }
      else if (status == "complete") {
        it->second = status;
      }
    }
  }
  m = std::move(result);
  return true;
}
/* BEVEL: BV-B3-7 end */

bool bevel_temporal_manifest_write(const string &path,
                                   const BevelTemporalManifest &m,
                                   string *error)
{
  string text = "{\n";
  /* BV-B3-7: marks the file as a Bevel temporal cache manifest. */
  text += string_printf("  \"bevel_temporal_manifest\": %d,\n", MANIFEST_VERSION);
  text += string_printf("  \"version\": %d,\n", MANIFEST_VERSION);
  text += "  \"settings_hash\": " + json_quote(m.settings_hash) + ",\n";
  text += "  \"blend_path\": " + json_quote(m.blend_path) + ",\n";
  /* BV-B3-7 */
  text += "  \"scene\": " + json_quote(m.scene) + ",\n";
  text += string_printf("  \"blend_mtime\": %lld,\n", (long long)m.blend_mtime);
  text += string_printf("  \"frame_start\": %d,\n", m.frame_start);
  text += string_printf("  \"frame_end\": %d,\n", m.frame_end);
  text += "  \"build_hash\": " + json_quote(m.build_hash) + ",\n";
  /* BV-B3-7: the run marker. */
  if (!m.run_id.empty()) {
    text += "  \"run\": {\"id\": " + json_quote(m.run_id) +
            ", \"finished\": " + (m.run_finished ? "true" : "false") + "},\n";
  }
  text += "  \"records\": [";
  for (size_t i = 0; i < m.records.size(); i++) {
    text += (i ? ", [" : "[") + json_quote(m.records[i].first) + ", " +
            json_quote(m.records[i].second) + "]";
  }
  text += "],\n";
  text += "  \"frames\": {";
  bool first = true;
  for (const auto &[frame, status] : m.frame_status) {
    text += first ? "\n" : ",\n";
    text += "    " + json_quote(to_string(frame)) + ": " + json_quote(status);
    first = false;
  }
  text += first ? "}\n}\n" : "\n  }\n}\n";

  /* Creates the directory holding `path`. */
  path_create_directories(path);
  const string tmp = path + "." + OIIO::Filesystem::unique_path("%%%%%%%%") + ".tmp";
  if (!path_write_text(tmp, text)) {
    std::string remove_error;
    OIIO::Filesystem::remove(tmp, remove_error);
    set_error(error, "cannot write temporal manifest " + tmp);
    return false;
  }
  std::string rename_error;
  if (!OIIO::Filesystem::rename(tmp, path, rename_error)) {
    std::string remove_error;
    OIIO::Filesystem::remove(tmp, remove_error);
    set_error(error, "cannot move " + tmp + " to " + path + ": " + rename_error);
    return false;
  }
  return true;
}

bool bevel_temporal_manifest_read(const string &path, BevelTemporalManifest &m, string *error)
{
  string text;
  if (!path_read_text(path, text)) {
    set_error(error, "cannot read temporal manifest " + path);
    return false;
  }
  JsonValue root;
  string parse_error;
  if (!JsonParser(text).parse(root, &parse_error) || root.type != JsonValue::OBJECT) {
    set_error(error,
              "temporal manifest " + path + ": " +
                  (parse_error.empty() ? string("not an object") : parse_error));
    return false;
  }
  int64_t version = 0, mtime = 0, start = 0, end = 0;
  BevelTemporalManifest r;
  if (!json_int(root, "version", version) || version != MANIFEST_VERSION) {
    set_error(error, "temporal manifest " + path + ": unsupported version");
    return false;
  }
  if (!json_string(root, "settings_hash", r.settings_hash) ||
      !json_string(root, "blend_path", r.blend_path) ||
      !json_int(root, "blend_mtime", mtime) || !json_int(root, "frame_start", start) ||
      !json_int(root, "frame_end", end) || !json_string(root, "build_hash", r.build_hash))
  {
    set_error(error, "temporal manifest " + path + ": missing or invalid field");
    return false;
  }
  /* BV-B3-7: optional, "" in a manifest written before the scene was recorded. */
  if (root.find("scene") != nullptr && !json_string(root, "scene", r.scene)) {
    set_error(error, "temporal manifest " + path + ": invalid scene");
    return false;
  }
  /* BV-B3-7: the run marker, optional. */
  const JsonValue *run = root.find("run");
  if (run != nullptr) {
    const JsonValue *finished = run->type == JsonValue::OBJECT ? run->find("finished") : nullptr;
    if (run->type != JsonValue::OBJECT || !json_string(*run, "id", r.run_id) ||
        finished == nullptr || finished->type != JsonValue::BOOL)
    {
      set_error(error, "temporal manifest " + path + ": invalid run marker");
      return false;
    }
    r.run_finished = finished->boolean;
  }
  r.blend_mtime = mtime;
  r.frame_start = int(start);
  r.frame_end = int(end);
  const JsonValue *records = root.find("records");
  if (records != nullptr) {
    if (records->type != JsonValue::ARRAY) {
      set_error(error, "temporal manifest " + path + ": records is not an array");
      return false;
    }
    for (const JsonValue &item : records->items) {
      if (item.type != JsonValue::ARRAY || item.items.size() != 2 ||
          item.items[0].type != JsonValue::STRING || item.items[1].type != JsonValue::STRING)
      {
        set_error(error, "temporal manifest " + path + ": invalid record entry");
        return false;
      }
      r.records.emplace_back(item.items[0].text, item.items[1].text);
    }
  }
  const JsonValue *frames = root.find("frames");
  if (frames != nullptr) {
    if (frames->type != JsonValue::OBJECT) {
      set_error(error, "temporal manifest " + path + ": frames is not an object");
      return false;
    }
    for (const auto &[key, status] : frames->members) {
      char *key_end = nullptr;
      const long frame = std::strtol(key.c_str(), &key_end, 10);
      if (key.empty() || *key_end != '\0' || status.type != JsonValue::STRING) {
        set_error(error, "temporal manifest " + path + ": invalid frame entry " + key);
        return false;
      }
      r.frame_status[int(frame)] = status.text;
    }
  }
  m = std::move(r);
  return true;
}

/* BEVEL: BV-B3-7 begin */
bool bevel_temporal_manifest_finish(const string &path, const string &run_id, string *error)
{
  BevelTemporalManifest m;
  if (!bevel_temporal_manifest_read(path, m, error)) {
    return false;
  }
  if (run_id.empty() || m.run_id != run_id) {
    set_error(error, "temporal manifest " + path + " is not of run " + run_id);
    return false;
  }
  m.run_finished = true;
  return bevel_temporal_manifest_write(path, m, error);
}
/* BEVEL: BV-B3-7 end */

CCL_NAMESPACE_END
