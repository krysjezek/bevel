/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-2 -- file-level driver for the temporal STABLE blend. */

#include "integrator/bevel_temporal_stable_files.h"
#include "integrator/bevel_temporal_record.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <memory>

#include "session/tile.h" /* BEVEL: BV-B5-7 */

#include "util/image.h"
#include "util/path.h"
#include "util/task.h"
#include "util/tbb.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

namespace {

const char *const LIGHT_PASSES[6] = {"Glossy Direct",
                                     "Glossy Indirect",
                                     "Glossy Color",
                                     "Transmission Direct",
                                     "Transmission Indirect",
                                     "Transmission Color"};

/* A precomputed share (bevel_temporal_record_stable_exr). */
const char *const SHARE_PASS = "bevel_share";

vector<string> split_dots(const string &s)
{
  vector<string> parts;
  size_t start = 0;
  while (true) {
    const size_t dot = s.find('.', start);
    if (dot == string::npos) {
      parts.push_back(s.substr(start));
      return parts;
    }
    parts.push_back(s.substr(start, dot - start));
    start = dot + 1;
  }
}

int combined_order(const string &suffix)
{
  if (suffix == "R") {
    return 0;
  }
  if (suffix == "G") {
    return 1;
  }
  if (suffix == "B") {
    return 2;
  }
  if (suffix == "A") {
    return 3;
  }
  return 9;
}

void set_error(string *error, const string &message)
{
  if (error) {
    *error = message;
  }
}

/* Location of the single integer conversion: [begin, end) of e.g. "%04d", plus its width and
 * zero flag. */
struct FramePattern {
  size_t begin = 0, end = 0;
  int width = 0;
  bool zero = false;
};

bool parse_pattern(const string &pattern, FramePattern &fp, string *error)
{
  int found = 0;
  for (size_t i = 0; i < pattern.size(); i++) {
    if (pattern[i] != '%') {
      continue;
    }
    if (i + 1 < pattern.size() && pattern[i + 1] == '%') {
      i++;
      continue;
    }
    size_t j = i + 1;
    bool zero = false;
    if (j < pattern.size() && pattern[j] == '0') {
      zero = true;
      j++;
    }
    int width = 0;
    while (j < pattern.size() && std::isdigit((unsigned char)pattern[j])) {
      width = width * 10 + (pattern[j] - '0');
      if (width > 32) {
        set_error(error, "frame pattern width too large: " + pattern);
        return false;
      }
      j++;
    }
    if (j >= pattern.size() || pattern[j] != 'd') {
      set_error(error, "frame pattern has an unsupported % conversion: " + pattern);
      return false;
    }
    fp.begin = i;
    fp.end = j + 1;
    fp.width = width;
    fp.zero = zero;
    found++;
    i = j;
  }
  if (found != 1) {
    set_error(error,
              "frame pattern needs exactly one integer conversion such as %04d: " + pattern);
    return false;
  }
  return true;
}

string unescape_percent(const string &s)
{
  string out;
  for (size_t i = 0; i < s.size(); i++) {
    out += s[i];
    if (s[i] == '%' && i + 1 < s.size() && s[i + 1] == '%') {
      i++;
    }
  }
  return out;
}

const BevelImage *find_pass(const map<string, BevelImage> &passes, const char *name)
{
  const auto it = passes.find(name);
  return it == passes.end() ? nullptr : &it->second;
}

void half_round_all(BevelImage &img)
{
  for (float &v : img.data) {
    v = bevel_half_round(v);
  }
}

/* The first `channels` channels of `src`. */
BevelImage leading_channels(const BevelImage &src, const int channels)
{
  BevelImage out;
  out.width = src.width;
  out.height = src.height;
  out.channels = channels;
  const size_t n = size_t(src.width) * src.height;
  out.data.resize(n * channels);
  for (size_t i = 0; i < n; i++) {
    for (int c = 0; c < channels; c++) {
      out.data[i * channels + c] = src.data[i * src.channels + c];
    }
  }
  return out;
}

/* Keeps OIIO's own thread pool (EXR decompression) within the blend's thread budget for the
 * duration of a run, restoring the caller's setting afterwards. */
class OIIOThreadsScope {
 public:
  explicit OIIOThreadsScope(const int threads)
  {
    have_old_ = OIIO::getattribute("threads", old_);
    OIIO::attribute("threads", threads);
  }
  ~OIIOThreadsScope()
  {
    if (have_old_) {
      OIIO::attribute("threads", old_);
    }
  }

 private:
  int old_ = 0;
  bool have_old_ = false;
};

}  // namespace

bool bevel_exr_read_passes(const string &path, map<string, BevelImage> &passes, string *error)
{
  passes.clear();
  std::unique_ptr<ImageInput> in(ImageInput::open(path));
  if (!in) {
    set_error(error, "cannot open " + path + ": " + OIIO::geterror());
    return false;
  }
  for (int sub = 0; in->seek_subimage(sub, 0); sub++) {
    const ImageSpec spec = in->spec();
    const int w = spec.width, h = spec.height, nch = spec.nchannels;
    if (w <= 0 || h <= 0 || nch <= 0) {
      continue;
    }
    vector<float> data(size_t(w) * h * nch);
    /* BEVEL: BV-B5-7: HALF converted alike in every float mode and on every OIIO thread. */
    if (!bevel_read_image_exact(in.get(), sub, 0, nch, data.data())) {
      set_error(error, "cannot read " + path + ": " + in->geterror());
      return false;
    }
    /* Group channels by pass in first-appearance order, as lab.read_exr's dict does. */
    vector<string> keys;
    map<string, vector<std::pair<string, int>>> groups;
    for (int i = 0; i < nch; i++) {
      const vector<string> parts = split_dots(spec.channel_name(i));
      const string key = parts.size() >= 2 ? parts[parts.size() - 2] : string("rgba");
      if (groups.find(key) == groups.end()) {
        keys.push_back(key);
      }
      groups[key].emplace_back(parts.back(), i);
    }
    for (const string &key : keys) {
      vector<std::pair<string, int>> chans = groups[key];
      if (key == "Combined") {
        std::stable_sort(chans.begin(), chans.end(), [](const auto &a, const auto &b) {
          const int oa = combined_order(a.first), ob = combined_order(b.first);
          return oa != ob ? oa < ob : a.second < b.second;
        });
      }
      BevelImage img;
      img.width = w;
      img.height = h;
      img.channels = int(chans.size());
      img.data.resize(size_t(w) * h * img.channels);
      const size_t n = size_t(w) * h;
      for (size_t p = 0; p < n; p++) {
        for (int c = 0; c < img.channels; c++) {
          img.data[p * img.channels + c] = data[p * nch + chans[c].second];
        }
      }
      passes[key] = std::move(img);
    }
  }
  if (passes.empty()) {
    set_error(error, "no channels in " + path);
    return false;
  }
  return true;
}

bool bevel_stable_frame_from_exr(const string &path,
                                 const int frame,
                                 BevelStableFrame &out,
                                 string *error)
{
  map<string, BevelImage> passes;
  if (!bevel_exr_read_passes(path, passes, error)) {
    return false;
  }
  const BevelImage *combined = find_pass(passes, "Combined");
  const BevelImage *vec = find_pass(passes, "Vector");
  if (combined == nullptr || combined->channels < 3) {
    set_error(error, path + ": no Combined RGB pass");
    return false;
  }
  if (vec == nullptr || vec->channels < 4) {
    set_error(error, path + ": no 4-channel Vector pass");
    return false;
  }
  out = BevelStableFrame();
  out.frame = frame;
  out.colour = leading_channels(*combined, 3);
  half_round_all(out.colour);
  out.vector = leading_channels(*vec, 4);
  half_round_all(out.vector);

  const BevelImage *given_share = find_pass(passes, SHARE_PASS);
  if (given_share != nullptr && given_share->channels == 1) {
    out.share = *given_share;
  }
  else {
    const BevelImage *light[6];
    for (int i = 0; i < 6; i++) {
      light[i] = find_pass(passes, LIGHT_PASSES[i]);
    }
    /* Reflective share uses the Combined pass read from the file (half values held in float). */
    bevel_stable_share(
        *combined, light[0], light[1], light[2], light[3], light[4], light[5], out.share);
  }
  half_round_all(out.share);

  const BevelImage *depth = find_pass(passes, "Depth");
  if (depth != nullptr && depth->channels >= 1) {
    out.depth = leading_channels(*depth, 1);
  }
  return true;
}

bool bevel_exr_write_rgb(const string &path, const BevelImage &rgb, string *error)
{
  if (rgb.empty() || rgb.channels != 3) {
    set_error(error, "write " + path + ": need an RGB image");
    return false;
  }
  std::unique_ptr<ImageOutput> out(ImageOutput::create(path));
  if (!out) {
    set_error(error, "cannot create " + path + ": " + OIIO::geterror());
    return false;
  }
  ImageSpec spec(rgb.width, rgb.height, 3, OIIO::TypeDesc::FLOAT);
  spec.attribute("compression", "zip");
  if (!out->open(path, spec)) {
    set_error(error, "cannot open " + path + " for writing: " + out->geterror());
    return false;
  }
  bool ok = out->write_image(OIIO::TypeDesc::FLOAT, rgb.data.data());
  if (!ok) {
    set_error(error, "cannot write " + path + ": " + out->geterror());
  }
  if (!out->close() && ok) {
    set_error(error, "cannot close " + path + ": " + out->geterror());
    ok = false;
  }
  return ok;
}

bool bevel_temporal_record_stable_exr(const string &record, const string &path, string *error)
{
  BevelStableFrame f;
  if (!bevel_temporal_record_read_stable(record, f, error)) {
    return false;
  }
  const int w = f.colour.width, h = f.colour.height;
  /* Channel names sort (as OpenEXR stores them) in the order the passes need. */
  struct Part {
    const BevelImage *img;
    vector<string> names;
  };
  vector<Part> parts = {
      {&f.colour, {"Bevel.Combined.R", "Bevel.Combined.G", "Bevel.Combined.B"}},
      {&f.vector, {"Bevel.Vector.V0", "Bevel.Vector.V1", "Bevel.Vector.V2", "Bevel.Vector.V3"}}};
  if (!f.depth.empty()) {
    parts.push_back({&f.depth, {"Bevel.Depth.Z"}});
  }
  if (!f.share.empty()) {
    parts.push_back({&f.share, {string("Bevel.") + SHARE_PASS + ".X"}});
  }
  std::vector<std::string> names;
  for (const Part &part : parts) {
    if (part.img->width != w || part.img->height != h ||
        part.img->channels != int(part.names.size()))
    {
      set_error(error, record + ": passes of different sizes");
      return false;
    }
    names.insert(names.end(), part.names.begin(), part.names.end());
  }
  const int nch = int(names.size());
  const size_t n = size_t(w) * h;
  vector<float> pixels(n * nch);
  int base = 0;
  for (const Part &part : parts) {
    const int ch = part.img->channels;
    for (size_t p = 0; p < n; p++) {
      for (int c = 0; c < ch; c++) {
        pixels[p * nch + base + c] = part.img->data[p * ch + c];
      }
    }
    base += ch;
  }

  std::unique_ptr<ImageOutput> out(ImageOutput::create(path));
  if (!out) {
    set_error(error, "cannot create " + path + ": " + OIIO::geterror());
    return false;
  }
  ImageSpec spec(w, h, nch, OIIO::TypeDesc::FLOAT);
  spec.channelnames = names;
  spec.attribute("compression", "zip");
  if (!out->open(path, spec)) {
    set_error(error, "cannot open " + path + " for writing: " + out->geterror());
    return false;
  }
  bool ok = out->write_image(OIIO::TypeDesc::FLOAT, pixels.data());
  if (!ok) {
    set_error(error, "cannot write " + path + ": " + out->geterror());
  }
  if (!out->close() && ok) {
    set_error(error, "cannot close " + path + ": " + out->geterror());
    ok = false;
  }
  return ok;
}

bool bevel_frame_pattern_valid(const string &pattern, string *error)
{
  FramePattern fp;
  return parse_pattern(pattern, fp, error);
}

string bevel_frame_path(const string &pattern, const int frame)
{
  FramePattern fp;
  if (!parse_pattern(pattern, fp, nullptr)) {
    return string();
  }
  char buf[64];
  if (fp.zero) {
    std::snprintf(buf, sizeof(buf), "%0*d", fp.width, frame);
  }
  else {
    std::snprintf(buf, sizeof(buf), "%*d", fp.width, frame);
  }
  return unescape_percent(pattern.substr(0, fp.begin)) + buf +
         unescape_percent(pattern.substr(fp.end));
}

bool bevel_temporal_stable_files(const string &pattern,
                                 const int first,
                                 const int last,
                                 const string &out_dir,
                                 const BevelStableParams &params,
                                 const vector<int> &cuts,
                                 BevelStableFilesResult &result,
                                 string *error)
{
  result = BevelStableFilesResult();
  if (!bevel_frame_pattern_valid(pattern, error)) {
    return false;
  }
  if (last < first) {
    set_error(error, "last frame is before the first frame");
    return false;
  }
  if (params.radius < 0) {
    set_error(error, "negative radius");
    return false;
  }
  if (!path_is_directory(out_dir) && !path_create_directories(path_join(out_dir, "x"))) {
    set_error(error, "cannot create output directory " + out_dir);
    return false;
  }

  const double t_start = time_dt();
  TaskScheduler::init();
  result.threads = TaskScheduler::max_concurrency();
#ifdef WITH_TBB_GLOBAL_CONTROL
  /* The arena reports the hardware; Blender's `-t` caps it through a global control. */
  result.threads = std::min(result.threads,
                            int(tbb::global_control::active_value(
                                tbb::global_control::max_allowed_parallelism)));
#endif
  bool ok = true;
  {
    OIIOThreadsScope oiio_threads(result.threads);
    const int lo_read = first - params.radius, hi_read = last + params.radius;
    map<int, string> on_disk;
    for (int f = lo_read; f <= hi_read; f++) {
      const string path = bevel_frame_path(pattern, f);
      if (path_exists(path)) {
        on_disk[f] = path;
      }
    }

    map<int, std::unique_ptr<BevelStableFrame>> cache;
    for (int t = first; t <= last && ok; t++) {
      if (on_disk.find(t) == on_disk.end()) {
        result.missing.push_back(t);
        continue;
      }
      int lo = t - params.radius, hi = t + params.radius;
      bool have_lo = false, have_hi = false;
      for (const int c : cuts) {
        if (c <= t && (!have_lo || c > lo)) {
          lo = c;
          have_lo = true;
        }
        if (c > t && (!have_hi || c - 1 < hi)) {
          hi = c - 1;
          have_hi = true;
        }
      }
      const int k_begin = std::max(t - params.radius, lo);
      const int k_end = std::min(t + params.radius, hi);

      /* Release frames no later window can use. */
      for (auto it = cache.begin(); it != cache.end();) {
        it = (it->first < t - params.radius) ? cache.erase(it) : std::next(it);
      }

      map<int, const BevelStableFrame *> window;
      for (int k = k_begin; k <= k_end && ok; k++) {
        const auto disk = on_disk.find(k);
        if (disk == on_disk.end()) {
          continue;
        }
        auto cached = cache.find(k);
        if (cached == cache.end()) {
          auto frame = std::make_unique<BevelStableFrame>();
          if (!bevel_stable_frame_from_exr(disk->second, k, *frame, error)) {
            ok = false;
            break;
          }
          result.frames_read++;
          result.frames_with_share += frame->share.empty() ? 0 : 1;
          cached = cache.emplace(k, std::move(frame)).first;
        }
        window[k] = cached->second.get();
      }
      if (!ok) {
        break;
      }

      BevelImage out_rgb;
      BevelStableStats stats;
      string blend_error;
      if (!bevel_temporal_stable(window, t, params, out_rgb, &stats, &blend_error)) {
        set_error(error, "frame " + std::to_string(t) + ": " + blend_error);
        ok = false;
        break;
      }
      string name = path_filename(on_disk[t]);
      const size_t dot = name.rfind('.');
      if (dot != string::npos) {
        name = name.substr(0, dot);
      }
      if (!bevel_exr_write_rgb(path_join(out_dir, name + ".exr"), out_rgb, error)) {
        ok = false;
        break;
      }
      result.cuts[t] = stats.cut_at;
      result.frames++;
    }
  }
  TaskScheduler::exit();
  result.seconds = time_dt() - t_start;
  result.seconds_per_frame = result.frames > 0 ? result.seconds / result.frames : 0.0;
  return ok;
}

CCL_NAMESPACE_END
