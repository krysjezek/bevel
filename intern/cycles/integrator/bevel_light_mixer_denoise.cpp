/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/bevel_light_mixer_denoise.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

#include "device/denoise.h"
#include "session/buffers.h"
#include "util/math.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr float BEVEL_LIGHT_MIXER_INPUT_SCALE_MIN = 1e-4f;
constexpr float BEVEL_LIGHT_MIXER_INPUT_SCALE_MAX = 1e4f;

inline float3 bevel_lm_finite_or_zero3(const float3 v)
{
  return make_float3(std::isfinite(v.x) ? v.x : 0.0f,
                     std::isfinite(v.y) ? v.y : 0.0f,
                     std::isfinite(v.z) ? v.z : 0.0f);
}

inline float3 bevel_lm_read_pass3(const float *px, const int pass_offset)
{
  if (pass_offset == PASS_UNUSED) {
    return zero_float3();
  }
  return bevel_lm_finite_or_zero3(
      make_float3(px[pass_offset + 0], px[pass_offset + 1], px[pass_offset + 2]));
}

inline float3 bevel_lm_load_rgb(const float *buf, const size_t pixel_index)
{
  const size_t i = pixel_index * 3;
  return make_float3(buf[i + 0], buf[i + 1], buf[i + 2]);
}

inline void bevel_lm_store_rgb(float *buf, const size_t pixel_index, const float3 v)
{
  const size_t i = pixel_index * 3;
  buf[i + 0] = v.x;
  buf[i + 1] = v.y;
  buf[i + 2] = v.z;
}

inline float3 bevel_lm_clamp_nonnegative(const float3 val, const float3 orig)
{
  return make_float3((orig.x >= 0.0f && val.x < 0.0f) ? 0.0f : val.x,
                     (orig.y >= 0.0f && val.y < 0.0f) ? 0.0f : val.y,
                     (orig.z >= 0.0f && val.z < 0.0f) ? 0.0f : val.z);
}

}  // namespace

float bevel_light_mixer_estimate_input_scale(const float *rgb, const size_t num_pixels)
{
  if (rgb == nullptr || num_pixels == 0) {
    return 1.0f;
  }

  constexpr size_t kMaxSamples = 65536;
  const size_t step = (num_pixels > kMaxSamples) ? (num_pixels / kMaxSamples) : 1;

  std::vector<float> log_lums;
  log_lums.reserve(std::min(num_pixels, kMaxSamples));

  for (size_t i = 0; i < num_pixels; i += step) {
    const float r = rgb[i * 3 + 0];
    const float g = rgb[i * 3 + 1];
    const float b = rgb[i * 3 + 2];
    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
      continue;
    }
    const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    if (lum > 1e-6f && std::isfinite(lum)) {
      log_lums.push_back(std::log(lum));
    }
  }

  if (log_lums.empty()) {
    return 1.0f;
  }

  const size_t mid = log_lums.size() / 2;
  std::nth_element(log_lums.begin(), log_lums.begin() + mid, log_lums.end());
  float med_log = log_lums[mid];
  if ((log_lums.size() & 1U) == 0U && mid > 0) {
    const float prev_max = *std::max_element(log_lums.begin(), log_lums.begin() + mid);
    med_log = 0.5f * (prev_max + med_log);
  }

  const float med_lum = std::exp(med_log);
  if (!std::isfinite(med_lum) || med_lum <= 1e-6f) {
    return 1.0f;
  }

  /* Match OIDN's autoexposure middle-gray key (0.18). */
  const float scale = 0.18f / med_lum;
  if (!std::isfinite(scale)) {
    return 1.0f;
  }
  return clamp(scale, BEVEL_LIGHT_MIXER_INPUT_SCALE_MIN, BEVEL_LIGHT_MIXER_INPUT_SCALE_MAX);
}

int bevel_light_mixer_count_passes(const BufferParams &buffer_params)
{
  int count = 0;
  for (const BufferPass &pass : buffer_params.passes) {
    if (pass.type == PASS_COMBINED && !pass.lightgroup.empty() && pass.offset != PASS_UNUSED) {
      ++count;
    }
  }
  return count;
}

bool bevel_light_mixer_denoise_should_run(const DenoiseParams &params, const int num_lightgroups)
{
  return params.use && params.bevel_light_mixer_denoise && num_lightgroups > 0;
}

bool bevel_light_mixer_denoise_buffer_cpu(const BufferParams &buffer_params,
                                          const BufferParams &denoised_buffer_params,
                                          RenderBuffers *render_buffers,
                                          const int num_samples,
                                          const DenoiseParams &denoise_params,
                                          const BevelLightGroupOIDNExecFn &exec_oidn,
                                          const std::function<bool()> &is_cancelled)
{
  const int num_lightgroups = bevel_light_mixer_count_passes(buffer_params);
  if (!bevel_light_mixer_denoise_should_run(denoise_params, num_lightgroups)) {
    return true;
  }

  if (buffer_params.width <= 0 || buffer_params.height <= 0) {
    return true;
  }

  /* Skip when denoiser upscaling alters dimensions between noisy and denoised buffers. */
  if (buffer_params.width != denoised_buffer_params.width ||
      buffer_params.height != denoised_buffer_params.height)
  {
    return true;
  }

  if (render_buffers == nullptr || !exec_oidn) {
    return false;
  }

  float *buffer_data = render_buffers->buffer.data();
  if (buffer_data == nullptr) {
    return false;
  }

  const int width = buffer_params.width;
  const int height = buffer_params.height;
  const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  const size_t num_floats = num_pixels * 3;

  const int off_den_albedo = buffer_params.get_pass_offset(PASS_DENOISING_ALBEDO);
  const int off_den_normal = buffer_params.get_pass_offset(PASS_DENOISING_NORMAL);
  const int off_samples = buffer_params.get_pass_offset(PASS_SAMPLE_COUNT);

  const bool want_albedo = ((denoise_params.passes & DENOISER_PASS_ALBEDO) != 0) &&
                           (off_den_albedo != PASS_UNUSED);
  const bool want_normal = ((denoise_params.passes & DENOISER_PASS_NORMAL) != 0) &&
                           (off_den_normal != PASS_UNUSED);
  const bool clean_aux = (denoise_params.prefilter != DENOISER_PREFILTER_FAST);

  std::vector<uint32_t> sample_counts(num_pixels, 0U);
  std::vector<float> guide_albedo;
  std::vector<float> guide_normal;
  if (want_albedo) {
    guide_albedo.resize(num_floats, 0.0f);
  }
  else if (want_normal) {
    /* OIDN requires an albedo buffer whenever a normal guide is bound. */
    guide_albedo.assign(num_floats, 0.5f);
  }
  if (want_normal) {
    guide_normal.resize(num_floats, 0.0f);
  }

  const int64_t full_x = buffer_params.full_x;
  const int64_t full_y = buffer_params.full_y;
  const int64_t offset = buffer_params.offset;
  const int64_t stride = buffer_params.stride;
  const int64_t pass_stride = buffer_params.pass_stride;
  const int64_t row_stride = stride * pass_stride;
  const int64_t buffer_offset = (offset + full_x + full_y * stride) * pass_stride;

  /* Extract shared per-pixel sample counts and guiding passes once for all light groups. */
  parallel_for(0, height, [&](const int y) {
    const float *row_ptr = buffer_data + buffer_offset + static_cast<int64_t>(y) * row_stride;
    for (int x = 0; x < width; ++x) {
      const float *px = row_ptr + static_cast<int64_t>(x) * pass_stride;
      const size_t p = static_cast<size_t>(y) * static_cast<size_t>(width) +
                       static_cast<size_t>(x);

      const uint32_t ns = (off_samples != PASS_UNUSED) ?
                              __float_as_uint(px[off_samples]) :
                              static_cast<uint32_t>(std::max(num_samples, 0));
      sample_counts[p] = ns;
      const float inv_ns = (ns > 0U) ? (1.0f / static_cast<float>(ns)) : 0.0f;

      if (want_albedo) {
        bevel_lm_store_rgb(guide_albedo.data(), p, bevel_lm_read_pass3(px, off_den_albedo) * inv_ns);
      }
      if (want_normal) {
        bevel_lm_store_rgb(guide_normal.data(), p, bevel_lm_read_pass3(px, off_den_normal) * inv_ns);
      }
    }
  });

  const float *albedo_ptr = guide_albedo.empty() ? nullptr : guide_albedo.data();
  const float *normal_ptr = guide_normal.empty() ? nullptr : guide_normal.data();

  std::vector<float> lg_buf(num_floats, 0.0f);
  std::vector<float> orig_buf(num_floats, 0.0f);

  for (const BufferPass &pass : buffer_params.passes) {
    if (pass.type != PASS_COMBINED || pass.lightgroup.empty() || pass.offset == PASS_UNUSED) {
      continue;
    }

    if (is_cancelled && is_cancelled()) {
      return false;
    }

    std::atomic<bool> has_signal{false};
    parallel_for(0, height, [&](const int y) {
      const float *row_ptr = buffer_data + buffer_offset + static_cast<int64_t>(y) * row_stride;
      bool row_has_signal = false;
      for (int x = 0; x < width; ++x) {
        const float *px = row_ptr + static_cast<int64_t>(x) * pass_stride;
        const size_t p = static_cast<size_t>(y) * static_cast<size_t>(width) +
                         static_cast<size_t>(x);
        const uint32_t ns = sample_counts[p];
        const float inv_ns = (ns > 0U) ? (1.0f / static_cast<float>(ns)) : 0.0f;
        const float3 rgb = bevel_lm_read_pass3(px, pass.offset) * inv_ns;
        bevel_lm_store_rgb(lg_buf.data(), p, rgb);
        bevel_lm_store_rgb(orig_buf.data(), p, rgb);
        if (!row_has_signal && (rgb.x != 0.0f || rgb.y != 0.0f || rgb.z != 0.0f)) {
          row_has_signal = true;
        }
      }
      if (row_has_signal) {
        has_signal.store(true, std::memory_order_relaxed);
      }
    });

    if (!has_signal.load(std::memory_order_relaxed)) {
      continue;
    }

    const float input_scale = bevel_light_mixer_estimate_input_scale(lg_buf.data(), num_pixels);
    if (!exec_oidn(lg_buf.data(), albedo_ptr, normal_ptr, input_scale, clean_aux)) {
      return false;
    }

    if (is_cancelled && is_cancelled()) {
      return false;
    }

    /* Write denoised 3-component RGB light-group pass back in-place, scaled by sample count. */
    parallel_for(0, height, [&](const int y) {
      float *row_ptr = buffer_data + buffer_offset + static_cast<int64_t>(y) * row_stride;
      for (int x = 0; x < width; ++x) {
        float *px = row_ptr + static_cast<int64_t>(x) * pass_stride;
        const size_t p = static_cast<size_t>(y) * static_cast<size_t>(width) +
                         static_cast<size_t>(x);
        const float pixel_scale = static_cast<float>(sample_counts[p]);
        const float3 orig = bevel_lm_load_rgb(orig_buf.data(), p);
        const float3 denoised = bevel_lm_clamp_nonnegative(
            bevel_lm_finite_or_zero3(bevel_lm_load_rgb(lg_buf.data(), p)), orig);
        float *dst = px + pass.offset;
        dst[0] = denoised.x * pixel_scale;
        dst[1] = denoised.y * pixel_scale;
        dst[2] = denoised.z * pixel_scale;
      }
    });
  }

  return true;
}

CCL_NAMESPACE_END
