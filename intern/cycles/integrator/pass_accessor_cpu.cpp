/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/device.h"

/* BEVEL: BV-PASS-FAST begin */
#include <algorithm>
/* BEVEL: BV-PASS-FAST end */

#include "integrator/pass_accessor_cpu.h"

#include "session/buffers.h"

#include "util/log.h"
/* BEVEL: BV-PASS-FAST begin */
#include "util/math_base.h"
#include "util/vector.h"
/* BEVEL: BV-PASS-FAST end */
#include "util/tbb.h"

#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* --------------------------------------------------------------------
 * Kernel processing.
 */

inline void PassAccessorCPU::run_get_pass_kernel_processor_float(
    const KernelFilmConvert *kfilm_convert,
    const RenderBuffers *render_buffers,
    const BufferParams &buffer_params,
    const Destination &destination,
    const CPUKernels::FilmConvertFunction func) const
{
  /* NOTE: No overlays are applied since they are not used for final renders.
   * Can be supported via some sort of specialization to avoid code duplication. */

  DCHECK_EQ(destination.stride, 0) << "Custom stride for float destination is not implemented.";

  const int64_t pass_stride = buffer_params.pass_stride;
  const int64_t buffer_row_stride = buffer_params.stride * buffer_params.pass_stride;

  const float *window_data = render_buffers->buffer.data() + buffer_params.window_x * pass_stride +
                             buffer_params.window_y * buffer_row_stride;

  const int pixel_stride = destination.pixel_stride ? destination.pixel_stride :
                                                      destination.num_components;

  parallel_for(0, buffer_params.window_height, [&](int64_t y) {
    const float *buffer = window_data + y * buffer_row_stride;
    float *pixel = destination.pixels + destination.pixel_offset +
                   (y * buffer_params.window_width + destination.offset) * pixel_stride;
    func(kfilm_convert, buffer, pixel, buffer_params.window_width, pass_stride, pixel_stride);
  });
}

inline void PassAccessorCPU::run_get_pass_kernel_processor_half_rgba(
    const KernelFilmConvert *kfilm_convert,
    const RenderBuffers *render_buffers,
    const BufferParams &buffer_params,
    const Destination &destination,
    const CPUKernels::FilmConvertHalfRGBAFunction func) const
{
  const int64_t pass_stride = buffer_params.pass_stride;
  const int64_t buffer_row_stride = buffer_params.stride * buffer_params.pass_stride;

  const float *window_data = render_buffers->buffer.data() + buffer_params.window_x * pass_stride +
                             buffer_params.window_y * buffer_row_stride;

  half4 *dst_start = destination.pixels_half_rgba + destination.offset;
  const int destination_stride = destination.stride != 0 ? destination.stride :
                                                           buffer_params.window_width;

  parallel_for(0, buffer_params.window_height, [&](int64_t y) {
    const float *buffer = window_data + y * buffer_row_stride;
    half4 *pixel = dst_start + y * destination_stride;
    func(kfilm_convert, buffer, pixel, buffer_params.window_width, pass_stride);
  });
}

/* --------------------------------------------------------------------
 * Pass accessors.
 */

#define DEFINE_PASS_ACCESSOR(pass) \
  void PassAccessorCPU::get_pass_##pass(const RenderBuffers *render_buffers, \
                                        const BufferParams &buffer_params, \
                                        const Destination &destination) const \
  { \
    const CPUKernels &kernels = Device::get_cpu_kernels(); \
    KernelFilmConvert kfilm_convert; \
    init_kernel_film_convert(&kfilm_convert, buffer_params, destination); \
\
    if (destination.pixels) { \
      run_get_pass_kernel_processor_float(&kfilm_convert, \
                                          render_buffers, \
                                          buffer_params, \
                                          destination, \
                                          kernels.film_convert_##pass); \
    } \
\
    if (destination.pixels_half_rgba) { \
      run_get_pass_kernel_processor_half_rgba(&kfilm_convert, \
                                              render_buffers, \
                                              buffer_params, \
                                              destination, \
                                              kernels.film_convert_half_rgba_##pass); \
    } \
  }

/* Float (scalar) passes. */
DEFINE_PASS_ACCESSOR(depth)
DEFINE_PASS_ACCESSOR(mist)
DEFINE_PASS_ACCESSOR(volume_majorant)
DEFINE_PASS_ACCESSOR(sample_count)
DEFINE_PASS_ACCESSOR(float)

/* Float3 passes. */
DEFINE_PASS_ACCESSOR(light_path)
DEFINE_PASS_ACCESSOR(shadow_catcher)
DEFINE_PASS_ACCESSOR(rgbe)
DEFINE_PASS_ACCESSOR(float3)

/* Float4 passes. */
DEFINE_PASS_ACCESSOR(motion)
DEFINE_PASS_ACCESSOR(cryptomatte)
DEFINE_PASS_ACCESSOR(shadow_catcher_matte_with_shadow)
DEFINE_PASS_ACCESSOR(combined)
DEFINE_PASS_ACCESSOR(float4)

#undef DEFINE_PASS_ACCESSOR

/* BEVEL: BV-PASS-FAST begin */
namespace {

struct BevelPreparedPass {
  KernelFilmConvert kfilm_convert;
  const CPUKernels::FilmConvertFunction *func = nullptr;
  float *dst_base = nullptr;
  int num_written_components = 0;
  int dest_num_components = 0;
  int pixel_stride = 0;
  bool needs_pad = false;
};

static inline void bevel_pad_strip_pixels(float *dst_strip,
                                          const int width,
                                          const int src_num_components,
                                          const int dest_num_components)
{
  float *pixel = dst_strip;
  for (int i = 0; i < width; ++i, pixel += dest_num_components) {
    if (dest_num_components >= 3 && src_num_components == 1) {
      pixel[1] = pixel[0];
      pixel[2] = pixel[0];
    }
    if (dest_num_components >= 4) {
      pixel[3] = 1.0f;
    }
  }
}

static bool bevel_resolve_film_convert(const CPUKernels &kernels,
                                       const PassAccessor::PassAccessInfo &info,
                                       const PassAccessor::Destination &destination,
                                       const CPUKernels::FilmConvertFunction *&out_func,
                                       int &out_num_written_components)
{
  const PassType type = info.type;
  const PassMode mode = info.mode;
  const PassInfo pass_info = Pass::get_info(type, mode, info.include_albedo, info.is_lightgroup);
  int num_written_components = pass_info.num_components;
  const CPUKernels::FilmConvertFunction *func = nullptr;

  if (pass_info.num_components == 1) {
    if (is_volume_guiding_pass(type)) {
      func = &kernels.film_convert_rgbe;
      num_written_components = 3;
    }
    else if (mode == PassMode::DENOISED) {
      func = &kernels.film_convert_float;
    }
    else if (type == PASS_DEPTH) {
      func = &kernels.film_convert_depth;
    }
    else if (type == PASS_MIST) {
      func = &kernels.film_convert_mist;
    }
    else if (type == PASS_VOLUME_MAJORANT) {
      func = &kernels.film_convert_volume_majorant;
    }
    else if (type == PASS_SAMPLE_COUNT) {
      func = &kernels.film_convert_sample_count;
    }
    else {
      func = &kernels.film_convert_float;
    }
  }
  else if (type == PASS_MOTION) {
    DCHECK_EQ(destination.num_components, 4) << "Motion pass must have 4 components";
    func = &kernels.film_convert_motion;
  }
  else if (type == PASS_CRYPTOMATTE) {
    DCHECK_EQ(destination.num_components, 4) << "Cryptomatte pass must have 4 components";
    func = &kernels.film_convert_cryptomatte;
  }
  else {
    DCHECK(destination.num_components == 3 || destination.num_components == 4)
        << pass_type_as_string(type) << " pass must have 3 or 4 components";

    if (type == PASS_SHADOW_CATCHER_MATTE && info.use_approximate_shadow_catcher) {
      func = &kernels.film_convert_shadow_catcher_matte_with_shadow;
    }
    else if (type == PASS_SHADOW_CATCHER && mode != PassMode::DENOISED) {
      func = &kernels.film_convert_shadow_catcher;
    }
    else if ((pass_info.divide_type != PASS_NONE || pass_info.direct_type != PASS_NONE ||
              pass_info.indirect_type != PASS_NONE) &&
             mode != PassMode::DENOISED)
    {
      func = &kernels.film_convert_light_path;
      num_written_components = 4;
    }
    else {
      if (pass_info.num_components == 3) {
        func = &kernels.film_convert_float3;
        if (type == PASS_DIFFUSE_COLOR || type == PASS_GLOSSY_COLOR ||
            type == PASS_TRANSMISSION_COLOR)
        {
          num_written_components = destination.num_components;
        }
      }
      else if (pass_info.num_components == 4) {
        if (destination.num_components == 3) {
          func = &kernels.film_convert_float3;
        }
        else if (type == PASS_COMBINED || type == PASS_SHADOW_CATCHER ||
                 type == PASS_SHADOW_CATCHER_MATTE)
        {
          func = &kernels.film_convert_combined;
        }
        else {
          func = &kernels.film_convert_float4;
        }
      }
    }
  }

  if (func == nullptr) {
    return false;
  }

  out_func = func;
  out_num_written_components = num_written_components;
  return true;
}

}  // namespace

bool PassAccessorCPU::bevel_get_render_tile_passes_batched(const RenderBuffers *render_buffers,
                                                           const BufferParams &buffer_params,
                                                           std::span<const BatchedPass> passes)
{
  if (render_buffers == nullptr || render_buffers->buffer.data() == nullptr) {
    return false;
  }

  if (passes.empty()) {
    return true;
  }

  const bool has_overscan = (buffer_params.window_width != buffer_params.width ||
                             buffer_params.window_height != buffer_params.height);
  if (passes.size() < 2 || has_overscan || buffer_params.window_width <= 0 ||
      buffer_params.window_height <= 0 || buffer_params.pass_stride <= 0)
  {
    bool ok = true;
    for (const BatchedPass &p : passes) {
      const PassAccessorCPU accessor(p.pass_access_info, p.exposure, p.num_samples);
      if (!accessor.get_render_tile_pixels(render_buffers, buffer_params, p.destination)) {
        ok = false;
      }
    }
    return ok;
  }

  const CPUKernels &kernels = Device::get_cpu_kernels();

  vector<BevelPreparedPass> prepared;
  prepared.reserve(passes.size());
  vector<size_t> fallback_indices;

  for (size_t i = 0; i < passes.size(); ++i) {
    const BatchedPass &p = passes[i];
    const Destination &dst = p.destination;
    const bool eligible = (dst.pixels != nullptr && dst.pixels_half_rgba == nullptr &&
                           dst.stride == 0 && dst.pixel_offset == 0 && dst.num_components > 0 &&
                           (dst.pixel_stride == 0 || dst.pixel_stride == dst.num_components));
    if (!eligible) {
      fallback_indices.push_back(i);
      continue;
    }

    const CPUKernels::FilmConvertFunction *func = nullptr;
    int num_written_components = 0;
    if (!bevel_resolve_film_convert(
            kernels, p.pass_access_info, dst, func, num_written_components))
    {
      fallback_indices.push_back(i);
      continue;
    }

    BevelPreparedPass entry;
    const PassAccessorCPU accessor(p.pass_access_info, p.exposure, p.num_samples);
    accessor.init_kernel_film_convert(&entry.kfilm_convert, buffer_params, dst);
    entry.func = func;
    entry.dest_num_components = dst.num_components;
    entry.pixel_stride = dst.pixel_stride ? dst.pixel_stride : dst.num_components;
    entry.dst_base = dst.pixels + static_cast<int64_t>(dst.offset) * entry.pixel_stride;
    entry.num_written_components = num_written_components;
    entry.needs_pad = (num_written_components < dst.num_components);
    prepared.push_back(entry);
  }

  if (prepared.size() < 2) {
    bool ok = true;
    for (const BatchedPass &p : passes) {
      const PassAccessorCPU accessor(p.pass_access_info, p.exposure, p.num_samples);
      if (!accessor.get_render_tile_pixels(render_buffers, buffer_params, p.destination)) {
        ok = false;
      }
    }
    return ok;
  }

  bool ok = true;
  for (const size_t idx : fallback_indices) {
    const BatchedPass &p = passes[idx];
    const PassAccessorCPU accessor(p.pass_access_info, p.exposure, p.num_samples);
    if (!accessor.get_render_tile_pixels(render_buffers, buffer_params, p.destination)) {
      ok = false;
    }
  }

  const int64_t pass_stride = buffer_params.pass_stride;
  const int64_t buffer_row_stride = static_cast<int64_t>(buffer_params.stride) * pass_stride;
  const int64_t window_width = buffer_params.window_width;
  const int64_t window_height = buffer_params.window_height;

  const float *window_data = render_buffers->buffer.data() +
                             static_cast<int64_t>(buffer_params.window_x) * pass_stride +
                             static_cast<int64_t>(buffer_params.window_y) * buffer_row_stride;

  /* Size each horizontal strip so `strip_w * pass_stride * 4 B <= 64 KiB`, keeping the source
   * render-buffer strip hot in per-core L2 cache while every pass in the batch runs on it. */
  constexpr int64_t kTargetL2StripBytes = 64 * 1024;
  const int64_t bytes_per_pixel = pass_stride * static_cast<int64_t>(sizeof(float));
  const int64_t strip_w = std::clamp<int64_t>(
      bytes_per_pixel > 0 ? (kTargetL2StripBytes / bytes_per_pixel) : 256, 16, 256);

  parallel_for(int64_t(0), window_height, [&](const int64_t y) {
    const float *src_row = window_data + y * buffer_row_stride;
    for (int64_t x = 0; x < window_width; x += strip_w) {
      const int cur_w = static_cast<int>(std::min<int64_t>(strip_w, window_width - x));
      const float *src_strip = src_row + x * pass_stride;
      for (const BevelPreparedPass &entry : prepared) {
        float *dst_strip = entry.dst_base + (y * window_width + x) * entry.pixel_stride;
        (*entry.func)(&entry.kfilm_convert,
                      src_strip,
                      dst_strip,
                      cur_w,
                      static_cast<int>(pass_stride),
                      entry.pixel_stride);
        if (entry.needs_pad) {
          bevel_pad_strip_pixels(
              dst_strip, cur_w, entry.num_written_components, entry.dest_num_components);
        }
      }
    }
  });

  return ok;
}
/* BEVEL: BV-PASS-FAST end */

CCL_NAMESPACE_END
