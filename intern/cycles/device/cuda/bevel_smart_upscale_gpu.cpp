/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SMART-UPSCALE-GPU -- GPU-resident Smart Upscale runner on CUDA and OptiX devices.
 * Launches the 4 Bevel-variant kernels (`kernel/film/bevel_smart_upscale.h`) by name via
 * `cuModuleGetFunction` on `cuModule` (zero `DeviceKernel` enum changes). OptiXDevice inherits
 * from CUDADevice and shares the same CUDA module for utility kernels.
 *
 * All temporary GPU buffers are allocated directly via `cuMemAlloc` / RAII `cuMemFree` (never
 * through `generic_alloc`), so OOM returns false cleanly for transparent host TBB fallback with
 * zero sticky device errors and zero host-mapping evictions. */

#ifdef WITH_CUDA

#  include <algorithm>
#  include <climits>
#  include <cmath>
#  include <cstdint>
#  include <vector>

#  include "device/bevel_smart_upscale_gpu.h"
#  include "device/cuda/device_impl.h"

#  include "util/log.h"
#  include "util/types.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr int BEVEL_SMART_UPSCALE_BLOCK_SIZE = 256;

static_assert(sizeof(int4) == 4 * sizeof(int), "int4 must match CUDA 16-byte layout");
static_assert(sizeof(float4) == 4 * sizeof(float), "float4 must match CUDA 16-byte layout");

/* RAII guard for temporary CUDA device allocations via `cuMemAlloc` / `cuMemFree` directly
 * (bypasses `generic_alloc` so OOM never sets a sticky device error or spills scene textures).
 * Caller must already hold `CUDAContextScope`. */
class BevelSmartUpscaleScratch {
 public:
  BevelSmartUpscaleScratch() = default;
  ~BevelSmartUpscaleScratch()
  {
    for (CUdeviceptr ptr : ptrs_) {
      if (ptr != 0) {
        cuMemFree(ptr);
      }
    }
  }
  BevelSmartUpscaleScratch(const BevelSmartUpscaleScratch &) = delete;
  BevelSmartUpscaleScratch &operator=(const BevelSmartUpscaleScratch &) = delete;

  CUdeviceptr alloc(const size_t bytes)
  {
    const size_t alloc_bytes = std::max<size_t>(bytes, sizeof(float));
    CUdeviceptr ptr = 0;
    if (cuMemAlloc(&ptr, alloc_bytes) != CUDA_SUCCESS || ptr == 0) {
      return 0;
    }
    ptrs_.push_back(ptr);
    return ptr;
  }

 private:
  std::vector<CUdeviceptr> ptrs_;
};

inline bool launch_1d(CUfunction fn, const size_t work, void **args)
{
  if (work == 0) {
    return true;
  }
  const unsigned int blocks = static_cast<unsigned int>(
      (work + BEVEL_SMART_UPSCALE_BLOCK_SIZE - 1) / BEVEL_SMART_UPSCALE_BLOCK_SIZE);
  return cuLaunchKernel(
             fn, blocks, 1, 1, BEVEL_SMART_UPSCALE_BLOCK_SIZE, 1, 1, 0, nullptr, args, nullptr) ==
         CUDA_SUCCESS;
}

inline CUfunction resolve_kernel(CUmodule mod, const char *name)
{
  CUfunction fn = nullptr;
  if (cuModuleGetFunction(&fn, mod, name) != CUDA_SUCCESS || fn == nullptr) {
    LOG_WARNING << "Bevel Smart Upscale (GPU): kernel " << name
                << " not found in CUDA module; falling back to host TBB";
    return nullptr;
  }
  return fn;
}

}  // namespace

bool CUDADevice::bevel_smart_upscale_gpu_supported() const
{
  if (cuModule == nullptr || !bevel_variant_module_ || !error_msg.empty()) {
    return false;
  }
  if (bevel_smart_upscale_gpu_disabled_by_env()) {
    return false;
  }
  return true;
}

device_ptr CUDADevice::bevel_device_scratch_alloc(const size_t bytes)
{
  if (bytes == 0 || have_error() || cuContext == nullptr) {
    return 0;
  }
  const CUDAContextScope scope(this);
  CUdeviceptr ptr = 0;
  if (cuMemAlloc(&ptr, bytes) != CUDA_SUCCESS || ptr == 0) {
    return 0;
  }
  return static_cast<device_ptr>(ptr);
}

void CUDADevice::bevel_device_scratch_free(const device_ptr ptr)
{
  if (ptr == 0 || cuContext == nullptr) {
    return;
  }
  const CUDAContextScope scope(this);
  cuMemFree(static_cast<CUdeviceptr>(ptr));
}

bool CUDADevice::bevel_device_buffer_copy_dtod(const device_ptr dst,
                                               const device_ptr src,
                                               const size_t bytes)
{
  if (bytes == 0) {
    return true;
  }
  if (dst == 0 || src == 0 || have_error() || cuContext == nullptr) {
    return false;
  }
  const CUDAContextScope scope(this);
  if (cuCtxSynchronize() != CUDA_SUCCESS) {
    return false;
  }
  if (cuMemcpyDtoD(static_cast<CUdeviceptr>(dst), static_cast<CUdeviceptr>(src), bytes) !=
      CUDA_SUCCESS)
  {
    return false;
  }
  return cuCtxSynchronize() == CUDA_SUCCESS;
}

bool CUDADevice::bevel_smart_upscale_gpu_lanczos(const BevelSmartUpscaleLanczosParams &params)
{
  if (!bevel_smart_upscale_gpu_supported() || have_error()) {
    return false;
  }
  if (params.low_render_buffer == 0 || params.low_w <= 0 || params.low_h <= 0 ||
      params.low_stride <= 0 || params.low_pass_stride <= 0 || params.low_base_index < 0 ||
      params.low_pass_combined < 0 || params.low_pass_combined + 3 >= params.low_pass_stride)
  {
    return false;
  }

  const float low_fallback_inv_scale =
      (params.low_fallback_inv_scale > 0.0f && std::isfinite(params.low_fallback_inv_scale)) ?
          params.low_fallback_inv_scale :
          ((params.fallback_num_samples > 0) ? (1.0f / float(params.fallback_num_samples)) : 1.0f);

  const CUDAContextScope scope(this);
  if (cuCtxSynchronize() != CUDA_SUCCESS) {
    return false;
  }

  /* Fast extract-only mode (OptiX 2x): copy normalized RGBA from `low_render_buffer` -> `dst_rgba`
   * without running Lanczos-3 resampling. */
  if (params.extract_only) {
    if (params.dst_rgba == 0) {
      return false;
    }
    const size_t total_px = size_t(params.low_w) * size_t(params.low_h);
    if (total_px > size_t(INT_MAX)) {
      return false;
    }
    const CUfunction extract_fn = resolve_kernel(cuModule,
                                                 "kernel_gpu_bevel_smart_upscale_extract_rgba");
    if (extract_fn == nullptr) {
      return false;
    }
    CUdeviceptr src_ptr = static_cast<CUdeviceptr>(params.low_render_buffer);
    CUdeviceptr dst_ptr = static_cast<CUdeviceptr>(params.dst_rgba);
    int w_arg = params.low_w;
    int h_arg = params.low_h;
    int stride_arg = params.low_stride;
    int pass_stride_arg = params.low_pass_stride;
    uint64_t base_arg = static_cast<uint64_t>(params.low_base_index);
    int pass_comb_arg = params.low_pass_combined;
    int pass_sc_arg = params.low_pass_sample_count;
    float inv_scale_arg = low_fallback_inv_scale;
    void *args[] = {&src_ptr,
                    &dst_ptr,
                    &w_arg,
                    &h_arg,
                    &stride_arg,
                    &pass_stride_arg,
                    &base_arg,
                    &pass_comb_arg,
                    &pass_sc_arg,
                    &inv_scale_arg};
    if (!launch_1d(extract_fn, total_px, args)) {
      return false;
    }
    return cuCtxSynchronize() == CUDA_SUCCESS;
  }

  if (params.out_w <= 0 || params.out_h <= 0) {
    return false;
  }
  if (!params.write_to_render_buffer && params.dst_rgba == 0) {
    return false;
  }
  if (params.write_to_render_buffer &&
      (params.out_render_buffer == 0 || params.out_stride <= 0 || params.out_pass_stride <= 0 ||
       params.out_base_index < 0 || params.out_pass_combined < 0 ||
       params.out_pass_combined + 3 >= params.out_pass_stride))
  {
    return false;
  }

  const size_t tmp_px = size_t(params.out_w) * size_t(params.low_h);
  const size_t out_px = size_t(params.out_w) * size_t(params.out_h);
  const size_t low_px = size_t(params.low_w) * size_t(params.low_h);
  if (tmp_px > size_t(INT_MAX) || out_px > size_t(INT_MAX) || low_px > size_t(INT_MAX)) {
    return false;
  }

  const CUfunction lanczos_x_fn = resolve_kernel(cuModule,
                                                 "kernel_gpu_bevel_smart_upscale_lanczos_x");
  const CUfunction lanczos_y_fn = resolve_kernel(cuModule,
                                                 "kernel_gpu_bevel_smart_upscale_lanczos_y");
  if (lanczos_x_fn == nullptr || lanczos_y_fn == nullptr) {
    return false;
  }

  BevelSmartUpscaleScratch scratch;

  /* When writing in-place into the same render buffer (`low_render_buffer == out_render_buffer`),
   * stage a compact tightly-packed `low_w * low_h * 4` RGBA copy first so `lanczos_y` can read
   * the 2x2 enclosing anti-ringing quad with zero read/write aliasing and minimal VRAM. */
  CUdeviceptr effective_low_ptr = static_cast<CUdeviceptr>(params.low_render_buffer);
  int effective_low_stride = params.low_stride;
  int effective_low_pass_stride = params.low_pass_stride;
  uint64_t effective_low_base_index = static_cast<uint64_t>(params.low_base_index);
  int effective_low_pass_combined = params.low_pass_combined;
  int effective_low_pass_sc = params.low_pass_sample_count;
  float effective_low_inv_scale = low_fallback_inv_scale;

  if (params.write_to_render_buffer && params.low_render_buffer == params.out_render_buffer) {
    const CUfunction extract_fn = resolve_kernel(cuModule,
                                                 "kernel_gpu_bevel_smart_upscale_extract_rgba");
    if (extract_fn == nullptr) {
      return false;
    }
    CUdeviceptr staged_low = scratch.alloc(low_px * 4 * sizeof(float));
    if (staged_low == 0) {
      return false;
    }
    CUdeviceptr orig_low_ptr = effective_low_ptr;
    int low_w_arg = params.low_w;
    int low_h_arg = params.low_h;
    int low_stride_arg = effective_low_stride;
    int low_ps_arg = effective_low_pass_stride;
    uint64_t low_base_arg = effective_low_base_index;
    int low_comb_arg = effective_low_pass_combined;
    int low_sc_arg = effective_low_pass_sc;
    float low_inv_arg = effective_low_inv_scale;
    void *extract_args[] = {&orig_low_ptr,
                            &staged_low,
                            &low_w_arg,
                            &low_h_arg,
                            &low_stride_arg,
                            &low_ps_arg,
                            &low_base_arg,
                            &low_comb_arg,
                            &low_sc_arg,
                            &low_inv_arg};
    if (!launch_1d(extract_fn, low_px, extract_args)) {
      return false;
    }
    effective_low_ptr = staged_low;
    effective_low_stride = params.low_w;
    effective_low_pass_stride = 4;
    effective_low_base_index = 0;
    effective_low_pass_combined = 0;
    effective_low_pass_sc = -1;
    effective_low_inv_scale = 1.0f;
  }

  CUdeviceptr tmp_rgba = scratch.alloc(tmp_px * 4 * sizeof(float));
  if (tmp_rgba == 0) {
    return false;
  }

  /* Pass 1: Horizontal 6-tap Anti-Ringed Lanczos-3 (`effective_low_ptr` -> `tmp_rgba`). */
  int low_w_arg = params.low_w;
  int low_h_arg = params.low_h;
  int out_w_arg = params.out_w;
  int out_h_arg = params.out_h;
  int low_full_x_arg = params.low_full_x;
  int low_full_w_arg = params.low_full_width;
  int out_full_x_arg = params.out_full_x;
  int out_full_w_arg = params.out_full_width;
  int anti_ring_arg = params.anti_ring ? (params.premul_transparency ? 2 : 1) : 0;

  {
    void *args_x[] = {&effective_low_ptr,
                      &tmp_rgba,
                      &low_w_arg,
                      &low_h_arg,
                      &effective_low_stride,
                      &effective_low_pass_stride,
                      &effective_low_base_index,
                      &effective_low_pass_combined,
                      &effective_low_pass_sc,
                      &effective_low_inv_scale,
                      &out_w_arg,
                      &low_full_x_arg,
                      &low_full_w_arg,
                      &out_full_x_arg,
                      &out_full_w_arg,
                      &anti_ring_arg};
    if (!launch_1d(lanczos_x_fn, tmp_px, args_x)) {
      return false;
    }
  }

  /* Pass 2: Vertical 6-tap Anti-Ringed Lanczos-3 (`tmp_rgba` + 2x2 quad -> `dst_rgba` /
   * `out_render_buffer`). */
  CUdeviceptr dst_rgba_ptr = static_cast<CUdeviceptr>(params.dst_rgba);
  CUdeviceptr out_rb_ptr = static_cast<CUdeviceptr>(params.out_render_buffer);
  int out_stride_arg = params.out_stride;
  int out_ps_arg = params.out_pass_stride;
  uint64_t out_base_arg = (params.out_base_index >= 0) ?
                              static_cast<uint64_t>(params.out_base_index) :
                              0ull;
  int out_comb_arg = params.out_pass_combined;
  float out_scale_arg = params.out_sample_scale;
  int write_rb_arg = params.write_to_render_buffer ? 1 : 0;
  int4 full_xy_arg = make_int4(
      params.low_full_x, params.low_full_y, params.out_full_x, params.out_full_y);
  int4 full_wh_arg = make_int4(
      params.low_full_width, params.low_full_height, params.out_full_width, params.out_full_height);

  {
    void *args_y[] = {&tmp_rgba,
                      &effective_low_ptr,
                      &dst_rgba_ptr,
                      &out_rb_ptr,
                      &low_w_arg,
                      &low_h_arg,
                      &effective_low_stride,
                      &effective_low_pass_stride,
                      &effective_low_base_index,
                      &effective_low_pass_combined,
                      &effective_low_pass_sc,
                      &effective_low_inv_scale,
                      &out_w_arg,
                      &out_h_arg,
                      &out_stride_arg,
                      &out_ps_arg,
                      &out_base_arg,
                      &out_comb_arg,
                      &out_scale_arg,
                      &write_rb_arg,
                      &anti_ring_arg,
                      &full_xy_arg,
                      &full_wh_arg};
    if (!launch_1d(lanczos_y_fn, out_px, args_y)) {
      return false;
    }
  }

  return cuCtxSynchronize() == CUDA_SUCCESS;
}

bool CUDADevice::bevel_smart_upscale_gpu_rcas(const BevelSmartUpscaleRcasParams &params)
{
  if (!bevel_smart_upscale_gpu_supported() || have_error()) {
    return false;
  }
  if (params.u2x_rgba == 0 || params.out_render_buffer == 0 ||
      params.u2x_rgba == params.out_render_buffer || params.width <= 0 || params.height <= 0 ||
      params.out_stride <= 0 || params.out_pass_stride <= 0 || params.out_base_index < 0 ||
      params.out_pass_combined < 0 || params.out_pass_combined + 3 >= params.out_pass_stride)
  {
    return false;
  }

  const size_t total_px = size_t(params.width) * size_t(params.height);
  if (total_px > size_t(INT_MAX)) {
    return false;
  }

  const CUDAContextScope scope(this);
  if (cuCtxSynchronize() != CUDA_SUCCESS) {
    return false;
  }

  const CUfunction rcas_fn = resolve_kernel(cuModule, "kernel_gpu_bevel_smart_upscale_rcas");
  if (rcas_fn == nullptr) {
    return false;
  }

  CUdeviceptr u2x_ptr = static_cast<CUdeviceptr>(params.u2x_rgba);
  CUdeviceptr out_ptr = static_cast<CUdeviceptr>(params.out_render_buffer);
  int width_arg = params.width;
  int height_arg = params.height;
  int out_stride_arg = params.out_stride;
  int out_ps_arg = params.out_pass_stride;
  uint64_t out_base_arg = static_cast<uint64_t>(params.out_base_index);
  int out_comb_arg = params.out_pass_combined;
  float out_scale_arg = params.out_sample_scale;
  int write_alpha_arg = params.write_alpha ? 1 : 0;
  float exposure_arg = (std::isfinite(params.exposure) && params.exposure > 1e-6f) ?
                           params.exposure :
                           1.0f;
  float rcas_sharpness_arg = (std::isfinite(params.rcas_sharpness) &&
                              params.rcas_sharpness > 0.0f) ?
                                 params.rcas_sharpness :
                                 0.0f;
  int rcas_denoise_arg = params.rcas_denoise ? 1 : 0;

  void *args_rcas[] = {&u2x_ptr,
                       &out_ptr,
                       &width_arg,
                       &height_arg,
                       &out_stride_arg,
                       &out_ps_arg,
                       &out_base_arg,
                       &out_comb_arg,
                       &out_scale_arg,
                       &write_alpha_arg,
                       &exposure_arg,
                       &rcas_sharpness_arg,
                       &rcas_denoise_arg};
  if (!launch_1d(rcas_fn, total_px, args_rcas)) {
    return false;
  }

  return cuCtxSynchronize() == CUDA_SUCCESS;
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
