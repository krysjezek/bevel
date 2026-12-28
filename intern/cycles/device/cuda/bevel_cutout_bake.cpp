/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows bake on CUDA and OptiX devices: launches the
 * Bevel-variant CUDA module's texture-space grid bake kernels by name
 * (`kernel/device/gpu/bevel_cutout_kernels.h`) on the render device's own image data.
 * OptiXDevice inherits from CUDADevice and loads the same CUDA module for utility kernels. */

#ifdef WITH_CUDA

#  include <algorithm>

#  include "device/cuda/device_impl.h"

#  include "device/bevel_cutout_bake.h"

#  include "kernel/geom/bevel_cutout_bake.h"

#  include "util/log.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Threads per block for the bake kernels (compiled with the default bound). */
constexpr int BEVEL_CUTOUT_BAKE_BLOCK = 256;

/* Bake scratch on the device, allocated with `alloc_device` directly: never through
 * `generic_alloc`, which would move scene textures to host memory or set a sticky out-of-memory
 * device error on failure. Freed automatically when the bake returns (never resident). */
class BevelBakeScratch {
 public:
  explicit BevelBakeScratch(CUDADevice *device) : device_(device) {}
  ~BevelBakeScratch()
  {
    for (void *p : ptrs_) {
      device_->free_device(p);
    }
  }
  BevelBakeScratch(const BevelBakeScratch &) = delete;
  BevelBakeScratch &operator=(const BevelBakeScratch &) = delete;

  /* Allocates a buffer of `bytes` (at least 4), or returns 0 when it does not fit. */
  CUdeviceptr alloc(const size_t bytes)
  {
    void *p = nullptr;
    if (!device_->alloc_device(p, std::max(bytes, sizeof(uint)))) {
      return 0;
    }
    ptrs_.push_back(p);
    return (CUdeviceptr)p;
  }

  void release(const CUdeviceptr ptr)
  {
    for (size_t i = 0; i < ptrs_.size(); i++) {
      if ((CUdeviceptr)ptrs_[i] == ptr) {
        device_->free_device(ptrs_[i]);
        ptrs_.erase(ptrs_.begin() + i);
        return;
      }
    }
  }

 private:
  CUDADevice *device_;
  vector<void *> ptrs_;
};

}  // namespace

bool CUDADevice::bevel_cutout_bake(BevelCutoutBakeImage &job)
{
  job.words.clear();
  job.violations = 0;
  job.checked = 0;
  job.known_blocks = 0;
  job.total_blocks = 0;
  job.scratch_bytes = 0;
  job.refused_memory = false;

  if (!cuModule || !bevel_variant_module_ || have_error() || job.image_texture_id < 0 ||
      job.block_shift < 0 || job.block_shift > 15)
  {
    return false;
  }

  if (job.image_info_id != ~0u) {
    const thread_scoped_lock lock(image_info_mutex);
    if (job.image_info_id >= image_info.size()) {
      return false;
    }
    const KernelImageInfo &iinfo = image_info[job.image_info_id];
    if (!iinfo.data || iinfo.width == 0 || iinfo.height == 0 || is_nanovdb_type(iinfo.data_type)) {
      return false;
    }
    job.width = int(iinfo.width);
    job.height = int(iinfo.height);
    job.interpolation = int(iinfo.interpolation);
    job.extension = int(iinfo.extension);
    job.alpha_one = job.use_color_luma ? false : bevel_cutout_alpha_is_one(iinfo.data_type);
  }
  else if (job.width <= 0 || job.height <= 0) {
    return false;
  }
  else if (job.use_color_luma) {
    job.alpha_one = false;
  }
  job.device = info.description;

  const int w = job.width;
  const int h = job.height;
  const size_t texels = size_t(w) * size_t(h);
  if (texels >= size_t(BEVEL_CUTOUT_MAX_TEXELS)) {
    LOG_WARNING << "Bevel cut-out bake: image " << job.image_texture_id << " (" << w << "x" << h
                << ") is too large to bake; its blocks stay unknown";
    job.refused_memory = true;
    return false;
  }

  const int bw = bevel_cutout_grid_dim(w, job.block_shift);
  const int bh = bevel_cutout_grid_dim(h, job.block_shift);
  if (bw <= 0 || bh <= 0 || bw > 0xFFFF || bh > 0xFFFF) {
    return false;
  }

  job.scratch_bytes = bevel_cutout_bake_scratch_bytes(texels, bw, bh, job.alpha_one, job.verify);
  {
    size_t total = 0;
    size_t free = 0;
    get_device_memory_info(total, free);
    const bool over_free = (job.scratch_bytes >= free) ||
                           (device_working_headroom >= free - job.scratch_bytes);
    if (job.scratch_bytes > job.scratch_bytes_cap || over_free) {
      LOG_INFO << "Bevel cut-out bake: " << info.description << " skips image "
               << job.image_texture_id << " (" << w << "x" << h << "): scratch "
               << (job.scratch_bytes >> 20) << " MiB, cap " << (job.scratch_bytes_cap >> 20)
               << " MiB, free " << (free >> 20) << " MiB, headroom "
               << (device_working_headroom >> 20) << " MiB; its blocks stay unknown";
      job.refused_memory = true;
      return false;
    }
  }

  const CUDAContextScope scope(this);
  /* Ensure image infos (texture objects) are on the device before the bake kernels read them. */
  load_image_info(nullptr);

  auto function = [&](const char *name) -> CUfunction {
    CUfunction f = nullptr;
    if (cuModuleGetFunction(&f, cuModule, name) != CUDA_SUCCESS) {
      LOG_ERROR << "Bevel cut-out bake: kernel " << name << " not found in the CUDA module";
      return nullptr;
    }
    return f;
  };
  const CUfunction texel_class = function("kernel_gpu_bevel_cutout_texel_class");
  const CUfunction sat_rows = function("kernel_gpu_bevel_cutout_sat_rows");
  const CUfunction sat_cols = function("kernel_gpu_bevel_cutout_sat_cols");
  const CUfunction bake_grid = function("kernel_gpu_bevel_cutout_bake_grid");
  const CUfunction verify_grid = function("kernel_gpu_bevel_cutout_verify_grid");
  if (!texel_class || !sat_rows || !sat_cols || !bake_grid || !verify_grid) {
    return false;
  }

  auto launch = [&](CUfunction f, const size_t work, void **args) -> bool {
    if (work == 0) {
      return true;
    }
    const unsigned int blocks = unsigned((work + BEVEL_CUTOUT_BAKE_BLOCK - 1) /
                                         BEVEL_CUTOUT_BAKE_BLOCK);
    return cuLaunchKernel(
               f, blocks, 1, 1, BEVEL_CUTOUT_BAKE_BLOCK, 1, 1, 0, nullptr, args, nullptr) ==
           CUDA_SUCCESS;
  };

  int image_texture_id = job.image_texture_id;
  int w_arg = w;
  int h_arg = h;
  int interpolation = job.interpolation;
  int extension = job.extension;
  int invert_i = job.invert ? 1 : 0;
  int alpha_one_i = job.alpha_one ? 1 : 0;
  int use_color_luma_i = job.use_color_luma ? 1 : 0;
  int block_shift = job.block_shift;
  int bw_arg = bw;
  int bh_arg = bh;

  BevelBakeScratch scratch(this);
  CUdeviceptr s0 = 0;
  CUdeviceptr s1 = 0;
  if (!job.alpha_one) {
    s0 = scratch.alloc(texels * sizeof(uint));
    s1 = scratch.alloc(texels * sizeof(uint));
    if (!s0 || !s1) {
      job.refused_memory = true;
      return false;
    }
    {
      void *args[] = {&image_texture_id, &w_arg, &h_arg, &use_color_luma_i, &s0, &s1};
      if (!launch(texel_class, texels, args)) {
        LOG_ERROR << "Bevel cut-out bake: texel_class kernel failed on " << info.description;
        return false;
      }
    }
    {
      void *args[] = {&s0, &s1, &w_arg, &h_arg};
      if (!launch(sat_rows, size_t(h), args) || !launch(sat_cols, size_t(w), args)) {
        LOG_ERROR << "Bevel cut-out bake: SAT kernel failed on " << info.description;
        return false;
      }
    }
  }

  const size_t num_words = size_t(bevel_cutout_grid_words(bw, bh));
  job.words.assign(num_words, 0u);
  job.total_blocks = uint64_t(bw) * uint64_t(bh);

  bool ok = true;
  if (num_words > 0) {
    CUdeviceptr word_ptr = scratch.alloc(num_words * sizeof(uint));
    if (!word_ptr) {
      job.refused_memory = true;
      return false;
    }
    {
      void *args[] = {&w_arg,
                      &h_arg,
                      &interpolation,
                      &extension,
                      &invert_i,
                      &alpha_one_i,
                      &block_shift,
                      &bw_arg,
                      &bh_arg,
                      &s0,
                      &s1,
                      &word_ptr};
      if (!launch(bake_grid, num_words, args)) {
        ok = false;
      }
    }
    if (ok && cuMemcpyDtoH(job.words.data(), word_ptr, num_words * sizeof(uint)) != CUDA_SUCCESS) {
      ok = false;
    }

    /* Release SATs once the grid is baked and copied back (reduces peak during optional verify). */
    if (s0) {
      scratch.release(s0);
      s0 = 0;
    }
    if (s1) {
      scratch.release(s1);
      s1 = 0;
    }

    if (ok && job.verify) {
      CUdeviceptr v_ptr = scratch.alloc(num_words * sizeof(uint));
      CUdeviceptr c_ptr = scratch.alloc(num_words * sizeof(uint));
      if (!v_ptr || !c_ptr) {
        job.refused_memory = true;
        ok = false;
      }
      else {
        void *args[] = {&image_texture_id,
                        &w_arg,
                        &h_arg,
                        &invert_i,
                        &use_color_luma_i,
                        &block_shift,
                        &bw_arg,
                        &bh_arg,
                        &word_ptr,
                        &v_ptr,
                        &c_ptr};
        if (!launch(verify_grid, num_words, args)) {
          ok = false;
        }
        else {
          vector<uint> violations(num_words, 0u);
          vector<uint> checked(num_words, 0u);
          if (cuMemcpyDtoH(violations.data(), v_ptr, num_words * sizeof(uint)) != CUDA_SUCCESS ||
              cuMemcpyDtoH(checked.data(), c_ptr, num_words * sizeof(uint)) != CUDA_SUCCESS)
          {
            ok = false;
          }
          else {
            for (size_t i = 0; i < num_words; i++) {
              job.violations += violations[i];
              job.checked += checked[i];
            }
          }
        }
        scratch.release(v_ptr);
        scratch.release(c_ptr);
      }
    }
    scratch.release(word_ptr);
  }

  if (cuCtxSynchronize() != CUDA_SUCCESS) {
    ok = false;
  }
  if (!ok) {
    job.words.clear();
    job.known_blocks = 0;
    job.total_blocks = 0;
    if (!job.refused_memory) {
      LOG_ERROR << "Bevel cut-out bake: a CUDA bake kernel failed on " << info.description;
    }
    return false;
  }

  job.known_blocks = bevel_cutout_count_known_blocks(job.words, bw, bh);
  return true;
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
