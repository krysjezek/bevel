/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include <atomic>
#  include <memory>
#  include <mutex>
#  include <thread>
#  include <vector>

/* BEVEL: BV-B10-3 begin */
#  include "device/bevel_kernel_params.h"
/* BEVEL: BV-B10-3 end */
/* BEVEL: Phase 3A begin */
#  include "device/cuda/bevel_cuda_spec.h"
/* BEVEL: Phase 3A end */
#  include "device/cuda/kernel.h"
#  include "device/cuda/queue.h"
#  include "device/cuda/util.h"
#  include "device/device.h"

#  ifdef WITH_CUDA_DYNLOAD
#    include "cuew.h"
#  else
#    include <cuda.h>
#    include <cudaGL.h>
#  endif

CCL_NAMESPACE_BEGIN

class DeviceQueue;

class CUDADevice : public GPUDevice {

  friend class CUDAContextScope;

 public:
  CUdevice cuDevice;
  CUcontext cuContext;
  CUmodule cuModule;
  /* BEVEL: BV-B10-3 begin */
  /* The loaded module is the Bevel kernel variant (`kernel_bevel`). */
  bool bevel_variant_module_ = false;
  /* The last pointer bound to each Bevel array, whichever module is loaded; replayed after a
   * switch into the variant (device/bevel_kernel_params.h). */
  BevelKernelParamsBindings bevel_bindings_;
  /* Size of the stock module's `kernel_params`: up to the last stock member, aligned. */
  static size_t bevel_stock_kernel_params_size();
  /* BEVEL: BV-B10-3 end */
  bool integrated_gpu = false;
  int pitch_alignment;
  int max_shared_mem_bytes = 0;
  int cuDevId;
  int cuDevArchitecture;
  bool first_error;
  int scene_max_shaders_ = 0;

  CUDADeviceKernels kernels;

  static bool have_precompiled_kernels();

  BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const override;

  void set_error(const string &error) override;

  CUDADevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless);

  ~CUDADevice() override;

  bool support_device(const uint64_t kernel_features);

  bool check_peer_access(Device *peer_device) override;

  bool use_adaptive_compilation();

  string compile_kernel_get_common_cflags(uint64_t kernel_features);

  string compile_kernel(const string &cflags, const char *name, bool optix = false);

  bool load_kernels(uint64_t kernel_features) override;
  void reserve_local_memory(uint64_t kernel_features);

  /* All memory types. */
  void mem_alloc(device_memory &mem) override;
  void mem_copy_to(device_memory &mem) override;
  void mem_move_to_host(device_memory &mem) override;
  void mem_copy_from(
      device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem) override;
  void mem_zero(device_memory &mem) override;
  void mem_free(device_memory &mem) override;

  device_ptr mem_alloc_sub_ptr(device_memory &mem, const size_t offset, size_t /*size*/) override;

  /* Global memory. */
  void global_alloc(device_memory &mem);
  void global_copy_to(device_memory &mem);
  void global_free(device_memory &mem);

  /* Image memory. */
  void image_alloc(device_image &mem);
  void image_copy_to(device_image &mem);
  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload begin */
  bool bevel_image_copy_to_subrect(device_image &mem,
                                   size_t x_offset,
                                   size_t y_offset,
                                   size_t width,
                                   size_t height) override;
  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload end */
  void image_free(device_image &mem);

  /* Device side memory. */
  GPUDevice::Mem *generic_alloc(device_memory &mem, const size_t pitch_padding = 0) override;
  void get_device_memory_info(size_t &total, size_t &free) override;
  /* BEVEL: BV-B1-4 begin */
  bool bevel_device_wide_free_memory(size_t &free) const override;
  /* BEVEL: BV-B1-4 end */
  /* BEVEL: BV-B9-1 begin */
  size_t bevel_reclaim_host_memory(const BevelVramReclaimBudget &budget) override;
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: BV-B10-2 begin */
  /* Fast Cut-Out Shadows bake on this device (device/cuda/bevel_cutout_bake.cpp). */
  bool bevel_cutout_bake(BevelCutoutBakeImage &job) override;
  /* BEVEL: BV-B10-2 end */
  /* BEVEL: BV-SMART-UPSCALE-GPU begin */
  /* GPU-resident Smart Upscale kernels on CUDA/OptiX (device/cuda/bevel_smart_upscale_gpu.cpp). */
  bool bevel_smart_upscale_gpu_supported() const override;
  bool bevel_smart_upscale_gpu_lanczos(const BevelSmartUpscaleLanczosParams &params) override;
  bool bevel_smart_upscale_gpu_rcas(const BevelSmartUpscaleRcasParams &params) override;
  bool bevel_device_buffer_copy_dtod(device_ptr dst, device_ptr src, size_t bytes) override;
  device_ptr bevel_device_scratch_alloc(size_t bytes) override;
  void bevel_device_scratch_free(device_ptr ptr) override;
  /* BEVEL: BV-SMART-UPSCALE-GPU end */
  bool alloc_device(void *&device_pointer, const size_t size) override;
  void free_device(void *device_pointer) override;

  /* Shared memory. */
  bool shared_alloc(void *&shared_pointer, const size_t size) override;
  void shared_free(void *shared_pointer, const size_t size) override;
  void *shared_to_device_pointer(const void *shared_pointer) override;

  /* BEVEL: BV-P2B-1 begin */
  /* Page-locked (pinned) host memory for `MEM_FLAG_HOST_PINNED` buffers (inherited by OptiX). */
  void *bevel_host_alloc_pinned(size_t size) override;
  void bevel_host_free_pinned(void *host_pointer, size_t size) override;
  /* BEVEL: BV-P2B-1 end */

  /* Memory copy. */
  void copy_host_to_device(void *device_pointer, void *host_pointer, const size_t size) override;
  void const_copy_to(const char *name, void *host, const size_t size) override;

  /* BEVEL: Phase 5B begin */
  uint64_t bevel_const_copy_epoch() const override
  {
    return bevel_const_copy_epoch_;
  }
  uint64_t bevel_const_copy_epoch_ = 0;

  uint64_t bevel_integrator_state_epoch() const override
  {
    return bevel_integrator_state_epoch_;
  }
  uint64_t bevel_integrator_state_epoch_ = 0;
  /* BEVEL: Phase 5B end */

  /* BEVEL: Phase 3A begin */
  void set_bevel_shader_specialization(bool enabled) override;
  void optimize_for_scene(Scene *scene) override;
  void adopt_pending_specialized_modules();
  /* BEVEL: Phase 5.1 begin */
  bool is_ready(string &status) const override;
  /* BEVEL: Phase 5.1 end */
  /* BEVEL: BV-SPEC-PREFETCH begin */
  void bevel_prefetch_spec_modules(Scene *scene) override;
  void bevel_cancel_spec_prefetch() override;
  /* BEVEL: BV-SPEC-PREFETCH end */
  const CUDADeviceKernel &get_active_kernel(DeviceKernel kernel) const
  {
    const CUDADeviceKernel *spec = bevel_specialized_kernels_[(int)kernel].load(
        std::memory_order_acquire);
    return (spec != nullptr) ? *spec : kernels.get(kernel);
  }
  /* BEVEL: Phase 3A end */

  bool should_use_graphics_interop(const GraphicsInteropDevice &interop_device,
                                   const bool log) override;

  unique_ptr<DeviceQueue> gpu_queue_create() override;

  int get_num_multiprocessors();
  int get_max_num_threads_per_multiprocessor();

 protected:
  bool get_device_attribute(CUdevice_attribute attribute, int *value);
  int get_device_default_attribute(CUdevice_attribute attribute, const int default_value);

  /* BEVEL: Phase 3A begin */
  struct BevelSpecModuleSlot {
    CUmodule module = nullptr;
    CUdeviceptr kernel_params_ptr = 0;
    size_t kernel_params_size = 0;
  };
  struct BevelSpecLifetime {
    std::mutex mutex;
    bool alive = true;
  };

  std::atomic<bool> bevel_shader_spec_enabled_{false};
  uint64_t bevel_spec_device_token_ = 0;
  std::atomic<uint64_t> bevel_spec_generation_{0};
  BevelCudaSpecKey bevel_spec_active_key_;
  bool bevel_spec_has_active_key_ = false;
  bool bevel_spec_logged_no_nvrtc_ = false;
  BevelSpecModuleSlot bevel_spec_modules_[BEVEL_CUDA_SPEC_NUM_SLOTS];
  CUDADeviceKernel bevel_spec_kernel_storage_[DEVICE_KERNEL_NUM];
  std::atomic<const CUDADeviceKernel *> bevel_specialized_kernels_[DEVICE_KERNEL_NUM];
  std::mutex bevel_spec_pending_mutex_;
  std::vector<BevelCudaSpecCompiledSlot> bevel_spec_pending_cubins_;
  std::atomic<bool> bevel_spec_has_pending_{false};
  std::shared_ptr<BevelSpecLifetime> bevel_spec_lifetime_;

  struct BevelLoadedSpecModule {
    CUmodule module = nullptr;
    CUdeviceptr kernel_params_ptr = 0;
    size_t kernel_params_size = 0;
    CUDADeviceKernel kernels[3];
    int num_kernels = 0;
    int primary_num_regs = 0;
    int primary_local_bytes = 0;
  };
  static bool bevel_load_spec_module_from_cubin(BevelCudaSpecSlot slot,
                                                const std::vector<char> &cubin,
                                                size_t expected_params_size,
                                                const char *log_prefix,
                                                BevelLoadedSpecModule &out);
  void bevel_log_adopted_slot(int slot_idx,
                              int num_kernels,
                              size_t cubin_bytes,
                              int primary_num_regs,
                              int primary_local_bytes,
                              const CUDADeviceKernel &primary_kernel,
                              bool prefetched) const;

  bool bevel_adopt_spec_cubin(BevelCudaSpecSlot slot, const std::vector<char> &cubin);
  void bevel_unload_specialized_modules();
  /* BEVEL: Phase 3A end */

  /* BEVEL: BV-SPEC-PREFETCH begin */
  int bevel_spec_active_kdata_max_closures_ = 0;

  struct BevelSpecPrefetchedSlot {
    bool cubin_loaded = false;
    bool module_loaded = false;
    std::vector<char> cubin;
    size_t cubin_bytes = 0;
    CUmodule module = nullptr;
    CUdeviceptr kernel_params_ptr = 0;
    size_t kernel_params_size = 0;
    CUDADeviceKernel kernels[3];
    int num_kernels = 0;
    int primary_num_regs = 0;
    int primary_local_bytes = 0;
  };
  struct BevelSpecPrefetchState {
    std::thread worker;
    std::atomic<bool> cancel{false};
    bool active = false;
    BevelCudaSpecKey key;
    BevelSpecPrefetchedSlot slots[BEVEL_CUDA_SPEC_NUM_SLOTS];
  };
  BevelSpecPrefetchState bevel_spec_prefetch_;

  bool bevel_build_spec_key(Scene *scene, int &out_driver_version, BevelCudaSpecKey &out_key);
  /* BEVEL: BV-SPEC-PREFETCH end */

  /* BEVEL: BV-SYNC-OVERLAP begin */
  static constexpr size_t BEVEL_IMAGE_STAGE_BYTES = 8ULL * 1024ULL * 1024ULL;
  static constexpr size_t BEVEL_IMAGE_STAGE_THRESHOLD = 256ULL * 1024ULL;

  std::mutex bevel_image_copy_mutex_;
  CUstream bevel_image_copy_stream_ = nullptr;
  void *bevel_image_stage_buf_[2] = {nullptr, nullptr};
  CUevent bevel_image_stage_event_[2] = {nullptr, nullptr};
  bool bevel_image_stage_init_failed_ = false;

  bool bevel_ensure_image_copy_staging();
  void bevel_free_image_copy_staging(bool free_stream);
  void bevel_image_copy_2d(device_image &mem);
  /* BEVEL: BV-SYNC-OVERLAP end */
};

CCL_NAMESPACE_END

#endif
