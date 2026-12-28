/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if defined(WITH_OPENIMAGEDENOISE)

#  include "integrator/denoiser_gpu.h"
#  include "integrator/denoiser_oidn_base.h"
#  include "util/openimagedenoise.h"  // IWYU pragma: keep

CCL_NAMESPACE_BEGIN

/* Implementation of a GPU denoiser which uses OpenImageDenoise library. */
class OIDNDenoiserGPU : public DenoiserGPU {
 public:
  class State;

  OIDNDenoiserGPU(Device *denoiser_device, const DenoiseParams &params);
  /* BEVEL: BV-PASS-FAST begin */
  ~OIDNDenoiserGPU() override;

  struct BevelCacheKey {
    DeviceType device_type = DEVICE_NONE;
    int device_num = -1;
    string device_id;
    DenoiserQuality quality = DENOISER_QUALITY_HIGH;
    bool use_albedo = false;
    bool use_normal = false;
    int max_mem = 768;
    string custom_weights_id;

    bool operator==(const BevelCacheKey &other) const
    {
      return device_type == other.device_type && device_num == other.device_num &&
             device_id == other.device_id && quality == other.quality &&
             use_albedo == other.use_albedo && use_normal == other.use_normal &&
             max_mem == other.max_mem && custom_weights_id == other.custom_weights_id;
    }
    bool operator!=(const BevelCacheKey &other) const
    {
      return !(*this == other);
    }
  };

  /* Strictly CUDA / OptiX / HIP ONLY — never SYCL (`DEVICE_ONEAPI`) or Metal (`DEVICE_METAL`),
   * which borrow session-owned command queues. */
  static bool bevel_is_cacheable_device_type(DeviceType type);

  /* Release any cached persistent OIDN GPU device/filters. When `shutting_down` is true, also
   * latches shutdown so subsequent destructors will not repopulate the cache (call before
   * `Device::free_memory()` on process exit so `oidnRelease*` runs while driver DLLs are loaded).
   */
  static void bevel_clear_persistent_cache(bool shutting_down = false);

  static bool bevel_has_persistent_cache_entry();
  /* BEVEL: BV-PASS-FAST end */

  static bool is_device_supported(const DeviceInfo &device);

 protected:
  enum class ExecMode {
    SYNC,
    ASYNC,
  };

  /* Create OIDN denoiser descriptor if needed.
   * Will do nothing if the current OIDN descriptor is usable for the given parameters.
   * If the OIDN denoiser descriptor did re-allocate here it is left unconfigured. */
  bool denoise_create_if_needed(DenoiseContext &context) override;

  /* Configure existing OIDN denoiser descriptor for the use for the given task. */
  bool denoise_configure_if_needed(DenoiseContext &context) override;

  /* Run configured denoiser. */
  bool denoise_run(const DenoiseContext &context, const DenoisePass &pass) override;

  bool commit_and_execute_filter(OIDNFilter filter, ExecMode mode = ExecMode::SYNC);

  void set_filter_pass(OIDNFilter filter,
                       const char *name,
                       device_ptr ptr,
                       const int format,
                       const int width,
                       const int height,
                       const size_t offset_in_bytes,
                       const size_t pixel_stride_in_bytes,
                       size_t row_stride_in_bytes);

  OIDNDenoiserBase base_;

  /* Filter memory usage limit if we ran out of memory with OIDN's default limit. */
  int max_mem_ = 768;

  /* BEVEL: BV-PASS-FAST begin */
  BevelCacheKey bevel_cached_key_;
  bool bevel_had_oidn_error_ = false;
  /* BEVEL: BV-PASS-FAST end */
};

CCL_NAMESPACE_END

#endif
