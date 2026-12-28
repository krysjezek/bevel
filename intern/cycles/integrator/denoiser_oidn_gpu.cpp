/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#if defined(WITH_OPENIMAGEDENOISE)

#  include "integrator/denoiser_oidn_gpu.h"

/* BEVEL: BV-PASS-FAST begin */
#  include <cstdlib>
#  include <mutex>
/* BEVEL: BV-PASS-FAST end */

#  include "device/device.h"
#  include "device/oneapi/device_impl.h"
#  include "device/queue.h"

#  include "session/buffers.h"

#  include "util/log.h"

#  if OIDN_VERSION_MAJOR < 2
#    define oidnSetFilterBool oidnSetFilter1b
#    define oidnSetFilterInt oidnSetFilter1i
#    define oidnExecuteFilterAsync oidnExecuteFilter
#  endif

CCL_NAMESPACE_BEGIN

#  if OIDN_VERSION < 20300
static const char *oidn_device_type_to_string(const OIDNDeviceType type)
{
  switch (type) {
    case OIDN_DEVICE_TYPE_DEFAULT:
      return "DEFAULT";
    case OIDN_DEVICE_TYPE_CPU:
      return "CPU";

      /* The initial GPU support was added in OIDN 2.0. */
#    if OIDN_VERSION_MAJOR >= 2
    case OIDN_DEVICE_TYPE_SYCL:
      return "SYCL";
    case OIDN_DEVICE_TYPE_CUDA:
      return "CUDA";
    case OIDN_DEVICE_TYPE_HIP:
      return "HIP";
#    endif

      /* The Metal support was added in OIDN 2.2. */
#    if (OIDN_VERSION_MAJOR > 2) || ((OIDN_VERSION_MAJOR == 2) && (OIDN_VERSION_MINOR >= 2))
    case OIDN_DEVICE_TYPE_METAL:
      return "METAL";
#    endif
  }
  return "UNKNOWN";
}
#  endif

bool OIDNDenoiserGPU::is_device_supported(const DeviceInfo &device)
{
#  if OIDN_VERSION >= 20300
  if (device.type == DEVICE_MULTI) {
    for (const DeviceInfo &multi_device : device.multi_devices) {
      if (multi_device.type != DEVICE_CPU && multi_device.denoisers & DENOISER_OPENIMAGEDENOISE) {
        return true;
      }
    }

    return false;
  }

  return device.denoisers & DENOISER_OPENIMAGEDENOISE;
#  else
  if (device.type == DEVICE_MULTI) {
    for (const DeviceInfo &multi_device : device.multi_devices) {
      if (multi_device.type != DEVICE_CPU && is_device_supported(multi_device)) {
        return true;
      }
    }

    return false;
  }

  LOG_TRACE << "Checking device " << device.description << " (" << device.id
            << ") for OIDN GPU support";

  int device_type = OIDN_DEVICE_TYPE_DEFAULT;
  switch (device.type) {
#    ifdef OIDN_DEVICE_SYCL
    case DEVICE_ONEAPI:
      device_type = OIDN_DEVICE_TYPE_SYCL;
      break;
#    endif
#    ifdef OIDN_DEVICE_HIP
    case DEVICE_HIP:
      device_type = OIDN_DEVICE_TYPE_HIP;
      break;
#    endif
#    ifdef OIDN_DEVICE_CUDA
    case DEVICE_CUDA:
    case DEVICE_OPTIX:
      device_type = OIDN_DEVICE_TYPE_CUDA;
      break;
#    endif
#    ifdef OIDN_DEVICE_METAL
    case DEVICE_METAL: {
      const int num_devices = oidnGetNumPhysicalDevices();
      LOG_TRACE << "Found " << num_devices << " OIDN device(s)";
      for (int i = 0; i < num_devices; i++) {
        const int type = oidnGetPhysicalDeviceInt(i, "type");
        const char *name = oidnGetPhysicalDeviceString(i, "name");
        LOG_TRACE << "OIDN device " << i << ": name=\"" << name
                  << "\", type=" << oidn_device_type_to_string(OIDNDeviceType(type));
        if (type == OIDN_DEVICE_TYPE_METAL) {
          if (device.id.find(name) != std::string::npos) {
            LOG_TRACE << "OIDN device name matches the Cycles device name";
            return true;
          }
        }
      }
      LOG_TRACE << "No matched OIDN device found";
      return false;
    }
#    endif
    case DEVICE_CPU:
      /* This is the GPU denoiser - CPU devices shouldn't end up here. */
      assert(0);
    default:
      return false;
  }

  /* Match GPUs by their PCI ID. */
  const int num_devices = oidnGetNumPhysicalDevices();
  LOG_TRACE << "Found " << num_devices << " OIDN device(s)";
  for (int i = 0; i < num_devices; i++) {
    const int type = oidnGetPhysicalDeviceInt(i, "type");
    const char *name = oidnGetPhysicalDeviceString(i, "name");
    LOG_TRACE << "OIDN device " << i << ": name=\"" << name
              << "\" type=" << oidn_device_type_to_string(OIDNDeviceType(type));
    if (type == device_type) {
      if (oidnGetPhysicalDeviceBool(i, "pciAddressSupported")) {
        unsigned int pci_domain = oidnGetPhysicalDeviceInt(i, "pciDomain");
        unsigned int pci_bus = oidnGetPhysicalDeviceInt(i, "pciBus");
        unsigned int pci_device = oidnGetPhysicalDeviceInt(i, "pciDevice");
        string pci_id = string_printf("%04x:%02x:%02x", pci_domain, pci_bus, pci_device);
        LOG_INFO << "OIDN device PCI-e identifier: " << pci_id;
        if (device.id.find(pci_id) != string::npos) {
          LOG_TRACE << "OIDN device PCI-e identifier matches the Cycles device ID";
          return true;
        }
      }
      else {
        LOG_TRACE << "Device does not support pciAddressSupported";
      }
    }
  }
  LOG_TRACE << "No matched OIDN device found";
  return false;
#  endif
}

OIDNDenoiserGPU::OIDNDenoiserGPU(Device *denoiser_device, const DenoiseParams &params)
    : DenoiserGPU(denoiser_device, params), base_(this)
{
  DCHECK_EQ(params.type, DENOISER_OPENIMAGEDENOISE);
}

/* BEVEL: BV-PASS-FAST begin */
namespace {

struct BevelOIDNPersistentSlot {
  bool occupied = false;
  OIDNDenoiserGPU::BevelCacheKey key;
  OIDNDevice oidn_device = nullptr;
  OIDNFilter oidn_filter = nullptr;
  OIDNFilter albedo_filter = nullptr;
  OIDNFilter normal_filter = nullptr;
  vector<uint8_t> custom_weights;

  void release()
  {
    if (albedo_filter != nullptr) {
      oidnReleaseFilter(albedo_filter);
      albedo_filter = nullptr;
    }
    if (normal_filter != nullptr) {
      oidnReleaseFilter(normal_filter);
      normal_filter = nullptr;
    }
    if (oidn_filter != nullptr) {
      oidnReleaseFilter(oidn_filter);
      oidn_filter = nullptr;
    }
    if (oidn_device != nullptr) {
      oidnReleaseDevice(oidn_device);
      oidn_device = nullptr;
    }
    custom_weights.clear();
    key = OIDNDenoiserGPU::BevelCacheKey{};
    occupied = false;
  }
};

static BevelOIDNPersistentSlot bevel_take_oidn_slot(BevelOIDNPersistentSlot &src)
{
  BevelOIDNPersistentSlot out;
  out.occupied = src.occupied;
  out.key = std::move(src.key);
  out.oidn_device = src.oidn_device;
  out.oidn_filter = src.oidn_filter;
  out.albedo_filter = src.albedo_filter;
  out.normal_filter = src.normal_filter;
  out.custom_weights = std::move(src.custom_weights);

  src.occupied = false;
  src.key = OIDNDenoiserGPU::BevelCacheKey{};
  src.oidn_device = nullptr;
  src.oidn_filter = nullptr;
  src.albedo_filter = nullptr;
  src.normal_filter = nullptr;
  src.custom_weights.clear();
  return out;
}

struct BevelOIDNPersistentCache {
  std::mutex mutex;
  bool shutting_down = false;
  BevelOIDNPersistentSlot slot;

  ~BevelOIDNPersistentCache()
  {
    if (slot.occupied) {
      slot.release();
    }
  }
};

static BevelOIDNPersistentCache &bevel_oidn_cache()
{
  static BevelOIDNPersistentCache cache;
  return cache;
}

static string bevel_current_custom_weights_id()
{
  const char *custom_weight_path = getenv("CYCLES_OIDN_CUSTOM_WEIGHTS");
  return custom_weight_path ? string(custom_weight_path) : string();
}

static OIDNDenoiserGPU::BevelCacheKey bevel_make_oidn_cache_key(const DeviceInfo &device_info,
                                                                const DenoiserQuality quality,
                                                                const bool use_albedo,
                                                                const bool use_normal,
                                                                const int max_mem)
{
  OIDNDenoiserGPU::BevelCacheKey key;
  key.device_type = device_info.type;
  key.device_num = device_info.num;
  key.device_id = device_info.id;
  key.quality = quality;
  key.use_albedo = use_albedo;
  key.use_normal = use_normal;
  key.max_mem = max_mem;
  key.custom_weights_id = bevel_current_custom_weights_id();
  return key;
}

}  // namespace

bool OIDNDenoiserGPU::bevel_is_cacheable_device_type(const DeviceType type)
{
  return type == DEVICE_CUDA || type == DEVICE_OPTIX || type == DEVICE_HIP;
}

void OIDNDenoiserGPU::bevel_clear_persistent_cache(const bool shutting_down)
{
  BevelOIDNPersistentCache &cache = bevel_oidn_cache();
  BevelOIDNPersistentSlot evicted;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (shutting_down) {
      cache.shutting_down = true;
    }
    if (cache.slot.occupied) {
      evicted = bevel_take_oidn_slot(cache.slot);
    }
  }
  if (evicted.occupied) {
    evicted.release();
  }
}

bool OIDNDenoiserGPU::bevel_has_persistent_cache_entry()
{
  BevelOIDNPersistentCache &cache = bevel_oidn_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  return cache.slot.occupied;
}

OIDNDenoiserGPU::~OIDNDenoiserGPU()
{
  if (params_.bevel_oidn_persistent_cache && denoiser_device_ != nullptr &&
      !denoiser_device_->have_error() && !bevel_had_oidn_error_ &&
      bevel_is_cacheable_device_type(denoiser_device_->info.type) &&
      base_.oidn_device_ != nullptr && base_.oidn_filter_ != nullptr)
  {
    BevelOIDNPersistentSlot incoming;
    incoming.occupied = true;
    incoming.key = bevel_cached_key_;
    incoming.key.max_mem = max_mem_;
    incoming.oidn_device = base_.oidn_device_;
    incoming.oidn_filter = base_.oidn_filter_;
    incoming.albedo_filter = base_.albedo_filter_;
    incoming.normal_filter = base_.normal_filter_;
    incoming.custom_weights = std::move(base_.custom_weights_);

    BevelOIDNPersistentSlot evicted;
    bool stored = false;
    {
      BevelOIDNPersistentCache &cache = bevel_oidn_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      if (!cache.shutting_down) {
        if (cache.slot.occupied) {
          evicted = bevel_take_oidn_slot(cache.slot);
        }
        cache.slot = bevel_take_oidn_slot(incoming);
        stored = true;
      }
    }

    if (stored) {
      base_.bevel_reset_detached_state();
    }
    else {
      base_.custom_weights_ = std::move(incoming.custom_weights);
      incoming.occupied = false;
      incoming.oidn_device = nullptr;
      incoming.oidn_filter = nullptr;
      incoming.albedo_filter = nullptr;
      incoming.normal_filter = nullptr;
    }

    if (evicted.occupied) {
      evicted.release();
    }
  }
}
/* BEVEL: BV-PASS-FAST end */

bool OIDNDenoiserGPU::commit_and_execute_filter(OIDNFilter filter, ExecMode mode)
{
  const char *error_message = nullptr;
  OIDNError err = OIDN_ERROR_NONE;

  for (;;) {
    oidnCommitFilter(filter);
    if (mode == ExecMode::ASYNC) {
      oidnExecuteFilterAsync(filter);
    }
    else {
      oidnExecuteFilter(filter);
    }

    /* If OIDN runs out of memory, reduce mem limit and retry */
    err = oidnGetDeviceError(base_.oidn_device_, &error_message);
    /* BEVEL: BV-PASS-FAST begin */
    if (err == OIDN_ERROR_OUT_OF_MEMORY) {
      bevel_had_oidn_error_ = true;
      bevel_clear_persistent_cache(false);
    }
    /* BEVEL: BV-PASS-FAST end */
    if (err != OIDN_ERROR_OUT_OF_MEMORY || max_mem_ < 200) {
      break;
    }
    max_mem_ = max_mem_ / 2;
    oidnSetFilterInt(filter, "maxMemoryMB", max_mem_);
  }

  if (err != OIDN_ERROR_NONE) {
    /* BEVEL: BV-PASS-FAST begin */
    bevel_had_oidn_error_ = true;
    /* BEVEL: BV-PASS-FAST end */
    if (error_message == nullptr) {
      error_message = "Unspecified OIDN error";
    }
    LOG_ERROR << "OIDN error: " << error_message;
    set_error(error_message);
    return false;
  }
  return true;
}

bool OIDNDenoiserGPU::denoise_create_if_needed(DenoiseContext &context)
{
  const bool use_pass_albedo = (context.denoise_params.passes & DENOISER_PASS_ALBEDO) != 0;
  const bool use_pass_normal = (context.denoise_params.passes & DENOISER_PASS_NORMAL) != 0;

  const bool recreate_denoiser = (base_.oidn_device_ == nullptr) ||
                                 (base_.oidn_filter_ == nullptr) ||
                                 (base_.use_pass_albedo_ != use_pass_albedo) ||
                                 (base_.use_pass_normal_ != use_pass_normal) ||
                                 (base_.quality_ != params_.quality);
  if (!recreate_denoiser) {
    return true;
  }

  /* Destroy existing handles before creating new ones. */
  base_.release_all_resources();

  /* BEVEL: BV-PASS-FAST begin */
  bevel_had_oidn_error_ = false;
  const BevelCacheKey cache_key = bevel_make_oidn_cache_key(
      denoiser_device_->info, params_.quality, use_pass_albedo, use_pass_normal, max_mem_);

  if (params_.bevel_oidn_persistent_cache &&
      bevel_is_cacheable_device_type(denoiser_device_->info.type))
  {
    BevelOIDNPersistentSlot hit;
    BevelOIDNPersistentSlot evicted;
    {
      BevelOIDNPersistentCache &cache = bevel_oidn_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      if (cache.slot.occupied) {
        if (cache.slot.key == cache_key) {
          hit = bevel_take_oidn_slot(cache.slot);
        }
        else {
          /* Evict mismatched slot before allocating a new OIDN device so VRAM never peaks at 2. */
          evicted = bevel_take_oidn_slot(cache.slot);
        }
      }
    }

    if (evicted.occupied) {
      evicted.release();
    }

    if (hit.occupied) {
      base_.oidn_device_ = hit.oidn_device;
      base_.oidn_filter_ = hit.oidn_filter;
      base_.albedo_filter_ = hit.albedo_filter;
      base_.normal_filter_ = hit.normal_filter;
      base_.custom_weights_ = std::move(hit.custom_weights);
      base_.quality_ = params_.quality;
      base_.use_pass_albedo_ = use_pass_albedo;
      base_.use_pass_normal_ = use_pass_normal;
      base_.is_configured_ = false;
      base_.configured_size_ = make_int2(0, 0);
      max_mem_ = hit.key.max_mem;
      bevel_cached_key_ = cache_key;

      if (denoiser_queue_) {
        denoiser_queue_->init_execution();
      }

      LOG_INFO << "Bevel Pass-Fast: reused persistent OIDN GPU device/filter cache";
      return true;
    }
  }
  else if (!params_.bevel_oidn_persistent_cache) {
    /* Release any stale cached slot from a prior Bevel render so Stock mode has full VRAM. */
    bevel_clear_persistent_cache(false);
  }
  /* BEVEL: BV-PASS-FAST end */

  switch (denoiser_device_->info.type) {
#  if defined(OIDN_DEVICE_SYCL) && defined(WITH_ONEAPI)
    case DEVICE_ONEAPI:
      base_.oidn_device_ = oidnNewSYCLDevice(
          (const sycl::queue *)reinterpret_cast<OneapiDevice *>(denoiser_device_)->sycl_queue(),
          1);
      break;
#  endif
#  if defined(OIDN_DEVICE_METAL) && defined(WITH_METAL)
    case DEVICE_METAL: {
      denoiser_queue_->init_execution();
      const MTLCommandQueue_id queue = (const MTLCommandQueue_id)denoiser_queue_->native_queue();
      base_.oidn_device_ = oidnNewMetalDevice(&queue, 1);
    } break;
#  endif
#  if defined(OIDN_DEVICE_CUDA) && defined(WITH_CUDA)
    case DEVICE_CUDA:
    case DEVICE_OPTIX: {
      /* Directly using the stream from the DeviceQueue returns "invalid resource handle". */
      cudaStream_t stream = nullptr;
      base_.oidn_device_ = oidnNewCUDADevice(&denoiser_device_->info.num, &stream, 1);
      break;
    }
#  endif
#  if defined(OIDN_DEVICE_HIP) && defined(WITH_HIP)
    case DEVICE_HIP: {
      hipStream_t stream = nullptr;
      base_.oidn_device_ = oidnNewHIPDevice(&denoiser_device_->info.num, &stream, 1);
      break;
    }
#  endif
    default:
      break;
  }

  if (!base_.oidn_device_) {
    set_error("Failed to create OIDN device");
    return false;
  }

  if (denoiser_queue_) {
    denoiser_queue_->init_execution();
  }

  oidnCommitDevice(base_.oidn_device_);
  base_.load_custom_weights();
  /* BEVEL: BV-PASS-FAST begin */
  const bool filters_ok = base_.create_filters(params_.quality, use_pass_albedo, use_pass_normal);
  if (filters_ok) {
    bevel_cached_key_ = cache_key;
  }
  else {
    bevel_had_oidn_error_ = true;
  }
  return filters_ok;
  /* BEVEL: BV-PASS-FAST end */
}

bool OIDNDenoiserGPU::denoise_configure_if_needed(DenoiseContext &context)
{
  /* Limit maximum tile size denoiser can be invoked with. */
  return base_.denoise_configure_if_needed(context.buffer_params.width,
                                           context.buffer_params.height);
}

bool OIDNDenoiserGPU::denoise_run(const DenoiseContext &context, const DenoisePass &pass)
{
  /* Color pass. */
  const int64_t pass_stride_in_bytes = context.buffer_params.pass_stride * sizeof(float);

  set_filter_pass(base_.oidn_filter_,
                  "color",
                  context.render_buffers->buffer.device_pointer,
                  OIDN_FORMAT_FLOAT3,
                  context.buffer_params.width,
                  context.buffer_params.height,
                  pass.denoised_offset * sizeof(float),
                  pass_stride_in_bytes,
                  pass_stride_in_bytes * context.buffer_params.stride);

  set_filter_pass(base_.oidn_filter_,
                  "output",
                  context.render_buffers->buffer.device_pointer,
                  OIDN_FORMAT_FLOAT3,
                  context.buffer_params.width,
                  context.buffer_params.height,
                  pass.denoised_offset * sizeof(float),
                  pass_stride_in_bytes,
                  pass_stride_in_bytes * context.buffer_params.stride);

  /* Optional albedo and color passes. */
  const device_ptr d_guiding_buffer = context.guiding_params.device_pointer;
  const int64_t pixel_stride_in_bytes = context.guiding_params.pass_stride * sizeof(float);
  const int64_t row_stride_in_bytes = context.guiding_params.stride * pixel_stride_in_bytes;

  /* BEVEL: BV-LT02 begin */
  /* Light Mixer per-group passes reuse the already-prefiltered guiding buffer produced by
   * PASS_COMBINED so accurate prefiltering does not re-filter in-place N times. */
  const bool skip_guiding_prefilter =
      params_.bevel_light_mixer_denoise && pass.type == PASS_COMBINED &&
      pass.num_components == 3 && !context.albedo_replaced_with_fake &&
      (context.buffer_params.get_pass_offset(PASS_COMBINED, PassMode::NOISY) != PASS_UNUSED);
  /* BEVEL: BV-LT02 end */

  if (base_.use_pass_albedo_) {
    set_filter_pass(base_.oidn_filter_,
                    "albedo",
                    d_guiding_buffer,
                    OIDN_FORMAT_FLOAT3,
                    context.buffer_params.width,
                    context.buffer_params.height,
                    context.guiding_params.pass_albedo * sizeof(float),
                    pixel_stride_in_bytes,
                    row_stride_in_bytes);

    if (params_.prefilter == DENOISER_PREFILTER_ACCURATE && !skip_guiding_prefilter) {
      set_filter_pass(base_.albedo_filter_,
                      "albedo",
                      d_guiding_buffer,
                      OIDN_FORMAT_FLOAT3,
                      context.buffer_params.width,
                      context.buffer_params.height,
                      context.guiding_params.pass_albedo * sizeof(float),
                      pixel_stride_in_bytes,
                      row_stride_in_bytes);

      set_filter_pass(base_.albedo_filter_,
                      "output",
                      d_guiding_buffer,
                      OIDN_FORMAT_FLOAT3,
                      context.buffer_params.width,
                      context.buffer_params.height,
                      context.guiding_params.pass_albedo * sizeof(float),
                      pixel_stride_in_bytes,
                      row_stride_in_bytes);

      if (!commit_and_execute_filter(base_.albedo_filter_, ExecMode::ASYNC)) {
        return false;
      }
    }
  }

  if (base_.use_pass_normal_) {
    set_filter_pass(base_.oidn_filter_,
                    "normal",
                    d_guiding_buffer,
                    OIDN_FORMAT_FLOAT3,
                    context.buffer_params.width,
                    context.buffer_params.height,
                    context.guiding_params.pass_normal * sizeof(float),
                    pixel_stride_in_bytes,
                    row_stride_in_bytes);

    if (params_.prefilter == DENOISER_PREFILTER_ACCURATE && !skip_guiding_prefilter) {
      set_filter_pass(base_.normal_filter_,
                      "normal",
                      d_guiding_buffer,
                      OIDN_FORMAT_FLOAT3,
                      context.buffer_params.width,
                      context.buffer_params.height,
                      context.guiding_params.pass_normal * sizeof(float),
                      pixel_stride_in_bytes,
                      row_stride_in_bytes);

      set_filter_pass(base_.normal_filter_,
                      "output",
                      d_guiding_buffer,
                      OIDN_FORMAT_FLOAT3,
                      context.buffer_params.width,
                      context.buffer_params.height,
                      context.guiding_params.pass_normal * sizeof(float),
                      pixel_stride_in_bytes,
                      row_stride_in_bytes);

      if (!commit_and_execute_filter(base_.normal_filter_, ExecMode::ASYNC)) {
        return false;
      }
    }
  }

  oidnSetFilterInt(base_.oidn_filter_, "cleanAux", params_.prefilter != DENOISER_PREFILTER_FAST);
  return commit_and_execute_filter(base_.oidn_filter_);
}

void OIDNDenoiserGPU::set_filter_pass(OIDNFilter filter,
                                      const char *name,
                                      device_ptr ptr,
                                      const int format,
                                      const int width,
                                      const int height,
                                      const size_t offset_in_bytes,
                                      const size_t pixel_stride_in_bytes,
                                      const size_t row_stride_in_bytes)
{
#  if defined(OIDN_DEVICE_METAL) && defined(WITH_METAL)
  if (denoiser_device_->info.type == DEVICE_METAL) {
    void *mtl_buffer = denoiser_device_->get_native_buffer(ptr);
    OIDNBuffer oidn_buffer = oidnNewSharedBufferFromMetal(base_.oidn_device_, mtl_buffer);

    oidnSetFilterImage(filter,
                       name,
                       oidn_buffer,
                       (OIDNFormat)format,
                       width,
                       height,
                       offset_in_bytes,
                       pixel_stride_in_bytes,
                       row_stride_in_bytes);

    oidnReleaseBuffer(oidn_buffer);
  }
  else
#  endif
  {
    oidnSetSharedFilterImage(filter,
                             name,
                             (void *)ptr,
                             (OIDNFormat)format,
                             width,
                             height,
                             offset_in_bytes,
                             pixel_stride_in_bytes,
                             row_stride_in_bytes);
  }
}

CCL_NAMESPACE_END

#endif
