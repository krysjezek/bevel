/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include <algorithm> /* BEVEL: BV-SYNC-OVERLAP */
#  include <cfloat>
#  include <cstdio>
#  include <cstdlib>
#  include <cstring>
#  include <iomanip>

#  ifdef WITH_OSL
#    include <OSL/oslversion.h>
#    include <OpenImageIO/oiioversion.h>
#  endif

#  include "device/cuda/device_impl.h"
/* BEVEL: BV-B1-4 begin */
#  include "device/cuda/bevel_nvml.h"
/* BEVEL: BV-B1-4 end */
/* BEVEL: BV-B9-1 begin */
#  include "device/bevel_device_memory.h"
#  include "device/bevel_vram_reclaim.h"
/* BEVEL: BV-B9-1 end */

#  include "util/debug.h"
#  include "util/log.h"
#  include "util/md5.h"
#  include "util/path.h"
#  include "util/string.h"
#  include "util/system.h"
#  include "util/time.h"
#  include "util/types.h"
#  include "util/types_image.h"

#  ifdef _WIN32
#    include "util/windows.h"
#  endif

#  include "kernel/device/cuda/globals.h"

/* BEVEL: Phase 3A + BV-VOL-SLOT3-L1 + Phase 15 begin */
#  include "device/cuda/bevel_nvrtc.h"
#  include "scene/integrator.h"
#  include "scene/object.h"
#  include "scene/scene.h"
#  include "scene/shader.h"
#  include "scene/shader_graph.h"
#  include "scene/shader_nodes.h"
/* BEVEL: Phase 3A + BV-VOL-SLOT3-L1 + Phase 15 end */
#  include "integrator/denoiser.h"
#  include "session/display_driver.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: Phase 3A begin */
static std::atomic<uint64_t> bevel_spec_next_device_token{1};

static bool bevel_cuda_spec_env_flag(const char *name)
{
  const char *value = getenv(name);
  return value != nullptr && value[0] != '\0' && strcmp(value, "0") != 0;
}

/* BEVEL: BV-SPEC-PREFETCH begin */
static int bevel_spec_slot_kernels(const BevelCudaSpecSlot slot, DeviceKernel out_kernels[3])
{
  int num_kernels = 0;
  switch (slot) {
    case BEVEL_CUDA_SPEC_SLOT_SHADOW:
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW;
      break;
    case BEVEL_CUDA_SPEC_SLOT_SURFACE:
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;
      break;
    case BEVEL_CUDA_SPEC_SLOT_LIGHT_BG:
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE;
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD;
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND;
      break;
    case BEVEL_CUDA_SPEC_SLOT_VOLUME:
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME;
      out_kernels[num_kernels++] = DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING;
      break;
    default:
      break;
  }
  return num_kernels;
}
/* BEVEL: BV-SPEC-PREFETCH end */
/* BEVEL: Phase 3A end */

class CUDADevice;

bool CUDADevice::have_precompiled_kernels()
{
  string cubins_path = path_get("lib");
  return path_exists(cubins_path);
}

BVHLayoutMask CUDADevice::get_bvh_layout_mask(const uint64_t /*kernel_features*/) const
{
  return BVH_LAYOUT_BVH2;
}

void CUDADevice::set_error(const string &error)
{
  Device::set_error(error);

  if (first_error) {
    LOG_ERROR << "Refer to the Cycles GPU rendering documentation for possible solutions:\n"
                 "https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html\n";
    first_error = false;
  }
}

CUDADevice::CUDADevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless)
    : GPUDevice(info, stats, profiler, headless)
{
  /* Verify that base class types can be used with specific backend types */
  static_assert(sizeof(texMemObject) == sizeof(CUtexObject));
  static_assert(sizeof(arrayMemObject) == sizeof(CUarray));

  /* BEVEL: Phase 3A begin */
  bevel_spec_device_token_ = bevel_spec_next_device_token.fetch_add(1, std::memory_order_relaxed);
  bevel_spec_lifetime_ = std::make_shared<BevelSpecLifetime>();
  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; ++i) {
    bevel_specialized_kernels_[i].store(nullptr, std::memory_order_relaxed);
  }
  /* BEVEL: Phase 3A end */

  first_error = true;

  cuDevId = info.num;
  cuDevice = 0;
  cuContext = nullptr;

  cuModule = nullptr;

  need_image_info = false;

  pitch_alignment = 0;

  /* Initialize CUDA. */
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to initialize CUDA runtime (%s)", cuewErrorString(result)));
    return;
  }

  /* Setup device and context. */
  result = cuDeviceGet(&cuDevice, cuDevId);
  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to get CUDA device handle from ordinal (%s)",
                            cuewErrorString(result)));
    return;
  }

  /* CU_CTX_MAP_HOST for mapping host memory when out of device memory.
   * CU_CTX_LMEM_RESIZE_TO_MAX for reserving local memory ahead of render,
   * so we can predict which memory to map to host. */
  int value;
  cuda_assert(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, cuDevice));
  can_map_host = value != 0;

  cuda_assert(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_INTEGRATED, cuDevice));
  integrated_gpu = value != 0;

  cuda_assert(cuDeviceGetAttribute(
      &pitch_alignment, CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT, cuDevice));

  cuda_assert(cuDeviceGetAttribute(
      &max_shared_mem_bytes, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, cuDevice));

  if (can_map_host) {
    init_host_memory();
  }

  int active = 0;
  unsigned int ctx_flags = 0;
  cuda_assert(cuDevicePrimaryCtxGetState(cuDevice, &ctx_flags, &active));

  /* Configure primary context only once. */
  if (active == 0) {
    ctx_flags |= CU_CTX_LMEM_RESIZE_TO_MAX;
    result = cuDevicePrimaryCtxSetFlags(cuDevice, ctx_flags);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE) {
      set_error(string_printf("Failed to configure CUDA context (%s)", cuewErrorString(result)));
      return;
    }
  }

  /* Create context. */
  result = cuDevicePrimaryCtxRetain(&cuContext, cuDevice);

  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to retain CUDA context (%s)", cuewErrorString(result)));
    return;
  }

  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);
  cuDevArchitecture = major * 100 + minor * 10;
}

CUDADevice::~CUDADevice()
{
  /* BEVEL: BV-SPEC-PREFETCH begin */
  bevel_cancel_spec_prefetch();
  /* BEVEL: BV-SPEC-PREFETCH end */
  /* BEVEL: Phase 3A begin */
  if (bevel_spec_lifetime_) {
    std::lock_guard<std::mutex> lock(bevel_spec_lifetime_->mutex);
    bevel_spec_lifetime_->alive = false;
  }
  bevel_unload_specialized_modules();
  if (bevel_spec_generation_.load(std::memory_order_acquire) > 0 &&
      bevel_spec_device_token_ != 0)
  {
    /* Reclaim this destroyed device's `min_valid_gen` entry in the global compiler pool. */
    BevelCudaSpecCompiler::instance().cancel_for_device(bevel_spec_device_token_, UINT64_MAX);
  }
  /* BEVEL: Phase 3A end */
  /* BEVEL: BV-SYNC-OVERLAP begin */
  bevel_free_image_copy_staging(true);
  /* BEVEL: BV-SYNC-OVERLAP end */
  image_info.free();
  if (cuModule) {
    cuda_assert(cuModuleUnload(cuModule));
  }
  cuda_assert(cuDevicePrimaryCtxRelease(cuDevice));
}

bool CUDADevice::support_device(const uint64_t /*kernel_features*/)
{
  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);

  /* We only support sm_50 and above */
  if (major < 5) {
    set_error(string_printf(
        "CUDA backend requires compute capability 5.0 or up, but found %d.%d.", major, minor));
    return false;
  }

  return true;
}

bool CUDADevice::check_peer_access(Device *peer_device)
{
  if (peer_device == this) {
    return false;
  }
  if (peer_device->info.type != DEVICE_CUDA && peer_device->info.type != DEVICE_OPTIX) {
    return false;
  }

  CUDADevice *const peer_device_cuda = static_cast<CUDADevice *>(peer_device);

  int can_access = 0;
  cuda_assert(cuDeviceCanAccessPeer(&can_access, cuDevice, peer_device_cuda->cuDevice));
  if (can_access == 0) {
    return false;
  }

  // Ensure array access over the link is possible as well (for 3D images)
  cuda_assert(cuDeviceGetP2PAttribute(&can_access,
                                      CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED,
                                      cuDevice,
                                      peer_device_cuda->cuDevice));
  if (can_access == 0) {
    return false;
  }

  // Enable peer access in both directions
  {
    const CUDAContextScope scope(this);
    CUresult result = cuCtxEnablePeerAccess(peer_device_cuda->cuContext, 0);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
      set_error(string_printf("Failed to enable peer access on CUDA context (%s)",
                              cuewErrorString(result)));
      return false;
    }
  }
  {
    const CUDAContextScope scope(peer_device_cuda);
    CUresult result = cuCtxEnablePeerAccess(cuContext, 0);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
      set_error(string_printf("Failed to enable peer access on CUDA context (%s)",
                              cuewErrorString(result)));
      return false;
    }
  }

  return true;
}

bool CUDADevice::use_adaptive_compilation()
{
  return DebugFlags().cuda.adaptive_compile;
}

/* Common NVCC flags which stays the same regardless of shading model,
 * kernel sources md5 and only depends on compiler or compilation settings.
 */
string CUDADevice::compile_kernel_get_common_cflags(const uint64_t kernel_features)
{
  const int machine = system_cpu_bits();
  const string source_path = path_get("source");
  const string include_path = source_path;
  string cflags = string_printf(
      "-std=c++17 "
      "-m%d "
      "--ptxas-options=\"-v\" "
      "--use_fast_math "
      "-DNVCC "
      "-I\"%s\"",
      machine,
      include_path.c_str());
  if (use_adaptive_compilation()) {
    cflags += " -D__KERNEL_FEATURES__=" + to_string(kernel_features);
  }
  const char *extra_cflags = getenv("CYCLES_CUDA_EXTRA_CFLAGS");
  if (extra_cflags) {
    cflags += string(" ") + string(extra_cflags);
  }

#  ifdef WITH_NANOVDB
  cflags += " -DWITH_NANOVDB";
#  endif

#  ifdef WITH_OSL
  cflags += string_printf(
      " -DOSL_LIBRARY_VERSION_CODE=%d -DOIIO_VERSION=%d", OSL_LIBRARY_VERSION_CODE, OIIO_VERSION);
#  endif

#  ifdef WITH_CYCLES_DEBUG
  cflags += " -DWITH_CYCLES_DEBUG";
#  endif

  return cflags;
}

string CUDADevice::compile_kernel(const string &common_cflags, const char *name, bool optix)
{
  /* Compute kernel name. */
  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);

  if (optix) {
    /* CUDA 13 introduced PTX verification for compute_90+, which is not compatible with OptiX
     * device intrinsics, so avoid triggering it by targeting a lower version. */
    if (major >= 9) {
      major = 8;
      minor = 9;
    }
  }
  /* Attempt to use kernel provided with Blender. */
  else if (!use_adaptive_compilation()) {
    /* Binaries within a major version are compatible, so find the closest one. */
    int cubin_minor = minor;
    while (cubin_minor >= 0) {
      const string cubin = path_get(
          string_printf("lib/%s_sm_%d%d.cubin.zst", name, major, cubin_minor));
      LOG_INFO << "Testing for pre-compiled kernel " << cubin << ".";
      if (path_exists(cubin)) {
        LOG_INFO << "Using precompiled kernel.";
        return cubin;
      }

      cubin_minor--;
    }

    /* The driver can JIT-compile PTX generated for older generations, so find the closest one. */
    int ptx_major = major, ptx_minor = minor;
    while (ptx_major >= 5) {
      const string ptx = path_get(
          string_printf("lib/%s_compute_%d%d.ptx.zst", name, ptx_major, ptx_minor));
      LOG_INFO << "Testing for pre-compiled kernel " << ptx << ".";
      if (path_exists(ptx)) {
        LOG_INFO << "Using precompiled kernel.";
        return ptx;
      }

      if (ptx_minor > 0) {
        ptx_minor--;
      }
      else {
        ptx_major--;
        ptx_minor = 9;
      }
    }
  }

  /* Try to use locally compiled kernel. */
  string source_path = path_get("source");
  const string source_md5 = path_files_md5_hash(source_path);

  /* We include cflags into md5 so changing cuda toolkit or changing other
   * compiler command line arguments makes sure cubin gets re-built.
   */
  const string kernel_md5 = util_md5_string(source_md5 + common_cflags);

  const char *const kernel_ext = optix ? "ptx" : "cubin";
  const char *const kernel_arch = optix ? "compute" : "sm";
  const string cubin_file = string_printf(
      "cycles_%s_%s_%d%d_%s.%s", name, kernel_arch, major, minor, kernel_md5.c_str(), kernel_ext);
  const string cubin = path_cache_get(path_join("kernels", cubin_file));
  LOG_INFO << "Testing for locally compiled kernel " << cubin << ".";
  if (path_exists(cubin)) {
    LOG_INFO << "Using locally compiled kernel.";
    return cubin;
  }

#  ifdef _WIN32
  if (!use_adaptive_compilation() && have_precompiled_kernels()) {
    if (major < 5) {
      set_error(
          string_printf("CUDA backend requires compute capability 5.0 or up, but found %d.%d. "
                        "Your GPU is not supported.",
                        major,
                        minor));
    }
    else {
      set_error(
          string_printf("CUDA binary kernel for this graphics card compute "
                        "capability (%d.%d) not found.",
                        major,
                        minor));
    }
    return string();
  }
#  endif

  /* Compile. */
  const char *const nvcc = cuewCompilerPath();
  if (nvcc == nullptr) {
    set_error(
        "CUDA nvcc compiler not found. "
        "Install CUDA toolkit in default location.");
    return string();
  }

  const int nvcc_cuda_version = cuewCompilerVersion();
  LOG_INFO << "Found nvcc " << nvcc << ", CUDA version " << nvcc_cuda_version << ".";
  if (nvcc_cuda_version < 101) {
    LOG_ERROR << "Unsupported CUDA version " << nvcc_cuda_version / 10 << "."
              << nvcc_cuda_version % 10 << ", you need CUDA 10.1 or newer";
    return string();
  }
  if (!(nvcc_cuda_version >= 102 && nvcc_cuda_version < 130)) {
    LOG_ERROR << "CUDA version " << nvcc_cuda_version / 10 << "." << nvcc_cuda_version % 10
              << " detected, build may succeed but only CUDA 10.1 to 12 are officially supported.";
  }

  double starttime = time_dt();

  path_create_directories(cubin);

  source_path = path_join(
      path_join(source_path, "kernel"),
      path_join("device", path_join(optix ? "optix" : "cuda", string_printf("%s.cu", name))));

  string command = string_printf(
      "\"%s\" "
      "-arch=%s_%d%d "
      "--%s \"%s\" "
      "-o \"%s\" "
      "%s",
      nvcc,
      kernel_arch,
      major,
      minor,
      kernel_ext,
      source_path.c_str(),
      cubin.c_str(),
      common_cflags.c_str());

  LOG_INFO_IMPORTANT << "Compiling " << ((use_adaptive_compilation()) ? "adaptive " : "")
                     << "CUDA kernel ...";
  LOG_INFO_IMPORTANT << command;

#  ifdef _WIN32
  command = "call " + command;
#  endif
  if (system(command.c_str()) != 0) {
    set_error(
        "Failed to execute compilation command, "
        "see console for details.");
    return string();
  }

  /* Verify if compilation succeeded */
  if (!path_exists(cubin)) {
    set_error(
        "CUDA kernel compilation failed, "
        "see console for details.");
    return string();
  }

  LOG_INFO_IMPORTANT << "Kernel compilation finished in " << std::fixed << std::setprecision(2)
                     << time_dt() - starttime << "s";

  return cubin;
}

bool CUDADevice::load_kernels(const uint64_t kernel_features)
{
  /* TODO(sergey): Support kernels re-load for CUDA devices adaptive compile.
   *
   * Currently re-loading kernel will invalidate memory pointers,
   * causing problems in cuCtxSynchronize.
   */
  /* BEVEL: BV-B10-3 begin */
  /* Switching between the stock and the Bevel variant module keeps the launch parameters (every
   * data pointer the scene uploaded). A request without path tracing or baking (the denoiser
   * loads its kernels with KERNEL_FEATURE_DENOISING alone) keeps the loaded module: both carry
   * the denoising kernels, and swapping the variant out there would leave every GPU-denoised
   * render path traced with the stock kernels. */
  vector<char> bevel_kernel_params;
  const bool bevel_path_request = (kernel_features &
                                   (KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BAKING)) != 0;
  const bool bevel_variant = bevel_path_request ?
                                 (kernel_features & KERNEL_FEATURE_BEVEL_VARIANT_MASK) != 0 :
                                 (cuModule != nullptr && bevel_variant_module_);
  if (cuModule && !bevel_path_request) {
    LOG_INFO << "Bevel kernel variant: request without path tracing keeps CUDA module "
             << (bevel_variant_module_ ? "kernel_bevel" : "kernel");
  }
  if (cuModule && bevel_variant != bevel_variant_module_ && !use_adaptive_compilation()) {
    /* BEVEL: BV-SPEC-PREFETCH begin */
    bevel_cancel_spec_prefetch();
    /* BEVEL: BV-SPEC-PREFETCH end */
    /* BEVEL: Phase 3A begin */
    bevel_unload_specialized_modules();
    /* BEVEL: Phase 3A end */
    /* Only the stock part of the launch parameters carries over: the Bevel slots are bound again
     * from the record after the load. */
    CUDAContextScope scope(this);
    CUdeviceptr mem;
    size_t bytes;
    cuda_assert(cuModuleGetGlobal(&mem, &bytes, cuModule, "kernel_params"));
    bevel_kernel_params.resize(std::min(bytes, bevel_stock_kernel_params_size()));
    cuda_assert(cuMemcpyDtoH(bevel_kernel_params.data(), mem, bevel_kernel_params.size()));
    cuda_assert(cuModuleUnload(cuModule));
    cuModule = nullptr;
    bevel_variant_module_ = false;
  }
  /* BEVEL: BV-B10-3 end */
  if (cuModule) {
    if (use_adaptive_compilation()) {
      LOG_INFO << "Skipping CUDA kernel reload for adaptive compilation, not currently supported.";
    }
    return true;
  }

  /* BEVEL: BV-SPEC-PREFETCH begin */
  bevel_cancel_spec_prefetch();
  /* BEVEL: BV-SPEC-PREFETCH end */
  /* BEVEL: Phase 3A begin */
  bevel_unload_specialized_modules();
  /* BEVEL: Phase 3A end */

  /* check if cuda init succeeded */
  if (cuContext == nullptr) {
    return false;
  }

  /* check if GPU is supported */
  if (!support_device(kernel_features)) {
    return false;
  }

  /* get kernel */
  /* BEVEL: BV-B10-3 begin */
  /* With adaptive compilation (a debug environment variable) the first load compiles
   * `kernel_bevel.cu` when the scene asks for the variant; like every other kernel feature there,
   * later requests do not reload the module (stock limitation). */
  const char *kernel_name = bevel_variant ? "kernel_bevel" : "kernel";
  LOG_INFO << "Bevel kernel variant: CUDA module " << kernel_name;
  /* BEVEL: BV-B10-3 end */
  string cflags = compile_kernel_get_common_cflags(kernel_features);
  string cubin = compile_kernel(cflags, kernel_name);
  if (cubin.empty()) {
    return false;
  }

  /* open module */
  CUDAContextScope scope(this);

  string cubin_data;
  CUresult result;

  if (path_read_compressed_text(cubin, cubin_data)) {
    result = cuModuleLoadData(&cuModule, cubin_data.c_str());
  }
  else {
    result = CUDA_ERROR_FILE_NOT_FOUND;
  }

  if (result != CUDA_SUCCESS) {
    set_error(string_printf(
        "Failed to load CUDA kernel from '%s' (%s)", cubin.c_str(), cuewErrorString(result)));
  }

  if (result == CUDA_SUCCESS) {
    /* BEVEL: Phase 5B begin */
    ++bevel_const_copy_epoch_;
    ++bevel_integrator_state_epoch_;
    /* BEVEL: Phase 5B end */
    /* BEVEL: BV-SYNC-OVERLAP begin */
    {
      std::lock_guard<std::mutex> lock(bevel_image_copy_mutex_);
      bevel_image_stage_init_failed_ = false;
    }
    /* BEVEL: BV-SYNC-OVERLAP end */
    kernels.load(this);
    /* BEVEL: BV-B10-3 begin */
    {
      const bool loaded_variant = strcmp(kernel_name, "kernel_bevel") == 0;
      CUdeviceptr mem;
      size_t bytes;
      cuda_assert(cuModuleGetGlobal(&mem, &bytes, cuModule, "kernel_params"));
      const size_t stock_bytes = bevel_stock_kernel_params_size();
      const size_t expected = loaded_variant ? sizeof(KernelParamsCUDA) : stock_bytes;
      LOG_INFO << "Bevel kernel variant: kernel_params " << bytes << " B (expected " << expected
               << " B, stock " << stock_bytes << " B)";
      if (bytes != expected) {
        LOG_ERROR << "Bevel kernel variant: kernel_params size mismatch in CUDA module "
                  << kernel_name;
        assert(bytes == expected);
      }
      if (!bevel_kernel_params.empty()) {
        /* The stock part carries over; the variant's Bevel tail starts at zero. Use a single
         * host-to-device copy rather than `cuMemsetD8` on the `__constant__` symbol pointer. */
        bevel_kernel_params.resize(bytes, 0);
        cuda_assert(cuMemcpyHtoD(mem, bevel_kernel_params.data(), bytes));
      }
      /* Set only after a successful load. */
      bevel_variant_module_ = loaded_variant;
      if (bevel_variant_module_) {
        /* Bevel arrays bound while the stock module was loaded (persistent data), replayed from
         * this device's own record (correct under MultiDevice). */
        for (const auto &entry : bevel_bindings_.bound()) {
          device_ptr ptr = entry.second;
          CUDADevice::const_copy_to(entry.first.c_str(), &ptr, sizeof(ptr));
          LOG_DEBUG << "Bevel kernel variant: bound " << entry.first << " again";
        }
      }
    }
    /* BEVEL: BV-B10-3 end */
    reserve_local_memory(kernel_features);
  }

  return (result == CUDA_SUCCESS);
}

void CUDADevice::reserve_local_memory(const uint64_t kernel_features)
{
  /* Together with CU_CTX_LMEM_RESIZE_TO_MAX, this reserves local memory
   * needed for kernel launches, so that we can reliably figure out when
   * to allocate scene data in mapped host memory. */
  size_t total = 0, free_before = 0, free_after = 0;

  {
    CUDAContextScope scope(this);
    cuMemGetInfo(&free_before, &total);
  }

  {
    /* Use the biggest kernel for estimation. */
    const DeviceKernel test_kernel = (kernel_features & KERNEL_FEATURE_NODE_RAYTRACE) ?
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE :
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;

    /* Launch kernel, using just 1 block appears sufficient to reserve memory for all
     * multiprocessors. It would be good to do this in parallel for the multi GPU case
     * still to make it faster. */
    CUDADeviceQueue queue(this);

    device_ptr d_path_index = 0;
    device_ptr d_render_buffer = 0;
    int d_work_size = 0;
    DeviceKernelArguments args(&d_path_index, &d_render_buffer, &d_work_size);

    queue.init_execution();
    queue.enqueue(test_kernel, 1, args);
    queue.synchronize();
  }

  {
    CUDAContextScope scope(this);
    cuMemGetInfo(&free_after, &total);
  }

  LOG_INFO << "Local memory reserved " << string_human_readable_number(free_before - free_after)
           << " bytes. (" << string_human_readable_size(free_before - free_after) << ")";

#  if 0
  /* For testing mapped host memory, fill up device memory. */
  const size_t keep_mb = 1024;

  while (free_after > keep_mb * 1024 * 1024LL) {
    CUdeviceptr tmp;
    cuda_assert(cuMemAlloc(&tmp, 10 * 1024 * 1024LL));
    cuMemGetInfo(&free_after, &total);
  }
#  endif
}

GPUDevice::Mem *CUDADevice::generic_alloc(device_memory &mem, const size_t pitch_padding)
{
  /* Force frequently copied allocations into shared memory on integrated GPUs. */
  if (integrated_gpu && mem.type == MEM_READ_WRITE && mem.host_pointer) {
    mem.move_to_host = true;
    Mem *const cmem = GPUDevice::generic_alloc(mem, pitch_padding);
    mem.move_to_host = false;

    if (cmem && mem.shared_pointer && mem.host_pointer != mem.shared_pointer) {
      memcpy(mem.shared_pointer, mem.host_pointer, mem.memory_size());
      /* BEVEL: BV-P2B-1 begin */
      if (mem.bevel_host_pinned_allocated_) {
        mem.host_only_free();
      }
      else {
        host_free(mem.type, mem.host_pointer, mem.memory_size());
      }
      /* BEVEL: BV-P2B-1 end */
      mem.host_pointer = mem.shared_pointer;
    }
    return cmem;
  }

  /* BEVEL: BV-PASS-FAST begin */
  /* Before falling back to mapped host memory or evicting textures, release any cached
   * persistent OIDN GPU device/filters when free VRAM is tight. */
  if (!integrated_gpu && !mem.move_to_host) {
    const bool is_texture = (mem.type == MEM_IMAGE_TEXTURE || mem.type == MEM_GLOBAL) &&
                            (&mem != &image_info);
    const size_t headroom = is_texture ? device_image_headroom : device_working_headroom;
    const size_t req_size = mem.memory_size() + pitch_padding;
    size_t total = 0;
    size_t free = 0;
    get_device_memory_info(total, free);
    if ((req_size + headroom) >= free) {
      Denoiser::bevel_clear_oidn_gpu_persistent_cache(false);
    }
  }
  /* BEVEL: BV-PASS-FAST end */

  return GPUDevice::generic_alloc(mem, pitch_padding);
}

void CUDADevice::get_device_memory_info(size_t &total, size_t &free)
{
  CUDAContextScope scope(this);

  cuMemGetInfo(&free, &total);
}

/* BEVEL: BV-B1-4 begin */
bool CUDADevice::bevel_device_wide_free_memory(size_t &free) const
{
#  ifdef _WIN32
  /* WDDM: `cuMemGetInfo` sees this process only; NVML sees the whole device. */
  char pci_bus_id[32] = {0};
  if (cuDeviceGetPCIBusId(pci_bus_id, int(sizeof(pci_bus_id)), cuDevice) != CUDA_SUCCESS) {
    return false;
  }
  return bevel_nvml_free_memory(pci_bus_id, free);
#  else
  /* Linux: `cuMemGetInfo` is device-wide already; NVML is never loaded. */
  (void)free;
  return false;
#  endif
}
/* BEVEL: BV-B1-4 end */

bool CUDADevice::alloc_device(void *&device_pointer, const size_t size)
{
  CUresult mem_alloc_result;
  {
    CUDAContextScope scope(this);
    mem_alloc_result = cuMemAlloc((CUdeviceptr *)&device_pointer, size);
  }
  /* BEVEL: BV-PASS-FAST begin */
  if (mem_alloc_result == CUDA_ERROR_OUT_OF_MEMORY) {
    /* Evict any cached persistent OIDN GPU device/filters and retry once before spilling to
     * host-mapped memory or reporting OOM. */
    Denoiser::bevel_clear_oidn_gpu_persistent_cache(false);
    CUDAContextScope scope(this);
    mem_alloc_result = cuMemAlloc((CUdeviceptr *)&device_pointer, size);
  }
  /* BEVEL: BV-PASS-FAST end */
  return mem_alloc_result == CUDA_SUCCESS;
}

void CUDADevice::free_device(void *device_pointer)
{
  CUDAContextScope scope(this);

  cuda_assert(cuMemFree((CUdeviceptr)device_pointer));
}

bool CUDADevice::shared_alloc(void *&shared_pointer, const size_t size)
{
  const CUDAContextScope scope(this);

#  if 1
  /* Register memory aligned to large page boundaries, since on integrated GPUs that is currently
   * the most optimal path for performance. */
  shared_pointer = util_page_aligned_malloc(size);
  if (!shared_pointer) {
    return false;
  }
  const unsigned int flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
  if (cuMemHostRegister(shared_pointer, size, flags) == CUDA_SUCCESS) {
    return true;
  }
  util_page_aligned_free(shared_pointer, size);
  shared_pointer = nullptr;
  return false;
#  else
  const unsigned int flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
  CUresult mem_alloc_result = cuMemHostAlloc(&shared_pointer, size, flags);
  return mem_alloc_result == CUDA_SUCCESS;
#  endif
}

void CUDADevice::shared_free(void *shared_pointer, const size_t size)
{
  const CUDAContextScope scope(this);

#  if 1
  cuMemHostUnregister(shared_pointer);
  util_page_aligned_free(shared_pointer, size);
#  else
  cuMemFreeHost(shared_pointer);
#  endif
}

void *CUDADevice::shared_to_device_pointer(const void *shared_pointer)
{
  const CUDAContextScope scope(this);

  void *device_pointer = nullptr;
  cuda_assert(
      cuMemHostGetDevicePointer((CUdeviceptr *)&device_pointer, (void *)shared_pointer, 0));
  return device_pointer;
}

/* BEVEL: BV-P2B-1 begin */
void *CUDADevice::bevel_host_alloc_pinned(const size_t size)
{
  if (size == 0 || cuContext == nullptr || have_error()) {
    return nullptr;
  }

  const CUDAContextScope scope(this);
  void *host_pointer = nullptr;
  const CUresult result = cuMemAllocHost(&host_pointer, size);
  if (result != CUDA_SUCCESS) {
    /* Graceful fallback: do not set device error; `device_memory` falls back to `host_alloc()`. */
    LOG_DEBUG << "Bevel pinned host alloc failed (" << cuewErrorString(result)
              << "), falling back to pageable host allocation";
    return nullptr;
  }

  return host_pointer;
}

void CUDADevice::bevel_host_free_pinned(void *host_pointer, const size_t /*size*/)
{
  if (host_pointer == nullptr || cuContext == nullptr) {
    return;
  }

  const CUDAContextScope scope(this);
  const CUresult result = cuMemFreeHost(host_pointer);
  if (result != CUDA_SUCCESS) {
    LOG_WARNING << "Bevel pinned host free failed (" << cuewErrorString(result) << ")";
  }
}
/* BEVEL: BV-P2B-1 end */

void CUDADevice::copy_host_to_device(void *device_pointer, void *host_pointer, const size_t size)
{
  const CUDAContextScope scope(this);

  cuda_assert(cuMemcpyHtoD((CUdeviceptr)device_pointer, host_pointer, size));
}

void CUDADevice::mem_alloc(device_memory &mem)
{
  if (mem.type == MEM_IMAGE_TEXTURE) {
    assert(!"mem_alloc not supported for images.");
  }
  else if (mem.type == MEM_GLOBAL) {
    assert(!"mem_alloc not supported for global memory.");
  }
  else {
    generic_alloc(mem);
  }
}

void CUDADevice::mem_copy_to(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_copy_to(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_copy_to((device_image &)mem);
  }
  else {
    if (!mem.device_pointer) {
      generic_alloc(mem);
      generic_copy_to(mem);
    }
    else if (mem.is_resident(this)) {
      generic_copy_to(mem);
    }
  }
}

void CUDADevice::mem_move_to_host(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_free(mem);
    global_alloc(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_free((device_image &)mem);
    image_alloc((device_image &)mem);
  }
  else {
    assert(!"mem_move_to_host only supported for image and global memory");
  }
}

void CUDADevice::mem_copy_from(
    device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem)
{
  if (mem.type == MEM_IMAGE_TEXTURE) {
    assert(!"mem_copy_from not supported for images.");
    return;
  }

  const size_t size = elem * w * h;
  const size_t offset = elem * y * w;

  if (!mem.host_pointer) {
    return;
  }
  if (!mem.device_pointer) {
    memset((char *)mem.host_pointer + offset, 0, size);
    return;
  }

  if (mem.is_shared(this) && mem.host_pointer == mem.shared_pointer) {
    return;
  }

  const CUDAContextScope scope(this);

  cuda_assert(cuMemcpyDtoH(
      (char *)mem.host_pointer + offset, (CUdeviceptr)mem.device_pointer + offset, size));
}

void CUDADevice::mem_zero(device_memory &mem)
{
  if (!mem.device_pointer) {
    mem_alloc(mem);
  }
  if (!mem.device_pointer) {
    return;
  }

  if (mem.is_shared(this) && mem.host_pointer == mem.shared_pointer) {
    memset(mem.host_pointer, 0, mem.memory_size());
    return;
  }

  const CUDAContextScope scope(this);

  cuda_assert(cuMemsetD8((CUdeviceptr)mem.device_pointer, 0, mem.memory_size()));
}

void CUDADevice::mem_free(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_free(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_free((device_image &)mem);
  }
  else {
    generic_free(mem);
  }
}

device_ptr CUDADevice::mem_alloc_sub_ptr(device_memory &mem, const size_t offset, size_t /*size*/)
{
  return (device_ptr)(((char *)mem.device_pointer) + mem.memory_elements_size(offset));
}

/* BEVEL: BV-B10-3 begin */
size_t CUDADevice::bevel_stock_kernel_params_size()
{
  /* The stock module declares `kernel_params` up to its last stock member: the Bevel arrays
   * follow `integrator_state` only in the variant (kernel/device/cuda/globals.h). */
  return align_up(offsetof(KernelParamsCUDA, integrator_state) + sizeof(IntegratorStateGPU),
                  alignof(KernelParamsCUDA));
}
/* BEVEL: BV-B10-3 end */

void CUDADevice::const_copy_to(const char *name, void *host, const size_t size)
{
  /* BEVEL: BV-B10-3 begin */
  /* Every Bevel array binding is recorded, whichever module is loaded; the stock module has no
   * slot for it and never receives it. */
  if (bevel_kernel_array_name(name)) {
    bevel_bindings_.record(name, size == sizeof(device_ptr) ? *(const device_ptr *)host : 0);
    if (!bevel_variant_module_ || cuModule == nullptr) {
      return;
    }
  }
  /* BEVEL: BV-B10-3 end */
  CUDAContextScope scope(this);
  CUdeviceptr mem;
  size_t bytes;

  cuda_assert(cuModuleGetGlobal(&mem, &bytes, cuModule, "kernel_params"));
  /* BEVEL: BV-B10-3 begin */
  assert(bytes == (bevel_variant_module_ ? sizeof(KernelParamsCUDA) :
                                           bevel_stock_kernel_params_size()));
  /* BEVEL: BV-B10-3 end */

  if (strcmp(name, "data") == 0) {
    const KernelData *kdata = static_cast<const KernelData *>(host);
    /* We need this value for shared memory size when launching integrator_sort_bucket_pass
     * and integrator_sort_write_pass kernels. */
    scene_max_shaders_ = kdata->max_shaders;

    /* BEVEL: Phase 3A begin */
    /* Defensive invalidation: if updated scene data requires any feature or SVM node not compiled
     * into the currently active specialized modules (or enables OSL shading), immediately fall
     * back to the precompiled module before any kernel launches with mismatched assumptions. */
    if (bevel_spec_has_active_key_ && size >= sizeof(KernelData)) {
      const uint64_t masked_features = bevel_cuda_spec_mask_features(kdata->kernel_features);
      uint64_t svm_lo = 0;
      uint64_t svm_hi = 0;
      bevel_cuda_spec_extract_svm_mask(kdata->svm_usage, svm_lo, svm_hi);
      const bool feature_uncovered =
          (masked_features & ~bevel_spec_active_key_.kernel_features) != 0;
      const bool svm_uncovered = ((svm_lo & ~bevel_spec_active_key_.svm_mask_lo) != 0) ||
                                 ((svm_hi & ~bevel_spec_active_key_.svm_mask_hi) != 0);
      const bool osl_enabled = (kdata->kernel_features & KERNEL_FEATURE_OSL_SHADING) != 0;
      /* BEVEL: Phase 7B + BV-SPEC-PREFETCH begin */
      const int active_surface_max_closures =
          bevel_spec_active_key_.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SURFACE];
      /* Viewport renders always pass `kdata->max_closures = MAX_CLOSURE` (64), and volume scenes
       * inflate `kdata->max_closures` to >= `MAX_VOLUME_STACK_SIZE` (32); both are safely clamped
       * inside `surface_shader.h`. In background non-volume renders, invalidate immediately if
       * `kdata->max_closures` grows beyond BOTH the compiled surface bucket AND the baseline
       * `kdata->max_closures` recorded when specialized modules were adopted. */
      const bool closures_uncovered = bevel_cuda_spec_closures_uncovered(
          int(kdata->max_closures),
          kdata->kernel_features,
          active_surface_max_closures,
          bevel_spec_active_kdata_max_closures_);
      /* BEVEL: Phase 15 P15-B1 begin */
      const uint32_t current_spec_flags = bevel_cuda_spec_derive_flags(
          *kdata, /*has_holdout_objects=*/false, bevel_spec_active_key_.closure_mask);
      const bool spec_flags_uncovered =
          (bevel_spec_active_key_.spec_flags & ~current_spec_flags) != 0u;
      /* BEVEL: Phase 15 P15-B1 end */
      if (feature_uncovered || svm_uncovered || osl_enabled || closures_uncovered ||
          spec_flags_uncovered)
      {
        if (closures_uncovered) {
          LOG_INFO << "Bevel CUDA specialization: invalidating active modules because "
                      "kernel_data.max_closures ("
                   << kdata->max_closures << ") exceeds compiled surface max_closures ("
                   << active_surface_max_closures << ") and baseline ("
                   << bevel_spec_active_kdata_max_closures_ << ")";
        }
        else if (spec_flags_uncovered) {
          LOG_INFO << "Bevel CUDA specialization: invalidating active modules because "
                      "scene-invariant spec_flags changed (active="
                   << string_printf("0x%x", bevel_spec_active_key_.spec_flags)
                   << ", current=" << string_printf("0x%x", current_spec_flags) << ")";
        }
        /* BEVEL: Phase 7B + BV-SPEC-PREFETCH end */
        for (int i = 0; i < (int)DEVICE_KERNEL_NUM; ++i) {
          bevel_specialized_kernels_[i].store(nullptr, std::memory_order_release);
        }
        bevel_spec_generation_.fetch_add(1, std::memory_order_acq_rel);
        bevel_spec_has_active_key_ = false;
        bevel_spec_active_kdata_max_closures_ = 0;
      }
    }
    /* BEVEL: Phase 3A end */
  }

  /* BEVEL: Phase 3A begin */
  auto copy_to_modules = [&](const size_t offset) {
    cuda_assert(cuMemcpyHtoD(mem + offset, host, size));
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      const BevelSpecModuleSlot &slot = bevel_spec_modules_[s];
      if (slot.module != nullptr && slot.kernel_params_ptr != 0 &&
          offset + size <= slot.kernel_params_size)
      {
        cuda_assert(cuMemcpyHtoD(slot.kernel_params_ptr + offset, host, size));
      }
    }
  };
  /* BEVEL: Phase 3A end */

  /* Update data storage pointers in launch parameters. */
  if (strcmp(name, "integrator_state") == 0) {
    copy_to_modules(offsetof(KernelParamsCUDA, integrator_state));
    /* BEVEL: Phase 5B begin */
    ++bevel_integrator_state_epoch_;
    /* BEVEL: Phase 5B end */
    return;
  }
#  define KERNEL_DATA_ARRAY(data_type, data_name) \
    if (strcmp(name, #data_name) == 0) { \
      copy_to_modules(offsetof(KernelParamsCUDA, data_name)); \
      return; \
    }
  KERNEL_DATA_ARRAY(KernelData, data)
#  include "kernel/data_arrays.h"
#  undef KERNEL_DATA_ARRAY
}

/* BEVEL: Phase 3A begin */
void CUDADevice::set_bevel_shader_specialization(bool enabled)
{
  bevel_shader_spec_enabled_.store(enabled, std::memory_order_release);
  if (!enabled) {
    bevel_unload_specialized_modules();
  }
}

/* BEVEL: Phase 5.1 begin */
bool CUDADevice::is_ready(string &status) const
{
  if (error_msg.empty() && !headless &&
      bevel_shader_spec_enabled_.load(std::memory_order_acquire))
  {
    const uint64_t gen = bevel_spec_generation_.load(std::memory_order_acquire);
    if (bevel_spec_device_token_ != 0 && gen != 0 &&
        BevelCudaSpecCompiler::has_active_jobs(bevel_spec_device_token_, gen))
    {
      status = bevel_cuda_spec_compiling_status_message();
    }
  }
  return true;
}
/* BEVEL: Phase 5.1 end */

void CUDADevice::bevel_unload_specialized_modules()
{
  /* BEVEL: BV-SPEC-PREFETCH begin */
  bevel_cancel_spec_prefetch();
  bevel_spec_active_kdata_max_closures_ = 0;
  /* BEVEL: BV-SPEC-PREFETCH end */

  bool any_module_loaded = false;
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    if (bevel_spec_modules_[s].module != nullptr) {
      any_module_loaded = true;
      break;
    }
  }

  const bool had_activity = any_module_loaded || bevel_spec_has_active_key_ ||
                            bevel_spec_generation_.load(std::memory_order_acquire) > 0 ||
                            bevel_spec_has_pending_.load(std::memory_order_acquire);
  if (!had_activity) {
    return;
  }

  const uint64_t next_gen = bevel_spec_generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
  BevelCudaSpecCompiler::instance().cancel_for_device(bevel_spec_device_token_, next_gen);

  bevel_spec_has_active_key_ = false;

  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; ++i) {
    bevel_specialized_kernels_[i].store(nullptr, std::memory_order_release);
    bevel_spec_kernel_storage_[i] = CUDADeviceKernel();
  }

  {
    std::lock_guard<std::mutex> lock(bevel_spec_pending_mutex_);
    bevel_spec_pending_cubins_.clear();
    bevel_spec_has_pending_.store(false, std::memory_order_release);
  }

  if (any_module_loaded && cuContext != nullptr) {
    const CUDAContextScope scope(this);
    cuCtxSynchronize();
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      if (bevel_spec_modules_[s].module != nullptr) {
        cuModuleUnload(bevel_spec_modules_[s].module);
        bevel_spec_modules_[s] = BevelSpecModuleSlot{};
      }
    }
  }
}

bool CUDADevice::bevel_load_spec_module_from_cubin(const BevelCudaSpecSlot slot,
                                                   const std::vector<char> &cubin,
                                                   const size_t expected_params_size,
                                                   const char *log_prefix,
                                                   BevelLoadedSpecModule &out)
{
  out = BevelLoadedSpecModule{};
  const int slot_idx = static_cast<int>(slot);
  if (slot_idx < 0 || slot_idx >= BEVEL_CUDA_SPEC_NUM_SLOTS || cubin.empty()) {
    return false;
  }

  DeviceKernel slot_kernels[3] = {};
  const int num_kernels = bevel_spec_slot_kernels(slot, slot_kernels);
  if (num_kernels <= 0) {
    return false;
  }

  CUmodule mod = nullptr;
  CUresult result = cuModuleLoadData(&mod, cubin.data());
  if (result != CUDA_SUCCESS || mod == nullptr) {
    LOG_WARNING << log_prefix << ": cuModuleLoadData failed for slot " << slot_idx << " ("
                << cuewErrorString(result) << ")";
    return false;
  }

  CUdeviceptr slot_params_ptr = 0;
  size_t slot_params_size = 0;
  result = cuModuleGetGlobal(&slot_params_ptr, &slot_params_size, mod, "kernel_params");
  if (result != CUDA_SUCCESS || slot_params_size != expected_params_size) {
    LOG_WARNING << log_prefix << ": kernel_params size mismatch in slot " << slot_idx << " (got "
                << slot_params_size << " B, expected " << expected_params_size << " B, "
                << cuewErrorString(result) << "); discarding specialized module";
    cuModuleUnload(mod);
    return false;
  }

  CUDADeviceKernel resolved[3];
  int primary_num_regs = 0;
  int primary_local_bytes = 0;
  for (int i = 0; i < num_kernels; ++i) {
    const DeviceKernel dk = slot_kernels[i];
    const std::string fn_name = std::string("kernel_gpu_") + device_kernel_as_string(dk);
    CUfunction fn = nullptr;
    result = cuModuleGetFunction(&fn, mod, fn_name.c_str());
    if (result != CUDA_SUCCESS || fn == nullptr) {
      LOG_WARNING << log_prefix << ": missing kernel " << fn_name << " in slot " << slot_idx
                  << " (" << cuewErrorString(result) << ")";
      cuModuleUnload(mod);
      return false;
    }

    cuFuncSetCacheConfig(fn, CU_FUNC_CACHE_PREFER_L1);

    int min_blocks = 0;
    int block_size = 0;
    result = cuOccupancyMaxPotentialBlockSize(&min_blocks, &block_size, fn, nullptr, 0, 0);
    if (result != CUDA_SUCCESS || block_size <= 0) {
      LOG_WARNING << log_prefix << ": occupancy query failed for " << fn_name << " in slot "
                  << slot_idx << " (" << cuewErrorString(result) << ")";
      cuModuleUnload(mod);
      return false;
    }

    /* BEVEL: Phase 5A begin */
    if (i == 0 && cuFuncGetAttribute != nullptr) {
      cuFuncGetAttribute(&primary_num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
      cuFuncGetAttribute(&primary_local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    }
    /* BEVEL: Phase 5A end */

    resolved[i].function = fn;
    resolved[i].min_blocks = min_blocks;
    resolved[i].num_threads_per_block = block_size;
  }

  out.module = mod;
  out.kernel_params_ptr = slot_params_ptr;
  out.kernel_params_size = slot_params_size;
  out.num_kernels = num_kernels;
  for (int i = 0; i < num_kernels; ++i) {
    out.kernels[i] = resolved[i];
  }
  out.primary_num_regs = primary_num_regs;
  out.primary_local_bytes = primary_local_bytes;
  return true;
}

void CUDADevice::bevel_log_adopted_slot(const int slot_idx,
                                        const int num_kernels,
                                        const size_t cubin_bytes,
                                        const int primary_num_regs,
                                        const int primary_local_bytes,
                                        const CUDADeviceKernel &primary_kernel,
                                        const bool prefetched) const
{
  /* BEVEL: Phase 7B + Phase 12 begin */
  const int adopted_max_closures = bevel_spec_active_key_.slot_max_closures[slot_idx];
  const int adopted_svm_stack = bevel_spec_active_key_.slot_svm_stack[slot_idx];
  LOG_INFO << "Bevel CUDA specialization adopted slot " << slot_idx << " (" << num_kernels
           << " kernels, " << cubin_bytes << " B cubin, regs=" << primary_num_regs
           << ", lmem=" << primary_local_bytes << " B, max_closures=" << adopted_max_closures
           << ", svm_stack=" << adopted_svm_stack
           << ", slim=" << (bevel_spec_active_key_.slim_closure ? 1 : 0)
           << ", dpdu=" << (bevel_spec_active_key_.need_dpdu ? 1 : 0)
           << ", spectral=" << (bevel_spec_active_key_.need_spectral ? 1 : 0)
           << ", sflags=" << string_printf("0x%x", bevel_spec_active_key_.spec_flags)
           << ", block_size=" << primary_kernel.num_threads_per_block
           << ", min_blocks=" << primary_kernel.min_blocks
           << ", nvrtc_loaded=" << (bevel_nvrtc_is_loaded() ? 1 : 0)
           << (prefetched ? ", prefetched=1" : "") << ")";
  /* BEVEL: Phase 7B + Phase 12 end */
}

bool CUDADevice::bevel_adopt_spec_cubin(BevelCudaSpecSlot slot, const std::vector<char> &cubin)
{
  const int slot_idx = static_cast<int>(slot);
  if (slot_idx < 0 || slot_idx >= BEVEL_CUDA_SPEC_NUM_SLOTS || cubin.empty() ||
      cuContext == nullptr || cuModule == nullptr || have_error())
  {
    return false;
  }

  DeviceKernel slot_kernels[3] = {};
  const int num_kernels = bevel_spec_slot_kernels(slot, slot_kernels);
  if (num_kernels <= 0) {
    return false;
  }

  const CUDAContextScope scope(this);

  const size_t expected_size = bevel_variant_module_ ? sizeof(KernelParamsCUDA) :
                                                       bevel_stock_kernel_params_size();
  BevelLoadedSpecModule loaded;
  if (!bevel_load_spec_module_from_cubin(
          slot, cubin, expected_size, "Bevel CUDA specialization", loaded))
  {
    return false;
  }

  CUdeviceptr primary_params_ptr = 0;
  size_t primary_params_size = 0;
  CUresult result = cuModuleGetGlobal(
      &primary_params_ptr, &primary_params_size, cuModule, "kernel_params");
  if (result != CUDA_SUCCESS || primary_params_size != expected_size) {
    LOG_WARNING << "Bevel CUDA specialization: failed to fetch primary kernel_params for slot "
                << slot_idx << " (" << cuewErrorString(result) << ")";
    cuModuleUnload(loaded.module);
    return false;
  }

  result = cuMemcpyDtoD(loaded.kernel_params_ptr, primary_params_ptr, loaded.kernel_params_size);
  if (result != CUDA_SUCCESS) {
    LOG_WARNING << "Bevel CUDA specialization: failed to sync kernel_params for slot " << slot_idx
                << " (" << cuewErrorString(result) << ")";
    cuModuleUnload(loaded.module);
    return false;
  }
  /* Ensure the constant-memory copy on stream 0 completes before non-blocking queue streams
   * launch any kernel from this newly adopted module. */
  cuStreamSynchronize(nullptr);

  if (bevel_spec_modules_[slot_idx].module != nullptr) {
    for (int i = 0; i < num_kernels; ++i) {
      bevel_specialized_kernels_[int(slot_kernels[i])].store(nullptr, std::memory_order_release);
    }
    cuCtxSynchronize();
    cuModuleUnload(bevel_spec_modules_[slot_idx].module);
    bevel_spec_modules_[slot_idx] = BevelSpecModuleSlot{};
  }

  bevel_spec_modules_[slot_idx].module = loaded.module;
  bevel_spec_modules_[slot_idx].kernel_params_ptr = loaded.kernel_params_ptr;
  bevel_spec_modules_[slot_idx].kernel_params_size = loaded.kernel_params_size;

  for (int i = 0; i < num_kernels; ++i) {
    const int dk_idx = int(slot_kernels[i]);
    bevel_spec_kernel_storage_[dk_idx] = loaded.kernels[i];
    bevel_specialized_kernels_[dk_idx].store(&bevel_spec_kernel_storage_[dk_idx],
                                             std::memory_order_release);
  }

  bevel_log_adopted_slot(slot_idx,
                         num_kernels,
                         cubin.size(),
                         loaded.primary_num_regs,
                         loaded.primary_local_bytes,
                         loaded.kernels[0],
                         false);
  return true;
}

void CUDADevice::adopt_pending_specialized_modules()
{
  if (!bevel_spec_has_pending_.load(std::memory_order_acquire)) {
    return;
  }

  std::vector<BevelCudaSpecCompiledSlot> ready;
  {
    std::lock_guard<std::mutex> lock(bevel_spec_pending_mutex_);
    ready.swap(bevel_spec_pending_cubins_);
    bevel_spec_has_pending_.store(false, std::memory_order_release);
  }

  if (!bevel_shader_spec_enabled_.load(std::memory_order_acquire) || !bevel_spec_has_active_key_ ||
      cuModule == nullptr || have_error())
  {
    return;
  }

  const uint64_t active_gen = bevel_spec_generation_.load(std::memory_order_acquire);
  for (const BevelCudaSpecCompiledSlot &entry : ready) {
    if (entry.generation != active_gen) {
      continue;
    }
    bevel_adopt_spec_cubin(entry.slot, entry.cubin);
  }
}

/* BEVEL: BV-VOL-SLOT3-L1 begin */
/* Conservatively count runtime volume closures reachable from a shader's Volume output subgraph.
 * Sums AddClosure/MixClosure branches; counts PrincipledVolume=2, VolumeCoefficients=2 (or 3 with
 * Mie), ScatterVolume=1 (or 2 with Mie), AbsorptionVolume=1, Emission/Holdout=1, unknown/OSL=8. */
static int bevel_count_volume_closures(ShaderOutput *out, const int depth = 0)
{
  if (out == nullptr || out->parent == nullptr) {
    return 0;
  }
  if (depth > 32) {
    return 8;
  }

  ShaderNode *node = out->parent;
  if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
    return 8;
  }

  const NodeType *type = node->type;
  if (type == AddClosureNode::get_node_type() || type == MixClosureNode::get_node_type()) {
    ShaderInput *cl1 = node->input("Closure1");
    ShaderInput *cl2 = node->input("Closure2");
    const int c1 = (cl1 != nullptr) ? bevel_count_volume_closures(cl1->link, depth + 1) : 0;
    const int c2 = (cl2 != nullptr) ? bevel_count_volume_closures(cl2->link, depth + 1) : 0;
    return std::min(c1 + c2, 8);
  }

  if (type == PrincipledVolumeNode::get_node_type()) {
    return 2;
  }
  if (type == VolumeCoefficientsNode::get_node_type()) {
    const auto *vol = static_cast<const VolumeCoefficientsNode *>(node);
    return (vol->get_phase() == CLOSURE_VOLUME_MIE_ID) ? 3 : 2;
  }
  if (type == ScatterVolumeNode::get_node_type()) {
    const auto *vol = static_cast<const ScatterVolumeNode *>(node);
    return (vol->get_phase() == CLOSURE_VOLUME_MIE_ID) ? 2 : 1;
  }
  if (type == AbsorptionVolumeNode::get_node_type() || type == EmissionNode::get_node_type() ||
      type == HoldoutNode::get_node_type())
  {
    return 1;
  }

  return 8;
}
/* BEVEL: BV-VOL-SLOT3-L1 end */

/* BEVEL: BV-SPEC-PREFETCH begin */
bool CUDADevice::bevel_build_spec_key(Scene *scene,
                                      int &out_driver_version,
                                      BevelCudaSpecKey &out_key)
{
  out_driver_version = 0;
  out_key = BevelCudaSpecKey{};

  if (scene == nullptr) {
    return false;
  }

  const uint64_t raw_features = scene->dscene.data.kernel_features;
  if ((raw_features & KERNEL_FEATURE_OSL_SHADING) != 0 ||
      (raw_features & KERNEL_FEATURE_PATH_TRACING) == 0)
  {
    return false;
  }

  int driver_version = 0;
  if (cuDriverGetVersion(&driver_version) != CUDA_SUCCESS) {
    return false;
  }

  /* BEVEL: Phase 5A begin */
  /* Lightweight filesystem-only NVRTC version probe (< 0.2 ms, ZERO LoadLibraryExW/dlopen) so
   * warm `.bvcs` cache hits never load `nvrtc64_*.dll` at all. */
  const int nvrtc_probed = bevel_nvrtc_probe_version_lightweight(driver_version);
  if (nvrtc_probed <= 0) {
    if (!bevel_spec_logged_no_nvrtc_) {
      LOG_INFO << "Bevel CUDA specialization unavailable (NVRTC not found or incompatible with "
                  "CUDA driver "
               << driver_version << "); using precompiled kernels.";
      bevel_spec_logged_no_nvrtc_ = true;
    }
    return false;
  }
  const uint32_t nvrtc_ver = uint32_t((nvrtc_probed / 1000) * 100 + ((nvrtc_probed % 1000) / 10));
  /* BEVEL: Phase 5A end */

  int major = 0;
  int minor = 0;
  if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice) !=
          CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice) !=
          CUDA_SUCCESS)
  {
    return false;
  }

  BevelCudaSpecKey key;
  key.nvrtc_version = nvrtc_ver;
  key.sm_arch = major * 10 + minor;
  key.bevel_variant = bevel_variant_module_;
#  ifdef WITH_NANOVDB
  key.use_nanovdb = true;
#  else
  key.use_nanovdb = false;
#  endif
  key.kernel_features = bevel_cuda_spec_mask_features(raw_features);
  bevel_cuda_spec_extract_svm_mask(
      scene->dscene.data.svm_usage, key.svm_mask_lo, key.svm_mask_hi);
  /* BEVEL: Phase 5A + 7B begin */
  if (scene->shader_manager != nullptr && scene->shader_manager->bevel_has_recorded_spec_masks()) {
    const uint64_t raw_closures = scene->shader_manager->bevel_get_used_closure_mask();
    const uint32_t raw_plobes = scene->shader_manager->bevel_get_used_principled_lobe_mask();
    key.principled_lobe_mask = (raw_closures != 0ULL) ? raw_plobes : ~0U;
    key.closure_mask = bevel_cuda_spec_expand_closure_mask(raw_closures, key.principled_lobe_mask);

    static_assert(int(ShaderManager::BEVEL_SPEC_SLOT_SHADOW) == int(BEVEL_CUDA_SPEC_SLOT_SHADOW),
                  "Slot shadow index mismatch");
    static_assert(int(ShaderManager::BEVEL_SPEC_SLOT_SURFACE) ==
                      int(BEVEL_CUDA_SPEC_SLOT_SURFACE),
                  "Slot surface index mismatch");
    static_assert(int(ShaderManager::BEVEL_SPEC_SLOT_LIGHT_BG) ==
                      int(BEVEL_CUDA_SPEC_SLOT_LIGHT_BG),
                  "Slot light_bg index mismatch");
    static_assert(int(ShaderManager::BEVEL_SPEC_SLOT_VOLUME) == int(BEVEL_CUDA_SPEC_SLOT_VOLUME),
                  "Slot volume index mismatch");
    static_assert(ShaderManager::BEVEL_SPEC_NUM_SLOTS == BEVEL_CUDA_SPEC_NUM_SLOTS,
                  "Slot count mismatch");

    const uint64_t forced_lo = (1ULL << uint64_t(NODE_END)) | (1ULL << uint64_t(NODE_SHADER_JUMP));
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      const uint64_t lo = scene->shader_manager->bevel_get_slot_svm_mask_lo(s);
      const uint64_t hi = scene->shader_manager->bevel_get_slot_svm_mask_hi(s);
      if (lo != 0ULL || hi != 0ULL) {
        key.slot_svm_mask_lo[s] = lo | forced_lo;
        key.slot_svm_mask_hi[s] = hi;
      }
      else {
        key.slot_svm_mask_lo[s] = key.svm_mask_lo;
        key.slot_svm_mask_hi[s] = key.svm_mask_hi;
      }
      const int peak_stack = scene->shader_manager->bevel_get_slot_peak_stack(s);
      key.slot_svm_stack[s] = (s == BEVEL_CUDA_SPEC_SLOT_VOLUME) ?
                                  bevel_cuda_spec_bucket_volume_svm_stack(peak_stack) :
                                  bevel_cuda_spec_bucket_svm_stack(peak_stack);
    }

    key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SHADOW] = 4;
    key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SURFACE] = bevel_cuda_spec_bucket_max_closures(
        scene->shader_manager->bevel_get_max_surface_closures());
    key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_LIGHT_BG] = 4;

    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 begin */
    int max_vol_closures = 1;
    bool has_aniso_standalone = false;
    bool has_shader_dispersion = false;
    for (Shader *shader : scene->shaders) {
      if (shader == nullptr || !shader->reference_count()) {
        continue;
      }
      if (shader->has_dispersion) {
        has_shader_dispersion = true;
      }
      if (shader->has_surface && !has_aniso_standalone) {
        if (shader->graph == nullptr) {
          has_aniso_standalone = true;
        }
        else {
          for (ShaderNode *node : shader->graph->nodes) {
            if (node == nullptr) {
              continue;
            }
            const NodeType *ntype = node->type;
            if (ntype == MetallicBsdfNode::get_node_type()) {
              if (!static_cast<MetallicBsdfNode *>(node)->is_isotropic()) {
                has_aniso_standalone = true;
                break;
              }
            }
            else if (ntype == GlossyBsdfNode::get_node_type()) {
              if (!static_cast<GlossyBsdfNode *>(node)->is_isotropic()) {
                has_aniso_standalone = true;
                break;
              }
            }
            else if (ntype == GlassBsdfNode::get_node_type()) {
              if (!static_cast<GlassBsdfNode *>(node)->is_isotropic()) {
                has_aniso_standalone = true;
                break;
              }
            }
          }
        }
      }
      if (shader->has_volume && max_vol_closures < 8) {
        if (shader->graph == nullptr || shader->graph->output() == nullptr) {
          max_vol_closures = 8;
        }
        else {
          ShaderInput *vol_in = shader->graph->output()->input("Volume");
          if (vol_in != nullptr && vol_in->link != nullptr) {
            const int shader_vol_closures = bevel_count_volume_closures(vol_in->link);
            max_vol_closures = std::max(max_vol_closures, std::min(shader_vol_closures, 8));
          }
        }
      }
    }
    key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_VOLUME] =
        bevel_cuda_spec_bucket_volume_closures(max_vol_closures);
    key.slim_closure = bevel_cuda_spec_can_use_slim_closure(
        key.kernel_features, key.principled_lobe_mask, key.closure_mask, has_aniso_standalone);
    key.need_dpdu = bevel_cuda_spec_needs_dpdu(
        key.kernel_features,
        key.slot_svm_mask_lo[BEVEL_CUDA_SPEC_SLOT_SURFACE],
        key.slot_svm_mask_hi[BEVEL_CUDA_SPEC_SLOT_SURFACE]);
    key.need_spectral = bevel_cuda_spec_needs_spectral(
        key.principled_lobe_mask, key.svm_mask_lo, key.svm_mask_hi, has_shader_dispersion);
    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 end */
  }
  else {
    key.closure_mask = ~0ULL;
    key.principled_lobe_mask = ~0U;
    key.slim_closure = false;
    key.need_dpdu = true;
    key.need_spectral = true;
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      key.slot_svm_mask_lo[s] = key.svm_mask_lo;
      key.slot_svm_mask_hi[s] = key.svm_mask_hi;
      key.slot_max_closures[s] = MAX_CLOSURE;
      key.slot_svm_stack[s] = SVM_STACK_SIZE;
    }
  }
  /* BEVEL: Phase 5A + 7B end */

  /* BEVEL: Phase 15 P15-B1 begin */
  bool has_holdout_objects = false;
  for (Object *ob : scene->objects) {
    if (ob != nullptr && ob->get_use_holdout()) {
      has_holdout_objects = true;
      break;
    }
  }
  if (scene->dscene.data.film.pass_stride > 0) {
    key.spec_flags = bevel_cuda_spec_derive_flags(
        scene->dscene.data, has_holdout_objects, key.closure_mask);
  }
  else {
    /* Early prefetch before `film->device_update()` / `integrator->device_update()`: predict the
     * exact same KernelData invariant fields from `scene->film`, `scene->passes`, and
     * `scene->integrator`. Any mismatch is safely discarded by `optimize_for_scene()`. */
    KernelData predicted_data{};
    predicted_data.kernel_features = raw_features;
    predicted_data.film.pass_lightgroup = PASS_UNUSED;
    predicted_data.film.pass_denoising_backward_motion = PASS_UNUSED;
    predicted_data.film.pass_flag = 0;
    predicted_data.film.cryptomatte_passes =
        (scene->film != nullptr) ? int(scene->film->get_cryptomatte_passes()) : 0;
    for (const Pass *pass : scene->passes) {
      if (pass == nullptr || pass->get_type() == PASS_NONE || !pass->is_written() ||
          pass->get_mode() == PassMode::DENOISED)
      {
        continue;
      }
      if (!pass->get_lightgroup().empty()) {
        predicted_data.film.pass_lightgroup = 0;
      }
      const PassType ptype = pass->get_type();
      if (ptype == PASS_DENOISING_BACKWARD_MOTION) {
        predicted_data.film.pass_denoising_backward_motion = 0;
      }
      else if (ptype > PASS_CATEGORY_LIGHT_END && ptype <= PASS_CATEGORY_DATA_END) {
        predicted_data.film.pass_flag |= (1 << (int(ptype) % 32));
      }
    }
    if (scene->integrator != nullptr) {
      const float clamp_direct = scene->integrator->get_sample_clamp_direct();
      const float clamp_indirect = scene->integrator->get_sample_clamp_indirect();
      predicted_data.integrator.sample_clamp_direct = (clamp_direct == 0.0f) ?
                                                          FLT_MAX :
                                                          clamp_direct * 3.0f;
      predicted_data.integrator.sample_clamp_indirect = (clamp_indirect == 0.0f) ?
                                                            FLT_MAX :
                                                            clamp_indirect * 3.0f;
      predicted_data.integrator.ao_bounces =
          (scene->integrator->get_ao_factor() != 0.0f) ? scene->integrator->get_ao_bounces() : 0;
      const float fg = scene->integrator->get_filter_glossy();
      predicted_data.integrator.filter_glossy = (fg == 0.0f) ? FLT_MAX : 1.0f / fg;
      predicted_data.integrator.filter_closures =
          ((raw_features & KERNEL_FEATURE_BAKING) != 0ULL) ? FILTER_CLOSURE_TRANSPARENT : 0;
    }
    key.spec_flags = bevel_cuda_spec_derive_flags(
        predicted_data, has_holdout_objects, key.closure_mask);
  }
  /* BEVEL: Phase 15 P15-B1 end */

  out_driver_version = driver_version;
  out_key = key;
  return true;
}

void CUDADevice::bevel_cancel_spec_prefetch()
{
  bevel_spec_prefetch_.cancel.store(true, std::memory_order_release);
  if (bevel_spec_prefetch_.worker.joinable()) {
    bevel_spec_prefetch_.worker.join();
  }

  bool any_module = false;
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    if (bevel_spec_prefetch_.slots[s].module != nullptr) {
      any_module = true;
      break;
    }
  }

  if (any_module && cuContext != nullptr) {
    const CUDAContextScope scope(this);
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      if (bevel_spec_prefetch_.slots[s].module != nullptr) {
        cuModuleUnload(bevel_spec_prefetch_.slots[s].module);
        bevel_spec_prefetch_.slots[s].module = nullptr;
      }
    }
  }

  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    bevel_spec_prefetch_.slots[s] = BevelSpecPrefetchedSlot{};
  }
  bevel_spec_prefetch_.active = false;
  bevel_spec_prefetch_.key = BevelCudaSpecKey{};
  bevel_spec_prefetch_.cancel.store(false, std::memory_order_release);
}

void CUDADevice::bevel_prefetch_spec_modules(Scene *scene)
{
  bevel_cancel_spec_prefetch();

  if (!bevel_shader_spec_enabled_.load(std::memory_order_acquire) || bevel_cuda_spec_disabled() ||
      bevel_cuda_spec_prefetch_disabled() || use_adaptive_compilation() || cuContext == nullptr ||
      cuModule == nullptr || !bevel_variant_module_ || scene == nullptr || have_error())
  {
    return;
  }

  int driver_version = 0;
  BevelCudaSpecKey predicted_key;
  if (!bevel_build_spec_key(scene, driver_version, predicted_key)) {
    return;
  }

  if (bevel_spec_has_active_key_ && predicted_key == bevel_spec_active_key_) {
    return;
  }

  size_t expected_params_size = bevel_variant_module_ ? sizeof(KernelParamsCUDA) :
                                                        bevel_stock_kernel_params_size();
  {
    const CUDAContextScope scope(this);
    CUdeviceptr primary_params_ptr = 0;
    size_t primary_params_size = 0;
    if (cuModuleGetGlobal(&primary_params_ptr, &primary_params_size, cuModule, "kernel_params") ==
            CUDA_SUCCESS &&
        primary_params_size > 0)
    {
      expected_params_size = primary_params_size;
    }
  }

  const bool cpu_only = bevel_cuda_spec_prefetch_cpu_only();

  bevel_spec_prefetch_.cancel.store(false, std::memory_order_release);
  bevel_spec_prefetch_.key = predicted_key;
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    bevel_spec_prefetch_.slots[s] = BevelSpecPrefetchedSlot{};
  }
  bevel_spec_prefetch_.active = true;

  bevel_spec_prefetch_.worker = std::thread(
      [this, predicted_key, expected_params_size, cpu_only]() {
        struct PrefetchCtxScope {
          bool pushed = false;
          explicit PrefetchCtxScope(CUcontext ctx)
          {
            pushed = (cuCtxPushCurrent(ctx) == CUDA_SUCCESS);
          }
          ~PrefetchCtxScope()
          {
            if (pushed) {
              CUcontext popped = nullptr;
              cuCtxPopCurrent(&popped);
            }
          }
          PrefetchCtxScope(const PrefetchCtxScope &) = delete;
          PrefetchCtxScope &operator=(const PrefetchCtxScope &) = delete;
        };

        for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
          if (bevel_spec_prefetch_.cancel.load(std::memory_order_acquire)) {
            return;
          }

          const BevelCudaSpecSlot slot = static_cast<BevelCudaSpecSlot>(s);
          if (!bevel_cuda_spec_slot_needed(predicted_key, slot)) {
            continue;
          }

          std::vector<char> cubin;
          if (!bevel_cuda_spec_cache_load(predicted_key, slot, cubin) || cubin.empty()) {
            continue;
          }

          BevelSpecPrefetchedSlot &slot_state = bevel_spec_prefetch_.slots[s];
          slot_state.cubin_bytes = cubin.size();
          slot_state.cubin = std::move(cubin);
          slot_state.cubin_loaded = true;

          if (cpu_only || bevel_spec_prefetch_.cancel.load(std::memory_order_acquire)) {
            continue;
          }

          /* Worker thread touches ONLY its own newly loaded CUmodule + metadata; NEVER touches
           * `bevel_spec_modules_[]`, `bevel_specialized_kernels_[]`, `cuModule`, `kernel_params`,
           * `cuMemcpyDtoD`, `cuStreamSynchronize`, `set_error()`, or `Device::stats`. */
          const PrefetchCtxScope ctx_scope(cuContext);
          if (!ctx_scope.pushed) {
            continue;
          }

          BevelLoadedSpecModule loaded;
          if (!bevel_load_spec_module_from_cubin(
                  slot, slot_state.cubin, expected_params_size, "Bevel CUDA spec prefetch", loaded))
          {
            std::vector<char>().swap(slot_state.cubin);
            slot_state.cubin_loaded = false;
            continue;
          }

          slot_state.module = loaded.module;
          slot_state.kernel_params_ptr = loaded.kernel_params_ptr;
          slot_state.kernel_params_size = loaded.kernel_params_size;
          slot_state.num_kernels = loaded.num_kernels;
          for (int i = 0; i < loaded.num_kernels; ++i) {
            slot_state.kernels[i] = loaded.kernels[i];
          }
          slot_state.primary_num_regs = loaded.primary_num_regs;
          slot_state.primary_local_bytes = loaded.primary_local_bytes;
          slot_state.module_loaded = true;
          std::vector<char>().swap(slot_state.cubin);
        }
      });
}
/* BEVEL: BV-SPEC-PREFETCH end */

void CUDADevice::optimize_for_scene(Scene *scene)
{
  if (!bevel_shader_spec_enabled_.load(std::memory_order_acquire) || bevel_cuda_spec_disabled() ||
      use_adaptive_compilation() || cuContext == nullptr || cuModule == nullptr ||
      scene == nullptr || have_error())
  {
    bevel_unload_specialized_modules();
    return;
  }

  const uint64_t raw_features = scene->dscene.data.kernel_features;
  if ((raw_features & KERNEL_FEATURE_OSL_SHADING) != 0 ||
      (raw_features & KERNEL_FEATURE_PATH_TRACING) == 0)
  {
    bevel_unload_specialized_modules();
    return;
  }

  int driver_version = 0;
  BevelCudaSpecKey key;
  if (!bevel_build_spec_key(scene, driver_version, key)) {
    bevel_cancel_spec_prefetch();
    return;
  }

  if (bevel_spec_has_active_key_ && key == bevel_spec_active_key_) {
    bevel_cancel_spec_prefetch();
    bevel_spec_active_kdata_max_closures_ = int(scene->dscene.data.max_closures);
    adopt_pending_specialized_modules();
    return;
  }

  /* BEVEL: BV-SPEC-PREFETCH begin */
  bool prefetch_matched = false;
  bool prefetch_mismatched = false;
  BevelSpecPrefetchedSlot prefetched_slots[BEVEL_CUDA_SPEC_NUM_SLOTS];

  struct LocalPrefetchCleanup {
    CUDADevice *dev = nullptr;
    BevelSpecPrefetchedSlot *slots = nullptr;
    LocalPrefetchCleanup(CUDADevice *d, BevelSpecPrefetchedSlot *s) : dev(d), slots(s) {}
    ~LocalPrefetchCleanup()
    {
      if (dev == nullptr || slots == nullptr || dev->cuContext == nullptr) {
        return;
      }
      bool any_module = false;
      for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
        if (slots[s].module != nullptr) {
          any_module = true;
          break;
        }
      }
      if (!any_module) {
        return;
      }
      const CUDAContextScope scope(dev);
      for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
        if (slots[s].module != nullptr) {
          cuModuleUnload(slots[s].module);
          slots[s].module = nullptr;
        }
      }
    }
    LocalPrefetchCleanup(const LocalPrefetchCleanup &) = delete;
    LocalPrefetchCleanup &operator=(const LocalPrefetchCleanup &) = delete;
  } prefetched_cleanup(this, prefetched_slots);

  if (bevel_spec_prefetch_.active) {
    if (bevel_spec_prefetch_.key == key) {
      if (bevel_spec_prefetch_.worker.joinable()) {
        bevel_spec_prefetch_.worker.join();
      }
      for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
        prefetched_slots[s] = std::move(bevel_spec_prefetch_.slots[s]);
        bevel_spec_prefetch_.slots[s] = BevelSpecPrefetchedSlot{};
      }
      bevel_spec_prefetch_.active = false;
      bevel_spec_prefetch_.key = BevelCudaSpecKey{};
      bevel_spec_prefetch_.cancel.store(false, std::memory_order_release);
      prefetch_matched = true;
    }
    else {
      prefetch_mismatched = true;
      bevel_cancel_spec_prefetch();
    }
  }
  else {
    bevel_cancel_spec_prefetch();
  }
  /* BEVEL: BV-SPEC-PREFETCH end */

  bevel_unload_specialized_modules();
  bevel_spec_active_key_ = key;
  bevel_spec_has_active_key_ = true;
  bevel_spec_active_kdata_max_closures_ = int(scene->dscene.data.max_closures);
  const uint64_t gen = bevel_spec_generation_.fetch_add(1, std::memory_order_acq_rel) + 1;

  /* BEVEL: BV-SPEC-PREFETCH begin */
  bool adopted_slot[BEVEL_CUDA_SPEC_NUM_SLOTS] = {};
  int prefetched_adopted = 0;
  int prefetched_cpu_adopted = 0;
  int sync_cache_adopted = 0;
  int queued_compiles = 0;

  if (prefetch_matched) {
    bool any_gpu_prefetched = false;
    for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
      const BevelCudaSpecSlot slot = static_cast<BevelCudaSpecSlot>(s);
      if (bevel_cuda_spec_slot_needed(key, slot) && prefetched_slots[s].module_loaded &&
          prefetched_slots[s].module != nullptr)
      {
        any_gpu_prefetched = true;
        break;
      }
    }

    if (any_gpu_prefetched) {
      const CUDAContextScope scope(this);
      const size_t expected_size = bevel_variant_module_ ? sizeof(KernelParamsCUDA) :
                                                           bevel_stock_kernel_params_size();
      CUdeviceptr primary_params_ptr = 0;
      size_t primary_params_size = 0;
      const CUresult primary_res = cuModuleGetGlobal(
          &primary_params_ptr, &primary_params_size, cuModule, "kernel_params");
      if (primary_res == CUDA_SUCCESS && primary_params_size == expected_size) {
        bool copy_queued[BEVEL_CUDA_SPEC_NUM_SLOTS] = {};
        bool any_copy_queued = false;
        for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
          const BevelCudaSpecSlot slot = static_cast<BevelCudaSpecSlot>(s);
          BevelSpecPrefetchedSlot &ps = prefetched_slots[s];
          if (!bevel_cuda_spec_slot_needed(key, slot) || !ps.module_loaded ||
              ps.module == nullptr || ps.kernel_params_ptr == 0 ||
              ps.kernel_params_size != expected_size || ps.num_kernels <= 0)
          {
            continue;
          }

          const CUresult copy_res =
              (cuMemcpyDtoDAsync != nullptr) ?
                  cuMemcpyDtoDAsync(
                      ps.kernel_params_ptr, primary_params_ptr, ps.kernel_params_size, nullptr) :
                  cuMemcpyDtoD(ps.kernel_params_ptr, primary_params_ptr, ps.kernel_params_size);
          if (copy_res != CUDA_SUCCESS) {
            LOG_WARNING << "Bevel CUDA specialization: failed to sync prefetched kernel_params "
                           "for slot "
                        << s << " (" << cuewErrorString(copy_res) << ")";
            continue;
          }
          copy_queued[s] = true;
          any_copy_queued = true;
        }

        /* Single stream synchronization covering all adopted prefetched modules. */
        if (any_copy_queued) {
          cuStreamSynchronize(nullptr);
          for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
            if (!copy_queued[s]) {
              continue;
            }
            const BevelCudaSpecSlot slot = static_cast<BevelCudaSpecSlot>(s);
            BevelSpecPrefetchedSlot &ps = prefetched_slots[s];
            DeviceKernel slot_kernels[3] = {};
            const int num_kernels = bevel_spec_slot_kernels(slot, slot_kernels);
            if (num_kernels != ps.num_kernels) {
              continue;
            }

            bevel_spec_modules_[s].module = ps.module;
            bevel_spec_modules_[s].kernel_params_ptr = ps.kernel_params_ptr;
            bevel_spec_modules_[s].kernel_params_size = ps.kernel_params_size;
            ps.module = nullptr; /* Ownership transferred to bevel_spec_modules_[s]. */

            for (int i = 0; i < num_kernels; ++i) {
              const int dk_idx = int(slot_kernels[i]);
              bevel_spec_kernel_storage_[dk_idx] = ps.kernels[i];
              bevel_specialized_kernels_[dk_idx].store(&bevel_spec_kernel_storage_[dk_idx],
                                                       std::memory_order_release);
            }

            adopted_slot[s] = true;
            ++prefetched_adopted;

            bevel_log_adopted_slot(s,
                                   num_kernels,
                                   ps.cubin_bytes,
                                   ps.primary_num_regs,
                                   ps.primary_local_bytes,
                                   ps.kernels[0],
                                   true);
          }
        }
      }
      else {
        LOG_WARNING << "Bevel CUDA specialization: failed to fetch primary kernel_params during "
                       "prefetch adoption ("
                    << cuewErrorString(primary_res) << ")";
      }
    }
  }
  /* BEVEL: BV-SPEC-PREFETCH end */

  const bool allow_async_compile = scene->params.background ||
                                   bevel_cuda_spec_env_flag("BEVEL_CUDA_SPEC_VIEWPORT");
  const std::string source_dir = path_get("source");

  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    if (adopted_slot[s]) {
      continue;
    }
    const BevelCudaSpecSlot slot = static_cast<BevelCudaSpecSlot>(s);
    if (!bevel_cuda_spec_slot_needed(key, slot)) {
      continue;
    }

    /* BEVEL: BV-SPEC-PREFETCH begin */
    if (prefetch_matched && prefetched_slots[s].cubin_loaded &&
        !prefetched_slots[s].cubin.empty())
    {
      if (bevel_adopt_spec_cubin(slot, prefetched_slots[s].cubin)) {
        ++prefetched_cpu_adopted;
      }
      continue;
    }
    /* BEVEL: BV-SPEC-PREFETCH end */

    std::vector<char> cubin;
    if (bevel_cuda_spec_cache_load(key, slot, cubin)) {
      if (bevel_adopt_spec_cubin(slot, cubin)) {
        ++sync_cache_adopted;
      }
      continue;
    }

    if (allow_async_compile) {
      ++queued_compiles;
      std::shared_ptr<BevelSpecLifetime> lifetime = bevel_spec_lifetime_;
      BevelCudaSpecCompiler::instance().enqueue(
          bevel_spec_device_token_,
          gen,
          key,
          slot,
          source_dir,
          [this, lifetime = std::move(lifetime)](BevelCudaSpecCompiledSlot compiled) {
            std::lock_guard<std::mutex> life_lock(lifetime->mutex);
            if (!lifetime->alive) {
              return;
            }
            {
              std::lock_guard<std::mutex> lock(bevel_spec_pending_mutex_);
              bevel_spec_pending_cubins_.push_back(std::move(compiled));
              bevel_spec_has_pending_.store(true, std::memory_order_release);
            }
          },
          driver_version);
    }
  }

  /* BEVEL: BV-SPEC-PREFETCH begin */
  const int total_adopted = prefetched_adopted + prefetched_cpu_adopted + sync_cache_adopted;
  LOG_INFO << "Bevel CUDA-Spec: adopted=" << total_adopted
           << " (prefetched=" << prefetched_adopted
           << ", cpu_prefetched=" << prefetched_cpu_adopted
           << ", cache_sync=" << sync_cache_adopted << ", queued=" << queued_compiles
           << ", prefetch_mismatch=" << (prefetch_mismatched ? 1 : 0) << ")";
  /* BEVEL: BV-SPEC-PREFETCH end */
}
/* BEVEL: Phase 3A end */

void CUDADevice::global_alloc(device_memory &mem)
{
  if (mem.is_resident(this)) {
    generic_alloc(mem);
    generic_copy_to(mem);
  }

  const_copy_to(mem.global_name(), &mem.device_pointer, sizeof(mem.device_pointer));
}

void CUDADevice::global_copy_to(device_memory &mem)
{
  if (!mem.device_pointer) {
    generic_alloc(mem);
    generic_copy_to(mem);
  }
  else if (mem.is_resident(this)) {
    generic_copy_to(mem);
  }

  const_copy_to(mem.global_name(), &mem.device_pointer, sizeof(mem.device_pointer));
}

void CUDADevice::global_free(device_memory &mem)
{
  if (mem.is_resident(this) && mem.device_pointer) {
    generic_free(mem);
  }
  /* BEVEL: BV-B10-3 begin */
  /* A freed Bevel array is bound to 0 (and dropped from the record), so no dangling pointer
   * survives while the variant stays loaded. */
  if (bevel_kernel_array_name(mem.global_name())) {
    device_ptr null_ptr = 0;
    const_copy_to(mem.global_name(), &null_ptr, sizeof(null_ptr));
  }
  /* BEVEL: BV-B10-3 end */
}

static size_t tex_src_pitch(const device_image &mem)
{
  return mem.data_width * datatype_size(mem.data_type) * mem.data_elements;
}

static CUDA_MEMCPY2D tex_2d_copy_param(const device_image &mem, const int pitch_alignment)
{
  /* 2D image using pitch aligned linear memory. */
  const size_t src_pitch = tex_src_pitch(mem);
  const size_t dst_pitch = align_up(src_pitch, pitch_alignment);

  CUDA_MEMCPY2D param;
  memset(&param, 0, sizeof(param));
  param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  param.dstDevice = mem.device_pointer;
  param.dstPitch = dst_pitch;
  param.srcMemoryType = CU_MEMORYTYPE_HOST;
  param.srcHost = mem.host_pointer;
  param.srcPitch = src_pitch;
  param.WidthInBytes = param.srcPitch;
  param.Height = mem.data_height;

  return param;
}

/* BEVEL: BV-SYNC-OVERLAP begin */
bool CUDADevice::bevel_ensure_image_copy_staging()
{
  /* Caller holds `bevel_image_copy_mutex_` and an active `CUDAContextScope`. */
  if (bevel_image_stage_init_failed_ || cuContext == nullptr || have_error()) {
    return false;
  }
#  ifdef WITH_CUDA_DYNLOAD
  if (cuStreamCreate == nullptr || cuStreamSynchronize == nullptr || cuStreamDestroy == nullptr ||
      cuEventCreate == nullptr || cuEventRecord == nullptr || cuEventSynchronize == nullptr ||
      cuEventDestroy == nullptr || cuMemHostAlloc == nullptr || cuMemFreeHost == nullptr ||
      cuMemcpy2DAsync == nullptr)
  {
    bevel_image_stage_init_failed_ = true;
    return false;
  }
#  endif

  if (bevel_image_copy_stream_ == nullptr) {
    if (cuStreamCreate(&bevel_image_copy_stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
      bevel_image_copy_stream_ = nullptr;
      bevel_image_stage_init_failed_ = true;
      return false;
    }
  }

  for (int k = 0; k < 2; ++k) {
    if (bevel_image_stage_event_[k] == nullptr) {
      if (cuEventCreate(&bevel_image_stage_event_[k], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        bevel_image_stage_event_[k] = nullptr;
        bevel_image_stage_init_failed_ = true;
        return false;
      }
    }
  }

  for (int k = 0; k < 2; ++k) {
    if (bevel_image_stage_buf_[k] == nullptr) {
      const CUresult res = cuMemHostAlloc(
          &bevel_image_stage_buf_[k], BEVEL_IMAGE_STAGE_BYTES, CU_MEMHOSTALLOC_WRITECOMBINED);
      if (res != CUDA_SUCCESS || bevel_image_stage_buf_[k] == nullptr) {
        bevel_image_stage_buf_[k] = nullptr;
        /* Free any partially allocated staging buffer cleanly without setting a device error. */
        for (int j = 0; j < k; ++j) {
          if (bevel_image_stage_buf_[j] != nullptr) {
            cuMemFreeHost(bevel_image_stage_buf_[j]);
            bevel_image_stage_buf_[j] = nullptr;
          }
        }
        LOG_DEBUG << "Bevel async image staging alloc failed (" << cuewErrorString(res)
                  << "), falling back to direct cuMemcpy2DUnaligned";
        return false;
      }
    }
  }

  return true;
}

void CUDADevice::bevel_free_image_copy_staging(const bool free_stream)
{
  std::lock_guard<std::mutex> lock(bevel_image_copy_mutex_);
  bevel_image_stage_init_failed_ = false;
  const bool has_bufs = (bevel_image_stage_buf_[0] != nullptr ||
                         bevel_image_stage_buf_[1] != nullptr);
  const bool has_sync = free_stream && (bevel_image_copy_stream_ != nullptr ||
                                        bevel_image_stage_event_[0] != nullptr ||
                                        bevel_image_stage_event_[1] != nullptr);
  if (!has_bufs && !has_sync) {
    return;
  }
  if (cuContext == nullptr) {
    return;
  }

  const CUDAContextScope scope(this);
  if (bevel_image_copy_stream_ != nullptr) {
    cuStreamSynchronize(bevel_image_copy_stream_);
  }

  for (int k = 0; k < 2; ++k) {
    if (bevel_image_stage_buf_[k] != nullptr) {
      cuMemFreeHost(bevel_image_stage_buf_[k]);
      bevel_image_stage_buf_[k] = nullptr;
    }
    if (free_stream && bevel_image_stage_event_[k] != nullptr) {
      cuEventDestroy(bevel_image_stage_event_[k]);
      bevel_image_stage_event_[k] = nullptr;
    }
  }

  if (free_stream && bevel_image_copy_stream_ != nullptr) {
    cuStreamDestroy(bevel_image_copy_stream_);
    bevel_image_copy_stream_ = nullptr;
  }
}

void CUDADevice::bevel_image_copy_2d(device_image &mem)
{
  /* Caller holds an active `CUDAContextScope`. */
  const size_t src_pitch = tex_src_pitch(mem);
  const size_t dst_pitch = align_up(src_pitch, pitch_alignment);
  const size_t height = mem.data_height;
  const size_t total_bytes = src_pitch * height;

  if (integrated_gpu || mem.host_pointer == nullptr || mem.device_pointer == 0 || src_pitch == 0 ||
      height == 0 || total_bytes < BEVEL_IMAGE_STAGE_THRESHOLD ||
      src_pitch > BEVEL_IMAGE_STAGE_BYTES || have_error())
  {
    const CUDA_MEMCPY2D param = tex_2d_copy_param(mem, pitch_alignment);
    cuda_assert(cuMemcpy2DUnaligned(&param));
    return;
  }

  std::unique_lock<std::mutex> lock(bevel_image_copy_mutex_);
  if (!bevel_ensure_image_copy_staging()) {
    lock.unlock();
    const CUDA_MEMCPY2D param = tex_2d_copy_param(mem, pitch_alignment);
    cuda_assert(cuMemcpy2DUnaligned(&param));
    return;
  }

  const size_t rows_per_chunk = std::min(height, BEVEL_IMAGE_STAGE_BYTES / src_pitch);
  const uint8_t *src_base = static_cast<const uint8_t *>(mem.host_pointer);
  bool slot_in_flight[2] = {false, false};
  int slot = 0;
  CUresult status = CUDA_SUCCESS;

  for (size_t y = 0; y < height; y += rows_per_chunk) {
    const size_t chunk_rows = std::min(rows_per_chunk, height - y);
    const size_t chunk_bytes = chunk_rows * src_pitch;

    if (slot_in_flight[slot]) {
      status = cuEventSynchronize(bevel_image_stage_event_[slot]);
      if (status != CUDA_SUCCESS) {
        break;
      }
      slot_in_flight[slot] = false;
    }

    memcpy(bevel_image_stage_buf_[slot], src_base + y * src_pitch, chunk_bytes);

    CUDA_MEMCPY2D param;
    memset(&param, 0, sizeof(param));
    param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    param.dstDevice = mem.device_pointer;
    param.dstPitch = dst_pitch;
    param.dstY = y;
    param.srcMemoryType = CU_MEMORYTYPE_HOST;
    param.srcHost = bevel_image_stage_buf_[slot];
    param.srcPitch = src_pitch;
    param.WidthInBytes = src_pitch;
    param.Height = chunk_rows;

    status = cuMemcpy2DAsync(&param, bevel_image_copy_stream_);
    if (status != CUDA_SUCCESS) {
      break;
    }
    status = cuEventRecord(bevel_image_stage_event_[slot], bevel_image_copy_stream_);
    if (status != CUDA_SUCCESS) {
      break;
    }
    slot_in_flight[slot] = true;
    slot ^= 1;
  }

  const CUresult sync_status = cuStreamSynchronize(bevel_image_copy_stream_);
  if (status == CUDA_SUCCESS) {
    status = sync_status;
  }
  cuda_assert(status);
}
/* BEVEL: BV-SYNC-OVERLAP end */

void CUDADevice::image_alloc(device_image &mem)
{
  CUDAContextScope scope(this);

  CUaddress_mode address_mode = CU_TR_ADDRESS_MODE_WRAP;
  switch (mem.info.extension) {
    case EXTENSION_REPEAT:
      address_mode = CU_TR_ADDRESS_MODE_WRAP;
      break;
    case EXTENSION_EXTEND:
      address_mode = CU_TR_ADDRESS_MODE_CLAMP;
      break;
    case EXTENSION_CLIP:
      address_mode = CU_TR_ADDRESS_MODE_BORDER;
      break;
    case EXTENSION_MIRROR:
      address_mode = CU_TR_ADDRESS_MODE_MIRROR;
      break;
    default:
      assert(0);
      break;
  }

  CUfilter_mode filter_mode;
  if (mem.info.interpolation == INTERPOLATION_CLOSEST) {
    filter_mode = CU_TR_FILTER_MODE_POINT;
  }
  else {
    filter_mode = CU_TR_FILTER_MODE_LINEAR;
  }

  /* Image Texture Storage
   *
   * Cycles expects to read all image data as normalized float values in
   * kernel/device/gpu/image.h. But storing all data as floats would be very inefficient due to the
   * huge size of float images. So in the code below, we define different texture types including
   * integer types, with the aim of using CUDA's default promotion behavior of integer data to
   * floating point data in the range [0, 1], as noted in the CUDA documentation on
   * cuTexObjectCreate API Call.
   *
   * Note that 32-bit integers are not supported by this promotion behavior and cannot be used
   * with Cycles's current implementation in kernel/device/gpu/image.h.
   */
  CUarray_format_enum format;
  switch (mem.data_type) {
    case TYPE_UCHAR:
      format = CU_AD_FORMAT_UNSIGNED_INT8;
      break;
    case TYPE_UINT16:
      format = CU_AD_FORMAT_UNSIGNED_INT16;
      break;
    case TYPE_FLOAT:
      format = CU_AD_FORMAT_FLOAT;
      break;
    case TYPE_HALF:
      format = CU_AD_FORMAT_HALF;
      break;
    default:
      assert(0);
      return;
  }

  Mem *cmem = nullptr;

  if (!mem.is_resident(this)) {
    thread_scoped_lock lock(device_mem_map_mutex);
    cmem = &device_mem_map[&mem];
    cmem->texobject = 0;
  }
  else if (mem.data_height > 0) {
    /* 2D image, using pitch aligned linear memory. */
    const size_t dst_pitch = align_up(tex_src_pitch(mem), pitch_alignment);
    const size_t dst_size = dst_pitch * mem.data_height;

    cmem = generic_alloc(mem, dst_size - mem.memory_size());
    if (!cmem) {
      return;
    }

    if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
      /* BEVEL: BV-SYNC-OVERLAP: double-buffered pinned async HtoD for >=256 KiB 2D images. */
      bevel_image_copy_2d(mem);
    }
  }
  else {
    /* 1D image, using linear memory. */
    cmem = generic_alloc(mem);
    if (!cmem) {
      return;
    }

    if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
      cuda_assert(cuMemcpyHtoD(mem.device_pointer, mem.host_pointer, mem.memory_size()));
    }
  }

  /* Set Mapping and tag that we need to (re-)upload to device */
  KernelImageInfo tex_info = mem.info;

  if (!is_nanovdb_type(mem.info.data_type)) {
    CUDA_RESOURCE_DESC resDesc;
    memset(&resDesc, 0, sizeof(resDesc));

    if (mem.data_height > 0) {
      const size_t dst_pitch = align_up(tex_src_pitch(mem), pitch_alignment);

      resDesc.resType = CU_RESOURCE_TYPE_PITCH2D;
      resDesc.res.pitch2D.devPtr = mem.device_pointer;
      resDesc.res.pitch2D.format = format;
      resDesc.res.pitch2D.numChannels = mem.data_elements;
      resDesc.res.pitch2D.height = mem.data_height;
      resDesc.res.pitch2D.width = mem.data_width;
      resDesc.res.pitch2D.pitchInBytes = dst_pitch;
    }
    else {
      resDesc.resType = CU_RESOURCE_TYPE_LINEAR;
      resDesc.res.linear.devPtr = mem.device_pointer;
      resDesc.res.linear.format = format;
      resDesc.res.linear.numChannels = mem.data_elements;
      resDesc.res.linear.sizeInBytes = mem.device_size;
    }

    CUDA_TEXTURE_DESC texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = address_mode;
    texDesc.addressMode[1] = address_mode;
    texDesc.addressMode[2] = address_mode;
    texDesc.filterMode = filter_mode;
    /* CUDA's flag CU_TRSF_READ_AS_INTEGER is intentionally not used and it is
     * significant, see above an explanation about how Blender treat images. */
    texDesc.flags = CU_TRSF_NORMALIZED_COORDINATES;

    thread_scoped_lock lock(device_mem_map_mutex);
    cmem = &device_mem_map[&mem];

    cuda_assert(cuTexObjectCreate(&cmem->texobject, &resDesc, &texDesc, nullptr));

    tex_info.data = (uint64_t)cmem->texobject;
  }
  else {
    tex_info.data = (uint64_t)mem.device_pointer;
  }

  /* Update image info. */
  image_info_update(mem.image_info_id, tex_info);
}

void CUDADevice::image_copy_to(device_image &mem)
{
  if (!mem.device_pointer) {
    /* Not yet allocated on device. */
    image_alloc(mem);
  }
  else if (!mem.is_resident(this)) {
    /* Peering with another device, may still need to create image info and object. */
    bool image_allocated = false;
    {
      thread_scoped_lock lock(image_info_mutex);
      image_allocated = mem.image_info_id < image_info.size() &&
                        image_info[mem.image_info_id].data != 0;
    }
    if (!image_allocated) {
      image_alloc(mem);
    }
  }
  else if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
    /* Resident and fully allocated, only copy. */
    if (mem.data_height > 0) {
      CUDAContextScope scope(this);
      /* BEVEL: BV-SYNC-OVERLAP: double-buffered pinned async HtoD for >=256 KiB 2D images. */
      bevel_image_copy_2d(mem);
    }
    else {
      generic_copy_to(mem);
    }
  }
}

/* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload begin */
bool CUDADevice::bevel_image_copy_to_subrect(device_image &mem,
                                             const size_t x_offset,
                                             const size_t y_offset,
                                             const size_t width,
                                             const size_t height)
{
  if (width == 0 || height == 0) {
    return true;
  }

  if (have_error() || !mem.device_pointer || !mem.host_pointer || mem.data_height == 0 ||
      !mem.is_resident(this))
  {
    return false;
  }

  if (x_offset >= mem.data_width || y_offset >= mem.data_height ||
      width > mem.data_width - x_offset || height > mem.data_height - y_offset)
  {
    return false;
  }

  if (mem.is_shared(this) && mem.host_pointer == mem.shared_pointer) {
    /* Host-mapped pinned/unified memory is already directly visible to the device. */
    return true;
  }

  const size_t pixel_bytes = datatype_size(mem.data_type) * mem.data_elements;
  if (pixel_bytes == 0) {
    return false;
  }

  const size_t src_pitch = tex_src_pitch(mem);
  const size_t dst_pitch = align_up(src_pitch, pitch_alignment);

  CUDA_MEMCPY2D param;
  memset(&param, 0, sizeof(param));
  param.srcMemoryType = CU_MEMORYTYPE_HOST;
  param.srcHost = mem.host_pointer;
  param.srcPitch = src_pitch;
  param.srcXInBytes = x_offset * pixel_bytes;
  param.srcY = y_offset;
  param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  param.dstDevice = mem.device_pointer;
  param.dstPitch = dst_pitch;
  param.dstXInBytes = x_offset * pixel_bytes;
  param.dstY = y_offset;
  param.WidthInBytes = width * pixel_bytes;
  param.Height = height;

  CUDAContextScope scope(this);
  cuda_assert(cuMemcpy2DUnaligned(&param));
  return !have_error();
}
/* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload end */

void CUDADevice::image_free(device_image &mem)
{
  CUDAContextScope scope(this);
  thread_scoped_lock lock(device_mem_map_mutex);

  /* Check if the memory was allocated for this device. */
  auto it = device_mem_map.find(&mem);
  if (it == device_mem_map.end()) {
    return;
  }

  const Mem &cmem = it->second;

  /* Always clear image info and image object, regardless of residency. */
  {
    thread_scoped_lock lock(image_info_mutex);
    image_info[mem.image_info_id] = KernelImageInfo();
  }

  if (cmem.texobject) {
    /* Free bindless texture. */
    cuTexObjectDestroy(cmem.texobject);
  }

  if (!mem.is_resident(this)) {
    /* Do not free memory here, since it was allocated on a different device. */
    device_mem_map.erase(device_mem_map.find(&mem));
  }
  else if (cmem.array) {
    /* Free array. */
    cuArrayDestroy(reinterpret_cast<CUarray>(cmem.array));
    stats.mem_free(mem.device_size);
    mem.device_pointer = 0;
    mem.device_size = 0;

    device_mem_map.erase(device_mem_map.find(&mem));
  }
  else {
    lock.unlock();
    generic_free(mem);
  }
}

/* BEVEL: BV-B9-1 begin */
/* A texture object over `dev_ptr` with `img`'s format, addressing and filter, as `image_alloc`
 * makes it. False for a format `image_alloc` does not support (never promoted then). */
static bool bevel_cuda_create_tex_object(const device_image &img,
                                         const CUdeviceptr dev_ptr,
                                         const size_t alloc_size,
                                         const int pitch_alignment,
                                         CUtexObject &out_texobject)
{
  out_texobject = 0;

  CUaddress_mode address_mode = CU_TR_ADDRESS_MODE_WRAP;
  switch (img.info.extension) {
    case EXTENSION_REPEAT:
      address_mode = CU_TR_ADDRESS_MODE_WRAP;
      break;
    case EXTENSION_EXTEND:
      address_mode = CU_TR_ADDRESS_MODE_CLAMP;
      break;
    case EXTENSION_CLIP:
      address_mode = CU_TR_ADDRESS_MODE_BORDER;
      break;
    case EXTENSION_MIRROR:
      address_mode = CU_TR_ADDRESS_MODE_MIRROR;
      break;
    default:
      return false;
  }

  const CUfilter_mode filter_mode = (img.info.interpolation == INTERPOLATION_CLOSEST) ?
                                        CU_TR_FILTER_MODE_POINT :
                                        CU_TR_FILTER_MODE_LINEAR;

  CUarray_format_enum format;
  switch (img.data_type) {
    case TYPE_UCHAR:
      format = CU_AD_FORMAT_UNSIGNED_INT8;
      break;
    case TYPE_UINT16:
      format = CU_AD_FORMAT_UNSIGNED_INT16;
      break;
    case TYPE_FLOAT:
      format = CU_AD_FORMAT_FLOAT;
      break;
    case TYPE_HALF:
      format = CU_AD_FORMAT_HALF;
      break;
    default:
      return false;
  }

  CUDA_RESOURCE_DESC res_desc;
  memset(&res_desc, 0, sizeof(res_desc));
  if (img.data_height > 0) {
    res_desc.resType = CU_RESOURCE_TYPE_PITCH2D;
    res_desc.res.pitch2D.devPtr = dev_ptr;
    res_desc.res.pitch2D.format = format;
    res_desc.res.pitch2D.numChannels = img.data_elements;
    res_desc.res.pitch2D.height = img.data_height;
    res_desc.res.pitch2D.width = img.data_width;
    res_desc.res.pitch2D.pitchInBytes = align_up(tex_src_pitch(img), pitch_alignment);
  }
  else {
    res_desc.resType = CU_RESOURCE_TYPE_LINEAR;
    res_desc.res.linear.devPtr = dev_ptr;
    res_desc.res.linear.format = format;
    res_desc.res.linear.numChannels = img.data_elements;
    res_desc.res.linear.sizeInBytes = alloc_size;
  }

  CUDA_TEXTURE_DESC tex_desc;
  memset(&tex_desc, 0, sizeof(tex_desc));
  tex_desc.addressMode[0] = address_mode;
  tex_desc.addressMode[1] = address_mode;
  tex_desc.addressMode[2] = address_mode;
  tex_desc.filterMode = filter_mode;
  tex_desc.flags = CU_TRSF_NORMALIZED_COORDINATES;

  return cuTexObjectCreate(&out_texobject, &res_desc, &tex_desc, nullptr) == CUDA_SUCCESS;
}

size_t CUDADevice::bevel_reclaim_host_memory(const BevelVramReclaimBudget &budget)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Release reusable 16 MiB pinned staging buffers under memory pressure (lazily re-allocated on
   * the next large image upload if host memory allows). */
  bevel_free_image_copy_staging(false);
  /* BEVEL: BV-SYNC-OVERLAP end */

  /* Discrete GPUs only; nothing to do without spilled memory or without an allowance. */
  if (integrated_gpu || !can_map_host || !cuContext || !cuModule || have_error() ||
      !bevel_vram_reclaim_worth_trying(map_host_used, budget.allowance))
  {
    return 0;
  }

  const CUDAContextScope scope(this);

  /* Free device memory now, clamped to the device-wide figure (WDDM hides other processes from
   * `cuMemGetInfo`; `DeviceQueue::bevel_get_memory_info` does the same). */
  auto free_now = [this]() {
    size_t total = 0;
    size_t free = 0;
    get_device_memory_info(total, free);
    size_t device_wide = 0;
    const bool have_device_wide = bevel_device_wide_free_memory(device_wide);
    return bevel_device_free_bytes(free, have_device_wide, device_wide);
  };

  vector<device_memory *> snapshot;
  vector<BevelVramReclaimCandidate> candidates;
  {
    const thread_scoped_lock lock(device_mem_map_mutex);
    for (MemMap::value_type &pair : device_mem_map) {
      device_memory &mem = *pair.first;
      if (mem.shared_pointer == nullptr || mem.device_pointer == 0) {
        continue;
      }
      if (mem.type != MEM_GLOBAL && mem.type != MEM_IMAGE_TEXTURE) {
        continue;
      }
      const bool owned = (mem.device == this);
      if (!owned || !mem.is_shared(this)) {
        continue;
      }
      BevelVramReclaimCandidate candidate;
      candidate.id = snapshot.size();
      candidate.type = mem.type;
      candidate.device_size = mem.device_size;
      candidate.memory_size = mem.memory_size();
      candidate.is_shared = true;
      candidate.is_owned_by_device = owned;
      candidate.has_host_pointer = (mem.host_pointer != nullptr);
      candidate.host_equals_shared = (mem.host_pointer != nullptr &&
                                      mem.host_pointer == mem.shared_pointer);
      candidate.shared_counter = mem.shared_counter;
      candidate.is_array = (pair.second.array != 0);
      candidate.is_image_info = (&mem == &image_info);
      snapshot.push_back(&mem);
      candidates.push_back(candidate);
    }
  }

  const vector<BevelVramReclaimDecision> plan = bevel_vram_plan_reclaim(candidates, budget);
  if (plan.empty()) {
    return 0;
  }

  const size_t map_host_before = map_host_used;
  size_t remaining = budget.allowance;
  size_t total_reclaimed = 0;
  int moved = 0;
  int skipped = 0;
  bool any_image_moved = false;

  for (const BevelVramReclaimDecision &decision : plan) {
    device_memory *mem = snapshot[decision.id];

    /* Re-verify live eligibility under the lock before allocating device memory. */
    MemoryType mem_type = MEM_GLOBAL;
    size_t logical_size = 0;
    size_t old_device_size = 0;
    BevelVramReclaimLayout layout;
    bool needs_copy_out = false;
    void *expected_shared_ptr = nullptr;
    void *expected_host_ptr = nullptr;
    {
      const thread_scoped_lock lock(device_mem_map_mutex);
      auto it = device_mem_map.find(mem);
      if (it == device_mem_map.end() || it->second.array != 0) {
        skipped++;
        continue;
      }
      if (mem->device != this || !mem->is_shared(this) || mem->shared_counter != 1 ||
          mem->host_pointer == nullptr || mem->shared_pointer == nullptr)
      {
        skipped++;
        continue;
      }
      if (mem->type == MEM_GLOBAL && mem->global_name() == nullptr) {
        skipped++;
        continue;
      }
      mem_type = mem->type;
      logical_size = mem->memory_size();
      old_device_size = mem->device_size;
      expected_shared_ptr = mem->shared_pointer;
      expected_host_ptr = mem->host_pointer;
      bool is_nanovdb = false;
      size_t src_pitch = 0;
      if (mem_type == MEM_IMAGE_TEXTURE) {
        const device_image &img = static_cast<const device_image &>(*mem);
        is_nanovdb = is_nanovdb_type(img.info.data_type);
        src_pitch = tex_src_pitch(img);
      }
      layout = bevel_vram_reclaim_layout(
          mem_type, is_nanovdb, mem->data_height, logical_size, src_pitch, pitch_alignment);
      needs_copy_out = (expected_host_ptr == expected_shared_ptr);
      if (logical_size == 0 || layout.alloc_size == 0 ||
          (needs_copy_out && layout.alloc_size != logical_size))
      {
        skipped++;
        continue;
      }
    }

    /* Live re-check: another process may have taken device memory since the plan. */
    if (!bevel_vram_reclaim_fits_live(free_now(), budget.free_floor, layout.alloc_size, remaining))
    {
      skipped++;
      continue;
    }

    /* 1. New device memory, transactionally (no error state on failure). */
    void *new_dev_ptr = nullptr;
    if (!alloc_device(new_dev_ptr, layout.alloc_size) || new_dev_ptr == nullptr) {
      skipped++;
      continue;
    }

    /* 2. Keep the CPU copy when host_pointer == shared_pointer. */
    void *new_host_ptr = nullptr;
    void *src_host_ptr = expected_host_ptr;
    if (needs_copy_out) {
      new_host_ptr = host_alloc(mem_type, logical_size);
      if (new_host_ptr == nullptr) {
        free_device(new_dev_ptr);
        skipped++;
        continue;
      }
      memcpy(new_host_ptr, expected_shared_ptr, logical_size);
      src_host_ptr = new_host_ptr;
    }

    /* 3. Host data to the new device memory. */
    CUresult copy_res = CUDA_SUCCESS;
    if (layout.pitched) {
      const device_image &img = static_cast<const device_image &>(*mem);
      const size_t src_pitch = tex_src_pitch(img);
      CUDA_MEMCPY2D copy_param;
      memset(&copy_param, 0, sizeof(copy_param));
      copy_param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      copy_param.dstDevice = (CUdeviceptr)new_dev_ptr;
      copy_param.dstPitch = align_up(src_pitch, pitch_alignment);
      copy_param.srcMemoryType = CU_MEMORYTYPE_HOST;
      copy_param.srcHost = src_host_ptr;
      copy_param.srcPitch = src_pitch;
      copy_param.WidthInBytes = src_pitch;
      copy_param.Height = img.data_height;
      copy_res = cuMemcpy2DUnaligned(&copy_param);
    }
    else {
      copy_res = cuMemcpyHtoD((CUdeviceptr)new_dev_ptr, src_host_ptr, logical_size);
    }
    if (copy_res != CUDA_SUCCESS) {
      if (new_host_ptr != nullptr) {
        host_free(mem_type, new_host_ptr, logical_size);
      }
      free_device(new_dev_ptr);
      skipped++;
      continue;
    }

    /* 4. The new texture object (not for NanoVDB) before touching the old state. */
    CUtexObject new_texobject = 0;
    if (layout.tex_object) {
      const device_image &img = static_cast<const device_image &>(*mem);
      if (!bevel_cuda_create_tex_object(
              img, (CUdeviceptr)new_dev_ptr, layout.alloc_size, pitch_alignment, new_texobject))
      {
        if (new_host_ptr != nullptr) {
          host_free(mem_type, new_host_ptr, logical_size);
        }
        free_device(new_dev_ptr);
        skipped++;
        continue;
      }
    }

    /* No transfer may still read the old mapped memory when it is freed. */
    if (cuCtxSynchronize() != CUDA_SUCCESS) {
      if (new_texobject != 0) {
        cuTexObjectDestroy(new_texobject);
      }
      if (new_host_ptr != nullptr) {
        host_free(mem_type, new_host_ptr, logical_size);
      }
      free_device(new_dev_ptr);
      skipped++;
      continue;
    }

    /* 5. Swap the pointers under the lock, then release the old mapped host memory. */
    CUtexObject old_texobject = 0;
    void *old_shared_ptr = nullptr;
    bool free_shared = false;
    {
      const thread_scoped_lock lock(device_mem_map_mutex);
      auto it = device_mem_map.find(mem);
      if (it == device_mem_map.end() || it->second.array != 0 || mem->device != this ||
          !mem->is_shared(this) || mem->shared_counter != 1 ||
          mem->shared_pointer != expected_shared_ptr || mem->device_size != old_device_size ||
          mem->memory_size() != logical_size || mem->host_pointer != expected_host_ptr)
      {
        if (new_texobject != 0) {
          cuTexObjectDestroy(new_texobject);
        }
        if (new_host_ptr != nullptr) {
          host_free(mem_type, new_host_ptr, logical_size);
        }
        free_device(new_dev_ptr);
        skipped++;
        continue;
      }
      if (mem_type == MEM_IMAGE_TEXTURE) {
        old_texobject = it->second.texobject;
        it->second.texobject = new_texobject;
      }
      old_shared_ptr = mem->shared_pointer;
      mem->device_pointer = (device_ptr)new_dev_ptr;
      mem->device_size = layout.alloc_size;
      if (new_host_ptr != nullptr) {
        mem->host_pointer = new_host_ptr;
      }
      if (--mem->shared_counter == 0) {
        mem->shared_pointer = nullptr;
        free_shared = true;
      }
      map_host_used = (map_host_used >= old_device_size) ? (map_host_used - old_device_size) : 0;
    }

    if (old_texobject != 0) {
      cuda_assert(cuTexObjectDestroy(old_texobject));
    }
    if (free_shared && old_shared_ptr != nullptr) {
      shared_free(old_shared_ptr, old_device_size);
    }
    if (layout.alloc_size != old_device_size) {
      stats.mem_free(old_device_size);
      stats.mem_alloc(layout.alloc_size);
    }

    /* 6. Kernel-visible pointers: the global's constant, or the image info entry. */
    if (mem_type == MEM_GLOBAL) {
      const_copy_to(mem->global_name(), &mem->device_pointer, sizeof(mem->device_pointer));
    }
    else {
      const device_image &img = static_cast<const device_image &>(*mem);
      KernelImageInfo tex_info = img.info;
      tex_info.data = layout.tex_object ? (uint64_t)new_texobject : (uint64_t)mem->device_pointer;
      image_info_update(img.image_info_id, tex_info);
      any_image_moved = true;
    }

    remaining -= std::min(remaining, layout.alloc_size);
    total_reclaimed += old_device_size;
    moved++;
  }

  if (any_image_moved) {
    /* Also done right before the next kernel enqueue (`need_image_info`); here no kernel runs. */
    load_image_info(nullptr);
  }

  LOG_INFO << "Bevel VRAM reclaim: promoted " << (total_reclaimed >> 20) << " MiB in " << moved
           << " allocations back to VRAM (host-mapped " << (map_host_before >> 20) << " -> "
           << (map_host_used >> 20) << " MiB, planned " << plan.size() << ", skipped " << skipped
           << ", allowance " << (budget.allowance >> 20) << " MiB, floor "
           << (budget.free_floor >> 20) << " MiB)";
  return total_reclaimed;
}
/* BEVEL: BV-B9-1 end */

unique_ptr<DeviceQueue> CUDADevice::gpu_queue_create()
{
  return make_unique<CUDADeviceQueue>(this);
}

bool CUDADevice::should_use_graphics_interop(const GraphicsInteropDevice &interop_device,
                                             const bool log)
{
  if (headless) {
    /* Avoid any call which might involve interaction with a graphics backend when we know that
     * we don't have active graphics context. This avoid crash on certain platforms when calling
     * cuGLGetDevices(). */
    return false;
  }

  CUDAContextScope scope(this);

  switch (interop_device.type) {
    case GraphicsInteropDevice::OPENGL: {
      /* Check whether this device is part of OpenGL context.
       *
       * Using CUDA device for graphics interoperability which is not part of the OpenGL context is
       * possible, but from the empiric measurements it can be considerably slower than using naive
       * pixels copy. */
      int num_all_devices = 0;
      cuda_assert(cuDeviceGetCount(&num_all_devices));

      if (num_all_devices == 0) {
        return false;
      }

      vector<CUdevice> gl_devices(num_all_devices);
      uint num_gl_devices = 0;
      cuGLGetDevices(&num_gl_devices, gl_devices.data(), num_all_devices, CU_GL_DEVICE_LIST_ALL);

      bool found = false;
      for (uint i = 0; i < num_gl_devices; ++i) {
        if (gl_devices[i] == cuDevice) {
          found = true;
          break;
        }
      }

      if (log) {
        if (found) {
          LOG_INFO << "Graphics interop: found matching OpenGL device for CUDA";
        }
        else {
          LOG_INFO << "Graphics interop: no matching OpenGL device for CUDA";
        }
      }

      return found;
    }
    case ccl::GraphicsInteropDevice::VULKAN: {
      /* Only do interop with matching device UUID. */
      CUuuid uuid = {};
      cuDeviceGetUuid(&uuid, cuDevice);
      const bool found = (sizeof(uuid.bytes) == interop_device.uuid.size() &&
                          memcmp(uuid.bytes, interop_device.uuid.data(), sizeof(uuid.bytes)) == 0);

      if (log) {
        if (found) {
          LOG_INFO << "Graphics interop: found matching Vulkan device for CUDA";
        }
        else {
          LOG_INFO << "Graphics interop: no matching Vulkan device for CUDA";
        }

        LOG_INFO << "Graphics Interop: CUDA UUID "
                 << string_hex(reinterpret_cast<uint8_t *>(uuid.bytes), sizeof(uuid.bytes))
                 << ", Vulkan UUID "
                 << string_hex(interop_device.uuid.data(), interop_device.uuid.size());
      }

      return found;
    }
    case GraphicsInteropDevice::METAL:
    case GraphicsInteropDevice::NONE: {
      return false;
    }
  }

  return false;
}

int CUDADevice::get_num_multiprocessors()
{
  return get_device_default_attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0);
}

int CUDADevice::get_max_num_threads_per_multiprocessor()
{
  return get_device_default_attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 0);
}

bool CUDADevice::get_device_attribute(CUdevice_attribute attribute, int *value)
{
  CUDAContextScope scope(this);

  return cuDeviceGetAttribute(value, attribute, cuDevice) == CUDA_SUCCESS;
}

int CUDADevice::get_device_default_attribute(CUdevice_attribute attribute, const int default_value)
{
  int value = 0;
  if (!get_device_attribute(attribute, &value)) {
    return default_value;
  }
  return value;
}

CCL_NAMESPACE_END

#endif
