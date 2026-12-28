/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B1-4 begin */
/* Windows only: the clamp exists for WDDM, where `cuMemGetInfo` does not see other processes.
 * Linux and TCC report device-wide memory through `cuMemGetInfo` already, so other platforms
 * build nothing here and never load NVML (`CUDADevice::bevel_device_wide_free_memory`). */
#if defined(WITH_CUDA) && defined(_WIN32)

#  include "device/cuda/bevel_nvml.h"

#  include <map>
#  include <mutex>
#  include <string>

#  include "util/windows.h"

#  include <knownfolders.h>
#  include <shlobj.h>

#  include "util/log.h"

CCL_NAMESPACE_BEGIN

namespace {

/* The few NVML entry points used, declared here (C ABI, documented in NVIDIA's NVML API
 * reference). `nvmlReturn_t` is an int enum, 0 = NVML_SUCCESS. */
struct BevelNvmlMemory {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};
using bevel_nvml_device = void *;
using bevel_nvml_init_fn = int (*)();
using bevel_nvml_handle_by_pci_fn = int (*)(const char *, bevel_nvml_device *);
using bevel_nvml_memory_info_fn = int (*)(bevel_nvml_device, BevelNvmlMemory *);

struct BevelNvml {
  bool ok = false;
  bevel_nvml_handle_by_pci_fn handle_by_pci = nullptr;
  bevel_nvml_memory_info_fn memory_info = nullptr;
  std::mutex mutex;
  std::map<std::string, bevel_nvml_device> devices;
};

void *bevel_nvml_symbol(HMODULE lib, const char *name)
{
  return reinterpret_cast<void *>(GetProcAddress(lib, name));
}

/* NVML from the driver, never through the default DLL search order (application directory,
 * current directory, PATH): an `nvml.dll` planted next to a `.blend` must not be loaded.
 * - System32, where DCH drivers (every current driver) install it: the search is limited to
 *   System32 (LOAD_LIBRARY_SEARCH_SYSTEM32).
 * - Older "Standard" drivers install it in `%ProgramFiles%\NVIDIA Corporation\NVSMI`: loaded by
 *   absolute path only, the folder resolved through the known-folder API. */
HMODULE bevel_nvml_load()
{
  /* bevel-security-ok: System32 only (LOAD_LIBRARY_SEARCH_SYSTEM32), no search-order lookup;
   * NVIDIA driver NVML for a read-only memory query, not linked (absent without the driver). */
  HMODULE lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (lib) {
    return lib;
  }
  PWSTR program_files = nullptr;
  if (SHGetKnownFolderPath(FOLDERID_ProgramFiles, KF_FLAG_DEFAULT, nullptr, &program_files) ==
          S_OK &&
      program_files)
  {
    const std::wstring path = std::wstring(program_files) +
                              L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
    /* bevel-security-ok: absolute path under the Program Files known folder (writable by
     * administrators only), never a bare name. Its imports resolve only from that folder and
     * System32 (no application directory, current directory or PATH). BEVEL: BV-B9-1 (N1). */
    lib = LoadLibraryExW(
        path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  }
  CoTaskMemFree(program_files);
  return lib;
}

BevelNvml &bevel_nvml()
{
  static BevelNvml nvml;
  static std::once_flag once;
  std::call_once(once, [] {
    HMODULE lib = bevel_nvml_load();
    if (!lib) {
      LOG_INFO << "Bevel: NVML not found, device-wide free VRAM unavailable";
      return;
    }
    auto init = reinterpret_cast<bevel_nvml_init_fn>(bevel_nvml_symbol(lib, "nvmlInit_v2"));
    nvml.handle_by_pci = reinterpret_cast<bevel_nvml_handle_by_pci_fn>(
        bevel_nvml_symbol(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    nvml.memory_info = reinterpret_cast<bevel_nvml_memory_info_fn>(
        bevel_nvml_symbol(lib, "nvmlDeviceGetMemoryInfo"));
    if (!init || !nvml.handle_by_pci || !nvml.memory_info || init() != 0) {
      LOG_INFO << "Bevel: NVML could not be initialized, device-wide free VRAM unavailable";
      return;
    }
    /* The library stays loaded for the process lifetime. */
    nvml.ok = true;
  });
  return nvml;
}

}  // namespace

bool bevel_nvml_free_memory(const char *pci_bus_id, size_t &free_bytes)
{
  BevelNvml &nvml = bevel_nvml();
  if (!nvml.ok || pci_bus_id == nullptr || pci_bus_id[0] == '\0') {
    return false;
  }
  bevel_nvml_device device = nullptr;
  {
    const std::lock_guard<std::mutex> lock(nvml.mutex);
    auto it = nvml.devices.find(pci_bus_id);
    if (it == nvml.devices.end()) {
      if (nvml.handle_by_pci(pci_bus_id, &device) != 0) {
        device = nullptr;
      }
      it = nvml.devices.emplace(pci_bus_id, device).first;
    }
    device = it->second;
  }
  if (!device) {
    return false;
  }
  BevelNvmlMemory memory = {0, 0, 0};
  if (nvml.memory_info(device, &memory) != 0) {
    return false;
  }
  free_bytes = size_t(memory.free);
  return true;
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA && _WIN32 */
/* BEVEL: BV-B1-4 end */
