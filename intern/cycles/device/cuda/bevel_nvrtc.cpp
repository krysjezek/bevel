/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3A begin */
/* Dynamic NVRTC loader and SASS CUBIN compiler with virtual in-memory STL shims. */

#include "device/cuda/bevel_cuda_spec.h"
#include "device/cuda/bevel_nvrtc.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#  include "util/windows.h"

#  include <knownfolders.h>
#  include <shlobj.h>
#elif defined(__linux__)
#  include <climits>
#  include <dirent.h>
#  include <dlfcn.h>
#  include <sys/stat.h>
#endif

#include "kernel/features.h"
#include "util/log.h"
#include "util/path.h"
#include "util/string.h"

CCL_NAMESPACE_BEGIN

namespace {

struct VirtualHeader {
  const char *name;
  const char *body;
};

/* Virtual in-memory C++ standard library shims for NVRTC so compilation requires zero host
 * MSVC / libc++ / glibc SDK headers. Verified against CUDA 13.x NVRTC with Cycles shading TUs. */
constexpr VirtualHeader kVirtualHeaders[] = {
    {
        "cstdlib",
        "#pragma once\n"
        "typedef decltype(sizeof(0)) size_t;\n"
        "typedef decltype((const char *)0 - (const char *)0) ptrdiff_t;\n",
    },
    {
        "cstdint",
        "#pragma once\n"
        "typedef signed char int8_t;\n"
        "typedef short int16_t;\n"
        "typedef int int32_t;\n"
        "typedef long long int64_t;\n"
        "typedef unsigned char uint8_t;\n"
        "typedef unsigned short uint16_t;\n"
        "typedef unsigned int uint32_t;\n"
        "typedef unsigned long long uint64_t;\n"
        "typedef long long intptr_t;\n"
        "typedef unsigned long long uintptr_t;\n"
        "#define INT8_MIN (-128)\n"
        "#define INT8_MAX 127\n"
        "#define UINT8_MAX 255U\n"
        "#define INT16_MIN (-32768)\n"
        "#define INT16_MAX 32767\n"
        "#define UINT16_MAX 65535U\n"
        "#define INT32_MIN (-2147483647 - 1)\n"
        "#define INT32_MAX 2147483647\n"
        "#define UINT32_MAX 0xffffffffU\n"
        "#define INT64_MIN (-9223372036854775807LL - 1)\n"
        "#define INT64_MAX 9223372036854775807LL\n"
        "#define UINT64_MAX 0xffffffffffffffffULL\n",
    },
    {
        "stdint.h",
        "#pragma once\n"
        "#include <cstdint>\n",
    },
    {
        "cfloat",
        "#pragma once\n"
        "#ifndef FLT_MIN\n"
        "#  define FLT_MIN 1.175494350822287507969e-38f\n"
        "#endif\n"
        "#ifndef FLT_MAX\n"
        "#  define FLT_MAX 340282346638528859811704183484516925440.0f\n"
        "#endif\n"
        "#ifndef FLT_EPSILON\n"
        "#  define FLT_EPSILON 1.192092896e-07F\n"
        "#endif\n"
        "#ifndef DBL_MIN\n"
        "#  define DBL_MIN 2.2250738585072014e-308\n"
        "#endif\n"
        "#ifndef DBL_MAX\n"
        "#  define DBL_MAX 1.7976931348623158e+308\n"
        "#endif\n",
    },
    {
        "float.h",
        "#pragma once\n"
        "#include <cfloat>\n",
    },
    {
        "climits",
        "#pragma once\n"
        "#ifndef CHAR_BIT\n"
        "#  define CHAR_BIT 8\n"
        "#endif\n"
        "#ifndef INT_MIN\n"
        "#  define INT_MIN (-2147483647 - 1)\n"
        "#endif\n"
        "#ifndef INT_MAX\n"
        "#  define INT_MAX 2147483647\n"
        "#endif\n"
        "#ifndef UINT_MAX\n"
        "#  define UINT_MAX 0xffffffffU\n"
        "#endif\n",
    },
    {
        "limits.h",
        "#pragma once\n"
        "#include <climits>\n",
    },
    {
        "cmath",
        "#pragma once\n"
        "#ifndef M_PI\n"
        "#  define M_PI 3.14159265358979323846\n"
        "#endif\n"
        "#ifndef M_PI_F\n"
        "#  define M_PI_F 3.14159265358979323846f\n"
        "#endif\n",
    },
    {
        "cstring",
        "#pragma once\n"
        "#include <cstdlib>\n",
    },
    {
        "cstddef",
        "#pragma once\n"
        "#include <cstdlib>\n"
        "#ifndef offsetof\n"
        "#  define offsetof(type, member) __builtin_offsetof(type, member)\n"
        "#endif\n",
    },
    {
        "stddef.h",
        "#pragma once\n"
        "#include <cstddef>\n",
    },
    {
        "type_traits",
        "#pragma once\n"
        "namespace std {\n"
        "template<class T, T v> struct integral_constant {\n"
        "  static constexpr T value = v;\n"
        "  using value_type = T;\n"
        "  using type = integral_constant;\n"
        "  __device__ constexpr operator value_type() const noexcept { return value; }\n"
        "};\n"
        "using true_type = integral_constant<bool, true>;\n"
        "using false_type = integral_constant<bool, false>;\n"
        "template<class T, class U> struct is_same : false_type {};\n"
        "template<class T> struct is_same<T, T> : true_type {};\n"
        "template<class T, class U> inline constexpr bool is_same_v = is_same<T, U>::value;\n"
        "template<bool B, class T = void> struct enable_if {};\n"
        "template<class T> struct enable_if<true, T> { using type = T; };\n"
        "template<bool B, class T = void> using enable_if_t = typename enable_if<B, T>::type;\n"
        "template<bool B, class T, class F> struct conditional { using type = T; };\n"
        "template<class T, class F> struct conditional<false, T, F> { using type = F; };\n"
        "template<bool B, class T, class F>\n"
        "using conditional_t = typename conditional<B, T, F>::type;\n"
        "template<class T> struct remove_const { using type = T; };\n"
        "template<class T> struct remove_const<const T> { using type = T; };\n"
        "template<class T> struct remove_volatile { using type = T; };\n"
        "template<class T> struct remove_volatile<volatile T> { using type = T; };\n"
        "template<class T> struct remove_cv {\n"
        "  using type = typename remove_volatile<typename remove_const<T>::type>::type;\n"
        "};\n"
        "template<class T> struct remove_reference { using type = T; };\n"
        "template<class T> struct remove_reference<T &> { using type = T; };\n"
        "template<class T> struct remove_reference<T &&> { using type = T; };\n"
        "template<class T> using remove_cv_t = typename remove_cv<T>::type;\n"
        "template<class T> using remove_reference_t = typename remove_reference<T>::type;\n"
        "}\n",
    },
    {
        "limits",
        "#pragma once\n"
        "#include <cfloat>\n"
        "#include <climits>\n"
        "#include <cstdint>\n"
        "namespace std {\n"
        "template<class T> struct numeric_limits;\n"
        "template<> struct numeric_limits<float> {\n"
        "  static constexpr float max() { return FLT_MAX; }\n"
        "  static constexpr float min() { return FLT_MIN; }\n"
        "  static constexpr float lowest() { return -FLT_MAX; }\n"
        "  static constexpr float epsilon() { return FLT_EPSILON; }\n"
        "  static constexpr float infinity() { return __builtin_huge_valf(); }\n"
        "};\n"
        "template<> struct numeric_limits<int> {\n"
        "  static constexpr int max() { return INT_MAX; }\n"
        "  static constexpr int min() { return INT_MIN; }\n"
        "};\n"
        "template<> struct numeric_limits<unsigned int> {\n"
        "  static constexpr unsigned int max() { return UINT_MAX; }\n"
        "  static constexpr unsigned int min() { return 0u; }\n"
        "};\n"
        "}\n",
    },
};

struct NvrtcLoaderState {
  std::mutex mutex;
  std::map<std::pair<std::string, int>, BevelNvrtcApi> cache;
  BevelNvrtcApi active_api;
};

std::atomic<bool> g_nvrtc_loaded{false};

NvrtcLoaderState &nvrtc_state()
{
  static NvrtcLoaderState state;
  return state;
}

bool parse_two_digits_version(const std::string &s,
                              const size_t start,
                              int &out_major,
                              int &out_minor)
{
  const size_t dot = s.find('.', start);
  if (dot == std::string::npos || dot == start || dot + 1 >= s.size()) {
    return false;
  }
  int maj = 0;
  for (size_t i = start; i < dot; i++) {
    if (s[i] < '0' || s[i] > '9') {
      return false;
    }
    maj = maj * 10 + int(s[i] - '0');
  }
  size_t min_end = dot + 1;
  while (min_end < s.size() && s[min_end] >= '0' && s[min_end] <= '9') {
    min_end++;
  }
  if (min_end == dot + 1) {
    return false;
  }
  int min = 0;
  for (size_t i = dot + 1; i < min_end; i++) {
    min = min * 10 + int(s[i] - '0');
  }
  if (maj <= 0 || min < 0) {
    return false;
  }
  out_major = maj;
  out_minor = min;
  return true;
}

/* Extract CUDA major.minor version from path components (`v13.4`, `cuda-13.4`) or versioned
 * library filename (`libnvrtc.so.13.4*`, `nvrtc-builtins64_134.dll`, `nvrtc64_130_0.dll`).
 * Sets `*out_from_dir = true` when matched from a `v{maj}.{min}` / `cuda-{maj}.{min}` component. */
bool parse_nvrtc_version_from_path_utf8(const std::string &path,
                                        int &out_major,
                                        int &out_minor,
                                        bool *out_from_dir = nullptr)
{
  /* 1. Scan directory components from leaf to root for `v{maj}.{min}` or `cuda-{maj}.{min}`. */
  size_t end = path.size();
  while (end > 0) {
    while (end > 0 && (path[end - 1] == '/' || path[end - 1] == '\\')) {
      end--;
    }
    if (end == 0) {
      break;
    }
    size_t start = end;
    while (start > 0 && path[start - 1] != '/' && path[start - 1] != '\\') {
      start--;
    }
    const std::string comp = path.substr(start, end - start);
    if (comp.size() >= 4 && (comp[0] == 'v' || comp[0] == 'V')) {
      int maj = 0;
      int min = 0;
      if (parse_two_digits_version(comp, 1, maj, min)) {
        /* Require exact `v{maj}.{min}` (no trailing junk). */
        const std::string expected = "v" + std::to_string(maj) + "." + std::to_string(min);
        const std::string expected_upper = "V" + std::to_string(maj) + "." + std::to_string(min);
        if (comp == expected || comp == expected_upper) {
          out_major = maj;
          out_minor = min;
          if (out_from_dir != nullptr) {
            *out_from_dir = true;
          }
          return true;
        }
      }
    }
    if (comp.size() >= 8 && comp.compare(0, 5, "cuda-") == 0) {
      int maj = 0;
      int min = 0;
      if (parse_two_digits_version(comp, 5, maj, min)) {
        out_major = maj;
        out_minor = min;
        if (out_from_dir != nullptr) {
          *out_from_dir = true;
        }
        return true;
      }
    }
    end = start;
  }

  /* 2. Extract basename and inspect versioned shared-library name. */
  const size_t sep = path.find_last_of("/\\");
  const std::string base = (sep == std::string::npos) ? path : path.substr(sep + 1);

  /* Linux: `libnvrtc.so.<maj>.<min>[.<patch>]` */
  static constexpr const char *kLinuxPrefix = "libnvrtc.so.";
  if (base.compare(0, std::strlen(kLinuxPrefix), kLinuxPrefix) == 0) {
    int maj = 0;
    int min = 0;
    if (parse_two_digits_version(base, std::strlen(kLinuxPrefix), maj, min)) {
      out_major = maj;
      out_minor = min;
      if (out_from_dir != nullptr) {
        *out_from_dir = false;
      }
      return true;
    }
  }

  /* Windows: `nvrtc-builtins64_<maj><min>.dll` or `nvrtc64_<maj><min>_<patch>.dll`. */
  static constexpr const char *kWinBuiltinsPrefix = "nvrtc-builtins64_";
  static constexpr const char *kWinDllPrefix = "nvrtc64_";
  const char *prefix = nullptr;
  if (base.compare(0, std::strlen(kWinBuiltinsPrefix), kWinBuiltinsPrefix) == 0) {
    prefix = kWinBuiltinsPrefix;
  }
  else if (base.compare(0, std::strlen(kWinDllPrefix), kWinDllPrefix) == 0) {
    prefix = kWinDllPrefix;
  }
  if (prefix != nullptr) {
    const size_t pos = std::strlen(prefix);
    size_t d_end = pos;
    while (d_end < base.size() && base[d_end] >= '0' && base[d_end] <= '9') {
      d_end++;
    }
    if (d_end - pos >= 2) {
      int code = 0;
      for (size_t i = pos; i < d_end; i++) {
        code = code * 10 + int(base[i] - '0');
      }
      const int maj = code / 10;
      const int min = code % 10;
      if (maj > 0 && min >= 0) {
        out_major = maj;
        out_minor = min;
        if (out_from_dir != nullptr) {
          *out_from_dir = false;
        }
        return true;
      }
    }
  }

  return false;
}

template<typename SymbolFn>
bool resolve_nvrtc_symbols(SymbolFn get_symbol, int cuda_driver_version, BevelNvrtcApi &out_api)
{
  BevelNvrtcApi api;
  api.version = reinterpret_cast<BevelNvrtcVersionFn>(get_symbol("nvrtcVersion"));
  api.create_program = reinterpret_cast<BevelNvrtcCreateProgramFn>(
      get_symbol("nvrtcCreateProgram"));
  api.destroy_program = reinterpret_cast<BevelNvrtcDestroyProgramFn>(
      get_symbol("nvrtcDestroyProgram"));
  api.compile_program = reinterpret_cast<BevelNvrtcCompileProgramFn>(
      get_symbol("nvrtcCompileProgram"));
  api.get_program_log_size = reinterpret_cast<BevelNvrtcGetProgramLogSizeFn>(
      get_symbol("nvrtcGetProgramLogSize"));
  api.get_program_log = reinterpret_cast<BevelNvrtcGetProgramLogFn>(
      get_symbol("nvrtcGetProgramLog"));
  api.get_cubin_size = reinterpret_cast<BevelNvrtcGetCUBINSizeFn>(get_symbol("nvrtcGetCUBINSize"));
  api.get_cubin = reinterpret_cast<BevelNvrtcGetCUBINFn>(get_symbol("nvrtcGetCUBIN"));
  api.get_ptx_size = reinterpret_cast<BevelNvrtcGetPTXSizeFn>(get_symbol("nvrtcGetPTXSize"));
  api.get_ptx = reinterpret_cast<BevelNvrtcGetPTXFn>(get_symbol("nvrtcGetPTX"));
  api.get_error_string = reinterpret_cast<BevelNvrtcGetErrorStringFn>(
      get_symbol("nvrtcGetErrorString"));

  if (!api.version || !api.create_program || !api.destroy_program || !api.compile_program ||
      !api.get_program_log_size || !api.get_program_log || !api.get_cubin_size || !api.get_cubin ||
      !api.get_ptx_size || !api.get_ptx || !api.get_error_string)
  {
    return false;
  }

  int maj = 0;
  int min = 0;
  if (api.version(&maj, &min) != BEVEL_NVRTC_SUCCESS || maj <= 0 || min < 0) {
    return false;
  }

  /* BEVEL: Phase 13 begin */
  if (!bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version)) {
    LOG_INFO << "Bevel CUDA spec: skipping NVRTC " << maj << "." << min
             << " (incompatible with CUDA driver version " << cuda_driver_version << ")";
    return false;
  }
  /* BEVEL: Phase 13 end */

  api.version_major = maj;
  api.version_minor = min;
  api.available = true;
  out_api = api;
  return true;
}

#ifdef _WIN32

bool parse_cuda_version_dirname(const std::wstring &name, int &out_major, int &out_minor)
{
  if (name.size() < 4 || (name[0] != L'v' && name[0] != L'V')) {
    return false;
  }
  const size_t dot = name.find(L'.', 1);
  if (dot == std::wstring::npos || dot == 1 || dot + 1 >= name.size()) {
    return false;
  }
  int maj = 0;
  int min = 0;
  for (size_t i = 1; i < dot; i++) {
    if (name[i] < L'0' || name[i] > L'9') {
      return false;
    }
    maj = maj * 10 + int(name[i] - L'0');
  }
  for (size_t i = dot + 1; i < name.size(); i++) {
    if (name[i] < L'0' || name[i] > L'9') {
      return false;
    }
    min = min * 10 + int(name[i] - L'0');
  }
  out_major = maj;
  out_minor = min;
  return maj > 0;
}

bool win32_is_existing_file(const std::wstring &path)
{
  const DWORD attrs = GetFileAttributesW(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

std::wstring find_win32_sibling_nvrtc_builtins(const std::wstring &dir,
                                               const int version_major,
                                               const int version_minor)
{
  if (dir.empty()) {
    return std::wstring();
  }

  /* 1. Exact version match first (e.g. `nvrtc-builtins64_134.dll` for NVRTC 13.4). */
  if (version_major > 0 && version_minor >= 0) {
    const std::wstring exact = dir + L"\\nvrtc-builtins64_" + std::to_wstring(version_major) +
                               std::to_wstring(version_minor) + L".dll";
    if (win32_is_existing_file(exact)) {
      return exact;
    }
  }

  /* 2. Prefer same-major builtins (e.g. `nvrtc-builtins64_13*.dll`), then any `nvrtc-builtins64_*.dll`. */
  auto scan_pattern = [&dir](const std::wstring &pattern) -> std::wstring {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
      return std::wstring();
    }
    std::wstring best_path;
    int best_maj = -1;
    int best_min = -1;
    do {
      if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        continue;
      }
      int bm = 0;
      int bn = 0;
      if (!parse_nvrtc_version_from_path_utf8(string_from_wstring(fd.cFileName), bm, bn)) {
        bm = 0;
        bn = 0;
      }
      const std::wstring cand = dir + L"\\" + fd.cFileName;
      if (best_path.empty() || std::tie(bm, bn, cand) > std::tie(best_maj, best_min, best_path)) {
        best_maj = bm;
        best_min = bn;
        best_path = cand;
      }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return best_path;
  };

  if (version_major > 0) {
    const std::wstring major_match = scan_pattern(dir + L"\\nvrtc-builtins64_" +
                                                  std::to_wstring(version_major) + L"*.dll");
    if (!major_match.empty()) {
      return major_match;
    }
  }
  return scan_pattern(dir + L"\\nvrtc-builtins64_*.dll");
}

bool try_load_nvrtc_win32(const std::wstring &abs_path,
                          int cuda_driver_version,
                          BevelNvrtcApi &out_api)
{
  if (!win32_is_existing_file(abs_path)) {
    return false;
  }

  /* Resolve full path so LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR always receives a canonical absolute
   * path even when a relative BEVEL_NVRTC_PATH override is provided. */
  std::wstring full_path = abs_path;
  const DWORD needed = GetFullPathNameW(abs_path.c_str(), 0, nullptr, nullptr);
  if (needed > 0) {
    std::wstring buf(needed, L'\0');
    const DWORD written = GetFullPathNameW(abs_path.c_str(), needed, buf.data(), nullptr);
    if (written > 0 && written < needed) {
      buf.resize(written);
      full_path = std::move(buf);
    }
  }

  /* bevel-security-ok: absolute path under bundled executable directory (`<exe_dir>` /
   * `<exe_dir>\blender.shared`), Program Files CUDA Toolkit (admin-writable), or explicit
   * BEVEL_NVRTC_PATH; dependency resolution restricted strictly to DLL directory and System32
   * (never CWD or PATH). */
  HMODULE lib = LoadLibraryExW(full_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32); /* bevel-security-ok: safe NVRTC DLL load */
  if (!lib) {
    return false;
  }

  auto get_sym = [lib](const char *name) -> void * {
    return reinterpret_cast<void *>(GetProcAddress(lib, name));
  };

  if (!resolve_nvrtc_symbols(get_sym, cuda_driver_version, out_api)) {
    FreeLibrary(lib);
    return false;
  }

  /* Preload sibling `nvrtc-builtins64_*.dll` from the exact same directory. `nvrtc64_*.dll`
   * dynamically loads `nvrtc-builtins64_<maj><min>.dll` by bare filename during
   * `nvrtcCompileProgram()`, which ignores `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` and fails when
   * NVRTC lives in `blender.shared/` or a CUDA Toolkit dir not on `PATH`. Mapping the sibling
   * module here makes Windows return the already-loaded handle with zero `PATH`/CWD mutation. */
  const size_t sep = full_path.find_last_of(L"/\\");
  if (sep != std::wstring::npos) {
    const std::wstring builtins_path = find_win32_sibling_nvrtc_builtins(
        full_path.substr(0, sep), out_api.version_major, out_api.version_minor);
    if (!builtins_path.empty()) {
      HMODULE builtins_lib = LoadLibraryExW(builtins_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32); /* bevel-security-ok: safe sibling NVRTC builtins DLL preload */
      if (builtins_lib) {
        /* Builtins handle stays loaded for process lifetime alongside `lib`. */
        LOG_INFO << "Bevel CUDA spec: preloaded sibling NVRTC builtins from "
                 << string_from_wstring(builtins_path);
      }
      else {
        LOG_WARNING << "Bevel CUDA spec: failed to preload sibling NVRTC builtins from "
                    << string_from_wstring(builtins_path);
      }
    }
  }

  /* Library handle stays loaded for process lifetime once validated. */
  g_nvrtc_loaded.store(true, std::memory_order_release);
  LOG_INFO << "Bevel CUDA spec: loaded NVRTC " << out_api.version_major << "."
           << out_api.version_minor << " from " << string_from_wstring(full_path);
  return true;
}

struct Win32NvrtcCandidate {
  int major = 0;
  int minor = 0;
  int source_rank = 0; /* 2 = exe_dir, 1 = exe_dir/blender.shared, 0 = Program Files */
  int layout_rank = 0; /* 1 = bin/x64 (CUDA 13+), 0 = bin (CUDA 11/12) or bundled dir */
  std::wstring dll_path;
};

void collect_nvrtc_dlls_in_dir(const std::wstring &dir,
                               int major,
                               int minor,
                               int source_rank,
                               int layout_rank,
                               std::vector<Win32NvrtcCandidate> &out)
{
  const std::wstring pattern = dir + L"\\nvrtc64_*.dll";
  WIN32_FIND_DATAW fd;
  HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) {
    return;
  }
  do {
    if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
      Win32NvrtcCandidate c;
      c.major = major;
      c.minor = minor;
      c.source_rank = source_rank;
      c.layout_rank = layout_rank;
      c.dll_path = dir + L"\\" + fd.cFileName;
      out.push_back(std::move(c));
    }
  } while (FindNextFileW(h, &fd));
  FindClose(h);
}

/* BEVEL: Phase 12 begin */
std::wstring get_win32_exe_dir()
{
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD len = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
    if (len == 0) {
      return std::wstring();
    }
    if (len < buf.size()) {
      buf.resize(len);
      break;
    }
    if (buf.size() >= 32768) {
      return std::wstring();
    }
    buf.resize(buf.size() * 2);
  }
  const size_t sep = buf.find_last_of(L"/\\");
  if (sep == std::wstring::npos) {
    return std::wstring();
  }
  return buf.substr(0, sep);
}

/* Infer exact CUDA minor version from sibling `nvrtc-builtins64_<maj><min>.dll` in `dir`
 * matching `target_major` without loading any DLL. */
bool infer_win32_dir_builtins_version(const std::wstring &dir,
                                      const int target_major,
                                      int &out_major,
                                      int &out_minor)
{
  const std::wstring pattern = dir + L"\\nvrtc-builtins64_*.dll";
  WIN32_FIND_DATAW fd;
  HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) {
    return false;
  }
  bool found = false;
  int best_maj = 0;
  int best_min = 0;
  do {
    if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
      int bm = 0;
      int bn = 0;
      if (parse_nvrtc_version_from_path_utf8(string_from_wstring(fd.cFileName), bm, bn)) {
        if ((target_major <= 0 || bm == target_major) &&
            (!found || std::tie(bm, bn) > std::tie(best_maj, best_min)))
        {
          best_maj = bm;
          best_min = bn;
          found = true;
        }
      }
    }
  } while (FindNextFileW(h, &fd));
  FindClose(h);
  if (found) {
    out_major = best_maj;
    out_minor = best_min;
  }
  return found;
}

void collect_bundled_nvrtc_dlls_in_dir(const std::wstring &dir,
                                       const int source_rank,
                                       const int cuda_driver_version,
                                       std::vector<Win32NvrtcCandidate> &out)
{
  if (dir.empty()) {
    return;
  }
  const std::wstring pattern = dir + L"\\nvrtc64_*.dll";
  WIN32_FIND_DATAW fd;
  HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) {
    return;
  }
  do {
    if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
      continue;
    }
    int maj = 0;
    int min = 0;
    const std::string fname_utf8 = string_from_wstring(fd.cFileName);
    if (!parse_nvrtc_version_from_path_utf8(fname_utf8, maj, min) || maj <= 0) {
      continue;
    }
    int bm = 0;
    int bn = 0;
    if (infer_win32_dir_builtins_version(dir, maj, bm, bn)) {
      maj = bm;
      min = bn;
    }
    if (!bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version)) {
      continue;
    }
    Win32NvrtcCandidate c;
    c.major = maj;
    c.minor = min;
    c.source_rank = source_rank;
    c.layout_rank = 0;
    c.dll_path = dir + L"\\" + fd.cFileName;
    out.push_back(std::move(c));
  } while (FindNextFileW(h, &fd));
  FindClose(h);
}

std::vector<Win32NvrtcCandidate> collect_win32_nvrtc_candidates_impl(
    const std::wstring &app_dir,
    const int cuda_driver_version,
    const bool include_program_files)
{
  std::vector<Win32NvrtcCandidate> candidates;

  /* 1. High-priority bundled NVRTC DLLs shipped alongside `bevel.exe` (`<exe_dir>` and
   * `<exe_dir>\blender.shared`), discovered automatically on machines without CUDA Toolkit. */
  if (!app_dir.empty()) {
    collect_bundled_nvrtc_dlls_in_dir(app_dir, 2, cuda_driver_version, candidates);
    collect_bundled_nvrtc_dlls_in_dir(
        app_dir + L"\\blender.shared", 1, cuda_driver_version, candidates);
  }

  /* 2. Fallback: installed CUDA Toolkits under Program Files. */
  if (include_program_files) {
    PWSTR program_files = nullptr;
    if (SHGetKnownFolderPath(FOLDERID_ProgramFiles, KF_FLAG_DEFAULT, nullptr, &program_files) ==
            S_OK &&
        program_files)
    {
      const std::wstring cuda_root = std::wstring(program_files) +
                                     L"\\NVIDIA GPU Computing Toolkit\\CUDA";
      CoTaskMemFree(program_files);

      const std::wstring dir_pattern = cuda_root + L"\\v*";
      WIN32_FIND_DATAW fd;
      HANDLE h = FindFirstFileW(dir_pattern.c_str(), &fd);
      if (h != INVALID_HANDLE_VALUE) {
        do {
          if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            continue;
          }
          int maj = 0;
          int min = 0;
          const std::wstring dirname = fd.cFileName;
          if (!parse_cuda_version_dirname(dirname, maj, min)) {
            continue;
          }
          if (!bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version)) {
            continue;
          }
          const std::wstring tk_dir = cuda_root + L"\\" + dirname;
          /* CUDA 13+ layout first, then CUDA 11/12 layout. */
          collect_nvrtc_dlls_in_dir(tk_dir + L"\\bin\\x64", maj, min, 0, 1, candidates);
          collect_nvrtc_dlls_in_dir(tk_dir + L"\\bin", maj, min, 0, 0, candidates);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
      }
    }
    else {
      CoTaskMemFree(program_files);
    }
  }

  /* Prefer bundled app-dir candidates first (`source_rank`), then exact/older versions
   * (`<= cuda_driver_version`) before newer same-major MVC candidates, then highest version. */
  std::sort(candidates.begin(),
            candidates.end(),
            [cuda_driver_version](const Win32NvrtcCandidate &a, const Win32NvrtcCandidate &b) {
              const int a_exact_or_older = (a.major * 1000 + a.minor * 10 <= cuda_driver_version) ?
                                               1 :
                                               0;
              const int b_exact_or_older = (b.major * 1000 + b.minor * 10 <= cuda_driver_version) ?
                                               1 :
                                               0;
              return std::tie(a.source_rank,
                              a_exact_or_older,
                              a.major,
                              a.minor,
                              a.layout_rank,
                              a.dll_path) >
                     std::tie(b.source_rank,
                              b_exact_or_older,
                              b.major,
                              b.minor,
                              b.layout_rank,
                              b.dll_path);
            });

  return candidates;
}

std::vector<Win32NvrtcCandidate> collect_win32_nvrtc_candidates(const int cuda_driver_version)
{
  return collect_win32_nvrtc_candidates_impl(get_win32_exe_dir(), cuda_driver_version, true);
}
/* BEVEL: Phase 12 end */

int probe_nvrtc_version_lightweight_platform(const std::string &env_path,
                                             const int cuda_driver_version)
{
  if (!env_path.empty()) {
    const std::wstring wpath = string_to_wstring(env_path);
    if (!win32_is_existing_file(wpath)) {
      return 0;
    }
    int maj = 0;
    int min = 0;
    bool from_dir = false;
    if (parse_nvrtc_version_from_path_utf8(env_path, maj, min, &from_dir)) {
      /* When `env_path` has no `v{maj}.{min}` / `cuda-{maj}.{min}` directory component (e.g. a
       * bundled `nvrtc64_130_0.dll`), refine the exact minor version from sibling
       * `nvrtc-builtins64_<maj><min>.dll` just like `collect_bundled_nvrtc_dlls_in_dir()`. */
      if (!from_dir) {
        const size_t sep = wpath.find_last_of(L"/\\");
        if (sep != std::wstring::npos) {
          int bm = 0;
          int bn = 0;
          if (infer_win32_dir_builtins_version(wpath.substr(0, sep), maj, bm, bn)) {
            maj = bm;
            min = bn;
          }
        }
      }
      const int encoded = maj * 1000 + min * 10;
      return bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version) ? encoded :
                                                                                         0;
    }
    /* Check sibling `nvrtc-builtins64_*.dll` in the same directory to infer exact minor version
     * without loading any DLL. */
    const size_t sep = wpath.find_last_of(L"/\\");
    if (sep != std::wstring::npos) {
      const std::wstring dir = wpath.substr(0, sep);
      const std::wstring pattern = dir + L"\\nvrtc-builtins64_*.dll";
      WIN32_FIND_DATAW fd;
      HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
      if (h != INVALID_HANDLE_VALUE) {
        int best = 0;
        bool best_exact_or_older = false;
        do {
          if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            int bm = 0;
            int bn = 0;
            if (parse_nvrtc_version_from_path_utf8(string_from_wstring(fd.cFileName), bm, bn) &&
                bevel_nvrtc_version_compatible_with_driver(bm, bn, cuda_driver_version))
            {
              const int encoded = bm * 1000 + bn * 10;
              const bool exact_or_older = (encoded <= cuda_driver_version);
              if (best == 0 ||
                  std::tie(exact_or_older, encoded) > std::tie(best_exact_or_older, best))
              {
                best = encoded;
                best_exact_or_older = exact_or_older;
              }
            }
          }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        if (best > 0) {
          return best;
        }
      }
    }
    /* Unrecognized custom filename on disk: fall back to loading to query `nvrtcVersion()`. */
    const uint32_t ver_code = bevel_nvrtc_init(cuda_driver_version);
    if (ver_code == 0u) {
      return 0;
    }
    return int((ver_code / 100u) * 1000u + (ver_code % 100u) * 10u);
  }

  const std::vector<Win32NvrtcCandidate> candidates = collect_win32_nvrtc_candidates(
      cuda_driver_version);
  if (candidates.empty()) {
    return 0;
  }
  return candidates.front().major * 1000 + candidates.front().minor * 10;
}

bool probe_nvrtc_platform(const std::string &env_path,
                          int cuda_driver_version,
                          BevelNvrtcApi &out_api)
{
  if (!env_path.empty()) {
    return try_load_nvrtc_win32(string_to_wstring(env_path), cuda_driver_version, out_api);
  }

  const std::vector<Win32NvrtcCandidate> candidates = collect_win32_nvrtc_candidates(
      cuda_driver_version);
  for (const Win32NvrtcCandidate &c : candidates) {
    if (try_load_nvrtc_win32(c.dll_path, cuda_driver_version, out_api)) {
      return true;
    }
  }
  return false;
}

#elif defined(__linux__)

bool try_load_nvrtc_linux(const char *path,
                          bool require_existing_file,
                          int cuda_driver_version,
                          BevelNvrtcApi &out_api)
{
  if (require_existing_file) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
      return false;
    }
  }

  /* bevel-security-ok: dynamic CUDA NVRTC library load (not linked at build time). */
  void *lib = dlopen(path, RTLD_LAZY | RTLD_LOCAL); /* bevel-security-ok: optional CUDA NVRTC */
  if (!lib) {
    return false;
  }

  auto get_sym = [lib](const char *name) -> void * { return dlsym(lib, name); };
  if (!resolve_nvrtc_symbols(get_sym, cuda_driver_version, out_api)) {
    dlclose(lib);
    return false;
  }

  /* Library handle stays loaded for process lifetime once validated. */
  g_nvrtc_loaded.store(true, std::memory_order_release);
  LOG_INFO << "Bevel CUDA spec: loaded NVRTC " << out_api.version_major << "."
           << out_api.version_minor << " from " << path;
  return true;
}

void scan_linux_nvrtc_dir(const std::string &dir,
                          const int cuda_driver_version,
                          int &best_encoded,
                          bool &best_exact_or_older)
{
  DIR *dp = opendir(dir.c_str());
  if (!dp) {
    return;
  }
  while (struct dirent *ent = readdir(dp)) {
    const std::string name(ent->d_name);
    if (name.compare(0, 11, "libnvrtc.so") != 0) {
      continue;
    }
    const std::string full = dir + "/" + name;
    struct stat st;
    if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      continue;
    }
    char resolved[PATH_MAX];
    const std::string probe_path = (realpath(full.c_str(), resolved) != nullptr) ?
                                       std::string(resolved) :
                                       full;
    int maj = 0;
    int min = 0;
    if (parse_nvrtc_version_from_path_utf8(probe_path, maj, min) &&
        bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version))
    {
      const int encoded = maj * 1000 + min * 10;
      const bool exact_or_older = (encoded <= cuda_driver_version);
      if (best_encoded == 0 ||
          std::tie(exact_or_older, encoded) > std::tie(best_exact_or_older, best_encoded))
      {
        best_encoded = encoded;
        best_exact_or_older = exact_or_older;
      }
    }
  }
  closedir(dp);
}

int probe_nvrtc_version_lightweight_platform(const std::string &env_path,
                                             const int cuda_driver_version)
{
  if (!env_path.empty()) {
    struct stat st;
    if (stat(env_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      return 0;
    }
    char resolved[PATH_MAX];
    const std::string probe_path = (realpath(env_path.c_str(), resolved) != nullptr) ?
                                       std::string(resolved) :
                                       env_path;
    int maj = 0;
    int min = 0;
    if (parse_nvrtc_version_from_path_utf8(probe_path, maj, min) ||
        parse_nvrtc_version_from_path_utf8(env_path, maj, min))
    {
      const int encoded = maj * 1000 + min * 10;
      return bevel_nvrtc_version_compatible_with_driver(maj, min, cuda_driver_version) ? encoded :
                                                                                         0;
    }
    const uint32_t ver_code = bevel_nvrtc_init(cuda_driver_version);
    if (ver_code == 0u) {
      return 0;
    }
    return int((ver_code / 100u) * 1000u + (ver_code % 100u) * 10u);
  }

  int best = 0;
  bool best_exact_or_older = false;
  /* Scan /usr/local/cuda-* toolkit installs and standard library paths without dlopen. */
  if (DIR *dp = opendir("/usr/local")) {
    while (struct dirent *ent = readdir(dp)) {
      const std::string name(ent->d_name);
      if (name == "cuda" || name.compare(0, 5, "cuda-") == 0) {
        scan_linux_nvrtc_dir(
            "/usr/local/" + name + "/lib64", cuda_driver_version, best, best_exact_or_older);
      }
    }
    closedir(dp);
  }
  scan_linux_nvrtc_dir(
      "/usr/lib/x86_64-linux-gnu", cuda_driver_version, best, best_exact_or_older);
  scan_linux_nvrtc_dir("/usr/lib64", cuda_driver_version, best, best_exact_or_older);
  scan_linux_nvrtc_dir("/usr/lib", cuda_driver_version, best, best_exact_or_older);
  return best;
}

bool probe_nvrtc_platform(const std::string &env_path,
                          int cuda_driver_version,
                          BevelNvrtcApi &out_api)
{
  if (!env_path.empty()) {
    return try_load_nvrtc_linux(env_path.c_str(), true, cuda_driver_version, out_api);
  }

  static constexpr const char *kCandidates[] = {
      "libnvrtc.so",
      "libnvrtc.so.13",
      "libnvrtc.so.12",
      "/usr/local/cuda/lib64/libnvrtc.so",
  };
  for (const char *candidate : kCandidates) {
    if (try_load_nvrtc_linux(candidate, false, cuda_driver_version, out_api)) {
      return true;
    }
  }
  return false;
}

#else

int probe_nvrtc_version_lightweight_platform(const std::string & /*env_path*/,
                                             int /*cuda_driver_version*/)
{
  return 0;
}

bool probe_nvrtc_platform(const std::string & /*env_path*/,
                          int /*cuda_driver_version*/,
                          BevelNvrtcApi & /*out_api*/)
{
  return false;
}

#endif

/* BEVEL: Phase 13 begin */
void read_nvrtc_program_log(const BevelNvrtcApi &api,
                            BevelNvrtcProgram prog,
                            std::string &out_log)
{
  size_t log_size = 0;
  if (api.get_program_log_size(prog, &log_size) == BEVEL_NVRTC_SUCCESS && log_size > 1) {
    out_log.resize(log_size);
    if (api.get_program_log(prog, out_log.data()) == BEVEL_NVRTC_SUCCESS) {
      while (!out_log.empty() && out_log.back() == '\0') {
        out_log.pop_back();
      }
    }
    else {
      out_log.clear();
    }
  }
}
/* BEVEL: Phase 13 end */

}  // namespace

/* BEVEL: Phase 13 begin */
bool bevel_nvrtc_version_compatible_with_driver(const int nvrtc_major,
                                                const int nvrtc_minor,
                                                const int cuda_driver_version)
{
  if (nvrtc_major <= 0 || nvrtc_minor < 0 || cuda_driver_version <= 0) {
    return false;
  }
  const int encoded = nvrtc_major * 1000 + nvrtc_minor * 10;
  if (encoded <= cuda_driver_version) {
    return true;
  }
  const int driver_major = cuda_driver_version / 1000;
  return (nvrtc_major >= 11) && (nvrtc_major == driver_major);
}
/* BEVEL: Phase 13 end */

int bevel_nvrtc_probe_version_lightweight(const int cuda_driver_version)
{
  if (cuda_driver_version <= 0) {
    return 0;
  }

  const char *env_cstr = std::getenv("BEVEL_NVRTC_PATH");
  const std::string env_path = (env_cstr != nullptr) ? std::string(env_cstr) : std::string();

  return probe_nvrtc_version_lightweight_platform(env_path, cuda_driver_version);
}

bool bevel_nvrtc_is_loaded()
{
  return g_nvrtc_loaded.load(std::memory_order_acquire);
}

/* BEVEL: Phase 12 begin */
#ifdef _WIN32
std::vector<BevelNvrtcWin32CandidateInfo> bevel_nvrtc_collect_win32_candidates_for_test(
    const std::string &app_dir,
    const int cuda_driver_version,
    const bool include_program_files)
{
  std::vector<BevelNvrtcWin32CandidateInfo> result;
  if (cuda_driver_version <= 0) {
    return result;
  }
  const std::vector<Win32NvrtcCandidate> raw = collect_win32_nvrtc_candidates_impl(
      string_to_wstring(app_dir), cuda_driver_version, include_program_files);
  result.reserve(raw.size());
  for (const Win32NvrtcCandidate &c : raw) {
    BevelNvrtcWin32CandidateInfo info;
    info.major = c.major;
    info.minor = c.minor;
    info.source_rank = c.source_rank;
    info.dll_path = string_from_wstring(c.dll_path);
    result.push_back(std::move(info));
  }
  return result;
}
#endif
/* BEVEL: Phase 12 end */

uint32_t bevel_nvrtc_init(const int cuda_driver_version)
{
  if (cuda_driver_version <= 0) {
    return 0u;
  }

  const char *env_cstr = std::getenv("BEVEL_NVRTC_PATH");
  const std::string env_path = (env_cstr != nullptr) ? std::string(env_cstr) : std::string();

  NvrtcLoaderState &state = nvrtc_state();
  const std::lock_guard<std::mutex> lock(state.mutex);

  const auto cache_key = std::make_pair(env_path, cuda_driver_version);
  auto it = state.cache.find(cache_key);
  if (it != state.cache.end()) {
    if (it->second.available) {
      state.active_api = it->second;
    }
    return it->second.version_code();
  }

  BevelNvrtcApi probed;
  probe_nvrtc_platform(env_path, cuda_driver_version, probed);
  state.cache.emplace(cache_key, probed);
  if (probed.available) {
    state.active_api = probed;
  }
  else {
    LOG_INFO << "Bevel CUDA spec: NVRTC unavailable for driver version " << cuda_driver_version;
  }
  return probed.version_code();
}

/* BEVEL: Phase 15 P15-B1 begin */
std::vector<std::string> bevel_nvrtc_build_compile_options(const BevelNvrtcCompileRequest &req)
{
  /* Normalize Windows backslashes to forward slashes for NVRTC -I include paths. */
  std::string include_dir = req.source_dir;
  std::replace(include_dir.begin(), include_dir.end(), '\\', '/');

  /* Exact verified NVRTC option set (never defines CYCLES_CUBIN_CC). */
  std::vector<std::string> opts;
  opts.reserve(48);
  opts.push_back("-arch=sm_" + std::to_string(req.sm_arch));
  opts.push_back("--std=c++17");
  opts.push_back("-default-device");
  opts.push_back("--use_fast_math");
  opts.push_back("-I" + include_dir);
  opts.push_back("-DCCL_NAMESPACE_BEGIN=");
  opts.push_back("-DCCL_NAMESPACE_END=");
  opts.push_back("-D__KERNEL_CUDA__=");
  opts.push_back("-D__KERNEL_LOCAL_ATOMIC_SORT__");
  opts.push_back("-D__KERNEL_FEATURES__=" + std::to_string(req.kernel_features) + "ULL");
  opts.push_back("-D__BEVEL_SVM_MASK_LO__=" + std::to_string(req.svm_mask_lo) + "ULL");
  opts.push_back("-D__BEVEL_SVM_MASK_HI__=" + std::to_string(req.svm_mask_hi) + "ULL");
  /* BEVEL: Phase 5A + Phase 12..15 begin */
  const uint64_t effective_closure_mask = (req.closure_mask != 0ULL) ? req.closure_mask : ~0ULL;
  opts.push_back("-DBEVEL_CUDA_SPEC_CLOSURE_MASK=" + std::to_string(effective_closure_mask) +
                 "ULL");
  opts.push_back("-DBEVEL_CUDA_SPEC_PRINCIPLED_LOBES=" + std::to_string(req.principled_lobe_mask) +
                 "U");
  {
    const char *slot_macro_prefix = nullptr;
    bool emit_block_size = true;
    switch (req.slot) {
      case BEVEL_CUDA_SPEC_SLOT_SHADOW:
        slot_macro_prefix = "SHADOW";
        break;
      case BEVEL_CUDA_SPEC_SLOT_SURFACE:
        slot_macro_prefix = "SURFACE";
        emit_block_size = false;
        break;
      case BEVEL_CUDA_SPEC_SLOT_LIGHT_BG:
        slot_macro_prefix = "LIGHT_BG";
        break;
      case BEVEL_CUDA_SPEC_SLOT_VOLUME:
        slot_macro_prefix = "VOLUME";
        break;
      default:
        break;
    }
    if (slot_macro_prefix != nullptr) {
      if (emit_block_size && req.block_size > 0) {
        opts.push_back(std::string("-DBEVEL_SPEC_") + slot_macro_prefix + "_BLOCK_SIZE=" +
                       std::to_string(req.block_size));
      }
      if (req.max_regs > 0) {
        opts.push_back(std::string("-DBEVEL_SPEC_") + slot_macro_prefix + "_MAX_REGS=" +
                       std::to_string(req.max_regs));
      }
      if (req.min_blocks > 0) {
        opts.push_back(std::string("-DBEVEL_SPEC_") + slot_macro_prefix + "_MIN_BLOCKS=" +
                       std::to_string(req.min_blocks));
      }
    }
  }
  if (req.verbose_ptxas) {
    /* Pass `--ptxas-options` and `-v` as two distinct tokens per NVRTC User Guide so ptxas
     * reliably emits register/stack/spill statistics into `nvrtcGetProgramLog`. */
    opts.push_back("--ptxas-options");
    opts.push_back("-v");
  }
  /* BEVEL: Phase 5A + Phase 12..15 end */
  /* BEVEL: Phase 7B + BV-VOL-SLOT3-L1 + Phase 12 begin */
  if (req.max_closures > 0) {
    if (req.slot == 3) {
      const int clamped_closures = std::clamp(req.max_closures, 4, 8);
      opts.push_back("-D__MAX_CLOSURE__=" + std::to_string(clamped_closures));
      opts.push_back("-DBEVEL_SPEC_MAX_VOLUME_CLOSURE=" + std::to_string(clamped_closures));
    }
    else {
      int clamped_closures = std::clamp(req.max_closures, 4, 64);
      if (req.slot == 0 && (req.kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL) {
        /* SLOT_SHADOW includes `shade_volume.h` (`ShaderDataVolumeStorage`) when volume is enabled;
         * ensure `MAX_CLOSURE >= MAX_VOLUME_CLOSURE` (default 8) even for direct NVRTC callers. */
        clamped_closures = std::max(clamped_closures, 8);
      }
      opts.push_back("-D__MAX_CLOSURE__=" + std::to_string(clamped_closures));
    }
  }
  if (req.svm_stack_size > 0) {
    const int clamped_stack = std::clamp(req.svm_stack_size, 16, 255);
    opts.push_back("-DBEVEL_SPEC_SVM_STACK_SIZE=" + std::to_string(clamped_stack));
  }
  if (req.slim_closure) {
    opts.push_back("-DBEVEL_SPEC_SLIM_CLOSURE");
  }
  if (req.no_dpdu) {
    opts.push_back("-DBEVEL_SPEC_NO_DPDU");
  }
  if (req.no_spectral) {
    opts.push_back("-DBEVEL_SPEC_NO_SPECTRAL");
  }
  /* BEVEL: Phase 7B + BV-VOL-SLOT3-L1 + Phase 12 end */
  /* BEVEL: Phase 15 P15-B1 begin */
  if ((req.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) == 0ULL) {
    opts.push_back("-DBEVEL_SPEC_NO_LIGHT_PASSES");
  }
  if ((req.kernel_features & KERNEL_FEATURE_NODE_PORTAL) == 0ULL) {
    opts.push_back("-DBEVEL_SPEC_NO_PORTAL");
  }
  if ((req.spec_flags & BEVEL_SPEC_FLAG_NO_DATA_PASSES) != 0u) {
    opts.push_back("-DBEVEL_SPEC_NO_DATA_PASSES");
  }
  if ((req.spec_flags & BEVEL_SPEC_FLAG_NO_CLAMP) != 0u) {
    opts.push_back("-DBEVEL_SPEC_NO_CLAMP");
  }
  if ((req.spec_flags & BEVEL_SPEC_FLAG_NO_AO_BOUNCES) != 0u) {
    opts.push_back("-DBEVEL_SPEC_NO_AO_BOUNCES");
  }
  if ((req.spec_flags & BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY) != 0u) {
    opts.push_back("-DBEVEL_SPEC_NO_FILTER_GLOSSY");
  }
  if ((req.spec_flags & BEVEL_SPEC_FLAG_NO_HOLDOUT) != 0u) {
    opts.push_back("-DBEVEL_SPEC_NO_HOLDOUT");
  }
  /* BEVEL: Phase 15 P15-B1 end */
  opts.push_back("-DBEVEL_SPEC_SLOT=" + std::to_string(req.slot));
  if (req.bevel_variant) {
    opts.push_back("-D__KERNEL_BEVEL_VARIANT__");
  }
  if (req.use_nanovdb) {
    opts.push_back("-DWITH_NANOVDB");
  }

  return opts;
}
/* BEVEL: Phase 15 P15-B1 end */

bool bevel_nvrtc_compile_cubin(const BevelNvrtcCompileRequest &req,
                               std::vector<char> &out_cubin,
                               std::string &out_log)
{
  out_cubin.clear();
  out_log.clear();

  BevelNvrtcApi api;
  {
    NvrtcLoaderState &state = nvrtc_state();
    const std::lock_guard<std::mutex> lock(state.mutex);
    api = state.active_api;
  }
  if (!api.available) {
    out_log = "NVRTC is not available.";
    return false;
  }
  if (req.sm_arch <= 0 || req.source_dir.empty()) {
    out_log = "Invalid NVRTC compile request (sm_arch or source_dir empty).";
    return false;
  }

  const std::string cu_path = path_join(
      req.source_dir,
      path_join("kernel", path_join("device", path_join("cuda", "bevel_shade_specialized.cu"))));
  std::string cu_source;
  if (!path_read_text(cu_path, cu_source) || cu_source.empty()) {
    out_log = "Failed to read specialized kernel source: " + cu_path;
    return false;
  }

  /* Prepare virtual STL shim headers passed directly in memory to nvrtcCreateProgram. */
  constexpr int kNumVirtualHeaders = int(sizeof(kVirtualHeaders) / sizeof(kVirtualHeaders[0]));
  const char *header_names[kNumVirtualHeaders];
  const char *header_bodies[kNumVirtualHeaders];
  for (int i = 0; i < kNumVirtualHeaders; i++) {
    header_names[i] = kVirtualHeaders[i].name;
    header_bodies[i] = kVirtualHeaders[i].body;
  }

  BevelNvrtcProgram prog = nullptr;
  const BevelNvrtcResult create_rc = api.create_program(&prog,
                                                        cu_source.c_str(),
                                                        "bevel_shade_specialized.cu",
                                                        kNumVirtualHeaders,
                                                        header_bodies,
                                                        header_names);
  if (create_rc != BEVEL_NVRTC_SUCCESS || prog == nullptr) {
    const char *err = api.get_error_string(create_rc);
    out_log = std::string("nvrtcCreateProgram failed: ") + (err ? err : "unknown error");
    return false;
  }

  struct ProgramGuard {
    BevelNvrtcDestroyProgramFn destroy_fn;
    BevelNvrtcProgram *prog_ptr;
    ~ProgramGuard()
    {
      if (prog_ptr && *prog_ptr && destroy_fn) {
        destroy_fn(prog_ptr);
      }
    }
  } guard{api.destroy_program, &prog};

  const std::vector<std::string> opts = bevel_nvrtc_build_compile_options(req);

  std::vector<const char *> c_opts;
  c_opts.reserve(opts.size());
  for (const std::string &o : opts) {
    c_opts.push_back(o.c_str());
  }

  const BevelNvrtcResult compile_rc = api.compile_program(
      prog, int(c_opts.size()), c_opts.data());

  read_nvrtc_program_log(api, prog, out_log);

  if (compile_rc != BEVEL_NVRTC_SUCCESS) {
    const char *err = api.get_error_string(compile_rc);
    if (out_log.empty()) {
      out_log = std::string("nvrtcCompileProgram failed: ") + (err ? err : "unknown error");
    }
    return false;
  }

  size_t cubin_size = 0;
  const BevelNvrtcResult size_rc = api.get_cubin_size(prog, &cubin_size);
  if (size_rc != BEVEL_NVRTC_SUCCESS || cubin_size == 0) {
    const char *err = api.get_error_string(size_rc);
    out_log = std::string("nvrtcGetCUBINSize failed: ") + (err ? err : "empty cubin");
    return false;
  }

  out_cubin.resize(cubin_size);
  const BevelNvrtcResult cubin_rc = api.get_cubin(prog, out_cubin.data());
  if (cubin_rc != BEVEL_NVRTC_SUCCESS) {
    out_cubin.clear();
    const char *err = api.get_error_string(cubin_rc);
    out_log = std::string("nvrtcGetCUBIN failed: ") + (err ? err : "unknown error");
    return false;
  }

  if (req.verbose_ptxas && out_log.empty()) {
    read_nvrtc_program_log(api, prog, out_log);
  }

  return true;
}

CCL_NAMESPACE_END
/* BEVEL: Phase 3A end */
