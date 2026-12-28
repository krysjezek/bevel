# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# BEVEL: V1.0 official Windows release build configuration.
# Full CUDA + OptiX binary coverage (RTX 20xx Turing, 30xx Ampere, 40xx Ada,
# 50xx Blackwell + forward-compat PTX), serial CUDA builds for peak kernel codegen,
# Bevel branding ON, GTests ON, zero proprietary DLSS SDKs.
#
# Usage:
#   cmake -G Ninja -S <source_dir> -B <build_dir> ^
#         -C <source_dir>/build_files/cmake/config/bevel_release.cmake ^
#         -DCMAKE_BUILD_TYPE=Release

include("${CMAKE_CURRENT_LIST_DIR}/blender_release.cmake")

set(WITH_BEVEL_BRANDING           ON  CACHE BOOL "" FORCE)
set(WITH_BUILDINFO                ON  CACHE BOOL "" FORCE)
set(WITH_GTESTS                   ON  CACHE BOOL "" FORCE)
# Keep portable CPU kernel dispatch so CPU identity checks match stock builds across machines.
set(WITH_CYCLES_NATIVE_ONLY       OFF CACHE BOOL "" FORCE)

set(WITH_CYCLES_DEVICE_CUDA       ON  CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_OPTIX      ON  CACHE BOOL "" FORCE)
set(WITH_CYCLES_CUDA_BINARIES     ON  CACHE BOOL "" FORCE)
set(CYCLES_CUDA_BINARIES_ARCH     "sm_75;sm_86;sm_89;sm_120;compute_75" CACHE STRING "" FORCE)
# BEVEL: BUILD-SERIAL begin
# Compile CUDA/OptiX kernels without `nvcc --split-compile` for optimal register allocation
# and SASS layout across all shipped architectures.
set(WITH_CYCLES_CUDA_BUILD_SERIAL ON  CACHE BOOL "" FORCE)
# BEVEL: BUILD-SERIAL end

if(WIN32 AND NOT DEFINED OPTIX_ROOT_DIR AND NOT DEFINED ENV{OPTIX_ROOT_DIR})
  set(OPTIX_ROOT_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0" CACHE PATH "OptiX SDK 9.0.0")
endif()

# BEVEL: P0-OPTIX-OSL-DUAL-CUDA begin
# Automatic dual CUDA toolkit discovery for official release builds:
# - CUDA 13.x compiles native sm_75/sm_86/sm_89/sm_120 cubins for best SASS codegen.
# - CUDA 12.9.x compiles forward-compat compute_50/compute_75 and OptiX/OSL PTX (<= PTX 8.8)
#   so OptiX OSL multi-module linking works cleanly across R580-R595+ drivers.
if(WIN32)
  if(NOT DEFINED CUDA12_TOOLKIT_ROOT_DIR)
    foreach(_cuda12_ver IN ITEMS "v12.9" "v12.8")
      set(_cuda12_dir "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/${_cuda12_ver}")
      if(EXISTS "${_cuda12_dir}/bin/nvcc.exe")
        set(CUDA12_TOOLKIT_ROOT_DIR "${_cuda12_dir}" CACHE PATH "CUDA 12 toolkit for PTX/OptiX/OSL compatibility")
        set(CUDA12_NVCC_EXECUTABLE "${_cuda12_dir}/bin/nvcc.exe" CACHE FILEPATH "CUDA 12 nvcc executable")
        break()
      endif()
    endforeach()
    unset(_cuda12_ver)
    unset(_cuda12_dir)
  elseif(NOT DEFINED CUDA12_NVCC_EXECUTABLE AND EXISTS "${CUDA12_TOOLKIT_ROOT_DIR}/bin/nvcc.exe")
    set(CUDA12_NVCC_EXECUTABLE "${CUDA12_TOOLKIT_ROOT_DIR}/bin/nvcc.exe" CACHE FILEPATH "CUDA 12 nvcc executable")
  endif()

  if(NOT DEFINED CUDA13_TOOLKIT_ROOT_DIR)
    foreach(_cuda13_ver IN ITEMS "v13.4" "v13.3" "v13.2" "v13.1" "v13.0")
      set(_cuda13_dir "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/${_cuda13_ver}")
      if(EXISTS "${_cuda13_dir}/bin/nvcc.exe")
        set(CUDA13_TOOLKIT_ROOT_DIR "${_cuda13_dir}" CACHE PATH "CUDA 13 toolkit for sm_* cubins")
        set(CUDA13_NVCC_EXECUTABLE "${_cuda13_dir}/bin/nvcc.exe" CACHE FILEPATH "CUDA 13 nvcc executable")
        break()
      endif()
    endforeach()
    unset(_cuda13_ver)
    unset(_cuda13_dir)
  elseif(NOT DEFINED CUDA13_NVCC_EXECUTABLE AND EXISTS "${CUDA13_TOOLKIT_ROOT_DIR}/bin/nvcc.exe")
    set(CUDA13_NVCC_EXECUTABLE "${CUDA13_TOOLKIT_ROOT_DIR}/bin/nvcc.exe" CACHE FILEPATH "CUDA 13 nvcc executable")
  endif()
endif()
# BEVEL: P0-OPTIX-OSL-DUAL-CUDA end

# Mandatory GPL-clean release build: never link or bundle proprietary DLSS SDKs.
set(WITH_DLSS                     OFF CACHE BOOL "" FORCE)

set(WITH_CYCLES_DEVICE_HIP        OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_HIP_BINARIES      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_HIPRT      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_ONEAPI     OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_ONEAPI_BINARIES   OFF CACHE BOOL "" FORCE)

set(CYCLES_TEST_DEVICES           CPU CUDA OPTIX CACHE STRING "" FORCE)
