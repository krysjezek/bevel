# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# BEVEL: F0. Clean Bevel 1.0 developer build configuration (Release feature set,
# CUDA + OptiX for sm_86/sm_89, GTest enabled, zero proprietary DLSS SDKs).
#
# Usage:
#   build_files\bevel\bevel_build.cmd <source_dir> <build_dir>

include("${CMAKE_CURRENT_LIST_DIR}/blender_release.cmake")

set(WITH_BUILDINFO                ON  CACHE BOOL "" FORCE)
set(WITH_GTESTS                   ON  CACHE BOOL "" FORCE)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON  CACHE BOOL "" FORCE)
# Keep portable CPU kernel dispatch so CPU identity checks match stock builds across machines.
set(WITH_CYCLES_NATIVE_ONLY       OFF CACHE BOOL "" FORCE)

set(WITH_CYCLES_DEVICE_CUDA       ON  CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_OPTIX      ON  CACHE BOOL "" FORCE)
set(WITH_CYCLES_CUDA_BINARIES     ON  CACHE BOOL "" FORCE)
set(CYCLES_CUDA_BINARIES_ARCH     sm_86 sm_89 CACHE STRING "" FORCE)
# BEVEL: BUILD-SERIAL begin
# Build-wide (every kernel, every block), not tied to a feature: compile CUDA/OptiX kernels
# without `nvcc --split-compile`. With two architectures and serial
# off, Cycles adds `--split-compile=0`, which changes inlining and layout of every kernel
# (shade_surface +6.5 % SASS, intersect_closest 120 -> 145 registers) and made 4K product benchmark path
# tracing ~3.5 % slower on the same source. Slower kernel builds, faster kernels.
# `build_files/bevel/bevel_package.py` refuses to package a build dir whose cache has it OFF.
set(WITH_CYCLES_CUDA_BUILD_SERIAL ON  CACHE BOOL "" FORCE)
# BEVEL: BUILD-SERIAL end

if(WIN32 AND NOT DEFINED OPTIX_ROOT_DIR AND NOT DEFINED ENV{OPTIX_ROOT_DIR})
  set(OPTIX_ROOT_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0" CACHE PATH "OptiX SDK 9.0.0")
endif()

# Mandatory GPL-clean build: never link or bundle proprietary DLSS SDKs.
set(WITH_DLSS                     OFF CACHE BOOL "" FORCE)

set(WITH_CYCLES_DEVICE_HIP        OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_HIP_BINARIES      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_HIPRT      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_ONEAPI     OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_ONEAPI_BINARIES   OFF CACHE BOOL "" FORCE)

set(CYCLES_TEST_DEVICES           CPU CUDA OPTIX CACHE STRING "" FORCE)
