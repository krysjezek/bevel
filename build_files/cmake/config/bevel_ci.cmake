# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# BEVEL: F0. Lean headless Cycles + GTest CI configuration for Linux (ASan/UBSan),
# macOS Apple Silicon (Metal override via -DWITH_CYCLES_DEVICE_METAL=ON), and Windows MSVC.
#
# Usage:
#   cmake -S . -B build_ci -G Ninja -C build_files/cmake/config/bevel_ci.cmake -DWITH_GTESTS=ON
#   cmake --build build_ci --target cycles_bevel_test
#   ctest --test-dir build_ci -L bevel_gtest --output-on-failure

# Start from lean headless Blender options while keeping WITH_BLENDER=ON so
# extern/gtest, extern/gmock, and intern/eigen targets required by
# blender_add_test_suite_executable() are available.
include("${CMAKE_CURRENT_LIST_DIR}/blender_lite.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/blender_headless.cmake")

if(UNIX AND NOT APPLE)
  set(WITH_GHOST_WAYLAND          OFF CACHE BOOL "" FORCE)
  set(WITH_DOC_MANPAGE            OFF CACHE BOOL "" FORCE)
endif()

if(WIN32)
  set(WITH_WINDOWS_BUNDLE_CRT     OFF CACHE BOOL "" FORCE)
endif()

set(WITH_PYTHON_INSTALL           OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES                   ON  CACHE BOOL "" FORCE)
set(WITH_GTESTS                   ON  CACHE BOOL "" FORCE)
set(WITH_TESTS_SINGLE_BINARY      ON  CACHE BOOL "" FORCE)
set(WITH_CYCLES_NATIVE_ONLY       OFF CACHE BOOL "" FORCE)

# Mandatory GPL-clean build: never link proprietary DLSS SDKs.
set(WITH_DLSS                     OFF CACHE BOOL "" FORCE)

set(WITH_CYCLES_DEVICE_CUDA       OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_CUDA_BINARIES     OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_OPTIX      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_HIP        OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_HIP_BINARIES      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_HIPRT      OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_DEVICE_ONEAPI     OFF CACHE BOOL "" FORCE)
set(WITH_CYCLES_ONEAPI_BINARIES   OFF CACHE BOOL "" FORCE)

if(APPLE)
  # Allow CI jobs to override with -DWITH_CYCLES_DEVICE_METAL=ON cleanly.
  set(WITH_CYCLES_DEVICE_METAL    OFF CACHE BOOL "")
else()
  set(WITH_CYCLES_DEVICE_METAL    OFF CACHE BOOL "" FORCE)
endif()

set(CYCLES_TEST_DEVICES           CPU CACHE STRING "")
