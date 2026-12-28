/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Compatibility header force-included only when compiling CUDA 12.x PTX kernels
 * with MSVC 14.5x+ (Visual Studio 2026) STL headers. MSVC 14.5x STL headers use
 * C++23 P2593R1 `static_assert(false, ...)` in uninstantiated templates, which
 * CUDA 12.x's older EDG frontend rejects during device preprocessing.
 *
 * Scoped strictly to `__CUDACC_VER_MAJOR__ < 13` so CUDA 13.x cubins and all
 * host MSVC C++ compilation evaluate every `static_assert` normally. */

#if defined(__CUDACC__) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
#  ifndef _ENABLE_EXTENDED_ALIGNED_STORAGE
#    define _ENABLE_EXTENDED_ALIGNED_STORAGE 1
#  endif
#  ifndef _ALLOW_KEYWORD_MACROS
#    define _ALLOW_KEYWORD_MACROS 1
#  endif
#  define static_assert(...)
#endif
