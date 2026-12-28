/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <span>

#include "device/cpu/kernel.h"

#include "integrator/pass_accessor.h"

CCL_NAMESPACE_BEGIN

struct KernelFilmConvert;

/* Pass accessor implementation for CPU side. */
class PassAccessorCPU : public PassAccessor {
 public:
  using PassAccessor::PassAccessor;

  /* BEVEL: BV-PASS-FAST begin */
  struct BatchedPass {
    PassAccessInfo pass_access_info;
    float exposure = 1.0f;
    int num_samples = 0;
    Destination destination;
  };

  /* Extract multiple float passes from the same `render_buffers` in a single L2-cache-tiled
   * `parallel_for` sweep, calling the exact same `CPUKernels::FilmConvertFunction` as
   * `get_render_tile_pixels()` for bit-for-bit identical output (`max_abs == 0.0`). */
  static bool bevel_get_render_tile_passes_batched(const RenderBuffers *render_buffers,
                                                   const BufferParams &buffer_params,
                                                   std::span<const BatchedPass> passes);
  /* BEVEL: BV-PASS-FAST end */

 protected:
  inline void run_get_pass_kernel_processor_float(
      const KernelFilmConvert *kfilm_convert,
      const RenderBuffers *render_buffers,
      const BufferParams &buffer_params,
      const Destination &destination,
      const CPUKernels::FilmConvertFunction func) const;

  inline void run_get_pass_kernel_processor_half_rgba(
      const KernelFilmConvert *kfilm_convert,
      const RenderBuffers *render_buffers,
      const BufferParams &buffer_params,
      const Destination &destination,
      const CPUKernels::FilmConvertHalfRGBAFunction func) const;

#define DECLARE_PASS_ACCESSOR(pass) \
  virtual void get_pass_##pass(const RenderBuffers *render_buffers, \
                               const BufferParams &buffer_params, \
                               const Destination &destination) const override;

  /* Float (scalar) passes. */
  DECLARE_PASS_ACCESSOR(depth)
  DECLARE_PASS_ACCESSOR(mist)
  DECLARE_PASS_ACCESSOR(volume_majorant)
  DECLARE_PASS_ACCESSOR(sample_count)
  DECLARE_PASS_ACCESSOR(float)

  /* Float3 passes. */
  DECLARE_PASS_ACCESSOR(light_path)
  DECLARE_PASS_ACCESSOR(shadow_catcher)
  DECLARE_PASS_ACCESSOR(rgbe)
  DECLARE_PASS_ACCESSOR(float3)

  /* Float4 passes. */
  DECLARE_PASS_ACCESSOR(motion)
  DECLARE_PASS_ACCESSOR(cryptomatte)
  DECLARE_PASS_ACCESSOR(shadow_catcher_matte_with_shadow)
  DECLARE_PASS_ACCESSOR(combined)
  DECLARE_PASS_ACCESSOR(float4)

#undef DECLARE_PASS_ACCESSOR
};

CCL_NAMESPACE_END
