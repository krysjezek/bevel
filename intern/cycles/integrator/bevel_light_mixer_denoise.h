/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstddef>
#include <functional>

#include "util/types.h"

CCL_NAMESPACE_BEGIN

class BufferParams;
class DenoiseParams;
class RenderBuffers;

/* BV-LT02: Interactive Light Mixer per-light-group denoising helpers. */

/* Callback invoked per active light-group pass to execute OIDN.
 * `color_rgb` is denoised in-place; `albedo_rgb` and `normal_rgb` may be nullptr. */
using BevelLightGroupOIDNExecFn = std::function<bool(float *color_rgb,
                                                     const float *albedo_rgb,
                                                     const float *normal_rgb,
                                                     float input_scale,
                                                     bool clean_aux)>;

/* Robust per-light-group OIDN inputScale estimator using log-median luminance over
 * finite positive pixels. Bounded cleanly to [1e-4, 1e4] (returns 1.0f when
 * no positive finite pixels exist). */
float bevel_light_mixer_estimate_input_scale(const float *rgb, size_t num_pixels);

/* Count active light-group combined passes in `buffer_params`. */
int bevel_light_mixer_count_passes(const BufferParams &buffer_params);

/* Return true when Light Mixer per-group denoising should execute. */
bool bevel_light_mixer_denoise_should_run(const DenoiseParams &params, int num_lightgroups);

/* Denoise every active `PASS_COMBINED` light-group pass inside `render_buffers` in-place
 * using shared clean `Denoising Albedo` and `Denoising Normal` guiding passes and per-group
 * `bevel_light_mixer_estimate_input_scale(...)`, without modifying Stock `PASS_COMBINED`.
 * Returns true on success (including clean no-op when disabled or zero lightgroups). */
bool bevel_light_mixer_denoise_buffer_cpu(const BufferParams &buffer_params,
                                          const BufferParams &denoised_buffer_params,
                                          RenderBuffers *render_buffers,
                                          int num_samples,
                                          const DenoiseParams &denoise_params,
                                          const BevelLightGroupOIDNExecFn &exec_oidn,
                                          const std::function<bool()> &is_cancelled = {});

CCL_NAMESPACE_END
