/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B2-1 -- first-hit bump normal denoise guide.
 *
 * The stock writers (kernel/film/denoising_passes.h) write every denoising feature; Bevel only
 * changes the normal guide, with three deltas, each marked `BEVEL: BV-B2-1 delta (a|b|c)`:
 *
 *   (a) At the first bounce, the bump share of the hit is the albedo-weighted fraction of
 *       glossy-reflection microfacet closures whose normal is bumped away from the unbumped
 *       shading normal (`bevel_denoise_bump_gate`; fully open for shaders with bump through the
 *       Displacement socket, which already replaced `sd->N`). Below
 *       `BEVEL_DENOISE_CAPTURE_SHARE` the hit keeps the stock guides. Shaders that can be
 *       transparent (alpha cut-outs, Transparent BSDF mixes) never capture
 *       (`bevel_denoise_shader_allows_capture`).
 *   (b) Otherwise `bevel_film_write_denoising_normal_surface` writes the first hit's normal with
 *       weight 1 instead of the diffuse feature weight, and sets
 *       PATH_RAY_BEVEL_DENOISING_NORMAL_DONE on the path.
 *   (c) Once that flag is set, the stock surface writer skips its normal write (one marked
 *       condition in denoising_passes.h, behind the DENOISING_PASS_BEVEL_BUMP_NORMAL bit), for
 *       this hit and the later hits of the sample, and volume scatter goes through
 *       `bevel_film_write_denoising_features_volume` (stock volume writer without its
 *       view-direction normal), from marked branches in shade_volume.h.
 *
 * Depth, albedo, roughness, specular albedo, motion and the deferral of features to the next
 * bounce are always written by the stock surface writer.
 *
 * Why the hook only adds the normal instead of replacing the whole writer: a full writer copy
 * reachable from `integrate_surface` (about 64 KB of SASS) changes how ptxas lays out and inlines
 * the whole shade_surface kernel, which cost 7 % of shade_surface time on CUDA/OptiX with the
 * switch off. This hook stays small, out of line, and is called behind a single kernel-data
 * branch.
 *
 * Selected at the single call site in `integrate_surface` by the
 * DENOISING_PASS_BEVEL_BUMP_NORMAL bit of `kernel_data.film.denoising_pass_options_flag`. */

#pragma once

#include "kernel/closure/bsdf.h"
#include "kernel/closure/bsdf_util.h"

#include "kernel/film/bevel_denoising_math.h"
#include "kernel/film/write.h"

CCL_NAMESPACE_BEGIN

#ifdef __DENOISING_FEATURES__

#  if !defined(__KERNEL_GPU__)
/* On the CPU `ccl_device_noinline` is plain `static inline`: force an out-of-line function. */
#    define BEVEL_DENOISE_NOINLINE ccl_attr_maybe_unused static ccl_never_inline
#  else
#    define BEVEL_DENOISE_NOINLINE ccl_device_noinline
#  endif

/* Closures whose bumped normal opens the gate: glossy-reflection microfacet closures (GGX,
 * Beckmann, multi-scatter GGX, Ashikhmin-Shirley). Glass, refraction, hair and diffuse keep the
 * stock guides. */
ccl_device_inline bool bevel_denoise_gate_eligible(const ClosureType type)
{
  return CLOSURE_IS_BSDF_MICROFACET(type) && CLOSURE_IS_BSDF_GLOSSY(type);
}

/* Unbumped reference normal, with the same specular-reflection correction stock applies to closure
 * normals (`maybe_ensure_valid_specular_reflection`), so an unbumped closure gives a zero gate. */
ccl_device_inline float3 bevel_denoise_reference_normal(const ccl_private ShaderData *sd)
{
  const float3 N = sd->N;
  if ((sd->shader_flag & SD_USE_BUMP_MAP_CORRECTION) == 0 || (sd->type & PRIMITIVE_CURVE) ||
      isequal(sd->Ng, N))
  {
    return N;
  }
  return ensure_valid_specular_reflection(sd->Ng, sd->wi, N);
}

/* Write the first hit's bumped normal in full when the bump gate captures it (deltas (a) and (b)).
 * Leaves every other hit to the stock writer, which runs right after this. */
BEVEL_DENOISE_NOINLINE void bevel_film_write_denoising_normal_surface(
    KernelGlobals kg,
    IntegratorState state,
    const uint32_t path_flag,
    const ccl_private ShaderData *sd,
    ccl_global float *ccl_restrict render_buffer)
{
  /* Same early outs as the stock writer; a sample whose normal is already captured, later
   * bounces and a disabled normal pass keep the stock writer alone. */
  if (!(path_flag & PATH_RAY_DENOISING_FEATURES) || (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) ||
      (path_flag & PATH_RAY_BEVEL_DENOISING_NORMAL_DONE) ||
      kernel_data.film.pass_denoising_normal == PASS_UNUSED ||
      INTEGRATOR_STATE(state, path, bounce) != 0)
  {
    return;
  }

  /* BEVEL: BV-B2-1 delta (a) begin */
  /* Cut-out / transparent shaders keep the stock guides (see the helper). */
  if (!bevel_denoise_shader_allows_capture(sd->shader_flag, sd->runtime_flag)) {
    return;
  }

  const bool bump_from_displacement = (sd->shader_flag & SD_HAS_BUMP_FROM_DISPLACEMENT) != 0;
  const float3 ref_N = bump_from_displacement ? zero_float3() : bevel_denoise_reference_normal(sd);

  /* Same closure weights and normal as the stock writer. */
  float3 normal = zero_float3();
  float sum_weight = 0.0f;
  float sum_bump_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      continue;
    }
    /* Unreachable since transparent shaders never get here (see above); kept as a guard. */
    if (CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
      continue;
    }
    const float closure_weight = average(closure_albedo(kg, sd, sc, true, true));
#ifdef __DPDU__
    normal += (sc->type == CLOSURE_BSDF_HAIR_HUANG_ID ? safe_normalize(sd->dPdu) : sc->N) *
              closure_weight;
#else
    normal += sc->N * closure_weight;
#endif
    sum_weight += closure_weight;
    if (bevel_denoise_gate_eligible(sc->type)) {
      const float gate = bump_from_displacement ? 1.0f : bevel_denoise_bump_gate(sc->N, ref_N);
      sum_bump_weight += closure_weight * gate;
    }
  }

  if (!(sum_weight > 0.0f) || !bevel_denoise_capture_first_hit(sum_bump_weight / sum_weight)) {
    return;
  }
  /* BEVEL: BV-B2-1 delta (a) end */

  /* BEVEL: BV-B2-1 delta (b) begin */
  /* The first hit's bumped normal is the whole normal guide of this sample. */
  normal /= sum_weight;

  /* Transform normal into camera space. */
  const Transform worldtocamera = kernel_data.cam.worldtocamera;
  float3 denoising_normal = transform_direction(&worldtocamera, normal);
  denoising_normal = ensure_finite(
      denoising_normal * average(INTEGRATOR_STATE(state, path, denoising_feature_throughput)));

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  film_write_pass_float3(buffer + kernel_data.film.pass_denoising_normal, denoising_normal);

  /* The stock writer (this hit and later ones) and the volume writers now skip the normal. */
  INTEGRATOR_STATE_WRITE(state, path, flag) |= PATH_RAY_BEVEL_DENOISING_NORMAL_DONE;
  /* BEVEL: BV-B2-1 delta (b) end */
}

/* Volume features for a sample whose first hit captured the normal
 * (PATH_RAY_BEVEL_DENOISING_NORMAL_DONE): a copy of stock `film_write_denoising_features_volume`
 * without the view-direction normal, which would add a second unit normal on top of the captured
 * one. Albedo and the end of feature writing on scatter are stock. Reached only through the
 * marked branches at the two volume call sites, which test the DONE bit first. */
BEVEL_DENOISE_NOINLINE void bevel_film_write_denoising_features_volume(
    KernelGlobals kg,
    IntegratorState state,
    const Spectrum albedo,
    const bool scatter,
    ccl_global float *ccl_restrict render_buffer)
{
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  const Spectrum denoising_feature_throughput = INTEGRATOR_STATE(
      state, path, denoising_feature_throughput);

  if (scatter && kernel_data.film.pass_denoising_normal != PASS_UNUSED) {
    /* Assume scatter is sufficiently diffuse to stop writing denoising features. */
    INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_DENOISING_FEATURES;
    /* BEVEL: BV-B2-1 delta (c): no view-direction normal, the first hit wrote it in full. */
  }

  if (kernel_data.film.pass_denoising_albedo != PASS_UNUSED) {
    /* Write albedo. */
    const Spectrum denoising_albedo = ensure_finite(denoising_feature_throughput * albedo);
    film_write_pass_spectrum(buffer + kernel_data.film.pass_denoising_albedo, denoising_albedo);
  }
}

#  undef BEVEL_DENOISE_NOINLINE

#endif /* __DENOISING_FEATURES__ */

CCL_NAMESPACE_END
