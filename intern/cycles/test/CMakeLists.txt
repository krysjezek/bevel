# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

if(WITH_GTESTS)
  # Otherwise we get warnings here that we can't fix in external projects
  remove_strict_flags()
endif()

set(INC
  ..
)

set(LIB
  cycles_kernel
  cycles_integrator
  cycles_scene
  cycles_session
  cycles_bvh
  cycles_graph
  cycles_subd
  cycles_device
  cycles_util
)
cycles_external_libraries_append(LIB)

include_directories(${INC})

set(SRC
  integrator_adaptive_sampling_test.cpp
  integrator_render_scheduler_test.cpp
  integrator_tile_test.cpp
  kernel_camera_projection_test.cpp
  render_graph_finalize_test.cpp
  util_aligned_malloc_test.cpp
  util_boundbox_test.cpp
  util_cache_limiter_test.cpp
  util_colorspace_test.cpp
  util_half_test.cpp
  util_ies_test.cpp
  util_math_test.cpp
  util_math_fast_test.cpp
  util_math_float3_test.cpp
  util_math_float4_test.cpp
  util_math_float3x3_test.cpp
  util_math_quaternion_test.cpp
  util_rgbe_test.cpp
  util_md5_test.cpp
  util_path_test.cpp
  util_simd_test.cpp
  util_string_test.cpp
  util_task_limiter_test.cpp
  util_task_test.cpp
  util_time_test.cpp
  util_transform_test.cpp
  util_types_base_test.cpp
  util_types_spherical_harmonics_test.cpp
)

# Disable AVX tests on macOS. Rosetta has problems running them, and other
# platforms should be enough to verify AVX operations are implemented correctly.
if(NOT APPLE)
  if(CXX_HAS_AVX2)
    list(APPEND SRC
      util_float8_avx2_test.cpp
      util_half_avx2_test.cpp
    )
    set_source_files_properties(util_float8_avx2_test.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
    set_source_files_properties(util_half_avx2_test.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
  endif()
endif()

if(WITH_GTESTS)
  set(INC_SYS "")
  blender_add_test_suite_executable(cycles "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
endif()

# BEVEL: F0 begin
set(SRC_BEVEL
  bevel_scaffold_test.cpp
  bevel_test_util.h
  # BEVEL: BV-B1-1 begin
  bevel_adaptive_budget_test.cpp
  # BEVEL: BV-B1-1 end
  # BEVEL: BV-B1-4 begin
  bevel_path_pool_test.cpp
  # BEVEL: BV-B1-4 end
  # BEVEL: BV-B2-1 begin
  bevel_denoise_guides_test.cpp
  # BEVEL: BV-B2-1 end
  # BEVEL: BV-B3-1 begin
  bevel_temporal_stable_test.cpp
  # BEVEL: BV-B3-1 end
  # BEVEL: BV-B3-3 begin
  # The session rules are Blender-free, so the test compiles them directly instead of linking
  # the Blender-dependent `cycles_blender` library.
  bevel_temporal_session_test.cpp
  ../blender/bevel_temporal_session.cpp
  ../blender/bevel_temporal_session.h
  # BEVEL: BV-B3-3 end
  # BEVEL: BV-B3-4 begin
  bevel_temporal_record_test.cpp
  # BEVEL: BV-B3-4 end
  # BEVEL: BV-B3-8 begin
  bevel_temporal_accum_test.cpp
  # BEVEL: BV-B3-8 end
  # BEVEL: BV-B5-5 begin
  bevel_seed_test.cpp
  # BEVEL: BV-B5-5 end
  # BEVEL: BV-B9-0 begin
  bevel_vram_budget_test.cpp
  # BEVEL: BV-B9-0 end
  # BEVEL: BV-B9-1 begin
  bevel_pipe_hygiene_test.cpp
  bevel_vram_reclaim_test.cpp
  # BEVEL: BV-B9-1 end
  # BEVEL: BV-B9-2 begin
  bevel_session_arbiter_test.cpp
  # BEVEL: BV-B9-2 end
  # BEVEL: BV-B9-3 begin
  bevel_image_dedupe_test.cpp
  # BEVEL: BV-B9-3 end
  # BEVEL: BV-B5-1 begin
  bevel_tiles_test.cpp
  # BEVEL: BV-B5-1 end
  # BEVEL: BV-B5-7 begin
  # The overlap worker's scheduling core is Blender-free (the computation is injected).
  bevel_temporal_overlap_test.cpp
  ../blender/bevel_temporal_overlap.cpp
  ../blender/bevel_temporal_overlap.h
  # BEVEL: BV-B5-7 end
  # BEVEL: BV-B10-1 begin
  bevel_cutout_test.cpp
  # BEVEL: BV-B10-1 end
  # BEVEL: BV-B10-2 begin
  bevel_cutout_bake_test.cpp
  # BEVEL: BV-B10-2 end
  # BEVEL: BV-B10-3 begin
  bevel_kernel_params_test.cpp
  bevel_cutout_lookup_test.cpp
  # BEVEL: BV-B10-3 end
  # BEVEL: BV-B10-5 begin
  bevel_cutout_budget_test.cpp
  # BEVEL: BV-B10-5 end
  # BEVEL: BV-P1-3 begin
  bevel_scheduler_test.cpp
  # BEVEL: BV-P1-3 end
  # BEVEL: BV-P1-4 begin
  bevel_vndf_test.cpp
  # BEVEL: BV-P1-4 end
  # BEVEL: BV-VP-1 begin
  bevel_viewport_scheduler_test.cpp
  # BEVEL: BV-VP-1 end
  # BEVEL: BV-DISP begin
  bevel_disp_test.cpp
  # BEVEL: BV-DISP end
  # BEVEL: Phase 2B begin
  bevel_pinned_queue_test.cpp
  bevel_glass_shadow_test.cpp
  bevel_turbo_transport_test.cpp
  bevel_optix_upscale2x_test.cpp
  # BEVEL: Phase 2B end
  # BEVEL: Phase 2C begin
  bevel_lt03_test.cpp
  bevel_mat08_test.cpp
  bevel_lt04_test.cpp
  # BEVEL: Phase 2C end
  # BEVEL: Phase 3A begin
  bevel_cuda_spec_test.cpp
  # BEVEL: Phase 3A end
  # BEVEL: Phase 4A begin
  bevel_perceptual_as_test.cpp
  bevel_upscale2x_sharpen_test.cpp
  # BEVEL: Phase 4A end
  # BEVEL: Phase 3C begin
  bevel_mip_pyramid_test.cpp
  bevel_packed_stream_test.cpp
  # BEVEL: Phase 3C end
  # BEVEL: Phase 4C begin
  bevel_work_steal_test.cpp
  bevel_metalfx_test.cpp
  # BEVEL: Phase 4C end
  # BEVEL: Phase 5A begin
  bevel_light_ray_fast_test.cpp
  bevel_auto_portals_test.cpp
  bevel_smart_clamp_test.cpp
  # BEVEL: Phase 5A end
  # BEVEL: Phase 5B begin
  bevel_wavefront_slim_test.cpp
  bevel_vp_camfast_test.cpp
  bevel_geom_compact_test.cpp
  # BEVEL: Phase 5B end
  # BEVEL: Phase 7A begin
  bevel_emissive_prune_test.cpp
  bevel_sync_overlap_test.cpp
  bevel_pass_fast_test.cpp
  bevel_lookdev_clay_test.cpp
  # BEVEL: Phase 7A end
  # BEVEL: Phase 7B begin
  bevel_vol_fast_test.cpp
  bevel_smart_upscale_gpu_test.cpp
  # BEVEL: Phase 7B end
  # BEVEL: Phase 8A begin
  bevel_svm_opt_test.cpp
  # BEVEL: Phase 8A end
  # BEVEL: Phase 11 begin
  bevel_vp_bluenoise_test.cpp
  # BEVEL: Phase 11 end
  # BEVEL: Phase 12 begin
  bevel_optix_hw_trace_test.cpp
  bevel_unbiased_eqmse_test.cpp
  # BEVEL: Phase 12 end
  # BEVEL: Phase 15 begin
  bevel_shadow_direct_test.cpp
  # BEVEL: Phase 15 end
)
if(WITH_GTESTS)
  # Always build a single `cycles_bevel_test` target and register the `cycles_bevel`
  # CTest entry (even in lean checkouts without `tests/files/render` or when
  # `WITH_TESTS_SINGLE_BINARY=OFF`).
  blender_add_test_executable(cycles_bevel "${SRC_BEVEL}" "${INC}" "" "${LIB}")
  if(NOT TEST cycles_bevel)
    add_test(NAME cycles_bevel COMMAND cycles_bevel_test)
    blender_test_set_envvars(cycles_bevel "")
  endif()
  set_tests_properties(cycles_bevel PROPERTIES LABELS "bevel;bevel_gtest")
endif()
# BEVEL: F0 end
