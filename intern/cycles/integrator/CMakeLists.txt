# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ..
)

set(INC_SYS
)

set(SRC
  adaptive_sampling.cpp
  # BEVEL: BV-B1-4 begin
  bevel_path_pool.cpp
  # BEVEL: BV-B1-4 end
  # BEVEL: BV-B2-1 begin
  bevel_denoise_guides.cpp
  # BEVEL: BV-B2-1 end
  # BEVEL: BV-B3-1 begin
  bevel_temporal_stable.cpp
  # BEVEL: BV-B3-1 end
  # BEVEL: BV-B3-2 begin
  bevel_temporal_stable_files.cpp
  # BEVEL: BV-B3-2 end
  # BEVEL: BV-B3-4 begin
  bevel_temporal_record.cpp
  # BEVEL: BV-B3-4 end
  # BEVEL: BV-B3-8 begin
  bevel_temporal_accum.cpp
  # BEVEL: BV-B3-8 end
  # BEVEL: BV-LT02 begin
  bevel_light_mixer_denoise.cpp
  # BEVEL: BV-LT02 end
  # BEVEL: Phase 4A begin
  bevel_upscale2x_sharpen.cpp
  # BEVEL: Phase 4A end
  # BEVEL: Phase 4C begin
  bevel_work_steal.cpp
  bevel_metalfx_config.cpp
  # BEVEL: Phase 4C end
  denoiser.cpp
  denoiser_dlss.cpp
  denoiser_gpu.cpp
  denoiser_oidn.cpp
  denoiser_oidn_base.cpp
  denoiser_oidn_gpu.cpp
  denoiser_optix.cpp
  path_trace.cpp
  tile.cpp
  pass_accessor.cpp
  pass_accessor_cpu.cpp
  pass_accessor_gpu.cpp
  path_trace_display.cpp
  path_trace_tile.cpp
  path_trace_work.cpp
  path_trace_work_cpu.cpp
  path_trace_work_gpu.cpp
  render_scheduler.cpp
  shader_eval.cpp
  work_balancer.cpp
  work_tile_scheduler.cpp
)

set(SRC_HEADERS
  adaptive_sampling.h
  # BEVEL: BV-B1-4 begin
  bevel_path_pool.h
  # BEVEL: BV-B1-4 end
  # BEVEL: BV-B2-1 begin
  bevel_denoise_guides.h
  # BEVEL: BV-B2-1 end
  # BEVEL: BV-B3-1 begin
  bevel_temporal_stable.h
  # BEVEL: BV-B3-1 end
  # BEVEL: BV-B3-2 begin
  bevel_temporal_stable_files.h
  # BEVEL: BV-B3-2 end
  # BEVEL: BV-B3-4 begin
  bevel_temporal_record.h
  # BEVEL: BV-B3-4 end
  # BEVEL: BV-B3-8 begin
  bevel_temporal_accum.h
  # BEVEL: BV-B3-8 end
  # BEVEL: BV-B9-1 begin
  bevel_pipe_hygiene.h
  # BEVEL: BV-B9-1 end
  # BEVEL: Phase 4A begin
  bevel_upscale2x_sharpen.h
  # BEVEL: Phase 4A end
  # BEVEL: BV-LT02 begin
  bevel_light_mixer_denoise.h
  # BEVEL: BV-LT02 end
  # BEVEL: Phase 4C begin
  bevel_work_steal.h
  bevel_metalfx_config.h
  denoiser_metalfx.h
  # BEVEL: Phase 4C end
  # BEVEL: Phase 5B begin
  bevel_wavefront_slim.h
  # BEVEL: Phase 5B end
  denoiser.h
  denoiser_dlss.h
  denoiser_gpu.h
  denoiser_oidn.h
  denoiser_oidn_base.h
  denoiser_oidn_gpu.h
  denoiser_optix.h
  guiding.h
  path_trace.h
  tile.h
  pass_accessor.h
  pass_accessor_cpu.h
  pass_accessor_gpu.h
  path_trace_display.h
  path_trace_tile.h
  path_trace_work.h
  path_trace_work_cpu.h
  path_trace_work_gpu.h
  render_scheduler.h
  shader_eval.h
  work_balancer.h
  work_tile_scheduler.h
)

set(LIB
  PUBLIC cycles_device

  # NOTE: Is required for RenderBuffers access. Might consider moving files around a bit to
  # avoid such cyclic dependency.
  PUBLIC cycles_session

  PUBLIC cycles_util
  PRIVATE bf::dependencies::optional::openimagedenoise
  PRIVATE bf::dependencies::optional::openpgl
)

if(WITH_DLSS)
  list(APPEND INC_SYS
    ${DLSS_INCLUDE_DIR}
  )
endif()

# BEVEL: BV-DN05 begin
if(WITH_CYCLES_DEVICE_METAL)
  list(APPEND SRC
    denoiser_metalfx.mm
  )
  list(APPEND LIB
    PRIVATE "-weak_framework MetalFX"
  )
endif()
# BEVEL: BV-DN05 end

include_directories(${INC})
include_directories(SYSTEM ${INC_SYS})

cycles_add_library(cycles_integrator "${LIB}" ${SRC} ${SRC_HEADERS})
