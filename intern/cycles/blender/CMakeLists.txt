# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ..
  ../../../source/blender/makesrna
  # RNA_prototypes.hh
  ${CMAKE_BINARY_DIR}/source/blender/makesrna
)

set(INC_SYS
)

set(SRC
  camera.cpp
  device.cpp
  display_driver.cpp
  image.cpp
  implicit_sharing.cpp
  geometry.cpp
  light.cpp
  light_linking.cpp
  mesh.cpp
  object.cpp
  object_cull.cpp
  output_driver.cpp
  particles.cpp
  pointcloud.cpp
  curves.cpp
  logging.cpp
  python.cpp
  session.cpp
  shader.cpp
  sync.cpp
  texture_cache.cpp
  viewport.cpp
  volume.cpp
  # BEVEL: BV-B3-3 begin
  bevel_temporal_session.cpp
  # BEVEL: BV-B3-3 end
  # BEVEL: BV-B3-5 begin
  bevel_temporal_bake.cpp
  # BEVEL: BV-B3-5 end
  # BEVEL: BV-B3-6 begin
  bevel_temporal_replay.cpp
  bevel_temporal_overlap.cpp # BEVEL: BV-B5-7
  # BEVEL: BV-B3-6 end
  # BEVEL: BV-B9-0 begin
  bevel_pipe_settings.cpp
  # BEVEL: BV-B9-0 end

  attribute_convert.h
  CCL_api.h
  device.h
  display_driver.h
  id_map.h
  image.h
  light_linking.h
  object_cull.h
  output_driver.h
  sync.h
  session.h
  util.h
  viewport.h
  # BEVEL: BV-B3-3 begin
  bevel_temporal_session.h
  # BEVEL: BV-B3-3 end
  # BEVEL: BV-B3-5 begin
  bevel_temporal_bake.h
  # BEVEL: BV-B3-5 end
  # BEVEL: BV-B3-6 begin
  bevel_temporal_replay.h
  bevel_temporal_overlap.h # BEVEL: BV-B5-7
  # BEVEL: BV-B3-6 end
  # BEVEL: BV-B5-5 begin
  bevel_seed.h
  # BEVEL: BV-B5-5 end
  # BEVEL: BV-B9-0 begin
  bevel_pipe_settings.h
  # BEVEL: BV-B9-0 end
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::depsgraph
  PRIVATE bf::blenlib
  PRIVATE bf::dna
  PRIVATE bf::imbuf
  PRIVATE bf::geometry
  PRIVATE bf::gpu
  PRIVATE bf::intern::guardedalloc
  PRIVATE bf::intern::clog
  PRIVATE bf::nodes
  PRIVATE bf::nodes::shader
  PRIVATE bf::render
  PRIVATE cycles_bvh
  PRIVATE cycles_device
  PRIVATE cycles_graph
  PRIVATE cycles_kernel
  PRIVATE cycles_scene
  PRIVATE cycles_session
  PRIVATE cycles_subd
  PRIVATE cycles_util

  PRIVATE bf::dependencies::epoxy
  PRIVATE bf::dependencies::optional::python
  PRIVATE bf::dependencies::optional::openimagedenoise
  PRIVATE bf::dependencies::optional::openvdb
  PRIVATE bf::dependencies::optional::osl
)

set(ADDON_FILES
  addon/__init__.py
  # BEVEL: F0 begin
  addon/bevel_engine.py
  addon/bevel_ui.py
  # BEVEL: F0 end
  # BEVEL: BV-B3-7 begin
  addon/bevel_temporal.py
  # BEVEL: BV-B3-7 end
  # BEVEL: BV-LT02 begin
  addon/bevel_light_mixer.py
  # BEVEL: BV-LT02 end
  addon/camera.py
  addon/engine.py
  addon/maketx.py
  addon/operators.py
  addon/osl.py
  addon/presets.py
  addon/properties.py
  addon/ui.py
  addon/version_update.py
)

if(WITH_CYCLES_DEVICE_HIP)
  add_definitions(-DWITH_HIP)
endif()

if(WITH_CYCLES_DEVICE_METAL)
  add_definitions(-DWITH_METAL)
endif()

if(WITH_MOD_FLUID)
  add_definitions(-DWITH_FLUID)
endif()

blender_add_lib(bf_intern_cycles "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")

add_dependencies(bf_intern_cycles bf_rna)

delayed_install(${CMAKE_CURRENT_SOURCE_DIR} "${ADDON_FILES}" ${CYCLES_INSTALL_PATH})
