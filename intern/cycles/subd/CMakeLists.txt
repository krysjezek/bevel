# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ..
)

set(INC_SYS

)

set(SRC
  # BEVEL: BV-DISP begin
  bevel_split_parallel.cpp
  # BEVEL: BV-DISP end
  dice.cpp
  interpolation.cpp
  osd.cpp
  patch.cpp
  split.cpp
)

set(SRC_HEADERS
  # BEVEL: BV-DISP begin
  bevel_split_parallel.h
  # BEVEL: BV-DISP end
  dice.h
  interpolation.h
  osd.h
  patch.h
  split.h
  subpatch.h
)

set(LIB
  PUBLIC cycles_scene
  PRIVATE bf::dependencies::openimageio
  PUBLIC bf::dependencies::optional::opensubdiv
)

include_directories(${INC})
include_directories(SYSTEM ${INC_SYS})

cycles_add_library(cycles_subd "${LIB}" ${SRC} ${SRC_HEADERS})
