@echo off
rem SPDX-FileCopyrightText: 2026 Bevel contributors
rem SPDX-License-Identifier: GPL-2.0-or-later
rem BEVEL: F0. Configure (when needed) and build/install Bevel with Ninja.

setlocal

if "%~2"=="" (
  echo Usage: %~nx0 ^<source_dir^> ^<build_dir^> 1>&2
  exit /b 2
)

for %%A in ("%~1") do set "SRC_DIR=%%~fA"
for %%B in ("%~2") do (
  set "BUILD_DIR=%%~fB"
  set "BUILD_DRIVE=%%~dB"
)
for %%C in ("%~dp0..\cmake\config\bevel_developer.cmake") do set "CONFIG_FILE=%%~fC"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo ERROR: vswhere.exe not found at "%VSWHERE%" 1>&2
  exit /b 1
)

set "VS_DIR="
for /f "usebackq delims=" %%I in (`call "%VSWHERE%" -version "[17.0,19.0)" -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
  set "VS_DIR=%%I"
)

if not defined VS_DIR (
  echo ERROR: Visual Studio 2022 or 2026 with VC.Tools.x86.x64 not found. 1>&2
  exit /b 1
)

if not exist "%VS_DIR%\VC\Auxiliary\Build\vcvarsall.bat" (
  echo ERROR: vcvarsall.bat not found under "%VS_DIR%". 1>&2
  exit /b 1
)

call "%VS_DIR%\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 (
  echo ERROR: vcvarsall.bat failed. 1>&2
  exit /b 1
)

if not defined CUDA_PATH (
  if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe" (
    set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
  )
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"

set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"

set "FREE_GB="
if not exist "%BUILD_DIR%\build.ninja" (
  for /f "usebackq delims=" %%G in (`powershell -NoProfile -Command "[int][math]::Floor([System.IO.DriveInfo]::new('%BUILD_DRIVE%').AvailableFreeSpace / 1GB)"`) do (
    set "FREE_GB=%%G"
  )
)
if not defined FREE_GB goto :disk_ok
echo(%FREE_GB%| findstr /r "^[0-9][0-9]*$" >nul || goto :disk_ok
if %FREE_GB% LSS 70 (
  echo ERROR: Drive %BUILD_DRIVE% has only %FREE_GB% GB free; at least 70 GB required for initial build. 1>&2
  exit /b 1
)
:disk_ok

set "DO_CONFIG=0"
if not exist "%BUILD_DIR%\build.ninja" set "DO_CONFIG=1"
if defined BEVEL_CMAKE_ARGS set "DO_CONFIG=1"

set "LIBDIR_ARG="
if not defined BEVEL_LIBDIR goto :libdir_done
set "CLEAN_LIBDIR=%BEVEL_LIBDIR%"
:strip_libdir_slash
if not defined CLEAN_LIBDIR goto :libdir_done
if "%CLEAN_LIBDIR:~-1%"=="\" (
  if not "%CLEAN_LIBDIR:~-2%"==":\" (
    set "CLEAN_LIBDIR=%CLEAN_LIBDIR:~0,-1%"
    goto :strip_libdir_slash
  )
)
set LIBDIR_ARG=-DLIBDIR="%CLEAN_LIBDIR%"
:libdir_done

if "%DO_CONFIG%"=="1" cmake -G Ninja -S "%SRC_DIR%" -B "%BUILD_DIR%" -C "%CONFIG_FILE%" -DCMAKE_BUILD_TYPE=Release %LIBDIR_ARG% %BEVEL_CMAKE_ARGS%
if errorlevel 1 exit /b %ERRORLEVEL%

if not defined BEVEL_NINJA_JOBS set "BEVEL_NINJA_JOBS=14"
ninja -j %BEVEL_NINJA_JOBS% -C "%BUILD_DIR%" install
exit /b %ERRORLEVEL%
