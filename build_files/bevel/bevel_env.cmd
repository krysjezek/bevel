@echo off
rem SPDX-FileCopyrightText: 2026 Bevel contributors
rem SPDX-License-Identifier: GPL-2.0-or-later
rem BEVEL: F0. Run a command inside the Visual Studio (2022/2026) x64 + CUDA environment.

setlocal

if "%~1"=="" (
  echo Usage: %~nx0 ^<command^> [args...] 1>&2
  exit /b 2
)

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

call "%VS_DIR%\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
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

%*
exit /b %ERRORLEVEL%
