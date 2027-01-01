<div align="center">
  <img src="doc/bevel/bevel_icon.png" alt="Bevel" width="68" height="68" />
  <h1>Bevel</h1>
  <p><strong>Drop-in Cycles fork of Blender 5.3.1.</strong><br/>Same UI. Same <code>.blend</code> files. Faster renders.</p>
  <p>
    <a href="https://bevel3d.dev">Website</a> &nbsp;·&nbsp;
    <a href="https://github.com/krysjezek/bevel/releases">Download</a> &nbsp;·&nbsp;
    <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
    <a href="#building-from-source">Build from Source</a> &nbsp;·&nbsp;
    <a href="ROADMAP.md">Roadmap</a> &nbsp;·&nbsp;
    <a href="SECURITY.md">Security</a>
  </p>
</div>

<p align="center">
  <img src="doc/bevel/bevel_ui.webp" alt="Bevel 0.1 Rendering workspace showing the Bevel panel inside Render Properties" width="100%" />
</p>

> **Independent fork:** Bevel is based on upstream **Blender 5.3.1** (`v5.3.1`, `6dba84d904e6`, plus 7 upstream Cycles fixes) and is not affiliated with or endorsed by the Blender Foundation. Report issues on [GitHub](https://github.com/krysjezek/bevel/issues) rather than `projects.blender.org`.
>
> **Platform scope:** Prebuilt **0.1.0** binaries target **Windows x64** and **Linux x64** (`glibc 2.28+`, **NVIDIA CUDA/OptiX and CPU**) — AMD HIP, Intel oneAPI GPU kernels, and NVIDIA DLSS are not included. macOS (Apple Silicon) can be built from source. Windows builds are currently unsigned (SmartScreen may warn on first launch); verify downloads against `SHA256SUMS.txt`.

## Same Pixels, Fraction of the Wait

<p align="center">
  <img src="doc/bevel/junkshop_wipe.gif" alt="Junkshop wipe comparison: Blender 5.3.1 (5.19s) vs Bevel 0.1 Default (2.66s, 1.95x faster)" width="100%" />
</p>

<p align="center"><sub><strong>Junkshop</strong> (Alex Treviño / Blender, CC-BY) — <code>5.19s → 2.66s</code> (<strong>1.95x</strong>, 256 spp, RTX 4070 Ti SUPER + CUDA Toolkit) · <strong>+49.5%</strong> raw Open Data SPM on RTX 3080 · <strong>-1.1 GB</strong> peak GPU VRAM · <code>&lt; 0.01%</code> energy delta</sub></p>

<table>
  <tr>
    <th width="50%">Blender 5.3.1 (Stock Cycles)</th>
    <th width="50%">Bevel 0.1 (Default Unbiased)</th>
  </tr>
  <tr>
    <td><img src="doc/bevel/flat_archiviz_stock.webp" alt="Flat Archviz rendered in Blender 5.3.1" width="100%" /></td>
    <td><img src="doc/bevel/flat_archiviz_bevel.webp" alt="Flat Archviz rendered in Bevel 0.1" width="100%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><strong>Flat Archviz</strong> (CC0, 10.7M polys) — <strong>1.53x</strong> faster Native unbiased (<code>13.3s → 8.7s</code>) · <strong>2.89x</strong> with Biased + Smart Upscale Q67 (<code>4.6s</code>, <code>59.4 dB</code>)</sub></td>
  </tr>
</table>

## Steady in Motion

<p align="center">
  <img src="doc/bevel/classroom_temporal.gif" alt="Classroom 60-frame animation: Blender 5.3 vs Bevel 0.1 Temporal Denoising (3.47x calmer walls)" width="100%" />
</p>

<p align="center"><sub><strong>Classroom</strong> (Christophe Seux / Blender, CC0) — 60-frame dolly animation with native fixed-window Temporal Denoising (<code>BOTH</code> mode) · physical DoF focus pulls &amp; motion-blur shutter gating</sub></p>

## Three Gears & Compatibility

| Mode | Behavior | Speedup |
| --- | --- | --- |
| **`Stock Cycles`** | 1-click fallback bypassing all Bevel hooks (matches a stock Cycles build from the same `v5.3.1` + 7 fixes source/toolchain on CPU; stock kernels on GPU) | Baseline |
| **`Bevel Default`** *(ON)* | Unbiased, look-neutral Cycles (`< 0.01%` energy delta vs stock) | **+11–19%** out of the box · **+30–49.5%** with CUDA Toolkit NVRTC |
| **`Bevel Biased`** *(Opt-in)* | Biased speedups + GPU Smart Upscale (Lanczos-3 + AMD FSR 1.0 RCAS / OptiX 2x, `< 3 ms` pass) | **2.0–3.6x** at 67% / 50% render scale |
| **`Bevel Animation`** *(Opt-in)* | Fixed-window Temporal Denoising (`BOTH`) with physical DoF focus-pull and motion-blur gating | **-51% to -79%** temporal flicker |

- **Zero custom `.blend` DNA:** All Bevel settings live in `bevel_*` ID properties, so `.blend` files open cleanly in stock Blender 5.3.1 and render farms without conversion.
- **Add-on compatibility:** `bpy.app.version` stays `5.3.1`; Bevel's version is exposed at `bpy.app.bevel_version`.
- **Isolated config & 1-click import:** Preferences, add-ons, and extensions stay in a separate Bevel config directory, with classic Blender-style 1-click import from Stock Blender on first launch. *(Minor floating-point differences in `Stock Cycles` mode can still appear versus blender.org's prebuilt binary due to the 7 upstream Cycles fixes and compiler differences.)*

## Benchmarks

### Blender Open Data (`30s x 3 runs`, `OPTIX`, raw path tracing)

Scenes: `monster` (`1024x1024`), `junkshop` (`2000x1000`), `classroom` (`1920x1080`), adaptive sampling off, denoising off, warm caches.

| GPU | Baseline SPM | Bevel (No NVRTC) | Bevel (+ CUDA Toolkit NVRTC) | Per-Scene (+ NVRTC) |
| --- | ---: | ---: | ---: | --- |
| **RTX 3080 (10 GB)** *(headless, 4x pool; baseline = Bevel `Stock Cycles`)* | `4,413.54` | **`5,246.02` (+18.9%)** | **`6,119.90` (+38.7%)** | `monster` +25.7%, `junkshop` +49.5%, `classroom` +44.8% |
| **RTX 4070 Ti SUPER (16 GB)** *(display GPU, 2x pool cap; baseline = Official Blender 5.3.1)* | `7,766.96` | **`8,637.40` (+11.2%)** | **`10,109.51` (+30.2%)** | `monster` +17.4%, `junkshop` +42.7%, `classroom` +36.1% |

On Windows desktop display GPUs, Bevel caps the default wavefront path pool to `2x` instead of `4x` to prevent driver timeouts (override via `BEVEL_PATH_POOL_FACTOR`). Release builds combine CUDA 12.9.1 PTX (`8.8`) for driver compatibility with CUDA 13.4 cubins (`sm_75`, `sm_86`, `sm_89`, `sm_120`).

### Equal-Quality (5 scenes, RTX 4070 Ti SUPER, `128 spp`)

Measured against high-SPP stock 5.3.1 references (`1024 spp` on `monster`, `junkshop`, `classroom`, `lone_monk`; `512 spp` on `blender_3_3_splash`):

| Mode | Raw Speedup | Time-to-Equal-Error | OIDN GPU (`128 spp`) | Notes |
| --- | ---: | ---: | ---: | --- |
| **Bevel (No NVRTC)** *(4 SVM scenes geomean)* | `1.10x` | `1.09x` | `1.09x` | `< 0.01%` energy delta vs stock |
| **Bevel (+ NVRTC)** *(4 SVM scenes geomean)* | `1.31x` | `1.30x` | `1.30x` | `74.9–77.8 dB` (`SSIM 0.99999+`) vs No-NVRTC |
| **Bevel + Smart Upscale Q67** *(4 SVM scenes)* | — | — | `2.63x` | `1.3–2.6 ms` GPU Lanczos-3 + RCAS |
| **All 5 scenes** *(incl. OSL `lone_monk`)* | `1.09x` / `1.25x` | `1.08x` / `1.24x` | `1.08x` / `1.24x` / `2.54x` | OSL skips SVM specialization automatically |

- **Smart Upscale** *(RTX 3080, `128 spp`, `classroom` / `junkshop`)*: Quality 67% (`RCAS 0.32`) `2.03–2.12x` (`38.86 / 44.65 dB`); Performance 50% (`RCAS 0.28`) `3.29–3.50x` (`35.98 / 42.07 dB`); OptiX 2x (`RCAS 0.16`) `3.21–3.57x` (`38.06 / 43.46 dB`).
- **Memory & Stability:** Texture-heavy scenes save significant RAM/VRAM (`junkshop`: `-750` to `-1,125 MB` peak GPU VRAM, `-800` to `-1,240 MB` host WS; `blender_3_3_splash`: host WS `~6.0 GB → ~3.2 GB`). Lighter scenes can use more VRAM (`+130` to `+1,650 MB`) for the larger wavefront path pool, which scales back automatically under pressure. Verified across a **1,050-frame continuous soak** on RTX 3080 with `0` crashes, `0` NaNs, and `0 MB` steady-state VRAM drift.

## Under the Hood

- **GPU & Kernel Throughput:** Runtime NVRTC scene-specialized CUDA shaders (`.bvcs` disk cache, zero NVIDIA DLLs bundled), SVM dead-node & constant folding, slim wavefront state, VRAM-adaptive path pool, direct unoccluded shadow writes, OptiX inline traversal & single-GAS SSS BLAS, and `bevel_omm` 2D opacity grids for alpha-cutout shadows.
- **Denoising & Upscaling:** Bump-normal OIDN guide for micro-detail preservation, GPU Smart Upscale (anti-ringed Lanczos-3 + MIT AMD FSR 1.0 RCAS, OptiX 2x, full-res `PASS_MOTION` rescaling), native multi-frame Temporal Animation Denoising (`BOTH`), fast camera-only viewport sync, and Apple MetalFX viewport denoising (macOS 26+ source builds).
- **Memory Hygiene:** 1-channel packed grayscale textures, pressure-triggered mip/tile streaming, compact mesh attributes, Persistent Data transient buffer cleanup, GPU image deduplication, and opt-in F12/viewport auto-evict.
- **Lookdev Tools:** Interactive Light Mixer (with per-group OIDN), per-light/world ray multipliers & shadow opacity, built-in `Reinhard` view transform, clean glass shadows, ray-free round edges, single-switch adaptive displacement, viewport Clay/Wireframe override, and read-only `Scene Check` diagnostics.

<details>
<summary>Upstream Base — Blender 5.3.1 (<code>6dba84d904e6</code>) + 7 Cycles fixes</summary>

Intentionally omits post-5.3.1 OpenPBR sheen layering change `055f4821a62` for 1:1 Blender 5.3.1 material parity:

- `6019fe356f4` — Fix: Cycles: Invalid denoising feature write with volume boundary
- `da15d67c076` — Fix: Cycles: wrong number of max closures for shaders with volume
- `c8e3cdaa700` — Cycles: Use closed-form inversion for Burley BSSRDF sampling
- `04e087a8fba` — Fix: Cycles: Cache limiter deleting resources that are in use
- `ef74db02d04` — Fix: Cycles: Wrong shadow/volume render result with texture cache miss
- `fadeb7425f0` — Cycles: Improve denoiser error handling
- `949f58dc490` — Fix: Cycles: Texture cache wrong tile padding for small mip levels

</details>

## Quick Start

### Prebuilt Binaries (Windows x64 & Linux x64)
Download the archive for your platform and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/krysjezek/bevel/releases):
- **Windows x64:** Extract `.zip` and run `bevel.exe`.
- **Linux x64 (`glibc 2.28+`):** Extract `.tar.xz` (`tar -xf bevel-*.tar.xz`) and run `./bevel`.

**Optional NVRTC specialization:** Bevel ships pure FOSS binaries with zero NVIDIA DLLs bundled. To unlock runtime `.bvcs` shader specialization (`+30–49.5%`), install the official NVIDIA **CUDA Toolkit** matching (or older than) your driver and restart Bevel (verify in **Render Properties → Bevel → Scene Check**).

## Building from Source

Skip GitHub LFS smudge on clone so `make update` fetches upstream Blender's LFS assets and platform libraries directly from `projects.blender.org`:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/krysjezek/bevel.git
cd bevel
make update
make   # or make.bat on Windows
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md) for development rules and upcoming milestones.

## Update Check & Privacy

Bevel sends **no telemetry**. When Blender's **Allow Online Access** is enabled, Bevel performs a single read-only HTTPS GET to `https://api.github.com/repos/krysjezek/bevel/releases/latest` at most once every 24 hours (cached locally), sending only `User-Agent: Bevel/0.1.0`. Disable it in **Preferences → System → Network → Check for Bevel Updates**, via **Allow Online Access**, or with `BEVEL_DISABLE_UPDATE_CHECK=1`.

## License

Bevel as a whole is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [COPYING](COPYING), [NOTICE](NOTICE), and `doc/license/`. Cycles code under `intern/cycles/` is licensed under **Apache-2.0**, and Smart Upscale sharpening adapts AMD FidelityFX FSR 1.0 RCAS under **MIT**.
