# Bevel Roadmap

Bevel tracks upstream Blender releases on its own version line: **`Bevel 0.1.0 (Blender 5.3.1)`** -> `Bevel 0.2 (Blender 5.3.1)` -> `Bevel 0.3 (Blender 5.4)`.

## Bevel 0.1.0 — Current Release

### Core & Compatibility
- Isolated `bevel_*` Cycles fork on **Blender 5.3.1** (`v5.3.1`, `6dba84d904e6`, plus 7 cherry-picked upstream Cycles fixes) with zero custom `.blend` DNA so files round-trip cleanly with stock Blender 5.3.1.
- Clean Cycles UI with a top-level `Bevel` panel, one-click `Stock Cycles` fallback, collapsed overrides drawer, read-only `Scene Check`, and privacy-safe `Copy System Info`.
- Pure FOSS binary distribution (optional runtime detection of a user-installed NVIDIA CUDA Toolkit for NVRTC), isolated branding and config directory, and Windows x64 prebuilt binaries (Linux/macOS build from source).

### Rendering, Sampling & Scheduling
- Runtime CUDA/OptiX shader specialization via user-installed NVRTC with `.bvcs` disk caching, local-memory spill reduction, and SVM folding / compact Principled BSDF passes.
- Direct unoccluded shadow writes, VRAM-adaptive wavefront path pool, perceptual and shallow-DoF adaptive sampling, opt-in budget-aware adaptive sampling, balanced untiled rendering, and automatic per-frame animated seed.
- Fast cut-out shadows (`bevel_omm`), automatic window portals, opt-in multi-GPU adaptive work-stealing, plus opt-in turbo transport, fast volume indirect, bounded VNDF GGX, and specular-preserving smart clamp.

### Denoising, Upscaling & Viewport
- GPU-resident Smart Upscale (anti-ringed Lanczos-3 + AMD FidelityFX FSR 1.0 RCAS under MIT) for Quality (67%) and Performance (50%) modes, plus NVIDIA OptiX 2x upscaling and full-res Vector pass rescaling.
- Bump-normal OIDN guide pass for micro-detail preservation in final renders and interactive viewports.
- Native Temporal Animation Denoising (`Render Temporal Animation`, `BOTH` mode) with configurable radius, disk cache, and optional background overlap.
- Fast camera-only interactive viewport sync with center-priority early sampling, plus Apple MetalFX viewport denoising on macOS 26+ Apple Silicon (source builds).

### Memory & Lookdev Tools
- 1-channel grayscale texture packing, pressure-triggered mip/tile streaming for packed images, compact mesh attributes, slimmer `shadow_isect` buffers, Persistent Data transient cleanup, GPU image deduplication, and opt-in F12/viewport auto-evict.
- Interactive Light Mixer, per-light/world contribution multipliers and shadow opacity, built-in `Reinhard` view transform, clean glass shadows, ray-free round edges, one-switch adaptive displacement, and instant viewport Clay/Wireframe lookdev overrides.

## Planned

### Bevel 0.2 — Upscaling, Viewer & Platform Polish
- **Intel OIDN 3** upscaling and denoising as a cross-platform Smart Upscale backend.
- A/B snapshot comparison and lightweight post controls in the render viewer.
- Additional opt-in lookdev tools (procedural anti-tiling, parametric SDR/HDR display transform).
- Broader HIP and oneAPI backend parity, plus automated Linux and macOS release builds.

### Bevel 0.3 — Blender 5.4 Rebase
- Rebase the `bevel_*` Cycles stack onto upstream Blender 5.4 while keeping zero-DNA `.blend` compatibility and `Stock Cycles` fallback.

## Out of Scope

To keep upstream rebases manageable, Bevel intentionally does not:
- Fork Blender's modeling, sculpting, rigging, Grease Pencil, Geometry Nodes, or Video Sequencer subsystems.
- Break stock `.blend` compatibility with custom DNA structs.
- Bundle proprietary third-party SDKs or non-GPL binaries.
