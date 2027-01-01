# Contributing to Bevel

Bevel is a focused Cycles rendering fork of Blender 5.3.1. Keeping the diff against upstream small, isolated, and easy to rebase is the main priority.

## Scope

Bevel focuses on **Cycles rendering speed, denoising, displacement, material/lighting craft, and VRAM reliability**. Check [ROADMAP.md](ROADMAP.md) before opening PRs outside Cycles.

General Blender or Cycles bug fixes should be written cleanly so they can also be contributed upstream to `projects.blender.org`.

## Getting the Source

Clone without GitHub LFS smudge so upstream Blender's binary LFS data is pulled directly from `projects.blender.org`:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/krysjezek/bevel.git
cd bevel
make update
```

Use branch names like `bevel/<topic>` for feature work.

## Code Guidelines

1. **Keep diffs isolated:** Put new engine code in dedicated `bevel_*` files (`intern/cycles/kernel/.../bevel_*.h`, `intern/cycles/blender/addon/bevel_*.py`, etc.). Keep hooks in upstream files minimal and wrapped with `/* BEVEL: ... begin */` / `/* BEVEL: ... end */` (or `# BEVEL: ...` in Python/CMake).
2. **`bevel_` prefix:** Use `bevel_` for new RNA properties, sockets, kernel struct members, symbols, and files (`scene.cycles.bevel_*`, `material.cycles.bevel_*`, `light.cycles.bevel_*`).
3. **No new `.blend` DNA:** Do not modify `source/blender/makesdna/` for Bevel settings. Store settings as RNA/ID properties so `.blend` files open cleanly in stock Blender 5.3.1.
4. **`Stock Cycles` fallback:** Gate every engine change so `Stock Cycles` mode disables Bevel hooks and matches a stock Cycles build from the same base/toolchain (`v5.3.1` + listed upstream Cycles fixes) on CPU and stays within the GPU repeat floor.
5. **Cross-platform kernels:** Use Cycles device macros (`ccl_device`, `ccl_private`, `safe_*`) so core code compiles across CUDA, OptiX, Metal, and CPU. Gate hardware-specific paths cleanly with fallbacks.

## Licensing & Assets

CI checks every PR for the following:

- **No proprietary SDKs or binaries:** Do not commit NVIDIA DLSS DLLs/headers, OptiX SDK headers/binaries, NVIDIA RTXDI code, or any GPL-incompatible code.
- **Clean test assets:** Test scenes should be generated in Python or use verified CC0 / self-authored assets. Do not commit commercial textures, HDRIs, or third-party `.blend` files.
- **Branding:** Do not reintroduce Blender Foundation logos or point Bevel support/issue links at `projects.blender.org`.
