## Summary

<!-- Briefly describe what this PR changes and why. -->

## Testing

- [ ] C++ unit tests (`ctest`) pass
- [ ] `Stock Cycles` mode stays unaffected (CPU matches Blender 5.3.1, GPU stays within repeat floor)
- [ ] Cross-platform builds / kernel macros checked (CUDA, OptiX, Metal, CPU)

## Checklist

- [ ] New engine code lives in `bevel_*` files with minimal `/* BEVEL: ... */` hooks in upstream files
- [ ] No new `.blend` DNA (`source/blender/makesdna/` untouched; ID properties only)
- [ ] No proprietary SDKs/binaries or non-CC0 test assets added
