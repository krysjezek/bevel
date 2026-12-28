# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end Blender Python test suite for BV-LT02 (Interactive Light Mixer + Per-Group Denoising).

Verifies:
1. Auto Light Groups -> Sync -> Compositor graph build (`Bevel Light Mixer` node group).
2. Per-group OIDN denoising render on CPU with `bevel_light_mixer_denoise = True`.
3. Live compositor remix updates (gain, color tint, mute, solo, reset) on `LM_Mult_*` sockets.
4. Apply-to-Scene round-trip writes energy/color/mute back to scene lights and resets sliders.
5. Exact Stock Cycles bit-identical fallback (`bevel_mode = 'STOCK'`, CPU `max_abs == 0.0`).
6. GPU per-group denoising smoke check on available CUDA / OPTIX / METAL backends.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import traceback

import bpy
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check


def _reset_scene(
    res_x: int = 48,
    res_y: int = 48,
    samples: int = 8,
    *,
    multilayer: bool = False,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    if multilayer and hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
        scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER' if multilayer else 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.use_guiding = False
    scene.cycles.seed = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.shading_system = False
    scene.render.use_compositing = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0
    scene.world = world
    return scene


def _configure_bevel_isolated(
    scene: bpy.types.Scene,
    mode: str,
    *,
    light_mixer_denoise: bool = False,
    use_denoising: bool = False,
) -> None:
    """Isolate BV-LT02 by turning off unrelated Bevel overrides."""
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = use_denoising
    if hasattr(c, "bevel_light_mixer_denoise"):
        c.bevel_light_mixer_denoise = light_mixer_denoise
    if mode == 'BEVEL':
        for attr in (
            "bevel_adaptive_budget",
            "bevel_path_pool",
            "bevel_denoise_bump_normal",
            "bevel_temporal",
            "bevel_animated_seed",
            "bevel_balanced_tiles",
            "bevel_pipe_vram_hygiene",
            "bevel_pipe_auto_evict",
            "bevel_pipe_image_dedupe",
            "bevel_omm",
            "bevel_bounded_vndf",
        ):
            if hasattr(c, attr):
                setattr(c, attr, False)


def _add_camera(scene: bpy.types.Scene, location, rotation_euler) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    cam_obj.rotation_euler = rotation_euler
    scene.camera = cam_obj
    return cam_obj


def _add_plane(scene: bpy.types.Scene, name: str, size: float, location, mat=None) -> bpy.types.Object:
    half = size * 0.5
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(
        [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)],
        [],
        [(0, 1, 2, 3)],
    )
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_box(
    scene: bpy.types.Scene,
    name: str,
    sx: float,
    sy: float,
    sz: float,
    location,
    mat=None,
) -> bpy.types.Object:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 4, 7, 3), (1, 2, 6, 5),
    ]
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _make_diffuse_mat(name: str, color=(0.8, 0.8, 0.8, 1.0)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = color
    nt.links.new(diff.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _build_light_mixer_scene(
    *,
    mode: str = 'BEVEL',
    use_denoising: bool = True,
    light_mixer_denoise: bool = True,
    multilayer: bool = False,
    samples: int = 8,
):
    scene = _reset_scene(res_x=48, res_y=48, samples=samples, multilayer=multilayer)
    _configure_bevel_isolated(
        scene,
        mode,
        use_denoising=use_denoising,
        light_mixer_denoise=light_mixer_denoise,
    )
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'

    _add_camera(scene, (0.0, -4.5, 2.5), (math.radians(60.0), 0.0, 0.0))
    floor_mat = _make_diffuse_mat("FloorMat", (0.75, 0.75, 0.75, 1.0))
    _add_plane(scene, "Floor", 8.0, (0.0, 0.0, 0.0), floor_mat)
    box_mat = _make_diffuse_mat("BoxMat", (0.6, 0.3, 0.25, 1.0))
    _add_box(scene, "HeroBox", 1.0, 1.0, 1.0, (0.0, 0.0, 0.5), box_mat)

    key_data = bpy.data.lights.new("KeyLight", type='AREA')
    key_data.energy = 100.0
    key_data.color = (1.0, 0.9, 0.8)
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.location = (-2.0, -2.0, 3.0)

    fill_data = bpy.data.lights.new("FillLight", type='POINT')
    fill_data.energy = 40.0
    fill_data.color = (0.7, 0.85, 1.0)
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_obj.location = (2.5, -1.5, 2.0)

    return scene, key_obj, key_data, fill_obj, fill_data


def _render_to_array(scene: bpy.types.Scene, backend: str = 'CPU') -> np.ndarray:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = str(Path(tmpdir) / "render.exr")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(out_path, check_existing=False)
        try:
            w, h = img.size
            arr = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            return arr.reshape((h, w, 4))[:, :, :3].copy()
        finally:
            bpy.data.images.remove(img)


def test_light_mixer_workflow() -> None:
    """Verify Auto Light Groups, per-group denoising, live compositor remix, and Apply-to-Scene."""
    print("[BV-LT02] Testing Interactive Light Mixer workflow + per-group denoising...")

    scene, key_obj, key_data, fill_obj, _fill_data = _build_light_mixer_scene(
        mode='BEVEL',
        use_denoising=True,
        light_mixer_denoise=True,
        multilayer=True,
        samples=8,
    )

    # 1. Auto Light Groups
    res = bpy.ops.bevel.light_mixer_auto_groups()
    assert 'FINISHED' in res
    lg_names = [lg.name for lg in bpy.context.view_layer.lightgroups]
    assert "KeyLight" in lg_names and "FillLight" in lg_names and "World" in lg_names, (
        f"Missing expected lightgroups: {lg_names}"
    )
    assert key_obj.lightgroup == "KeyLight"
    assert fill_obj.lightgroup == "FillLight"
    assert scene.world.lightgroup == "World"
    assert len(scene.bevel_light_mixer_groups) == len(lg_names)
    assert scene.compositing_node_group is not None
    expected_group_name = f"Bevel Light Mixer ({scene.name})"
    assert expected_group_name in bpy.data.node_groups, (
        f"Missing scene-namespaced node group {expected_group_name!r}; got {list(bpy.data.node_groups.keys())}"
    )

    # 2. Render with Light Mixer denoising enabled (verify render completes cleanly with OIDN CPU)
    bevel_device_check.enable_device(scene, 'CPU')
    with tempfile.TemporaryDirectory() as tmpdir:
        exr_path = str(Path(tmpdir) / "light_mixer.exr")
        scene.render.filepath = exr_path
        bpy.ops.render.render(write_still=True)
        assert Path(exr_path).exists() and Path(exr_path).stat().st_size > 0

    # 3. Live remix updates compositor multiply sockets directly
    key_item = next(g for g in scene.bevel_light_mixer_groups if g.name == "KeyLight")
    fill_item = next(g for g in scene.bevel_light_mixer_groups if g.name == "FillLight")
    key_item.gain = 2.5
    key_item.color = (1.0, 0.5, 0.25)
    fill_item.mute = True

    lm_group = bpy.data.node_groups[expected_group_name]
    def _find_mult(lg_name: str):
        for n in lm_group.nodes:
            if n.get("bevel_lightgroup") == lg_name:
                return n
        return lm_group.nodes[f"LM_Mult_{lg_name}"]

    key_mult = _find_mult("KeyLight")
    fill_mult = _find_mult("FillLight")
    key_b = [s for s in key_mult.inputs if s.name == "B" and s.type == 'RGBA'][0].default_value
    fill_b = [s for s in fill_mult.inputs if s.name == "B" and s.type == 'RGBA'][0].default_value
    assert abs(key_b[0] - 2.5) < 1e-4 and abs(key_b[1] - 1.25) < 1e-4 and abs(key_b[2] - 0.625) < 1e-4, (
        f"Unexpected KeyLight compositor mult: {tuple(key_b)}"
    )
    assert fill_b[0] == 0.0 and fill_b[1] == 0.0 and fill_b[2] == 0.0, (
        f"Expected muted FillLight mult (0,0,0), got {tuple(fill_b)}"
    )

    # 3b. Solo and Reset behavior
    fill_item.mute = False
    key_item.solo = True
    fill_b_solo = [s for s in fill_mult.inputs if s.name == "B" and s.type == 'RGBA'][0].default_value
    assert fill_b_solo[0] == 0.0 and fill_b_solo[1] == 0.0 and fill_b_solo[2] == 0.0, (
        f"Expected non-solo FillLight mult (0,0,0), got {tuple(fill_b_solo)}"
    )
    res_reset = bpy.ops.bevel.light_mixer_reset()
    assert 'FINISHED' in res_reset
    assert abs(key_item.gain - 1.0) < 1e-6 and not key_item.solo and not fill_item.mute
    key_b_reset = [s for s in key_mult.inputs if s.name == "B" and s.type == 'RGBA'][0].default_value
    assert abs(key_b_reset[0] - 1.0) < 1e-4 and abs(key_b_reset[1] - 1.0) < 1e-4 and abs(key_b_reset[2] - 1.0) < 1e-4

    # 4. Apply-to-Scene round-trip writes energy/color/mute back to lights and resets sliders
    key_item.gain = 2.5
    key_item.color = (1.0, 0.5, 0.25)
    fill_item.mute = True
    orig_key_energy = key_data.energy
    orig_key_color = tuple(key_data.color)
    res_apply = bpy.ops.bevel.light_mixer_apply_to_scene()
    assert 'FINISHED' in res_apply
    assert abs(key_data.energy - orig_key_energy * 2.5) < 1e-3, (
        f"Expected KeyLight energy {orig_key_energy * 2.5}, got {key_data.energy}"
    )
    assert abs(key_data.color[0] - orig_key_color[0] * 1.0) < 1e-3
    assert abs(key_data.color[1] - orig_key_color[1] * 0.5) < 1e-3
    assert abs(key_data.color[2] - orig_key_color[2] * 0.25) < 1e-3
    assert not key_obj.hide_render
    assert fill_obj.hide_render
    assert abs(key_item.gain - 1.0) < 1e-6 and not fill_item.mute
    print("  Light Mixer auto-groups, denoising render, live remix, solo/reset, and Apply-to-Scene OK!")


def test_stock_fallback_and_gpu_smoke() -> None:
    """Verify Stock mode ignores Light Mixer denoising (bit-identical) and smoke-test GPU backends."""
    print("[BV-LT02] Testing Stock fallback bit-identity and GPU per-group denoising smoke...")

    def render_stock(light_mixer_denoise: bool) -> np.ndarray:
        scene, *_ = _build_light_mixer_scene(
            mode='STOCK',
            use_denoising=True,
            light_mixer_denoise=light_mixer_denoise,
            multilayer=False,
            samples=8,
        )
        bpy.ops.bevel.light_mixer_auto_groups()
        scene.render.use_compositing = False
        return _render_to_array(scene, 'CPU')

    stock_off = render_stock(False)
    stock_on = render_stock(True)
    max_abs = float(np.max(np.abs(stock_off - stock_on)))
    print(f"  Stock mode fallback CPU max_abs = {max_abs:.9f}")
    assert max_abs == 0.0, f"Stock mode was not bit-identical: max_abs={max_abs}"

    for backend in ("CUDA", "OPTIX", "METAL"):
        gpu_scene, *_ = _build_light_mixer_scene(
            mode='BEVEL',
            use_denoising=True,
            light_mixer_denoise=True,
            multilayer=False,
            samples=8,
        )
        bpy.ops.bevel.light_mixer_auto_groups()
        try:
            bevel_device_check.enable_device(gpu_scene, backend)
        except RuntimeError:
            continue
        gpu_img = _render_to_array(gpu_scene, backend)
        assert np.all(np.isfinite(gpu_img)), f"Non-finite pixels on {backend}"
        mean_val = float(np.mean(gpu_img))
        print(f"  GPU {backend} Light Mixer denoising smoke OK (mean={mean_val:.4f})")
        assert mean_val > 0.001, f"Expected non-black Light Mixer output on {backend}, got {mean_val}"


def main() -> int:
    tests = [
        ("light_mixer_workflow", test_light_mixer_workflow),
        ("stock_fallback_and_gpu_smoke", test_stock_fallback_and_gpu_smoke),
    ]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            print(f"FAIL [{name}]: {exc}")
            traceback.print_exc()
            failed.append(name)

    if failed:
        print(f"BV-LT02 FAILED: {failed}")
        return 1
    print("BV-LT02 ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
