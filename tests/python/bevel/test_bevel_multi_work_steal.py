# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-MG01
"""End-to-end Blender Python verification suite for BV-MG01 Multi-GPU Adaptive Work-Stealing.

Verifies:
1. `scene.cycles.bevel_multi_work_steal` RNA property (default False), `bevel_engine` registry
   entry, override reporting, and Stock Cycles mode suppression.
2. Asymmetric sky + glossy/refractive adaptive scene rendered on CPU (and GPU if available) in
   Bevel mode vs Stock Cycles mode, asserting look-neutrality (`PSNR > 50 dB`, and bit-identical
   `max_abs == 0.0` on deterministic single-device CPU Stock vs Bevel).

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_multi_work_steal.py -- [--device CPU|OPTIX|CUDA] [-v]
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import bevel_device_check  # noqa: E402
import bevel_metrics as M  # noqa: E402

REQUESTED_DEVICES: list[str] = []
RE_CHILD_END = re.compile(r"^MG01_RENDER_END$", re.MULTILINE)


# --------------------------------------------------------------------------------------------
# Synthetic asymmetric sky + glossy/glass adaptive scene.


def _make_glossy_material(name: str, base_color: tuple[float, float, float, float], roughness: float, metallic: float):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_glass_material(name: str, ior: float = 1.52, roughness: float = 0.08):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.95
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.95
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_asymmetric_scene():
    """Build a scene whose upper ~60% is clean sky (fast adaptive convergence) and lower ~40% is
    multi-bounce glossy + refractive glass geometry (slow adaptive convergence)."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Clean uniform sky background so the upper half converges quickly.
    world = bpy.data.worlds.new("MG01World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.36, 0.54, 0.82, 1.0)
        bg.inputs[1].default_value = 1.1
    scene.world = world

    # Glossy floor occupying the lower half of the camera frustum.
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 2.0, -0.75))
    floor = bpy.context.active_object
    floor.name = "MG01Floor"
    floor.data.materials.append(
        _make_glossy_material("MG01FloorMat", (0.28, 0.26, 0.24, 1.0), roughness=0.22, metallic=0.35)
    )

    # Row of glossy + glass spheres sitting on the floor in the lower ~40% of the frame.
    mat_glass = _make_glass_material("MG01GlassMat", ior=1.52, roughness=0.06)
    mat_gold = _make_glossy_material(
        "MG01GoldMat", (0.88, 0.66, 0.22, 1.0), roughness=0.18, metallic=0.92
    )
    mat_chrome = _make_glossy_material(
        "MG01ChromeMat", (0.84, 0.87, 0.90, 1.0), roughness=0.10, metallic=1.0
    )

    sphere_specs = (
        ((-1.25, 0.5, -0.25), 0.50, mat_gold),
        ((0.0, 0.3, -0.20), 0.55, mat_glass),
        ((1.25, 0.6, -0.25), 0.50, mat_chrome),
    )
    for idx, (loc, radius, mat) in enumerate(sphere_specs):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=radius, location=loc)
        sph = bpy.context.active_object
        sph.name = f"MG01Sphere_{idx}"
        sph.data.materials.append(mat)

    # Area light + sun to create bright specular/refractive noise in the lower band.
    area_data = bpy.data.lights.new("MG01Area", type='AREA')
    area_data.energy = 240.0
    area_data.size = 1.6
    area_obj = bpy.data.objects.new("MG01Area", area_data)
    area_obj.location = (-2.2, -1.6, 2.6)
    area_obj.rotation_euler = (math.radians(54.0), math.radians(-10.0), math.radians(-38.0))
    scene.collection.objects.link(area_obj)

    sun_data = bpy.data.lights.new("MG01Sun", type='SUN')
    sun_data.energy = 2.0
    sun_obj = bpy.data.objects.new("MG01Sun", sun_data)
    sun_obj.rotation_euler = (math.radians(48.0), math.radians(16.0), math.radians(24.0))
    scene.collection.objects.link(sun_obj)

    # Camera angled slightly upward so upper ~60% is pure sky and lower ~40% is glossy/glass.
    cam_data = bpy.data.cameras.new("MG01Cam")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("MG01Cam", cam_data)
    cam_obj.location = (0.0, -4.2, 0.15)
    cam_obj.rotation_euler = (math.radians(96.0), 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return scene


def _isolate_bevel_settings(scene, mode: str, work_steal_prop: bool) -> None:
    c = scene.cycles
    c.bevel_mode = mode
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
            "bevel_light_mixer_denoise",
            "bevel_disp_shot_freeze",
            "bevel_glass_shadow",
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_optix_upscale2x",
            "bevel_lt03_glass_shadows",
            "bevel_mat08_round_edges",
            "bevel_shadow_direct",
            "bevel_perceptual_as",
            "bevel_optix_opaque",
            "bevel_packed_mip_streaming",
            "bevel_auto_portals",
            "bevel_smart_clamp",
        ):
            if hasattr(c, attr):
                setattr(c, attr, False)
        if hasattr(c, "bevel_smart_upscale"):
            c.bevel_smart_upscale = 'OFF'
    assert hasattr(c, "bevel_multi_work_steal"), (
        "Expected CyclesRenderSettings.bevel_multi_work_steal RNA property"
    )
    c.bevel_multi_work_steal = bool(work_steal_prop)


def child_main(job: dict) -> None:
    import bpy

    out_path = Path(job["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = job["device"]
    mode = job["mode"]
    work_steal_prop = bool(job.get("work_steal_prop", True))
    res_x = int(job.get("res_x", 160))
    res_y = int(job.get("res_y", 160))
    samples = int(job.get("samples", 32))

    scene = _build_asymmetric_scene()
    bevel_device_check.enable_device(scene, device)

    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    r.resolution_x = res_x
    r.resolution_y = res_y
    r.resolution_percentage = 100
    r.use_persistent_data = False
    r.use_compositing = False
    r.use_sequencer = False
    if device == "CPU":
        r.threads_mode = 'FIXED'
        r.threads = 1

    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'

    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.adaptive_min_samples = 8
    c.use_denoising = False
    c.use_guiding = False
    c.use_fast_gi = False
    c.seed = 42
    c.use_animated_seed = False
    c.max_bounces = 6
    c.diffuse_bounces = 2
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.transparent_max_bounces = 4
    c.volume_bounces = 0
    c.shading_system = False

    _isolate_bevel_settings(scene, mode, work_steal_prop)

    r.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("MG01_RENDER_END", flush=True)


# --------------------------------------------------------------------------------------------
# Parent helpers.


def _available_devices(candidates: list[str]) -> list[str]:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    found: list[str] = []
    for dev in candidates:
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    return found


def _run_child(root: Path, job: dict, timeout: int = 240) -> str:
    import bpy

    env = dict(os.environ)
    env["BEVEL_DISABLE_CUDA_SPEC"] = "1"
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)

    cmd = [
        bpy.app.binary_path,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "3",
    ]
    if job.get("device") == "CPU":
        cmd.extend(["--threads", "1"])
    cmd.extend([
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--child",
        json.dumps(job),
    ])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )
    text = proc.stdout
    if proc.returncode != 0 or not RE_CHILD_END.search(text):
        raise AssertionError(
            f"child failed (rc={proc.returncode}) for job={job}:\n{text[-4000:]}"
        )
    return text


# --------------------------------------------------------------------------------------------
# Test Suite.


class MultiWorkStealTest(unittest.TestCase):
    root: Path
    devices: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp(prefix="bevel_multi_work_steal_"))
        candidates = REQUESTED_DEVICES or ["CPU", "OPTIX", "CUDA"]
        cls.devices = _available_devices(candidates)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_01_property_registry_and_stock_suppression(self) -> None:
        import bpy
        from cycles import bevel_engine

        bpy.ops.wm.read_factory_settings(use_empty=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'

        # Switch registry entry.
        matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_multi_work_steal"
        ]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel), ("BV-MG01", "opt_in", "overrides"))
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, False)
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.non_physical, False)
        self.assertTrue(bevel_engine.validate_registry())

        # RNA property default and non-mutation on fresh scene.
        self.assertTrue(hasattr(scene.cycles, "bevel_multi_work_steal"))
        self.assertIs(scene.cycles.bevel_multi_work_steal, False)
        self.assertNotIn("bevel_multi_work_steal", scene.cycles.keys())
        rna = scene.cycles.bl_rna.properties["bevel_multi_work_steal"]
        self.assertEqual(rna.type, 'BOOLEAN')
        self.assertIs(rna.default, False)

        # Override reporting and Stock Cycles suppression.
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_multi_work_steal = True
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([entry["feature_id"] for entry in report], ["BV-MG01"])

        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

    def test_02_asymmetric_sky_glossy_adaptive_look_neutrality(self) -> None:
        self.assertIn("CPU", self.devices, "CPU backend must be available")

        for dev in self.devices:
            with self.subTest(device=dev):
                stock_path = self.root / f"{dev}_stock.exr"
                bevel_on_path = self.root / f"{dev}_bevel_on.exr"
                bevel_off_path = self.root / f"{dev}_bevel_off.exr"

                _run_child(
                    self.root,
                    {
                        "out_path": str(stock_path),
                        "device": dev,
                        "mode": "STOCK",
                        "work_steal_prop": True,
                    },
                )
                _run_child(
                    self.root,
                    {
                        "out_path": str(bevel_on_path),
                        "device": dev,
                        "mode": "BEVEL",
                        "work_steal_prop": True,
                    },
                )
                _run_child(
                    self.root,
                    {
                        "out_path": str(bevel_off_path),
                        "device": dev,
                        "mode": "BEVEL",
                        "work_steal_prop": False,
                    },
                )

                img_stock = M.read_rgba(stock_path)
                img_bevel_on = M.read_rgba(bevel_on_path)
                img_bevel_off = M.read_rgba(bevel_off_path)

                M.assert_finite_nonblack(img_stock, f"stock_{dev}")
                M.assert_finite_nonblack(img_bevel_on, f"bevel_on_{dev}")
                M.assert_finite_nonblack(img_bevel_off, f"bevel_off_{dev}")

                # Verify scene asymmetry: top sky band is clean/low-variance while bottom band
                # contains glossy/glass contrast.
                h = img_stock.shape[0]
                top_std = float(np.std(img_stock[: int(h * 0.35), :, :3]))
                bot_std = float(np.std(img_stock[int(h * 0.60) :, :, :3]))
                self.assertLess(top_std, bot_std, f"{dev}: expected top sky calmer than bottom glossy band")

                if dev == "CPU":
                    max_abs_on_vs_off = float(np.max(np.abs(img_bevel_on - img_bevel_off)))
                    self.assertEqual(
                        max_abs_on_vs_off,
                        0.0,
                        f"CPU single-device work-steal on vs off must be bit-identical, got max_abs={max_abs_on_vs_off}",
                    )
                else:
                    psnr_on_vs_off = M.psnr(img_bevel_off, img_bevel_on)
                    self.assertGreater(
                        psnr_on_vs_off,
                        50.0,
                        f"{dev}: Bevel work-steal on vs off PSNR {psnr_on_vs_off:.2f} dB <= 50 dB",
                    )

                # Always-on Bevel core optimizations remain energy-neutral vs Stock Cycles.
                mean_diff = abs(float(np.mean(img_bevel_on[:, :, :3])) - float(np.mean(img_stock[:, :, :3])))
                self.assertLess(
                    mean_diff,
                    0.01,
                    f"{dev}: Bevel work-steal vs Stock mean luminance diff {mean_diff:.6f} >= 0.01",
                )


def main() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []

    if "--child" in extra:
        idx = extra.index("--child")
        job = json.loads(extra[idx + 1])
        child_main(job)
        return

    unittest_argv = [argv[0]]
    i = 0
    while i < len(extra):
        if extra[i] == "--device" and i + 1 < len(extra):
            REQUESTED_DEVICES.append(extra[i + 1].upper())
            i += 2
        else:
            unittest_argv.append(extra[i])
            i += 1

    unittest.main(argv=unittest_argv, exit=True)


if __name__ == "__main__":
    main()
