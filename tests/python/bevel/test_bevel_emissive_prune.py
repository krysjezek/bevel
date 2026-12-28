# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-EMISSIVE-PRUNE
"""End-to-end verification suite for BV-EMISSIVE-PRUNE (Phase 7A).

Verifies texture-space zero-emission mesh-light pruning and LightTree luminance weighting:
1. Synthetic 2048-triangle emissive grid with a 90%-black / 10%-bright emissive texture:
   - Both `Principled BSDF` (`needs_sentinel=false`) and standalone `Emission` (`needs_sentinel=true`).
   - Both `use_light_tree=True` and `use_light_tree=False` (light distribution).
   - Verifies `>= 80%` of emissive mesh triangles are pruned in `--debug-cycles` log in Bevel mode.
   - Verifies Stock mode (`bevel_mode='STOCK'`) and `BEVEL_DISABLE_EMISSIVE_PRUNE=1` do not prune.
   - Verifies unbiased mean-luma parity (`|mean_signed_luma| < 0.5%`) vs Stock.
   - Verifies strictly lower noise RMSE vs Stock at matched low SPP (`16` SPP).
2. CPU Stock mode bit-identity (`max_abs == 0.0`) with and without `BEVEL_DISABLE_EMISSIVE_PRUNE=1`.

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_emissive_prune.py -- [--device OPTIX|CUDA|CPU]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback

import bpy
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics as M

_PRUNE_LOG_RE = re.compile(
    r"Bevel Emissive-Prune:\s+pruned\s+(\d+)\s*/\s*(\d+)\s+zero-emission mesh triangles"
)


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _luma_rmse(img: np.ndarray, ref: np.ndarray) -> float:
    diff = M.luma709(img).astype(np.float64) - M.luma709(ref).astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def _isolated_env(work_dir: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("BEVEL_DISABLE_EMISSIVE_PRUNE", None)
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if extra_env:
        env.update(extra_env)
    return env


_CHILD_SCENE_SCRIPT = r"""
import math
import sys
import bpy
import numpy as np

_SCRIPT_DIR = {script_dir!r}
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check


def _build_scene(shader_kind: str, use_light_tree: bool, mode: str, backend: str, samples: int, res: int) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False

    c = scene.cycles
    c.bevel_mode = mode
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.use_light_tree = use_light_tree
    c.seed = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.shading_system = False

    bevel_device_check.enable_device(scene, backend)

    # Dark world so the textured emissive mesh provides 100% of scene illumination.
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0
    scene.world = world

    # 256x256 texture: ~10% bright square in [0..79]x[0..79], 90% strictly black (0, 0, 0, 1).
    tex_w, tex_h = 256, 256
    img = bpy.data.images.new("EmissiveSparse90", width=tex_w, height=tex_h, alpha=True, float_buffer=False)
    arr = np.zeros((tex_h, tex_w, 4), dtype=np.float32)
    arr[:, :, 3] = 1.0
    arr[0:80, 0:80, 0] = 1.0
    arr[0:80, 0:80, 1] = 0.92
    arr[0:80, 0:80, 2] = 0.78
    img.pixels.foreach_set(arr.ravel())
    img.pack()

    # Emissive 32x32 grid (2048 triangles) overhead, facing down toward the receiver floor.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=33, y_subdivisions=33, size=4.0, location=(0.0, 0.0, 2.2))
    emitter = bpy.context.active_object
    emitter.name = "EmissivePanel"
    emitter.rotation_euler = (math.pi, 0.0, 0.0)

    em_mat = bpy.data.materials.new("EmissiveSparseMat")
    em_mat.use_nodes = True
    nt = em_mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = 'CLIP'
    tex.interpolation = 'Linear'

    if shader_kind == "principled":
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.04, 0.04, 0.04, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
        bsdf.inputs["Emission Strength"].default_value = 30.0
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    elif shader_kind == "emission":
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 30.0
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    else:
        raise ValueError(f"Unknown shader_kind: {{shader_kind}}")

    emitter.data.materials.append(em_mat)

    # Matte receiver floor + sphere to measure direct illumination bias and variance.
    floor_mat = bpy.data.materials.new("ReceiverMat")
    floor_mat.use_nodes = True
    f_bsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
    if f_bsdf is not None:
        f_bsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.72, 1.0)
        f_bsdf.inputs["Roughness"].default_value = 0.9

    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.data.materials.append(floor_mat)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.55, location=(0.0, 0.0, 0.55))
    sphere = bpy.context.active_object
    sphere.data.materials.append(floor_mat)

    # Camera looking at the receiver floor, sphere, and part of the overhead emissive panel.
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 28.0
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -4.2, 1.65)
    cam.rotation_euler = (math.radians(74.0), 0.0, 0.0)
    scene.camera = cam

    return scene


scene = _build_scene(
    shader_kind={shader_kind!r},
    use_light_tree={use_light_tree!r},
    mode={mode!r},
    backend={backend!r},
    samples={samples!r},
    res={res!r},
)
scene.render.filepath = {out_path!r}
bpy.ops.render.render(write_still=True)
"""


def _render_via_child(
    work_dir: Path,
    *,
    shader_kind: str,
    use_light_tree: bool,
    mode: str,
    backend: str,
    samples: int,
    res: int = 128,
    extra_env: dict[str, str] | None = None,
) -> tuple[np.ndarray, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    lt_tag = "lt1" if use_light_tree else "lt0"
    tag = f"{shader_kind}_{lt_tag}_{mode}_{backend}_{samples}spp"
    out_path = work_dir / f"{tag}.exr"
    script_path = work_dir / f"{tag}.py"
    script_path.write_text(
        _CHILD_SCENE_SCRIPT.format(
            script_dir=_SCRIPT_DIR,
            shader_kind=shader_kind,
            use_light_tree=use_light_tree,
            mode=mode,
            backend=backend,
            samples=samples,
            res=res,
            out_path=str(out_path),
        ),
        encoding="utf-8",
    )
    cmd = [
        bpy.app.binary_path,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--debug-cycles",
        "--python",
        str(script_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env=_isolated_env(work_dir, extra_env=extra_env),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child render failed ({tag}, rc={proc.returncode}):\n{proc.stdout[-4000:]}"
        )
    if not out_path.exists():
        raise RuntimeError(f"Expected output EXR missing: {out_path}")
    return M.read_exr_rgb(out_path), proc.stdout


def _parse_prune_counts(log: str) -> tuple[int, int] | None:
    m = _PRUNE_LOG_RE.search(log)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def test_emissive_prune_case(
    backend: str, work_dir: Path, *, shader_kind: str, use_light_tree: bool
) -> None:
    lt_label = "LightTree=ON" if use_light_tree else "LightTree=OFF"
    label = f"{backend}/{shader_kind}/{lt_label}"
    print(f"[{label}] Verifying pruning log, unbiased parity, and variance reduction", flush=True)

    # 1. Matched low-SPP (16 SPP) Stock vs Bevel for variance reduction check + log check.
    stock_low, stock_log = _render_via_child(
        work_dir,
        shader_kind=shader_kind,
        use_light_tree=use_light_tree,
        mode="STOCK",
        backend=backend,
        samples=16,
    )
    bevel_low, bevel_log = _render_via_child(
        work_dir,
        shader_kind=shader_kind,
        use_light_tree=use_light_tree,
        mode="BEVEL",
        backend=backend,
        samples=16,
    )

    assert _parse_prune_counts(stock_log) is None, (
        f"[{label}] Stock mode unexpectedly logged Bevel Emissive-Prune!"
    )
    counts = _parse_prune_counts(bevel_log)
    assert counts is not None, (
        f"[{label}] Expected 'Bevel Emissive-Prune: pruned ...' in Bevel log; tail:\n"
        f"{bevel_log[-2500:]}"
    )
    pruned, total = counts
    ratio = float(pruned) / float(max(total, 1))
    assert ratio >= 0.80, (
        f"[{label}] Expected >= 80% triangles pruned, got {pruned}/{total} ({100.0 * ratio:.1f}%)"
    )
    print(f"  OK {label} pruned {pruned}/{total} ({100.0 * ratio:.1f}%)", flush=True)

    # 2. High-SPP reference (256 SPP Bevel & 128 SPP Stock) for unbiased mean-luma parity & RMSE.
    ref_bevel, _ = _render_via_child(
        work_dir,
        shader_kind=shader_kind,
        use_light_tree=use_light_tree,
        mode="BEVEL",
        backend=backend,
        samples=256,
    )
    ref_stock, _ = _render_via_child(
        work_dir,
        shader_kind=shader_kind,
        use_light_tree=use_light_tree,
        mode="STOCK",
        backend=backend,
        samples=128,
    )

    M.assert_finite_nonblack(ref_stock, f"{label} stock_ref")
    M.assert_finite_nonblack(ref_bevel, f"{label} bevel_ref")
    M.assert_finite_nonblack(stock_low, f"{label} stock_16spp")
    M.assert_finite_nonblack(bevel_low, f"{label} bevel_16spp")

    luma_bias_pct = _mean_signed_luma_pct(ref_bevel, ref_stock)
    assert abs(luma_bias_pct) < 0.5, (
        f"FAIL {label}: |luma_bias|={abs(luma_bias_pct):.4f}% >= 0.5% "
        f"(signed={luma_bias_pct:+.4f}%)"
    )
    print(f"  OK {label} mean_luma_bias={luma_bias_pct:+.4f}% (< 0.5%)", flush=True)

    rmse_stock = _luma_rmse(stock_low, ref_bevel)
    rmse_bevel = _luma_rmse(bevel_low, ref_bevel)
    assert rmse_bevel < rmse_stock, (
        f"FAIL {label}: expected lower noise RMSE in Bevel at 16 SPP, got "
        f"bevel_rmse={rmse_bevel:.6f} >= stock_rmse={rmse_stock:.6f}"
    )
    print(
        f"  OK {label} 16-SPP RMSE: stock={rmse_stock:.5f} -> bevel={rmse_bevel:.5f} "
        f"({rmse_stock / max(rmse_bevel, 1e-12):.2f}x cleaner)",
        flush=True,
    )


def test_kill_switch_and_cpu_stock_off_identity(work_dir: Path) -> None:
    print("[CPU] Verifying BEVEL_DISABLE_EMISSIVE_PRUNE=1 kill-switch and Stock bit-identity", flush=True)
    _, disabled_log = _render_via_child(
        work_dir / "kill_switch",
        shader_kind="principled",
        use_light_tree=True,
        mode="BEVEL",
        backend="CPU",
        samples=8,
        res=64,
        extra_env={"BEVEL_DISABLE_EMISSIVE_PRUNE": "1"},
    )
    assert _parse_prune_counts(disabled_log) is None, (
        "FAIL BEVEL_DISABLE_EMISSIVE_PRUNE=1 did not disable emissive pruning!"
    )

    stock_a, _ = _render_via_child(
        work_dir / "stock_a",
        shader_kind="principled",
        use_light_tree=True,
        mode="STOCK",
        backend="CPU",
        samples=16,
        res=64,
    )
    stock_b, _ = _render_via_child(
        work_dir / "stock_b",
        shader_kind="principled",
        use_light_tree=True,
        mode="STOCK",
        backend="CPU",
        samples=16,
        res=64,
        extra_env={"BEVEL_DISABLE_EMISSIVE_PRUNE": "1"},
    )
    M.assert_finite_nonblack(stock_a, "CPU/stock_a")
    M.assert_finite_nonblack(stock_b, "CPU/stock_b")
    m_abs = M.max_abs(stock_a, stock_b)
    assert m_abs == 0.0, f"FAIL CPU Stock off_identity: max_abs={m_abs} (expected 0.0)"
    print(f"  OK CPU/stock_off_identity: max_abs={m_abs:.6g}", flush=True)


def _available_backends(requested: str | None) -> list[str]:
    if requested:
        return [requested.upper()]
    found: list[str] = []
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    for dev in ("OPTIX", "CUDA"):
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    if not found:
        found.append("CPU")
    return found


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="E2E test suite for BV-EMISSIVE-PRUNE.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["OPTIX", "CUDA", "CPU"],
        help="Run only on a specific backend (default: all available GPU backends, or CPU).",
    )
    args = parser.parse_args(argv)

    backends = _available_backends(args.device)
    failures: list[str] = []

    cases = (
        ("principled", True),
        ("principled", False),
        ("emission", True),
        ("emission", False),
    )

    with tempfile.TemporaryDirectory(prefix="bevel_emissive_prune_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            for shader_kind, use_light_tree in cases:
                lt_tag = "lt1" if use_light_tree else "lt0"
                name = f"{shader_kind}_{lt_tag}"
                try:
                    test_emissive_prune_case(
                        backend,
                        root / backend / name,
                        shader_kind=shader_kind,
                        use_light_tree=use_light_tree,
                    )
                    print(f"BEVEL_EMISSIVE_PRUNE_PASS {backend}:{name}", flush=True)
                except Exception as exc:
                    failures.append(f"{backend}:{name}: {exc}")
                    print(f"BEVEL_EMISSIVE_PRUNE_FAIL {backend}:{name}: {exc}", flush=True)
                    traceback.print_exc()

        if args.device in (None, "CPU"):
            try:
                test_kill_switch_and_cpu_stock_off_identity(root / "cpu_off_identity")
                print("BEVEL_EMISSIVE_PRUNE_PASS CPU:kill_switch_and_stock_identity", flush=True)
            except Exception as exc:
                failures.append(f"CPU:kill_switch_and_stock_identity: {exc}")
                print(
                    f"BEVEL_EMISSIVE_PRUNE_FAIL CPU:kill_switch_and_stock_identity: {exc}",
                    flush=True,
                )
                traceback.print_exc()

    if failures:
        print(f"BEVEL_EMISSIVE_PRUNE_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_EMISSIVE_PRUNE_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
