# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B2-1: first-hit bump normal denoise guide (`scene.cycles.bevel_denoise_bump_normal`).

CPU renders (16 threads, 128 x 128, 16 spp, seed 0, OpenImageDenoise with Albedo + Normal,
Denoising Data and Normal passes stored), read back from a multilayer EXR.

Scene A: a camera-facing smooth bumped metal plane (Principled metallic 1, roughness 0.1, noise bump
scale 300, strength 0.15) reflecting a flat diffuse grey backdrop behind the camera, so stock's
followed normal is the backdrop's near-constant normal.
Scene B: an unbumped chrome sphere (roughness 0.0) reflecting a checker plane.
Scene C: scene A's metal cut out by a checker mask (Principled Alpha, or a Transparent BSDF mix)
over a diffuse floor.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bevel_metrics  # noqa: E402

RES = 128
SPP = 16
THREADS = 16
SEED = 0
# Bump node distance (metres): with noise scale 300 and strength 0.15 most bumped normals tilt
# well past the 4-degree full-open point of the bump gate (at 0.01 the typical tilt is ~3 degrees
# and too many samples stay below the 2-degree capture point for a clean correlation).
BUMP_DISTANCE = 0.05

DENOISING_PASSES = ("Denoising Normal", "Denoising Albedo", "Denoising Depth")


def _new_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = RES
    scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = THREADS
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'Standard'

    c = scene.cycles
    c.device = 'CPU'
    c.samples = SPP
    c.use_adaptive_sampling = False
    c.seed = SEED
    c.use_animated_seed = False
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.denoising_prefilter = 'ACCURATE'

    view_layer = scene.view_layers[0]
    view_layer.use_pass_normal = True
    view_layer.cycles.denoising_store_passes = True
    view_layer.cycles.use_denoising = True

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.2, 0.2, 0.2, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world
    return scene


def _camera(scene, loc, target, lens=50.0):
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    scene.camera = cam
    return cam


def _plane(name, location, rotation, size, mat):
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def _diffuse_mat(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _metal_mat(name, roughness, bump):
    """Principled metal. `bump`: None, 'SURFACE' (Bump node -> Normal) or 'DISPLACEMENT' (the
    same noise through the output's Displacement socket, method Bump)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if bump is None:
        return mat
    # Noise scale 300 over object coordinates (metres): ~3 mm cells, a few pixels each on the
    # 15 cm plane of `build_bumped_plane`, so the bump is resolved at 128 x 128.
    coords = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 300.0
    nt.links.new(coords.outputs["Object"], noise.inputs["Vector"])
    if bump == 'SURFACE':
        node = nt.nodes.new("ShaderNodeBump")
        node.inputs["Strength"].default_value = 0.15
        node.inputs["Distance"].default_value = BUMP_DISTANCE
        nt.links.new(noise.outputs["Fac"], node.inputs["Height"])
        nt.links.new(node.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        mat.displacement_method = 'BUMP'
        node = nt.nodes.new("ShaderNodeDisplacement")
        node.inputs["Midlevel"].default_value = 0.5
        # Small-slope equivalent of the Bump node above (strength x distance).
        node.inputs["Scale"].default_value = 0.15 * BUMP_DISTANCE
        nt.links.new(noise.outputs["Fac"], node.inputs["Height"])
        nt.links.new(node.outputs["Displacement"], out.inputs["Displacement"])
    return mat


def build_bumped_plane(bump='SURFACE') -> bpy.types.Scene:
    """Scene A: camera 0.18 m above a 0.15 x 0.15 m bumped metal plane that fills the frame,
    looking straight down; a 60 x 60 m grey diffuse backdrop 2 m behind the camera faces the
    plane."""
    scene = _new_scene()
    _camera(scene, (0.0, 0.0, 0.18), (0.0, 0.0, 0.0))
    _plane("BumpedMetal", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.15, _metal_mat("Metal", 0.1, bump))
    _plane("Backdrop", (0.0, 0.0, 2.18), (math.pi, 0.0, 0.0), 60.0, _diffuse_mat("Grey", (0.5, 0.5, 0.5)))
    return scene


def _add_cutout(mat, kind):
    """Turn the bumped metal into a checker cut-out (1 cm cells, ~8 px at 128 x 128).
    'ALPHA': Principled Alpha <- checker. 'MIX': Mix Shader(metal, Transparent BSDF) <- checker."""
    nt = mat.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    coords = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    checker.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    checker.inputs["Scale"].default_value = 100.0
    nt.links.new(coords.outputs["Object"], checker.inputs["Vector"])
    if kind == 'ALPHA':
        nt.links.new(checker.outputs["Fac"], bsdf.inputs["Alpha"])
        return
    mix = nt.nodes.new("ShaderNodeMixShader")
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(checker.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def build_bumped_cutout_plane(kind, transparent_shadow=True) -> bpy.types.Scene:
    """Scene A with the bumped metal cut out by a checker mask (`_add_cutout`) over a diffuse
    floor 5 cm below, seen through the holes. `transparent_shadow`: the material's Transparent
    Shadows option (off: the shader has no SD_HAS_TRANSPARENT_SHADOW)."""
    scene = build_bumped_plane('SURFACE')
    metal = bpy.data.materials["Metal"]
    _add_cutout(metal, kind)
    metal.use_transparent_shadow = transparent_shadow
    _plane("Floor", (0.0, 0.0, -0.05), (0.0, 0.0, 0.0), 1.0, _diffuse_mat("Floor", (0.3, 0.3, 0.3)))
    return scene


def build_bumped_plane_fog() -> bpy.types.Scene:
    """Scene A plus a dense scattering fog slab between the camera and the backdrop (z 0.5 to 2.0),
    so rays reflected off the plane scatter in the volume while still writing denoising features.
    Camera rays go down from z = 0.18 and never enter the fog."""
    scene = build_bumped_plane('SURFACE')
    scene.cycles.volume_bounces = 2
    mat = bpy.data.materials.new("Fog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Density"].default_value = 5.0
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 1.25))
    fog = bpy.context.active_object
    fog.name = "Fog"
    fog.scale = (6.0, 6.0, 1.5)
    fog.data.materials.append(mat)
    return scene


def build_chrome_sphere() -> bpy.types.Scene:
    """Scene B: unbumped smooth-shaded chrome sphere above a checker floor."""
    scene = _new_scene()
    _camera(scene, (0.0, -5.0, 1.5), (0.0, 0.0, 0.5))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0, location=(0.0, 0.0, 0.5))
    sphere = bpy.context.active_object
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    sphere.data.materials.append(_metal_mat("Chrome", 0.0, None))

    mat = bpy.data.materials.new("Checker")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (0.05, 0.05, 0.05, 1.0)
    checker.inputs["Color2"].default_value = (0.85, 0.85, 0.85, 1.0)
    checker.inputs["Scale"].default_value = 16.0
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    _plane("CheckerFloor", (0.0, 0.0, -0.5), (0.0, 0.0, 0.0), 20.0, mat)
    return scene


def render_passes(scene, out_path: Path, bevel_mode='BEVEL', bump_normal=False) -> dict[str, np.ndarray]:
    scene.cycles.bevel_mode = bevel_mode
    scene.cycles.bevel_denoise_bump_normal = bump_normal
    img = scene.render.image_settings
    img.media_type = 'MULTI_LAYER_IMAGE'
    img.file_format = 'OPEN_EXR_MULTILAYER'
    img.color_depth = '32'
    img.exr_codec = 'ZIP'
    res = bpy.ops.render.render(write_still=False, scene=scene.name)
    if 'FINISHED' not in res:
        raise RuntimeError(f"render did not finish: {res}")
    bpy.data.images['Render Result'].save_render(str(out_path), scene=scene)
    return bevel_metrics.read_exr_passes(out_path)


def camera_space_normals(scene, world_normals: np.ndarray) -> np.ndarray:
    """Rotate world-space normals into Cycles camera space (Blender camera space with Z flipped,
    as `blender/camera.cpp` builds `cameratoworld`)."""
    rot = scene.camera.matrix_world.to_3x3().normalized().inverted()
    rot = Matrix.Diagonal((1.0, 1.0, -1.0)) @ rot
    m = np.array(rot, dtype=np.float64)
    return world_normals.astype(np.float64) @ m.T


def centred_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a = a[mask].astype(np.float64)
    b = b[mask].astype(np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


class TestBevelDenoiseGuides(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _bump_correlation(self, passes, scene) -> float:
        normal_cam = camera_space_normals(scene, passes["Normal"][..., :3])
        mask = np.linalg.norm(passes["Normal"][..., :3], axis=-1) > 0.5
        self.assertGreater(mask.mean(), 0.95, "the bumped plane must fill the frame")
        return centred_correlation(passes["Denoising Normal"][..., :3], normal_cam, mask)

    def test_bump_normal_follows_bump(self):
        scene = build_bumped_plane('SURFACE')
        on = render_passes(scene, self.tmp / "on.exr", bump_normal=True)
        off = render_passes(scene, self.tmp / "off.exr", bump_normal=False)
        corr_on = self._bump_correlation(on, scene)
        corr_off = self._bump_correlation(off, scene)
        print(f"BV-B2-1 bump correlation: on {corr_on:.4f}, off {corr_off:.4f}")
        self.assertGreaterEqual(corr_on, 0.9)
        self.assertLessEqual(corr_off, 0.5)

    def test_captured_normal_not_doubled_by_volume_scatter(self):
        # A captured sample has written its whole normal at the first hit. The stock volume writer
        # adds a full-weight view-direction normal on the first scatter; after a capture it must
        # not, or the guide grows to |N_bump + (0, 0, -1)| ~ 2 and is pulled toward the view.
        scene = build_bumped_plane_fog()
        on = render_passes(scene, self.tmp / "fog_on.exr", bump_normal=True)
        off = render_passes(scene, self.tmp / "fog_off.exr", bump_normal=False)
        len_on = np.linalg.norm(on["Denoising Normal"][..., :3], axis=-1)
        len_off = np.linalg.norm(off["Denoising Normal"][..., :3], axis=-1)
        print(f"BV-B2-1 fog normal length: on mean {len_on.mean():.4f} max {len_on.max():.4f}, "
              f"off mean {len_off.mean():.4f} max {len_off.max():.4f}")
        # The fog must actually be reached: stock writes the view-direction normal there.
        self.assertGreater(len_off.mean(), 0.5)
        self.assertLessEqual(len_on.mean(), 1.02)
        self.assertLessEqual(len_on.max(), 1.1)
        self.assertGreaterEqual(self._bump_correlation(on, scene), 0.9)
        # The albedo guide still follows the reflection into the fog.
        self.assertEqual(max_abs(on["Denoising Albedo"], off["Denoising Albedo"]), 0.0)

    def test_albedo_guide_unchanged(self):
        # Bit-exact by construction: the Bevel hook writes only the normal; albedo (and depth,
        # roughness, deferral) on every hit, captured or not, comes from the stock surface writer,
        # which only skips its normal write once the sample's normal is captured.
        scene = build_bumped_plane('SURFACE')
        on = render_passes(scene, self.tmp / "on.exr", bump_normal=True)
        off = render_passes(scene, self.tmp / "off.exr", bump_normal=False)
        self.assertEqual(max_abs(on["Denoising Albedo"], off["Denoising Albedo"]), 0.0)

    def test_unbumped_chrome_normal_unchanged(self):
        scene = build_chrome_sphere()
        on = render_passes(scene, self.tmp / "on.exr", bump_normal=True)
        off = render_passes(scene, self.tmp / "off.exr", bump_normal=False)
        self.assertEqual(max_abs(on["Denoising Normal"], off["Denoising Normal"]), 0.0)
        self.assertEqual(max_abs(on["Denoising Albedo"], off["Denoising Albedo"]), 0.0)

    def test_displacement_socket_bump_counts(self):
        scene = build_bumped_plane('DISPLACEMENT')
        on = render_passes(scene, self.tmp / "on.exr", bump_normal=True)
        corr_on = self._bump_correlation(on, scene)
        print(f"BV-B2-1 displacement-bump correlation: on {corr_on:.4f}")
        self.assertGreaterEqual(corr_on, 0.9)

    def test_cutout_keeps_stock_guides(self):
        # A bumped metal with an alpha / Transparent BSDF cut-out never captures (its shader has
        # SD_BEVEL_HAS_SURFACE_TRANSPARENT, with or without Transparent Shadows): the switch leaves
        # the guides exactly stock, also on the opaque (alpha 1) cells where the same bumped metal
        # alone would capture.
        for kind in ('ALPHA', 'MIX'):
            for transparent_shadow in (True, False):
                with self.subTest(kind=kind, transparent_shadow=transparent_shadow):
                    tag = f"{kind}_{int(transparent_shadow)}"
                    scene = build_bumped_cutout_plane(kind, transparent_shadow)
                    on = render_passes(scene, self.tmp / f"{tag}_on.exr", bump_normal=True)
                    off = render_passes(scene, self.tmp / f"{tag}_off.exr", bump_normal=False)
                    for name in DENOISING_PASSES:
                        self.assertEqual(max_abs(on[name], off[name]), 0.0, name)

    def test_cutout_check_is_not_vacuous(self):
        # The same scene with the cut-out mask held at fully opaque by an unlinked Alpha of 1 (no
        # transparent closure in the graph) does capture: the cut-out test above exercises the
        # transparency exclusion, not a scene where nothing would capture anyway.
        scene = build_bumped_cutout_plane('ALPHA', transparent_shadow=False)
        nt = bpy.data.materials["Metal"].node_tree
        bsdf = nt.nodes["Principled BSDF"]
        for link in list(bsdf.inputs["Alpha"].links):
            nt.links.remove(link)
        bsdf.inputs["Alpha"].default_value = 1.0
        on = render_passes(scene, self.tmp / "opaque_on.exr", bump_normal=True)
        off = render_passes(scene, self.tmp / "opaque_off.exr", bump_normal=False)
        self.assertGreater(max_abs(on["Denoising Normal"], off["Denoising Normal"]), 0.1)

    def test_stock_mode_ignores_denoise_switches(self):
        scene = build_bumped_plane('SURFACE')
        on = render_passes(scene, self.tmp / "on.exr", bevel_mode='STOCK', bump_normal=True)
        off = render_passes(scene, self.tmp / "off.exr", bevel_mode='STOCK', bump_normal=False)
        for name in ("Combined",) + DENOISING_PASSES:
            self.assertIn(name, on, f"{name} pass missing; have {sorted(on)}")
            self.assertEqual(max_abs(on[name], off[name]), 0.0, name)


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
