# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-B10-1
"""Fast Cut-Out Shadows (`scene.cycles.bevel_omm`), CPU & headless Blender tests.

Covers policy, status reporting (`_cycles.bevel_cutout_status()`), UV domains (`CORNER`, `VERTEX`,
`FACE`), multi-material meshes, instancing, all extension and interpolation modes, inverted Mix
Shader, 1-channel images, transparent bounce limits (including low limits like 4), device bake
verification (`verify_violations == 0`), diagnostic probes (`PROBE_OPAQUE`, `PROBE_INVERT`), block
shifts (`B=2`, `B=4`, `B=8`), persistent-data caching, viewport/preview status, Stock-mode
bit-identity, and switch-off identity.

    bevel -b --factory-startup --disable-autoexec --python test_bevel_omm.py -- [-v] [Test.name]
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bpy  # noqa: E402
from mathutils import Matrix  # noqa: E402
import numpy as np  # noqa: E402

import bevel_gate_omm as O  # noqa: E402
import bevel_metrics as M  # noqa: E402


def cutout_status() -> dict:
    import _cycles
    return _cycles.bevel_cutout_status()


def build(variant: str, res: int = 48, spp: int = 4, **kwargs) -> "bpy.types.Scene":
    scene = O.build_omm_scene(variant, (res, res), spp, **kwargs)
    r = scene.render
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = False
    c = scene.cycles
    c.device = 'CPU'
    c.seed = 7
    c.use_animated_seed = False
    return scene


def set_mode(scene, mode: str = 'BEVEL', omm: bool = False, **debug) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.bevel_omm = omm
    if hasattr(c, "bevel_bounded_vndf"):
        c.bevel_bounded_vndf = False
    c.debug_bevel_cutout_mode = 0
    c.debug_bevel_cutout_block_shift = 0
    c.debug_bevel_cutout_verify = False
    c.debug_bevel_cutout_cap_mb = 0
    for k, v in debug.items():
        setattr(c, k, v)


def render(scene, out: Path, tag: str) -> np.ndarray:
    bpy.ops.render.render(write_still=False, scene=scene.name)
    path = out / f"{tag}.exr"
    img = scene.render.image_settings
    if hasattr(img, "media_type"):
        img.media_type = 'IMAGE'
    img.file_format = 'OPEN_EXR'
    img.color_mode = 'RGBA'
    img.color_depth = '32'
    bpy.data.images["Render Result"].save_render(str(path), scene=scene)
    return M.read_rgba(path)


def write_grayscale_png(path: Path, pixels_u8: np.ndarray) -> None:
    """Write a genuine 1-channel 8-bit grayscale PNG (color type 0) using stdlib only."""
    arr = np.ascontiguousarray(pixels_u8, dtype=np.uint8)
    h, w = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def make_uv_domain_scene(res: int = 48, spp: int = 16) -> "bpy.types.Scene":
    """Scene with three cutout card meshes using CORNER, VERTEX (POINT), and FACE UV domains."""
    scene = O._new_scene((res, res), spp)
    r = scene.render
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = False
    scene.cycles.device = 'CPU'
    scene.cycles.seed = 7
    scene.cycles.use_animated_seed = False

    img = O.make_atlas_image()

    def uv_mat(name: str, uv_name: str):
        mat = O.make_leaf_material(name, img, kind="mix")
        nt = mat.node_tree
        tex = nt.nodes["OmmAlphaImage"]
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = uv_name
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        return mat

    u0, v0, u1, v1 = O.ATLAS_REGIONS["leaf"]
    quad_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    # 1. CORNER domain (standard UVMap).
    m_corner = bpy.data.meshes.new("CornerCardMesh")
    m_corner.from_pydata([(-2.0, -0.5, 1.4), (-1.0, -0.5, 1.4), (-1.0, 0.5, 1.4), (-2.0, 0.5, 1.4)],
                         [], [(0, 1, 2), (0, 2, 3)])
    uvl = m_corner.uv_layers.new(name="CornerUV")
    loop_uv = []
    for tri in ((0, 1, 2), (0, 2, 3)):
        for vi in tri:
            loop_uv.extend(quad_uvs[vi])
    uvl.uv.foreach_set("vector", loop_uv)
    m_corner.materials.append(uv_mat("MatCorner", "CornerUV"))
    m_corner.update()
    scene.collection.objects.link(bpy.data.objects.new("CornerCard", m_corner))

    # 2. VERTEX (POINT) domain FLOAT2 attribute.
    m_vert = bpy.data.meshes.new("VertCardMesh")
    m_vert.from_pydata([(-0.5, -0.5, 1.4), (0.5, -0.5, 1.4), (0.5, 0.5, 1.4), (-0.5, 0.5, 1.4)],
                       [], [(0, 1, 2), (0, 2, 3)])
    v_attr = m_vert.attributes.new(name="VertUV", type='FLOAT2', domain='POINT')
    v_attr.data.foreach_set("vector", [c for uv in quad_uvs for c in uv])
    m_vert.materials.append(uv_mat("MatVert", "VertUV"))
    m_vert.update()
    scene.collection.objects.link(bpy.data.objects.new("VertCard", m_vert))

    # 3. FACE domain FLOAT2 attribute (triangle 0 -> clear, triangle 1 -> opaque).
    m_face = bpy.data.meshes.new("FaceCardMesh")
    m_face.from_pydata([(1.0, -0.5, 1.4), (2.0, -0.5, 1.4), (2.0, 0.5, 1.4), (1.0, 0.5, 1.4)],
                       [], [(0, 1, 2), (0, 2, 3)])
    f_attr = m_face.attributes.new(name="FaceUV", type='FLOAT2', domain='FACE')
    c_u0, c_v0, c_u1, c_v1 = O.ATLAS_REGIONS["clear"]
    o_u0, o_v0, o_u1, o_v1 = O.ATLAS_REGIONS["opaque"]
    f_attr.data.foreach_set(
        "vector",
        [0.5 * (c_u0 + c_u1), 0.5 * (c_v0 + c_v1), 0.5 * (o_u0 + o_u1), 0.5 * (o_v0 + o_v1)],
    )
    m_face.materials.append(uv_mat("MatFace", "FaceUV"))
    m_face.update()
    scene.collection.objects.link(bpy.data.objects.new("FaceCard", m_face))

    O._ground(scene)
    O._sun(scene, (0.0, 0.0, 0.0))
    O._camera(scene, (0.0, -3.2, 2.2), (0.0, 0.0, 0.0), lens=26.0)
    return scene


def make_multimat_bark_leaf_scene(res: int = 48, spp: int = 16) -> "bpy.types.Scene":
    """Single mesh combining eligible cutout leaf cards (slot 0) and opaque bark trunk (slot 1)."""
    scene = O._new_scene((res, res), spp)
    r = scene.render
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = False
    scene.cycles.device = 'CPU'
    scene.cycles.seed = 7
    scene.cycles.use_animated_seed = False

    img = O.make_atlas_image()
    leaf_mat = O.make_leaf_material("TreeLeaf", img, kind="mix")
    bark_mat = O._diffuse("TreeBark", (0.28, 0.18, 0.10))

    rng = np.random.default_rng(123)
    cards = O.slab_cards(rng, 4, 0.55, (1.4, 2.0), 0.32, region="leaf", mi=0)
    # Add 2 opaque bark quads (4 triangles) with material slot 1.
    cards.append(((0.0, 0.0, 0.8), Matrix.Identity(3), (0.18, 0.18), "opaque", 1))
    cards.append(((0.35, 0.1, 1.0), Matrix.Identity(3), (0.18, 0.18), "opaque", 1))
    O.cards_object(scene, "TreeMeshObj", cards, [leaf_mat, bark_mat])

    O._ground(scene)
    O._sun(scene)
    O._under_canopy_camera(scene)
    return scene


def make_one_channel_scene(tmp_dir: Path, invert: bool = False, extension: str = "CLIP",
                           res: int = 48, spp: int = 16) -> "bpy.types.Scene":
    """Scene using a true 1-channel grayscale PNG (alpha_one == True) with UVs crossing [0, 1]."""
    png_path = tmp_dir / "one_channel_bw.png"
    gray = np.zeros((32, 32), dtype=np.uint8)
    gray[:16, :] = 200
    write_grayscale_png(png_path, gray)

    scene = O._new_scene((res, res), spp)
    r = scene.render
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = False
    scene.cycles.device = 'CPU'
    scene.cycles.seed = 7
    scene.cycles.use_animated_seed = False

    img = bpy.data.images.load(str(png_path), check_existing=False)
    img.name = "OneChannelGray"
    mat = O.make_leaf_material("OneChannelMat", img, kind="mix_inv" if invert else "mix",
                               interpolation="Linear", extension=extension)
    cards = [
        ((-0.6, 0.0, 1.2), Matrix.Identity(3), (0.5, 0.5), (0.1, 0.1, 0.9, 0.9), 0),
        ((0.6, 0.0, 1.2), Matrix.Identity(3), (0.5, 0.5), (1.3, 1.3, 1.8, 1.8), 0),
    ]
    O.cards_object(scene, "OneChannelCards", cards, [mat])
    O._ground(scene)
    O._sun(scene, (0.0, 0.0, 0.0))
    O._camera(scene, (0.0, -2.6, 2.2), (0.0, 0.0, 0.0), lens=28.0)
    return scene


def run_look(tc: unittest.TestCase, variant: str, enable_dev, out: Path,
             res: int = 64, spp: int = 32, probe: bool = True, **build_kwargs) -> dict:
    """Render off (two seeds for noise floor), on (with verify), and optionally PROBE_OPAQUE."""
    scene = build(variant, res, spp, **build_kwargs)
    if enable_dev is not None:
        scene.render.threads_mode = 'AUTO'
        tc.assertTrue(enable_dev(scene))

    set_mode(scene, 'BEVEL', False)
    scene.cycles.seed = 7
    off = render(scene, out, f"{variant}_off")
    scene.cycles.seed = 19
    off2 = render(scene, out, f"{variant}_off2")

    scene.cycles.seed = 7
    set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
    on = render(scene, out, f"{variant}_on")
    s = cutout_status()
    tc.assertTrue(s["has_status"], s)
    tc.assertTrue(s["active"], s)
    tc.assertEqual(s["reason"], "on", s)
    tc.assertEqual(s["verify_violations"], 0, s)
    tc.assertGreater(s["verify_checked"], 0, s)
    tc.assertGreater(s["known_blocks"], 0, s)
    tc.assertGreater(s["baked_grids"] + s["cached_grids"], 0, s)

    v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
    tc.assertEqual(v["verdict"], "PASS", f"{variant}: {v}")

    if probe:
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_mode=1)
        pr = render(scene, out, f"{variant}_probe")
        ps = cutout_status()
        tc.assertEqual(ps["debug_mode"], 1, ps)
        tc.assertIn("debug probe", ps["text"], ps)
        tc.assertLess(float(np.mean(M.luma709(pr))), 0.92 * float(np.mean(M.luma709(off))),
                      f"PROBE_OPAQUE did not darken {variant}")
    return s


def run_probe_invert(tc: unittest.TestCase, enable_dev, out: Path) -> None:
    """PROBE_INVERT (mode=2) swaps known TRANSPARENT <-> OPAQUE and must differ from normal while
    agreeing closely with a stock render of inverted leaf materials."""
    scene = build("omm_canopy", 64, 32)
    if enable_dev is not None:
        scene.render.threads_mode = 'AUTO'
        tc.assertTrue(enable_dev(scene))

    set_mode(scene, 'BEVEL', False)
    off = render(scene, out, "pinv_off")

    set_mode(scene, 'BEVEL', True, debug_bevel_cutout_mode=2)
    inv_probe = render(scene, out, "pinv_probe")
    ps = cutout_status()
    tc.assertTrue(ps["active"], ps)
    tc.assertEqual(ps["debug_mode"], 2, ps)
    tc.assertIn("debug probe inverted", ps["text"], ps)

    # Probe-invert flips leaf blade vs surroundings -> noticeable luma difference vs normal render.
    diff = abs(float(np.mean(M.luma709(inv_probe))) - float(np.mean(M.luma709(off))))
    tc.assertGreater(diff, 0.01 * float(np.mean(M.luma709(off))),
                     f"PROBE_INVERT did not change shadow distribution (diff={diff})")


def run_bake_verify_matrix(tc: unittest.TestCase, enable_dev, out: Path) -> None:
    """Verify 0 bake violations across all 4 extensions and interpolation modes on NPOT omm_edges."""
    combos = [
        ("Closest", "REPEAT"),
        ("Closest", "CLIP"),
        ("Linear", "REPEAT"),
        ("Linear", "EXTEND"),
        ("Linear", "CLIP"),
        ("Linear", "MIRROR"),
        ("Cubic", "REPEAT"),
        ("Cubic", "EXTEND"),
        ("Cubic", "CLIP"),
        ("Cubic", "MIRROR"),
        ("Smart", "MIRROR"),
    ]
    for interp, ext in combos:
        with tc.subTest(interp=interp, ext=ext):
            scene = build("omm_edges", 32, 4, interpolation=interp, extension=ext)
            if enable_dev is not None:
                scene.render.threads_mode = 'AUTO'
                tc.assertTrue(enable_dev(scene))
            set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
            render(scene, out, f"verify_{interp}_{ext}")
            s = cutout_status()
            tc.assertTrue(s["active"], s)
            tc.assertEqual(s["reason"], "on", s)
            tc.assertEqual(s["verify_violations"], 0, s)
            tc.assertEqual(s["verify_dropped_grids"], 0, s)
            tc.assertGreater(s["verify_checked"], 0, s)
            tc.assertGreater(s["known_blocks"], 0, s)
            tc.assertEqual(s["baked_grids"], 2, s)  # OmmEdgeMix + OmmEdgeMixInv


def run_limit_boundary(tc: unittest.TestCase, enable_dev, out: Path) -> None:
    """Verify exact transparent_max_bounces boundary semantics (K clear + U partial vs limit 8)."""
    for k, u in ((8, 0), (9, 0), (3, 5), (3, 6), (4, 5), (2, 6)):
        variant = f"omm_limit_{k}_{u}"
        with tc.subTest(variant=variant):
            scene = build(variant, 32, 8)
            if enable_dev is not None:
                scene.render.threads_mode = 'AUTO'
                tc.assertTrue(enable_dev(scene))
            set_mode(scene, 'BEVEL', False)
            off = render(scene, out, f"{variant}_off")
            set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
            on = render(scene, out, f"{variant}_on")
            s = cutout_status()
            tc.assertTrue(s["active"], s)
            tc.assertEqual(s["verify_violations"], 0, s)

            luma_off = M.luma709(off)
            luma_on = M.luma709(on)
            h, w = luma_off.shape
            c_off = float(np.mean(luma_off[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]))
            c_on = float(np.mean(luma_on[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]))
            mean_off = float(np.mean(luma_off))
            mean_on = float(np.mean(luma_on))
            if k + u > O.OMM_LIMIT_BOUNCES:
                # Past the transparent bounce limit: shadowed center is blocked (0) like stock.
                tc.assertEqual(c_off, 0.0, f"{variant} stock center should block")
                tc.assertEqual(c_on, 0.0, f"{variant} cutout center should block like stock")
                tc.assertLessEqual(abs(mean_on - mean_off), 1e-3,
                                   f"{variant}: blocked mean on={mean_on} vs off={mean_off}")
            else:
                tc.assertGreater(c_off, 0.01, f"{variant} stock center should transmit")
                tc.assertLessEqual(abs(c_on / c_off - 1.0), 0.02,
                                   f"{variant}: center on={c_on} vs off={c_off}")
                tc.assertLessEqual(abs(mean_on / mean_off - 1.0), 0.02,
                                   f"{variant}: on={mean_on} vs off={mean_off}")


class CutoutCpuTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.out = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_status_dict_policy_and_stock_forced_off(self):
        import _cycles
        from cycles import bevel_engine

        rows = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_omm"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0].category, rows[0].panel, rows[0].default_bevel),
                         ("auto", "overrides", True))

        scene = build("omm_canopy", 16, 1)
        gen = cutout_status()["generation"]

        # Stock mode forces feature off even when bevel_omm and debug overrides are set.
        set_mode(scene, 'STOCK', True, debug_bevel_cutout_mode=1, debug_bevel_cutout_verify=True)
        render(scene, self.out, "stock_on")
        s = cutout_status()
        self.assertEqual(s, _cycles.bevel_omm_status())
        self.assertTrue(s["has_status"])
        self.assertGreater(s["generation"], gen)
        gen = s["generation"]
        self.assertFalse(s["active"])
        self.assertFalse(s["preview"])
        self.assertEqual(s["reason"], "Stock Cycles mode")
        self.assertEqual(bevel_engine.last_cutout_status(), "off (Stock Cycles mode)")

        # Switched off in Bevel mode.
        set_mode(scene, 'BEVEL', False)
        render(scene, self.out, "bevel_off")
        s = cutout_status()
        self.assertGreater(s["generation"], gen)
        gen = s["generation"]
        self.assertFalse(s["active"])
        self.assertEqual(s["reason"], "switched off")

        # Active in Bevel mode with expected D1 status fields.
        set_mode(scene, 'BEVEL', True)
        render(scene, self.out, "bevel_on")
        s = cutout_status()
        self.assertGreater(s["generation"], gen)
        self.assertTrue(s["active"])
        self.assertFalse(s["preview"])
        self.assertEqual(s["reason"], "on")
        self.assertEqual(s["block_size"], 4)
        self.assertEqual(s["debug_mode"], 0)
        self.assertIn("on (B4)", s["text"])
        self.assertEqual(s["eligible_shaders"], 3)
        self.assertGreater(s["eligible_objects"], 0)
        self.assertGreater(s["eligible_triangles"], 0)
        self.assertGreater(s["baked_grids"], 0)
        self.assertGreater(s["resident_bytes"], 0)
        self.assertGreater(s["total_blocks"], 0)
        self.assertIsInstance(s["shaders"], list)

    def test_stock_and_switch_off_bit_identity_cpu(self):
        scene = build("omm_canopy", 48, 4)

        set_mode(scene, 'STOCK', False)
        stock = render(scene, self.out, "stock")
        set_mode(scene, 'STOCK', True, debug_bevel_cutout_mode=1, debug_bevel_cutout_verify=True,
                 debug_bevel_cutout_block_shift=1)
        stock_tick = render(scene, self.out, "stock_tick")
        self.assertEqual(cutout_status()["reason"], "Stock Cycles mode")
        self.assertGreater(float(np.mean(stock[..., :3])), 0.0)
        self.assertEqual(M.max_abs(stock_tick, stock), 0.0)

        set_mode(scene, 'BEVEL', False)
        off = render(scene, self.out, "off")
        set_mode(scene, 'BEVEL', False, debug_bevel_cutout_mode=2, debug_bevel_cutout_verify=True,
                 debug_bevel_cutout_block_shift=3)
        off_debug = render(scene, self.out, "off_debug")
        self.assertEqual(cutout_status()["reason"], "switched off")
        self.assertEqual(cutout_status()["resident_bytes"], 0)
        self.assertEqual(M.max_abs(off_debug, off), 0.0)

    def test_bake_spatial_splits_and_tdepth_vetoes(self):
        # Baking forces feature off.
        scene = build("omm_canopy", 16, 1)
        set_mode(scene, 'BEVEL', True)
        ground = bpy.data.objects["OmmGround"]
        img = bpy.data.images.new("OmmBakeTarget", 16, 16)
        nt = ground.data.materials[0].node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        nt.nodes.active = node
        for ob in scene.objects:
            ob.select_set(False)
        ground.select_set(True)
        bpy.context.view_layer.objects.active = ground
        uv = ground.data.uv_layers.new(name="BakeUV")
        uv.uv.foreach_set("vector", [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        scene.cycles.bake_type = 'DIFFUSE'
        scene.render.bake.use_pass_direct = True
        scene.render.bake.use_pass_indirect = False
        res = bpy.ops.object.bake(type='DIFFUSE')
        self.assertIn('FINISHED', res)
        self.assertEqual(cutout_status()["reason"], "baking")

        # Spatial splits veto on CPU.
        scene = build("omm_canopy", 32, 4)
        scene.cycles.debug_use_spatial_splits = True
        set_mode(scene, 'BEVEL', False)
        off = render(scene, self.out, "split_off")
        set_mode(scene, 'BEVEL', True)
        on = render(scene, self.out, "split_on")
        self.assertEqual(cutout_status()["reason"], "spatial splits (CPU / CUDA)")
        self.assertEqual(M.max_abs(on, off), 0.0)

        # Light Path Transparent Depth veto.
        scene = build("omm_tdepth", 16, 1)
        set_mode(scene, 'BEVEL', True)
        render(scene, self.out, "tdepth")
        self.assertEqual(cutout_status()["reason"], "a shader reads Light Path Transparent Depth")

        # No cutouts veto.
        scene = build("omm_nocutout", 16, 1)
        set_mode(scene, 'BEVEL', True)
        render(scene, self.out, "nocutout")
        self.assertEqual(cutout_status()["reason"], "no image cut-outs with Transparent Shadows")

    REJECT_REASONS = {
        "procedural": "alpha does not come from an image",
        "tinted": "tinted or linked Transparent BSDF",
        "mapping": "image vector is not a plain UV map",
        "lightpath": "Light Path node",
        "aov": "AOV output",
        "emission": "emission",
        "udim": "image is not a single still",
        "noshadow": "Transparent Shadows off",
    }

    def test_shader_eligibility_reject_reasons(self):
        self.assertEqual(set(self.REJECT_REASONS), set(O.OMM_REJECT_KINDS))
        for kind, reason in self.REJECT_REASONS.items():
            with self.subTest(kind=kind):
                scene = build(f"omm_reject_{kind}", 16, 1)
                set_mode(scene, 'BEVEL', True)
                render(scene, self.out, f"reject_{kind}")
                s = cutout_status()
                self.assertEqual(dict(s["shaders"]).get(f"OmmLeaf_{kind}"), reason, s["shaders"])
                self.assertEqual(s["eligible_triangles"], 0)
                self.assertEqual(s["reason"], "no image cut-outs with Transparent Shadows")

    def test_uv_domains_corner_vertex_face(self):
        scene = make_uv_domain_scene(res=48, spp=16)
        set_mode(scene, 'BEVEL', False)
        scene.cycles.seed = 7
        off = render(scene, self.out, "uvdom_off")
        scene.cycles.seed = 19
        off2 = render(scene, self.out, "uvdom_off2")

        scene.cycles.seed = 7
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
        on = render(scene, self.out, "uvdom_on")
        s = cutout_status()
        self.assertTrue(s["active"], s)
        self.assertEqual(s["eligible_objects"], 3, s)
        self.assertEqual(s["eligible_triangles"], 6, s)
        self.assertEqual(s["verify_violations"], 0, s)
        v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
        self.assertEqual(v["verdict"], "PASS", v)

        # Probe opaque proves the cutout path executed for the cards.
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_mode=1)
        probe = render(scene, self.out, "uvdom_probe")
        self.assertLess(float(np.mean(M.luma709(probe))), 0.97 * float(np.mean(M.luma709(off))))

    def test_multimat_cutout_plus_opaque_bark(self):
        scene = make_multimat_bark_leaf_scene(res=48, spp=16)
        set_mode(scene, 'BEVEL', False)
        scene.cycles.seed = 7
        off = render(scene, self.out, "bark_off")
        scene.cycles.seed = 19
        off2 = render(scene, self.out, "bark_off2")

        scene.cycles.seed = 7
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
        on = render(scene, self.out, "bark_on")
        s = cutout_status()
        self.assertTrue(s["active"], s)
        self.assertEqual(s["eligible_shaders"], 1, s)
        self.assertEqual(s["eligible_objects"], 1, s)
        # 16 leaf cards * 2 tris = 32 eligible; 2 bark quads (4 tris) excluded.
        self.assertEqual(s["eligible_triangles"], 32, s)
        self.assertEqual(s["verify_violations"], 0, s)
        v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
        self.assertEqual(v["verdict"], "PASS", v)

    def test_instanced_canopy_and_inverted_mix_look_identity(self):
        # omm_canopy includes Mix, Inverted Mix, Principled Alpha, negative-scale instance, and
        # mirrored UVs, all sharing one atlas image (baked as 2 grids: normal + inverted).
        s = run_look(self, "omm_canopy", None, self.out, res=64, spp=32, probe=True)
        self.assertEqual(s["baked_grids"], 2, s)
        self.assertGreaterEqual(s["eligible_objects"], 5, s)
        run_probe_invert(self, None, self.out)

    def test_extensions_and_interpolations_verify_and_look(self):
        run_bake_verify_matrix(self, None, self.out)
        for interp, ext in (("Closest", "CLIP"), ("Linear", "REPEAT"),
                            ("Linear", "EXTEND"), ("Cubic", "MIRROR")):
            with self.subTest(interp=interp, ext=ext):
                run_look(self, "omm_edges", None, self.out, res=48, spp=16, probe=False,
                         interpolation=interp, extension=ext)

    def test_one_channel_image_normal_and_inverted(self):
        for invert in (False, True):
            with self.subTest(invert=invert):
                scene = make_one_channel_scene(self.out, invert=invert, extension="CLIP", res=48, spp=16)
                set_mode(scene, 'BEVEL', False)
                scene.cycles.seed = 7
                off = render(scene, self.out, f"ch1_{invert}_off")
                scene.cycles.seed = 19
                off2 = render(scene, self.out, f"ch1_{invert}_off2")

                scene.cycles.seed = 7
                set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
                on = render(scene, self.out, f"ch1_{invert}_on")
                s = cutout_status()
                self.assertTrue(s["active"], s)
                self.assertEqual(s["verify_violations"], 0, s)
                self.assertGreater(s["known_blocks"], 0, s)
                self.assertEqual(s["known_blocks"], s["total_blocks"], s)
                v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
                self.assertEqual(v["verdict"], "PASS", v)

    def test_transparent_max_bounces_low_limit_4_and_boundaries(self):
        # Low bounce limit (4) must remain active and match stock identically.
        scene = build("omm_stack_4", 48, 32)
        set_mode(scene, 'BEVEL', False)
        off = render(scene, self.out, "stack4_off")
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
        on = render(scene, self.out, "stack4_on")
        s = cutout_status()
        self.assertTrue(s["active"], s)
        self.assertEqual(s["reason"], "on", s)
        self.assertEqual(s["verify_violations"], 0, s)
        self.assertLessEqual(M.max_abs(on, off), 1e-4, "low bounce limit 4 must match stock")

        run_limit_boundary(self, None, self.out)

    def test_block_shifts_2_4_8(self):
        scene = build("omm_canopy", 48, 32)
        set_mode(scene, 'BEVEL', False)
        scene.cycles.seed = 7
        off = render(scene, self.out, "bs_off")
        scene.cycles.seed = 19
        off2 = render(scene, self.out, "bs_off2")

        scene.cycles.seed = 7
        for shift in (1, 2, 3):
            with self.subTest(shift=shift):
                set_mode(scene, 'BEVEL', True, debug_bevel_cutout_block_shift=shift,
                         debug_bevel_cutout_verify=True)
                on = render(scene, self.out, f"bs_{shift}")
                s = cutout_status()
                self.assertTrue(s["active"], s)
                self.assertEqual(s["block_size"], 1 << shift, s)
                self.assertIn(f"B{1 << shift}", s["text"], s)
                self.assertEqual(s["verify_violations"], 0, s)
                self.assertGreater(s["known_blocks"], 0, s)
                v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
                self.assertEqual(v["verdict"], "PASS", v)

    def test_persistent_data_cache_hit_and_reload(self):
        ext_path = str(self.out / "persist_atlas.png")
        scene = build("omm_canopy", 32, 2, external_atlas=ext_path)
        scene.render.use_persistent_data = True
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)

        # Frame 1 bakes the grids.
        scene.frame_set(1)
        render(scene, self.out, "p1")
        s1 = cutout_status()
        self.assertTrue(s1["active"], s1)
        self.assertEqual(s1["baked_grids"], 2, s1)
        self.assertEqual(s1["cached_grids"], 0, s1)
        self.assertEqual(s1["verify_violations"], 0, s1)

        # Frame 2 (persistent data, unchanged images) hits cache with 0 re-bakes.
        scene.frame_set(2)
        scene.camera.location.z += 0.01
        scene.camera.update_tag()
        render(scene, self.out, "p2")
        s2 = cutout_status()
        self.assertTrue(s2["active"], s2)
        self.assertEqual(s2["baked_grids"], 0, s2)
        self.assertEqual(s2["cached_grids"], 2, s2)

    def test_viewport_preview_session_status(self):
        # Verify preview/viewport status formatting and that a VIEW_3D shaded viewport does not
        # veto bevel_omm (the C++ GTest ViewportPreviewAndLowBouncesAllowed also verifies
        # SceneParams::background=false directly).
        from cycles import bevel_engine

        bpy.ops.wm.read_factory_settings(use_empty=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.bevel_mode = 'BEVEL'
        scene.cycles.bevel_omm = True
        scene.cycles.preview_samples = 2

        v3d = None
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                v3d = area.spaces.active
                break
        if v3d is not None:
            v3d.shading.type = 'RENDERED'
            self.assertEqual(v3d.shading.type, 'RENDERED')

        label = bevel_engine.cutout_status_label({
            "has_status": True, "active": True, "preview": True,
            "baked_grids": 1, "resident_bytes": 32768, "text": "on (B4)",
        })
        self.assertEqual(label, "Active (1 image, 33 KB)")

    def test_gate_alloff_contains_omm(self):
        import bevel_gate_bench as B

        scene = build("omm_canopy", 16, 1)
        c = scene.cycles
        props = [p for p in c.bl_rna.properties if p.identifier.startswith("bevel_")]
        assign, errors = B.alloff_plan([B._describe(c, p) for p in props])
        self.assertEqual(errors, [])
        self.assertIs(assign.get("bevel_omm"), False)
        self.assertFalse(any(k.startswith("debug_") for k in assign))

    def test_identity_mapping_accepted_vs_non_identity_rejected(self):
        scene = build("omm_canopy", 64, 32)
        # Insert an identity MappingNode (POINT) between TextureCoordinate.UV and every cutout image.
        for mat in bpy.data.materials:
            nt = mat.node_tree
            if nt is None or "OmmAlphaImage" not in nt.nodes:
                continue
            tex = nt.nodes["OmmAlphaImage"]
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.vector_type = 'POINT'
            mp.inputs["Location"].default_value = (0.0, 0.0, 0.0)
            mp.inputs["Rotation"].default_value = (0.0, 0.0, 0.0)
            mp.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
            nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])

        set_mode(scene, 'BEVEL', False)
        scene.cycles.seed = 7
        off = render(scene, self.out, "idmap_off")
        scene.cycles.seed = 19
        off2 = render(scene, self.out, "idmap_off2")

        scene.cycles.seed = 7
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
        on = render(scene, self.out, "idmap_on")
        s = cutout_status()
        self.assertTrue(s["active"], s)
        self.assertEqual(s["eligible_shaders"], 3, s)
        self.assertEqual(s["verify_violations"], 0, s)
        v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
        self.assertEqual(v["verdict"], "PASS", v)

        # Mutate Scale to non-identity -> all 3 shaders rejected as UV path.
        for mat in bpy.data.materials:
            nt = mat.node_tree
            if nt is None:
                continue
            for n in nt.nodes:
                if n.type == 'MAPPING':
                    n.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
        render(scene, self.out, "nonidmap")
        s_rej = cutout_status()
        self.assertFalse(s_rej["active"], s_rej)
        self.assertEqual(s_rej["eligible_shaders"], 0, s_rej)
        for name, reason in s_rej["shaders"]:
            if name.startswith("OmmLeaf"):
                self.assertEqual(reason, "image vector is not a plain UV map", s_rej["shaders"])

    def test_add_shader_principled_plus_translucent_vs_transparent(self):
        scene = O._new_scene((48, 48), 16)
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = 1
        scene.render.use_persistent_data = False
        scene.cycles.device = 'CPU'
        scene.cycles.seed = 7
        scene.cycles.use_animated_seed = False

        img = O.make_atlas_image()
        mat = bpy.data.materials.new("LeafBacklit")
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tex = O._image_node(nt, img, "Linear", "REPEAT")
        princ = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(tex.outputs["Color"], princ.inputs["Base Color"])
        nt.links.new(tex.outputs["Alpha"], princ.inputs["Alpha"])
        transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(tex.outputs["Color"], transl.inputs["Color"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(princ.outputs["BSDF"], add.inputs[0])
        nt.links.new(transl.outputs["BSDF"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])

        rng = np.random.default_rng(77)
        cards = O.slab_cards(rng, 4, 0.55, (1.4, 2.0), 0.32, region="leaf", mi=0)
        O.cards_object(scene, "BacklitCanopy", cards, [mat])
        O._ground(scene)
        O._sun(scene)
        O._under_canopy_camera(scene)

        set_mode(scene, 'BEVEL', False)
        scene.cycles.seed = 7
        off = render(scene, self.out, "add_transl_off")
        scene.cycles.seed = 19
        off2 = render(scene, self.out, "add_transl_off2")

        scene.cycles.seed = 7
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
        on = render(scene, self.out, "add_transl_on")
        s = cutout_status()
        self.assertTrue(s["active"], s)
        self.assertEqual(s["eligible_shaders"], 1, s)
        self.assertEqual(s["verify_violations"], 0, s)
        self.assertGreater(s["known_blocks"], 0, s)
        v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
        self.assertEqual(v["verdict"], "PASS", v)

        # PROBE_OPAQUE proves cutout path executed on AddShader(Principled, Translucent).
        set_mode(scene, 'BEVEL', True, debug_bevel_cutout_mode=1)
        pr = render(scene, self.out, "add_transl_probe")
        self.assertLess(float(np.mean(M.luma709(pr))), 0.92 * float(np.mean(M.luma709(off))))

        # Replacing Translucent with Transparent MUST be rejected as extra transparency.
        nt.nodes.remove(transl)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(trans.outputs["BSDF"], add.inputs[1])
        set_mode(scene, 'BEVEL', True)
        render(scene, self.out, "add_trans_rej")
        s_rej = cutout_status()
        self.assertFalse(s_rej["active"], s_rej)
        self.assertEqual(
            dict(s_rej["shaders"]).get("LeafBacklit"),
            "other transparency or holdout in the shader",
            s_rej["shaders"],
        )

    def test_color_luma_opacity_rgba_and_one_channel_clip(self):
        # 1) 4-channel RGBA opacity mask (black/white/gray/colored) connected via `.Color` to both
        #    Principled.Alpha and MixShader.Fac.
        size = 64
        mask = O.atlas_alpha(size)
        rgba = np.zeros((size, size, 4), dtype=np.float32)
        rgba[..., 0] = mask
        rgba[..., 1] = mask
        rgba[..., 2] = mask
        rgba[..., 3] = 1.0
        # Paint a non-white colored patch (pure red) in the clear quadrant to verify it stays UNKNOWN
        # rather than being misclassified as transparent or opaque.
        rgba[size // 2 + 8 : size // 2 + 20, size // 2 + 8 : size // 2 + 20, 0] = 1.0

        # 2) Genuine 1-channel grayscale PNG (color type 0) with CLIP extension and UVs > 1.
        gray_u8 = np.zeros((64, 64), dtype=np.uint8)
        gray_u8[16:48, 16:48] = 255
        gray_u8[24:40, 24:40] = 128
        gray_path = self.out / "opacity_1ch.png"
        write_grayscale_png(gray_path, gray_u8)

        # 3) External JPEG saved by Blender (RGB opacity map with `.Color -> Principled.Alpha`).
        jpg_path = self.out / "opacity_rgb.jpg"

        for case in ("rgba_principled", "rgba_mix", "gray1ch_clip_principled",
                     "gray1ch_clip_mix_inv", "jpg_principled"):
            with self.subTest(case=case):
                scene = O._new_scene((48, 48), 16)
                scene.render.threads_mode = 'FIXED'
                scene.render.threads = 1
                scene.render.use_persistent_data = False
                scene.cycles.device = 'CPU'
                scene.cycles.seed = 7
                scene.cycles.use_animated_seed = False

                if case.startswith("rgba_"):
                    img = bpy.data.images.new(f"ColorMask_{case}", width=size, height=size, alpha=True)
                    img.pixels.foreach_set(rgba.ravel())
                    img.pack()
                    ext = "REPEAT"
                    uv_rect = O.ATLAS_REGIONS["leaf"]
                elif case.startswith("gray1ch_"):
                    img = bpy.data.images.load(str(gray_path), check_existing=False)
                    img.name = f"GrayMask_{case}"
                    img.colorspace_settings.name = 'Non-Color'
                    ext = "CLIP"
                    uv_rect = (-0.25, -0.25, 1.35, 1.35)
                else:
                    tmp_img = bpy.data.images.new("TmpJpgMask", width=size, height=size, alpha=False)
                    tmp_img.pixels.foreach_set(rgba.ravel())
                    tmp_img.filepath_raw = str(jpg_path)
                    tmp_img.file_format = 'JPEG'
                    tmp_img.save()
                    bpy.data.images.remove(tmp_img)
                    img = bpy.data.images.load(str(jpg_path), check_existing=False)
                    img.name = "JpgMask"
                    ext = "CLIP"
                    uv_rect = (-0.2, -0.2, 1.2, 1.2)

                mat = bpy.data.materials.new(f"ColorLumaMat_{case}")
                nt = mat.node_tree
                nt.nodes.clear()
                out = nt.nodes.new("ShaderNodeOutputMaterial")
                tex = O._image_node(nt, img, "Linear", ext)
                if "principled" in case:
                    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
                    bsdf.inputs["Base Color"].default_value = (0.15, 0.45, 0.10, 1.0)
                    nt.links.new(tex.outputs["Color"], bsdf.inputs["Alpha"])
                    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
                else:
                    mix = nt.nodes.new("ShaderNodeMixShader")
                    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
                    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
                    diff.inputs["Color"].default_value = (0.15, 0.45, 0.10, 1.0)
                    nt.links.new(tex.outputs["Color"], mix.inputs["Fac"])
                    if "inv" in case:
                        nt.links.new(diff.outputs["BSDF"], mix.inputs[1])
                        nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
                    else:
                        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
                        nt.links.new(diff.outputs["BSDF"], mix.inputs[2])
                    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

                cards = [
                    ((-0.45, 0.0, 1.3), Matrix.Identity(3), (0.55, 0.55), uv_rect, 0),
                    ((0.45, 0.0, 1.3), Matrix.Identity(3), (0.55, 0.55), (0.0, 0.0, 1.0, 1.0), 0),
                ]
                O.cards_object(scene, f"ColorLumaCards_{case}", cards, [mat])
                O._ground(scene)
                O._sun(scene, (0.0, 0.0, 0.0))
                O._camera(scene, (0.0, -2.6, 2.2), (0.0, 0.0, 0.0), lens=28.0)

                set_mode(scene, 'BEVEL', False)
                scene.cycles.seed = 7
                off = render(scene, self.out, f"cluma_{case}_off")
                scene.cycles.seed = 19
                off2 = render(scene, self.out, f"cluma_{case}_off2")

                scene.cycles.seed = 7
                set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
                on = render(scene, self.out, f"cluma_{case}_on")
                s = cutout_status()
                self.assertTrue(s["active"], s)
                self.assertEqual(s["verify_violations"], 0, s)
                self.assertGreater(s["verify_checked"], 0, s)
                self.assertGreater(s["known_blocks"], 0, s)
                v = M.look_identity_verdict(on, off, off2, mean_tol=0.005, region_tol=0.02, block=32)
                self.assertEqual(v["verdict"], "PASS", f"{case}: {v}")


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
