# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-B10-0
"""Block 10 (Fast Cut-Out Shadows) gate scenes: deterministic procedural `omm_*` scenes, built in
memory from `from_pydata` meshes and a numpy-generated leaf-alpha atlas packed into the file (CC0,
no downloads, never saved). Builders never set any `bevel_*` property.

    build_omm_scene("omm_canopy", (512, 512))
    build_omm_scene("omm_stack_4", (256, 256))        # transparent_max_bounces 4
    build_omm_scene("omm_canopy", (256, 256), interpolation="Cubic", extension="CLIP",
                    alpha_format="FLOAT4")
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

import numpy as np

try:
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:  # plain Python: only the constants and the atlas are usable
    bpy = Euler = Matrix = Vector = None

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

OMM_PREFIX = "omm_"
OMM_STACK_BOUNCES = (4, 8, 16, 32, 64)
OMM_REJECT_KINDS = ("procedural", "tinted", "mapping", "lightpath", "aov", "emission", "udim", "noshadow")
OMM_VARIANTS: tuple[str, ...] = (
    "omm_canopy", "omm_camera", "omm_camera_noshadow", "omm_self",
    *(f"omm_stack_{n}" for n in OMM_STACK_BOUNCES),
    "omm_mixed", "omm_linked", "omm_ao", "omm_tdepth",
    *(f"omm_reject_{k}" for k in OMM_REJECT_KINDS),
    "omm_full_record", "omm_full_record_cpu", "omm_nocutout", "omm_edges",
    *(f"omm_limit_{k}_{u}" for k, u in ((3, 6), (4, 5), (2, 6), (0, 9), (3, 5), (8, 0), (9, 0))),
    "omm_canopy_volume",
    "omm_letter",
    "omm_canopy_prod",
    *(f"omm_depth_{n}_{k}_{kind}" for n, k, kind in (
        (8, 8, "shadow"), (8, 9, "shadow"), (32, 32, "shadow"), (32, 33, "shadow"), (64, 48, "shadow"),
        (10, 5, "camera"), (9, 5, "camera"), (64, 32, "camera"), (64, 33, "camera"))),
)
LETTER_BLOCKS = 8
LETTER_TEXELS = 8
OMM_LIMIT_CASES = ((3, 6), (4, 5), (2, 6), (0, 9), (3, 5), (8, 0), (9, 0))
OMM_LIMIT_BOUNCES = 8
OMM_FULL_RECORD_CPU_CARDS = 1028
OMM_TRANSPARENT_BOUNCES = 64

ATLAS_SIZE = 512
ATLAS_REGIONS = {
    "leaf": (0.02, 0.02, 0.48, 0.48),
    "partial": (0.52, 0.02, 0.98, 0.48),
    "opaque": (0.02, 0.52, 0.48, 0.98),
    "clear": (0.52, 0.52, 0.98, 0.98),
}
ALPHA_FORMATS = ("BYTE4", "FLOAT4")
EDGE_SIZE = (383, 251)
EDGE_CARDS = {
    "span": (-0.3, -0.3, 1.3, 1.3),
    "far": (36.8, 36.75, 37.6, 37.5),
    "texel": (-5.0 / 383.0, -3.0 / 251.0, 200.0 / 383.0, 120.0 / 251.0),
    "minus_one": (-1.25, -0.4, -0.6, 0.3),
    "outside": (1.2, 1.1, 1.45, 1.4),
}
INTERPOLATIONS = ("Closest", "Linear", "Cubic", "Smart")
EXTENSIONS = ("REPEAT", "EXTEND", "CLIP", "MIRROR")


# ==============================================================================
# Leaf-alpha atlas (numpy, CC0)
# ==============================================================================

def atlas_alpha(size: int = ATLAS_SIZE) -> "np.ndarray":
    """Alpha of the atlas, shape (size, size), row 0 = v 0."""
    c = (np.arange(size, dtype=np.float64) + 0.5) / size
    u, v = np.meshgrid(c, c)
    a = np.zeros((size, size), np.float64)
    a[(u >= 0.5) & (v < 0.5)] = 0.5
    a[(u < 0.5) & (v >= 0.5)] = 1.0
    q = (u < 0.5) & (v < 0.5)
    lu, lv = u / 0.5, v / 0.5
    dv = (lv - 0.5) / 0.42
    taper = 1.0 - 0.35 * np.clip(dv, -1.0, 1.0) ** 2
    r = np.sqrt(((lu - 0.5) / 0.30 / np.maximum(taper, 0.35)) ** 2 + dv ** 2)
    leaf = np.where(r <= 0.84, 1.0, np.where(r < 1.04, (1.04 - r) / 0.20, 0.0))
    a[q] = leaf[q]
    return a


def _atlas_rgba(size: int = ATLAS_SIZE) -> "np.ndarray":
    c = (np.arange(size, dtype=np.float64) + 0.5) / size
    u, v = np.meshgrid(c, c)
    vein = 0.5 + 0.5 * np.cos(36.0 * (u - 0.25) + 12.0 * np.abs(v - 0.25))
    rgba = np.zeros((size, size, 4), np.float32)
    rgba[..., 0] = 0.08 + 0.08 * vein
    rgba[..., 1] = 0.34 + 0.16 * vein
    rgba[..., 2] = 0.06 + 0.04 * vein
    rgba[..., 3] = atlas_alpha(size)
    return rgba


def edge_alpha(size: tuple[int, int] = EDGE_SIZE) -> "np.ndarray":
    w, h = size
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    dc = np.sqrt(u * u + v * v)
    dm = np.sqrt((u - 0.55) ** 2 + (v - 0.6) ** 2)
    a = np.where(dc < 0.35, 1.0, np.where(dc < 0.45, (0.45 - dc) / 0.1, 0.0))
    a = np.where(u > 0.85, 1.0, a)
    ring = np.where(dm < 0.12, 1.0, np.where(dm < 0.2, (0.2 - dm) / 0.08, 0.0))
    return np.maximum(a, ring)


def edge_rgba(size: tuple[int, int] = EDGE_SIZE) -> "np.ndarray":
    w, h = size
    rgba = np.zeros((h, w, 4), np.float32)
    rgba[..., 0] = 0.15
    rgba[..., 1] = 0.45
    rgba[..., 2] = 0.10
    rgba[..., 3] = edge_alpha(size)
    return rgba


def make_edge_image(name: str = "OmmEdgeImage", float_buffer: bool = False) -> "bpy.types.Image":
    w, h = EDGE_SIZE
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=float_buffer)
    img.pixels.foreach_set(edge_rgba().ravel())
    img.pack()
    return img


LETTER_PATTERN = (
    "11000011",
    "11000001",
    "11000000",
    "11000000",
    "11111000",
    "11000000",
    "11000000",
    "11111100",
)


def letter_alpha() -> "np.ndarray":
    blocks = np.array([[c == "1" for c in row] for row in reversed(LETTER_PATTERN)], np.float64)
    return np.kron(blocks, np.ones((LETTER_TEXELS, LETTER_TEXELS)))


def make_letter_image(name: str = "OmmLetter") -> "bpy.types.Image":
    a = letter_alpha()
    n = a.shape[0]
    rgba = np.empty((n, n, 4), np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 0.8, 0.3, 0.1
    rgba[..., 3] = a
    img = bpy.data.images.new(name=name, width=n, height=n, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_atlas_image(name: str = "OmmLeafAtlas", alpha_format: str = "BYTE4",
                     external_path: str | None = None) -> "bpy.types.Image":
    if alpha_format not in ALPHA_FORMATS:
        raise ValueError(f"alpha_format must be one of {ALPHA_FORMATS}, got {alpha_format!r}")
    img = bpy.data.images.new(name=name, width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=True,
                              float_buffer=(alpha_format == "FLOAT4"))
    img.pixels.foreach_set(_atlas_rgba().ravel())
    if external_path is None:
        img.pack()
        return img
    if alpha_format != "BYTE4":
        raise ValueError("external_path needs BYTE4")
    img.filepath_raw = external_path
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
    ext = bpy.data.images.load(external_path)
    ext.name = name
    ext.alpha_mode = 'STRAIGHT'
    return ext


# ==============================================================================
# Materials
# ==============================================================================

def _image_node(nt, img, interpolation: str, extension: str):
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "OmmAlphaImage"
    tex.image = img
    tex.interpolation = interpolation
    tex.extension = extension
    return tex


def make_leaf_material(name: str, img, kind: str = "mix", interpolation: str = "Linear",
                       extension: str = "REPEAT") -> "bpy.types.Material":
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if kind == "opaque":
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (0.12, 0.40, 0.08, 1.0)
        nt.links.new(diff.outputs["BSDF"], out.inputs["Surface"])
        return mat
    tex = _image_node(nt, img, interpolation, extension)
    if kind == "principled":
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.5
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1.0) if kind == "tinted" else (1.0, 1.0, 1.0, 1.0)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(tex.outputs["Color"], diff.inputs["Color"])
    surface = diff.outputs["BSDF"]
    if kind == "emission":
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 0.2
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(diff.outputs["BSDF"], add.inputs[0])
        nt.links.new(emit.outputs["Emission"], add.inputs[1])
        surface = add.outputs["Shader"]
    if kind == "mix_inv":
        nt.links.new(surface, mix.inputs[1])
        nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    else:
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(surface, mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    fac = tex.outputs["Alpha"]
    if kind == "procedural":
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 8.0
        fac = noise.outputs["Fac"]
    nt.links.new(fac, mix.inputs["Fac"])

    if kind == "mapping":
        uvn = nt.nodes.new("ShaderNodeUVMap")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Location"].default_value = (0.01, 0.0, 0.0)
        nt.links.new(uvn.outputs["UV"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    elif kind == "uvmap":
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "UVMap"
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    elif kind == "texcoord":
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    elif kind == "lightpath":
        lp = nt.nodes.new("ShaderNodeLightPath")
        mixc = nt.nodes.new("ShaderNodeMix")
        mixc.data_type = 'RGBA'
        mixc.inputs["A"].default_value = (0.1, 0.3, 0.1, 1.0)
        nt.links.new(lp.outputs["Is Camera Ray"], mixc.inputs["Factor"])
        nt.links.new(tex.outputs["Color"], mixc.inputs["B"])
        nt.links.new(mixc.outputs["Result"], diff.inputs["Color"])
    elif kind == "aov":
        aov = nt.nodes.new("ShaderNodeOutputAOV")
        aov.aov_name = "omm_aov"
        nt.links.new(tex.outputs["Color"], aov.inputs["Color"])
    elif kind == "noshadow":
        mat.use_transparent_shadow = False
    return mat


def _diffuse(name: str, color) -> "bpy.types.Material":
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _ground_material(kind: str = "plain") -> "bpy.types.Material":
    mat = _diffuse("OmmGround", (0.72, 0.68, 0.60))
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfDiffuse")
    if kind == "ao":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.only_local = False
        ao.inputs["Color"].default_value = (0.72, 0.68, 0.60, 1.0)
        nt.links.new(ao.outputs["Color"], bsdf.inputs["Color"])
    elif kind == "tdepth":
        lp = nt.nodes.new("ShaderNodeLightPath")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = 0.001
        nt.links.new(lp.outputs["Transparent Depth"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])
    return mat


# ==============================================================================
# Geometry
# ==============================================================================

def _uv_rect(region):
    return tuple(region) if isinstance(region, tuple) else ATLAS_REGIONS[region]


def cards_object(scene, name: str, cards: list, materials: list, mesh=None) -> "bpy.types.Object":
    if mesh is None:
        verts, tris, uvs, mat_idx = [], [], [], []
        for center, rot, (hx, hy), region, mi in cards:
            u0, v0, u1, v1 = _uv_rect(region)
            base = len(verts)
            for (x, y), uv in zip(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)),
                                  ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                p = Vector(center) + rot @ Vector((x, y, 0.0))
                verts.append((p.x, p.y, p.z))
                uvs.append(uv)
            for t in ((0, 1, 2), (0, 2, 3)):
                tris.append(tuple(base + i for i in t))
                mat_idx.append(mi)
        mesh = bpy.data.meshes.new(name + "Mesh")
        mesh.from_pydata(verts, [], tris)
        uvl = mesh.uv_layers.new(name="UVMap")
        loop_uv = []
        for tri in tris:
            for vi in tri:
                loop_uv.extend(uvs[vi])
        uvl.uv.foreach_set("vector", loop_uv)
        for m in materials:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index", mat_idx)
        mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def _rot(rng, tilt: float) -> "Matrix":
    return Euler((float(rng.uniform(-tilt, tilt)), float(rng.uniform(-tilt, tilt)),
                  float(rng.uniform(0.0, 2.0 * math.pi))), 'XYZ').to_matrix()


def slab_cards(rng, n_side: int, spacing: float, z: tuple[float, float], half: float, region="leaf",
               mi: int = 0, tilt: float = 0.5, offset=(0.0, 0.0)) -> list:
    cards = []
    for gy in range(n_side):
        for gx in range(n_side):
            cx = offset[0] + (gx - 0.5 * (n_side - 1)) * spacing + float(rng.uniform(-0.1, 0.1)) * spacing
            cy = offset[1] + (gy - 0.5 * (n_side - 1)) * spacing + float(rng.uniform(-0.1, 0.1)) * spacing
            cz = float(rng.uniform(*z))
            cards.append(((cx, cy, cz), _rot(rng, tilt), (half, half), region, mi))
    return cards


def _ground(scene, kind: str = "plain", size: float = 6.0) -> "bpy.types.Object":
    mesh = bpy.data.meshes.new("OmmGroundMesh")
    mesh.from_pydata([(-size, -size, 0.0), (size, -size, 0.0), (size, size, 0.0), (-size, size, 0.0)], [],
                     [(0, 1, 2), (0, 2, 3)])
    mesh.materials.append(_ground_material(kind))
    mesh.update()
    obj = bpy.data.objects.new("OmmGround", mesh)
    scene.collection.objects.link(obj)
    return obj


def _sun(scene, rot_deg=(20.0, 10.0, 0.0), energy: float = 4.5) -> "bpy.types.Object":
    data = bpy.data.lights.new("OmmSun", type='SUN')
    data.energy = energy
    data.angle = math.radians(2.0)
    obj = bpy.data.objects.new("OmmSun", data)
    scene.collection.objects.link(obj)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), 'XYZ')
    return obj


def _camera(scene, location, target, lens: float = 35.0) -> "bpy.types.Object":
    data = bpy.data.cameras.new("OmmCamera")
    data.lens = lens
    obj = bpy.data.objects.new("OmmCamera", data)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = obj
    return obj


def _canopy_extras(scene, rng, mix_obj, mix_mat) -> None:
    neg = cards_object(scene, "CanopyMixNeg", [], [], mesh=mix_obj.data)
    neg.scale = (-1.0, 1.0, 1.0)
    neg.location = (0.0, 2.6, 0.0)
    cards = slab_cards(rng, 5, 0.36, (1.6, 2.4), 0.26, offset=(0.0, -2.2))
    mirrored = cards_object(scene, "CanopyMirrorUV", cards, [mix_mat])
    uvl = mirrored.data.uv_layers["UVMap"]
    u0, _v0, u1, _v1 = ATLAS_REGIONS["leaf"]
    flat = [0.0] * (2 * len(uvl.uv))
    uvl.uv.foreach_get("vector", flat)
    for i in range(0, len(flat), 2):
        flat[i] = u0 + u1 - flat[i]
    uvl.uv.foreach_set("vector", flat)
    mirrored.data.update()


def _volume_box(scene) -> "bpy.types.Object":
    s, z0, z1 = 3.0, 0.05, 3.0
    verts = [(-s, -s, z0), (s, -s, z0), (s, s, z0), (-s, s, z0),
             (-s, -s, z1), (s, -s, z1), (s, s, z1), (-s, s, z1)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tris = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    mesh = bpy.data.meshes.new("OmmVolumeBoxMesh")
    mesh.from_pydata(verts, [], tris)
    mat = bpy.data.materials.new("OmmVolume")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.5
    ramp = nt.nodes.new("ShaderNodeMath")
    ramp.operation = 'MULTIPLY'
    ramp.inputs[1].default_value = 0.15
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], vol.inputs["Density"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new("OmmVolumeBox", mesh)
    scene.collection.objects.link(obj)
    return obj


def _new_scene(res: tuple[int, int], samples: int) -> "bpy.types.Scene":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x, r.resolution_y = int(res[0]), int(res[1])
    r.resolution_percentage = 100
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = 0
    c.shading_system = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 8
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = OMM_TRANSPARENT_BOUNCES
    world = bpy.data.worlds.new("OmmWorld")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.18, 0.28, 0.45, 1.0)
            bg.inputs[1].default_value = 0.5
    scene.world = world
    return scene


# ==============================================================================
# Variants
# ==============================================================================

def _canopy_lite(scene, img, kind: str, opts: dict, name: str = "OmmCards", seed: int = 11, n_side: int = 10,
                 offset=(0.0, 0.0)) -> "bpy.types.Object":
    rng = np.random.default_rng(seed)
    mat = make_leaf_material(f"OmmLeaf_{kind}", img, kind, **opts)
    return cards_object(scene, name, slab_cards(rng, n_side, 0.5, (1.4, 2.0), 0.3, offset=offset), [mat])


def _under_canopy_camera(scene) -> None:
    _camera(scene, (0.0, -1.2, 1.15), (0.0, 0.6, 0.0), lens=24.0)


def build_omm_scene(variant: str, resolution: tuple[int, int] = (512, 512), samples: int = 64,
                    interpolation: str = "Linear", extension: str = "REPEAT",
                    alpha_format: str = "BYTE4", external_atlas: str | None = None) -> "bpy.types.Scene":
    """Build one `omm_*` variant in a fresh factory scene (never saved)."""
    if not variant.startswith(OMM_PREFIX):
        variant = OMM_PREFIX + variant
    if variant not in OMM_VARIANTS:
        raise ValueError(f"unknown omm variant {variant!r}; one of {', '.join(OMM_VARIANTS)}")
    if interpolation not in INTERPOLATIONS or extension not in EXTENSIONS:
        raise ValueError(f"bad interpolation / extension {interpolation!r} / {extension!r}")
    scene = _new_scene(resolution, samples)
    opts = {"interpolation": interpolation, "extension": extension}
    img = make_atlas_image(alpha_format=alpha_format, external_path=external_atlas)
    rng = np.random.default_rng(sum(map(ord, variant)))

    if variant == "omm_canopy":
        mats = [make_leaf_material("OmmLeafMix", img, "mix", **opts),
                make_leaf_material("OmmLeafMixInv", img, "mix_inv", **opts),
                make_leaf_material("OmmLeafPrincipled", img, "principled", **opts)]
        cards = slab_cards(rng, 20, 0.36, (1.6, 2.4), 0.26)
        groups = {"CanopyMix": [], "CanopyMixInv": [], "CanopyPrincipled": []}
        for i, card in enumerate(cards):
            key = ("CanopyMix", "CanopyMix", "CanopyMixInv", "CanopyPrincipled")[i % 4]
            groups[key].append(card)
        objs = {}
        for (name, cs), mat in zip(groups.items(), mats):
            objs[name] = cards_object(scene, name, cs, [mat])
        _canopy_extras(scene, rng, objs["CanopyMix"], mats[0])
        _ground(scene)
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant == "omm_canopy_volume":
        mats = [make_leaf_material("OmmLeafMix", img, "mix", **opts),
                make_leaf_material("OmmLeafMixInv", img, "mix_inv", **opts)]
        cards = slab_cards(rng, 12, 0.5, (1.4, 2.2), 0.3)
        cards_object(scene, "VolCardsMix", cards[0::2], [mats[0]])
        cards_object(scene, "VolCardsMixInv", cards[1::2], [mats[1]])
        _volume_box(scene)
        _ground(scene)
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant in ("omm_camera", "omm_camera_noshadow"):
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        cards = []
        for layer in range(8):
            y = -2.5 + 0.5 * layer
            for gz in range(5):
                for gx in range(8):
                    cx = -3.0 + (gx + 0.5) * 0.75 + float(rng.uniform(-0.08, 0.08))
                    cz = 0.2 + (gz + 0.5) * 0.56 + float(rng.uniform(-0.08, 0.08))
                    rot = Euler((math.pi / 2 + float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)),
                                 float(rng.uniform(0.0, 2 * math.pi))), 'ZXY').to_matrix()
                    cards.append(((cx, y, cz), rot, (0.3, 0.3), "leaf", 0))
        obj = cards_object(scene, "CameraCards", cards, [mat])
        if variant == "omm_camera_noshadow":
            obj.visible_shadow = False
        backdrop = cards_object(scene, "OmmBackdrop",
                                [((0.0, 2.5, 1.6), Euler((math.pi / 2, 0.0, 0.0), 'XYZ').to_matrix(), (4.0, 1.8),
                                  "opaque", 0)], [_diffuse("OmmBackdropMat", (0.8, 0.8, 0.8))])
        backdrop.name = "OmmBackdrop"
        _ground(scene)
        _sun(scene, (55.0, 0.0, 0.0))
        _camera(scene, (0.0, -6.0, 1.6), (0.0, 2.5, 1.4), lens=35.0)

    elif variant == "omm_self":
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        cards = [((0.0, 0.0, 0.6), Matrix.Identity(3), (1.0, 1.0), "opaque", 0)]
        for _ in range(40):
            c = (float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.9, 0.9)), float(rng.uniform(1.0, 1.6)))
            cards.append((c, _rot(rng, 0.3), (0.18, 0.18), "leaf", 0))
        cards_object(scene, "SelfCards", cards, [mat])
        _ground(scene)
        _sun(scene, (15.0, 8.0, 0.0))
        _camera(scene, (0.0, -1.8, 2.4), (0.0, 0.0, 0.6), lens=35.0)

    elif variant.startswith("omm_depth_"):
        n, k, kind = variant[len("omm_depth_"):].split("_")
        scene.cycles.transparent_max_bounces = int(n)
        scene.cycles.max_bounces = 0
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        cards = []
        for i in range(int(k)):
            rot = Euler((0.0, 0.0, math.radians(7.5 * i)), 'XYZ').to_matrix()
            cards.append(((0.0, 0.0, 0.5 + 0.02 * i), rot, (1.0, 1.0), "leaf" if i % 12 == 0 else "clear", 0))
        cards_object(scene, "StackCards", cards, [mat])
        _ground(scene)
        _sun(scene, (5.0, 0.0, 0.0))
        if kind == "shadow":
            _camera(scene, (0.0, 0.0, 0.3), (0.0, 0.0, 0.0), lens=12.0)
        else:
            _camera(scene, (0.0, -3.0, 3.0), (0.0, 0.0, 0.0), lens=35.0)

    elif variant.startswith("omm_stack_"):
        scene.cycles.transparent_max_bounces = int(variant[len("omm_stack_"):])
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        cards = []
        for k in range(48):
            rot = Euler((0.0, 0.0, math.radians(7.5 * k)), 'XYZ').to_matrix()
            cards.append(((0.0, 0.0, 0.5 + 0.02 * k), rot, (1.0, 1.0), "leaf" if k % 12 == 0 else "clear", 0))
        cards_object(scene, "StackCards", cards, [mat])
        _ground(scene)
        _sun(scene, (5.0, 0.0, 0.0))
        _camera(scene, (0.0, -3.0, 3.0), (0.0, 0.0, 0.0), lens=35.0)

    elif variant == "omm_mixed":
        good = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        bad = make_leaf_material("OmmLeafProcedural", img, "procedural", **opts)
        cards = slab_cards(rng, 8, 0.4, (1.2, 1.8), 0.25)
        cards = [(c, r, h, reg, i % 2) for i, (c, r, h, reg, _mi) in enumerate(cards)]
        a = cards_object(scene, "MixedA", cards, [good, bad])
        a.location = (-1.6, 0.0, 0.0)
        b = cards_object(scene, "MixedB", [], [], mesh=a.data)
        b.location = (1.6, 0.0, 0.0)
        b.visible_shadow = False
        cards_object(scene, "PureCards", slab_cards(rng, 8, 0.4, (1.2, 1.8), 0.25, offset=(0.0, 1.8)), [good])
        _ground(scene)
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant == "omm_linked":
        blockers = _canopy_lite(scene, img, "mix", opts, name="LinkedBlockers", seed=21, offset=(-1.3, 0.0))
        _canopy_lite(scene, img, "mix", opts, name="LinkedOthers", seed=22, offset=(1.3, 0.0))
        coll = bpy.data.collections.new("OmmShadowBlockers")
        scene.collection.children.link(coll)
        coll.objects.link(blockers)
        _ground(scene)
        sun = _sun(scene)
        sun.light_linking.blocker_collection = coll
        _under_canopy_camera(scene)

    elif variant in ("omm_ao", "omm_tdepth"):
        _canopy_lite(scene, img, "mix", opts)
        _ground(scene, "ao" if variant == "omm_ao" else "tdepth")
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant.startswith("omm_reject_"):
        kind = variant[len("omm_reject_"):]
        use_img = img
        if kind == "udim":
            use_img = bpy.data.images.new("OmmLeafUDIM", 64, 64, alpha=True, tiled=True)
        _canopy_lite(scene, use_img, kind, opts, name="RejectCards")
        _ground(scene)
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant in ("omm_full_record", "omm_full_record_cpu"):
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        n = 6 if variant == "omm_full_record" else OMM_FULL_RECORD_CPU_CARDS
        step = 0.1 if n == 6 else 0.6 / n
        cards = [((0.0, 0.0, 0.4 + step * k), Matrix.Identity(3), (0.8, 0.8), "partial", 0) for k in range(n)]
        cards.append(((0.0, 0.0, 1.0), Matrix.Identity(3), (0.8, 0.8), "opaque", 0))
        if variant == "omm_full_record_cpu":
            scene.cycles.transparent_max_bounces = 1024
        cards_object(scene, "RecordCards", cards, [mat])
        _ground(scene)
        _sun(scene, (0.0, 0.0, 0.0))
        _camera(scene, (0.0, -2.5, 2.0), (0.0, 0.0, 0.2), lens=35.0)

    elif variant == "omm_nocutout":
        _canopy_lite(scene, img, "opaque", opts, name="OpaqueCards")
        _ground(scene)
        _sun(scene)
        _under_canopy_camera(scene)

    elif variant.startswith("omm_limit_"):
        k, u = (int(x) for x in variant[len("omm_limit_"):].split("_"))
        scene.cycles.transparent_max_bounces = OMM_LIMIT_BOUNCES
        mat = make_leaf_material("OmmLeafMix", img, "mix", **opts)
        regions = ["clear"] * k + ["partial"] * u
        cards = [((0.0, 0.0, 0.4 + 0.08 * i), Matrix.Identity(3), (2.5, 2.5), reg, 0)
                 for i, reg in enumerate(regions)]
        obj = cards_object(scene, "LimitCards", cards, [mat])
        for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                     "visible_volume_scatter"):
            setattr(obj, attr, False)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
        _ground(scene)
        _sun(scene, (0.0, 0.0, 0.0))
        _camera(scene, (0.0, -2.5, 3.0), (0.0, 0.0, 0.0), lens=35.0)

    elif variant == "omm_canopy_prod":
        mats = [make_leaf_material("OmmLeafMix", img, "mix", **opts),
                make_leaf_material("OmmLeafMixInv", img, "mix_inv", **opts),
                make_leaf_material("OmmLeafPrincipled", img, "principled", **opts)]
        tile = 12.0
        for mi, mat in enumerate(mats):
            cards = slab_cards(np.random.default_rng(100 + mi), 100, tile / 100.0, (1.6, 3.4), 0.09,
                               offset=(0.04 * mi, 0.03 * mi))
            base = cards_object(scene, f"ProdTile{mi}", cards, [mat])
            for gx in range(-3, 4):
                for gy in range(-3, 4):
                    if gx == 0 and gy == 0:
                        continue
                    inst = cards_object(scene, f"ProdTile{mi}_{gx}_{gy}", [], [], mesh=base.data)
                    inst.location = (gx * tile, gy * tile, 0.0)
        _ground(scene, size=45.0)
        _sun(scene)
        _camera(scene, (0.0, -8.0, 1.2), (0.0, 12.0, 0.5), lens=20.0)

    elif variant == "omm_letter":
        letter = make_letter_image()
        mat = make_leaf_material("OmmLetterMix", letter, "mix", interpolation="Closest",
                                 extension="CLIP")
        cards_object(scene, "LetterCard", [((0.0, 0.0, 0.0), Matrix.Identity(3), (1.0, 1.0),
                                            (0.0, 0.0, 1.0, 1.0), 0)], [mat])
        scene.render.film_transparent = True
        cam = _camera(scene, (0.0, 0.0, 3.0), (0.0, 0.0, 0.0))
        cam.data.type = 'ORTHO'
        cam.data.ortho_scale = 1.9
        cam.rotation_euler = (0.0, 0.0, 0.0)

    elif variant == "omm_edges":
        edge = make_edge_image(float_buffer=(alpha_format == "FLOAT4"))
        mats = [make_leaf_material("OmmEdgeMix", edge, "mix", **opts),
                make_leaf_material("OmmEdgeMixInv", edge, "mix_inv", **opts)]
        cards = []
        for k, rect in enumerate(EDGE_CARDS.values()):
            for mi in (0, 1):
                x = -1.6 + 0.8 * k
                y = -0.5 + 1.0 * mi
                cards.append(((x, y, 1.0), Matrix.Identity(3), (0.35, 0.35), rect, mi))
        cards_object(scene, "EdgeCards", cards, mats)
        _ground(scene)
        _sun(scene, (0.0, 0.0, 0.0))
        _camera(scene, (0.0, -3.0, 3.2), (0.0, 0.0, 0.0), lens=30.0)

    return scene


# ==============================================================================
# Facts and fingerprint (tests)
# ==============================================================================

def _region_of(uv) -> str | None:
    for name, (u0, v0, u1, v1) in ATLAS_REGIONS.items():
        if u0 - 1e-6 <= uv[0] <= u1 + 1e-6 and v0 - 1e-6 <= uv[1] <= v1 + 1e-6:
            return name
    return None


def material_facts(mat) -> dict:
    nt = mat.node_tree
    types = sorted(n.bl_idname for n in nt.nodes)
    trans = [tuple(round(x, 6) for x in n.inputs["Color"].default_value[:3])
             for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfTransparent"]
    alpha_links = [(l.from_node.bl_idname, l.from_socket.identifier, l.to_node.bl_idname, l.to_socket.identifier)
                   for l in nt.links if l.to_socket.identifier in ("Fac", "Alpha")]
    images = [n.image for n in nt.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image is not None]
    filters = sorted((n.name, n.interpolation, n.extension, n.projection) for n in nt.nodes
                     if n.bl_idname == "ShaderNodeTexImage")
    return {
        "image_filters": filters,
        "nodes": types,
        "transparent_colors": trans,
        "alpha_links": alpha_links,
        "image_sources": [i.source for i in images],
        "transparent_shadow": bool(mat.use_transparent_shadow),
    }


def omm_scene_facts(scene) -> dict:
    objects = {}
    for ob in scene.objects:
        if ob.type != 'MESH':
            continue
        me = ob.data
        uvl = me.uv_layers.get("UVMap")
        regions: dict[str, int] = {}
        per_mat: dict[str, int] = {}
        for p in me.polygons:
            mname = me.materials[p.material_index].name if me.materials else ""
            per_mat[mname] = per_mat.get(mname, 0) + 1
            if uvl is not None:
                cu = sum(uvl.uv[li].vector[0] for li in p.loop_indices) / p.loop_total
                cv = sum(uvl.uv[li].vector[1] for li in p.loop_indices) / p.loop_total
                key = str(_region_of((cu, cv)))
                regions[key] = regions.get(key, 0) + 1
        objects[ob.name] = {"mesh": me.name, "tris": len(me.polygons), "visible_shadow": ob.visible_shadow,
                            "materials": [m.name for m in me.materials], "tris_per_material": per_mat,
                            "regions": regions}
    blockers = [ob.name for ob in scene.objects
                if getattr(ob, "light_linking", None) is not None and ob.light_linking.blocker_collection]
    return {
        "objects": objects,
        "materials": {m.name: material_facts(m) for m in bpy.data.materials if m.node_tree is not None},
        "transparent_max_bounces": scene.cycles.transparent_max_bounces,
        "shadow_linked_lights": blockers,
        "resolution": (scene.render.resolution_x, scene.render.resolution_y),
        "images": {img.name: list(img.size) for img in bpy.data.images},
    }


def scene_fingerprint(scene) -> str:
    h = hashlib.md5()
    for ob in sorted(scene.objects, key=lambda o: o.name):
        h.update(ob.name.encode())
        h.update(repr([list(r) for r in ob.matrix_basis]).encode())
        h.update(repr((ob.visible_shadow, ob.visible_camera)).encode())
        if ob.type == 'LIGHT':
            d = ob.data
            h.update(repr((d.type, d.energy, tuple(d.color), getattr(d, "angle", None),
                           getattr(d, "size", None))).encode())
        elif ob.type == 'CAMERA':
            d = ob.data
            h.update(repr((d.type, d.lens, d.sensor_width, d.sensor_fit, d.dof.use_dof)).encode())
        if ob.type == 'MESH':
            me = ob.data
            co = np.zeros(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            loops = np.zeros(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", loops)
            mi = np.zeros(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", mi)
            h.update(co.tobytes() + loops.tobytes() + mi.tobytes())
            for uvl in me.uv_layers:
                uv = np.zeros(len(me.loops) * 2, np.float32)
                uvl.uv.foreach_get("vector", uv)
                h.update(uv.tobytes())
            h.update(repr([m.name for m in me.materials]).encode())
    for img in sorted(bpy.data.images, key=lambda i: i.name):
        if img.source == 'TILED' or img.size[0] == 0:
            h.update(repr((img.name, img.source)).encode())
            continue
        px = np.zeros(img.size[0] * img.size[1] * img.channels, np.float32)
        img.pixels.foreach_get(px)
        h.update(img.name.encode() + px.tobytes())
    for mat in sorted(bpy.data.materials, key=lambda m: m.name):
        if mat.node_tree is None:
            continue
        h.update(repr(material_facts(mat)).encode())
    if scene.world is not None and scene.world.node_tree is not None:
        for n in sorted(scene.world.node_tree.nodes, key=lambda n: n.name):
            for i in n.inputs:
                if hasattr(i, "default_value"):
                    v = i.default_value
                    h.update(repr((n.name, i.identifier, tuple(v) if hasattr(v, "__len__") else v)).encode())
    h.update(repr((scene.cycles.transparent_max_bounces, scene.render.resolution_x,
                   scene.render.resolution_y)).encode())
    return h.hexdigest()
