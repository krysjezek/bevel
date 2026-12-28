# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Benchmark-gate scene catalogue and feature-neutral procedural scene builders.

The specs (`SceneSpec`, `PROCEDURAL`, `load_production`, `scene_set`) are plain Python so the
orchestrator and unit tests can import this module without Blender. The `build_*` functions run
inside Blender (called by `bevel_gate_bench.py`). Builders never set any `bevel_*` property.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

try:
    import bmesh
    import bpy
    from mathutils import Euler, Matrix, Vector
    import numpy as np
except ImportError:  # Plain Python (orchestrator, unit tests): only the specs are used.
    bmesh = bpy = Euler = Matrix = Vector = np = None


@dataclass(frozen=True)
class SceneSpec:
    name: str
    builder: str | None
    builder_kwargs: dict = field(default_factory=dict)
    blend: str | None = None
    pct: int | None = None
    spp: int = 64
    ref_spp: int = 2048
    machines: tuple[str, ...] = ("main", "render")
    production: bool = False
    # BEVEL: BV-B10-0 begin
    frame: int | None = None  # production stills: the frame to render (None = as saved)
    opt_in: bool = False  # production entries selectable by name only, never part of "all"
    # BEVEL: BV-B10-0 end


def _proc(name: str, builder: str, spp: int, ref_spp: int, **kwargs) -> SceneSpec:
    return SceneSpec(
        name=name,
        builder=builder,
        builder_kwargs={**kwargs, "samples": spp},
        spp=spp,
        ref_spp=ref_spp,
        machines=("main", "render"),
        production=False,
    )


# Procedural benchmark scene presets (sizes, spp, and reference spp).
PROCEDURAL: dict[str, SceneSpec] = {
    s.name: s
    for s in (
        _proc("pinhole", "build_pinhole_room", 64, 4096, res_x=1536, res_y=1536, world_sampling="NONE"),
        _proc("pinhole_nee", "build_pinhole_room", 64, 4096, res_x=1536, res_y=1536, world_sampling="AUTOMATIC"),
        _proc("many120", "build_many_lights", 32, 2048, res_x=1920, res_y=1080, num_local_lights=120),
        _proc("many960", "build_many_lights", 32, 2048, res_x=1920, res_y=1080, num_local_lights=960),
        _proc("cornell", "build_cornell_interior", 64, 4096, res_x=1920, res_y=1440),
        _proc("sphere", "build_glass_sphere", 128, 16384, res_x=1024, res_y=1024),
        _proc("ring", "build_chrome_ring", 128, 16384, res_x=1024, res_y=1024),
        _proc("vase", "build_vase", 64, 8192, res_x=1920, res_y=1080, use_denoising=False),
        _proc("alu", "build_alu", 64, 4096, res_x=1920, res_y=1080, use_denoising=True),
        _proc("product", "build_product", 64, 4096, res_x=1920, res_y=1080, use_denoising=True),
        _proc("foliage", "build_foliage", 64, 2048, res_x=1536, res_y=1536, num_layers=40, grid_n=16),
        # Block 2 (detail-true denoise guides): bump-driven reflection detail under the denoiser.
        _proc("chrome_pattern", "build_chrome_pattern", 64, 4096, res_x=1920, res_y=1080, use_denoising=True),
        _proc("alu_dof", "build_alu", 64, 4096, res_x=1920, res_y=1080, use_denoising=True, dof_fstop=2.0),
    )
}


def load_production(path: Path) -> dict[str, SceneSpec]:
    """Read the machine-local production scene map; a missing file means no production scenes."""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"{p}: unsupported schema_version {data.get('schema_version')!r}")
    out: dict[str, SceneSpec] = {}
    for name, e in data.get("scenes", {}).items():
        out[name] = SceneSpec(
            name=name,
            builder=None,
            builder_kwargs={},
            blend=str(e["blend"]),
            pct=None if e.get("pct") is None else int(e["pct"]),
            spp=int(e["spp"]),
            ref_spp=int(e["ref_spp"]),
            machines=tuple(e["machines"]),
            production=True,
            # BEVEL: BV-B10-0 begin
            frame=None if e.get("frame") is None else int(e["frame"]),
            opt_in=bool(e.get("opt_in", False)),
            # BEVEL: BV-B10-0 end
        )
    return out


def scene_set(machine: str, local_json: Path) -> list[SceneSpec]:
    """Procedural scenes for `machine` plus production entries that list it."""
    specs = [s for s in PROCEDURAL.values() if machine in s.machines]
    specs += [s for s in load_production(local_json).values()
              if machine in s.machines and not s.opt_in]  # BEVEL: BV-B10-0 (opt-in rows by name only)
    return specs


# ==============================================================================
# Sequence shots (Block 3 temporal gate, `bevel_gate_temporal.py`)
# ==============================================================================

@dataclass(frozen=True)
class ShotSpec:
    """A frame range of one scene. Frames `frames[0]..frames[1]` are scored; temporal configs also
    render `halo` frames on each side. `camera` is "scene" (as animated) or "lock:<frame>" (camera
    animation cleared in memory, matrix frozen at that frame: a static-camera shot). `border` is
    (x0, y0, x1, y1) in Blender's normalised render-border coordinates (y up), or None."""
    name: str
    scene: str
    frames: tuple[int, int]
    halo: int = 3
    camera: str = "scene"
    pct: int | None = None
    border: tuple[float, float, float, float] | None = None
    spp: int = 32
    ref_spp: int = 1024
    machines: tuple[str, ...] = ("main", "render")
    builder: str | None = None
    builder_kwargs: dict = field(default_factory=dict)
    blend: str | None = None
    production: bool = False
    res: tuple[int, int] | None = None  # before pct; disk estimates, and the anim bench sets it

    @property
    def static(self) -> bool:
        return lock_frame(self.camera) is not None


def lock_frame(camera: str) -> int | None:
    """"lock:<frame>" -> frame; "scene" -> None; anything else raises ValueError."""
    if camera == "scene":
        return None
    if isinstance(camera, str) and camera.startswith("lock:"):
        try:
            return int(camera[len("lock:"):])
        except ValueError:
            pass
    raise ValueError(f"camera must be 'scene' or 'lock:<frame>', got {camera!r}")


def parse_shot(name: str, e: dict, scenes: dict[str, SceneSpec]) -> ShotSpec:
    """One `shots` entry of `gate_scenes.local.json` -> ShotSpec (the scene must be a production
    entry of the same file). Raises ValueError on a bad entry."""
    scene = scenes.get(e.get("scene"))
    if scene is None:
        raise ValueError(f"shot {name!r}: unknown scene {e.get('scene')!r}")
    frames = e.get("frames")
    if not (isinstance(frames, (list, tuple)) and len(frames) == 2 and int(frames[0]) <= int(frames[1])):
        raise ValueError(f"shot {name!r}: frames must be [a, b] with a <= b, got {frames!r}")
    halo = int(e.get("halo", 3))  # temporal radius is checked against it at plan time
    if halo < 0:
        raise ValueError(f"shot {name!r}: halo must be >= 0")
    camera = str(e.get("camera", "scene"))
    lock_frame(camera)
    border = e.get("border")
    if border is not None:
        border = tuple(float(v) for v in border)
        if not (len(border) == 4 and 0.0 <= border[0] < border[2] <= 1.0 and 0.0 <= border[1] < border[3] <= 1.0):
            raise ValueError(f"shot {name!r}: border must be [x0, y0, x1, y1] in 0..1 with x0 < x1, y0 < y1")
    pct = e.get("pct", scene.pct)
    res = e.get("res")
    if res is not None:
        res = tuple(int(v) for v in res)
        if not (len(res) == 2 and res[0] > 0 and res[1] > 0):
            raise ValueError(f"shot {name!r}: res must be [width, height] > 0")
    return ShotSpec(
        name=name, scene=scene.name, frames=(int(frames[0]), int(frames[1])), halo=halo, camera=camera,
        pct=None if pct is None else int(pct), border=border, spp=int(e.get("spp", 32)),
        ref_spp=int(e.get("ref_spp", 1024)), machines=tuple(e.get("machines", scene.machines)),
        builder=None, builder_kwargs={}, blend=scene.blend, production=True, res=res,
    )


def load_shots(path: Path) -> dict[str, ShotSpec]:
    """The `shots` block of the machine-local scene map; a missing file means no production shots."""
    p = Path(path)
    if not p.exists():
        return {}
    scenes = load_production(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    return {name: parse_shot(name, e, scenes) for name, e in data.get("shots", {}).items()}


# CPU tests and smoke: 12 scored frames (3..14) + halo 2, rendered frames 1..16.
PROCEDURAL_SHOTS: dict[str, ShotSpec] = {
    s.name: s
    for s in (
        ShotSpec(name="temporal_dolly", scene="temporal_dolly", frames=(3, 14), halo=2, spp=16, ref_spp=512,
                 builder="build_temporal_dolly", builder_kwargs={"res_x": 128, "res_y": 128, "samples": 16}),
    )
}


# BEVEL: BV-B5-0 begin
# Block 5 animation-plumbing sequences, defined in `gate_scenes.local.json` (`shots` block); the committed
# `gate_scenes.example.json` shows the shape. name -> (scene, scored frame range or None = any).
ANIM_SEQUENCES: dict[str, tuple[str, tuple[int, int] | None]] = {
    "seq_a": ("interior_a", (10, 24)),
    "seq_b": ("interior_b", None),
}


def anim_sequences(machine: str, local_json: Path) -> list[ShotSpec]:
    """The Block 5 sequence shots that `local_json` defines for `machine` (names in ANIM_SEQUENCES);
    a defined sequence whose scene or frame range differs from ANIM_SEQUENCES raises ValueError."""
    shots = load_shots(local_json)
    out = []
    for name in ANIM_SEQUENCES:
        shot = shots.get(name)
        if shot is None or machine not in shot.machines:
            continue
        check_anim_sequence(shot)
        out.append(shot)
    return out


ANIM_SEQ_SCENE_FRAMES = 15  # a sequence without a fixed range: the first 15 frames of its scene range


def check_anim_sequence(shot: ShotSpec) -> None:
    """ValueError when a named sequence's scene differs from ANIM_SEQUENCES, or (fixed-range sequence,
    e.g. seq_a 10-24) its frame range does."""
    scene, frames = ANIM_SEQUENCES[shot.name]
    if shot.scene != scene or (frames is not None and tuple(shot.frames) != frames):
        raise ValueError(f"sequence {shot.name!r} must be scene {scene!r}"
                         + (f" frames {list(frames)}" if frames else "")
                         + f", got {shot.scene!r} {list(shot.frames)}")


def resolve_scene_range(frame_start: int, count: int = ANIM_SEQ_SCENE_FRAMES) -> tuple[int, int]:
    """Run-time range of a sequence with no fixed frames: (frame_start, frame_start + count - 1)."""
    return int(frame_start), int(frame_start) + int(count) - 1
# BEVEL: BV-B5-0 end


# BEVEL: BV-B10-0 begin
# Block 10 (Fast Cut-Out Shadows) gate scenes. Procedural `omm_*` scenes (`bevel_gate_omm.py`) are
# opt-in by name (`bevel_gate.py run --scenes omm_canopy,...`) and never part of the default set.
OMM_PROCEDURAL_RES = (512, 512)
OMM_PROCEDURAL_SPP = 64
OMM_PROCEDURAL_REF_SPP = 4096


def _omm_variants() -> tuple[str, ...]:
    import sys as _sys
    _here = str(Path(__file__).resolve().parent)
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import bevel_gate_omm

    return bevel_gate_omm.OMM_VARIANTS


OMM_PROCEDURAL: dict[str, SceneSpec] = {
    v: SceneSpec(name=v, builder="build_omm",
                 builder_kwargs={"variant": v, "res_x": OMM_PROCEDURAL_RES[0], "res_y": OMM_PROCEDURAL_RES[1],
                                 "samples": OMM_PROCEDURAL_SPP},
                 spp=OMM_PROCEDURAL_SPP, ref_spp=OMM_PROCEDURAL_REF_SPP, machines=("main", "render"),
                 production=False)
    for v in _omm_variants()
}
OMM_FIELD_FRAMES = (60, 300, 480)
OMM_FIELD_ROWS = tuple(f"{shot}{size}_f{f}" for size in ("", "_full") for shot in ("foliage_a", "foliage_b")
                       for f in OMM_FIELD_FRAMES) + tuple(f"foliage_a_cpu_f{f}" for f in OMM_FIELD_FRAMES)


def omm_procedural_spec(name: str) -> SceneSpec | None:
    """`OMM_PROCEDURAL[name]`, or for "<name>@<px>" the same scene at px x px; None when unknown."""
    base, sep, px = name.partition("@")
    spec = OMM_PROCEDURAL.get(base)
    if spec is None or (sep and not px.isdigit()):
        return None
    if not sep:
        return spec
    kwargs = {**spec.builder_kwargs, "res_x": int(px), "res_y": int(px)}
    return SceneSpec(name=name, builder=spec.builder, builder_kwargs=kwargs, spp=spec.spp,
                     ref_spp=spec.ref_spp, machines=spec.machines, production=False)


def omm_field_rows(machine: str, local_json: Path) -> list[SceneSpec]:
    """The foliage cutout rows (`OMM_FIELD_ROWS`) that `local_json` defines for `machine`."""
    prod = load_production(local_json)
    out = []
    for name in OMM_FIELD_ROWS:
        s = prod.get(name)
        if s is None or machine not in s.machines:
            continue
        if s.frame != int(name.rsplit("_f", 1)[1]):
            raise ValueError(f"Foliage row {name!r} must render frame {name.rsplit('_f', 1)[1]}, got {s.frame!r}")
        out.append(s)
    return out


def build_omm(variant: str, res_x: int, res_y: int, samples: int = 64, **kwargs) -> bpy.types.Scene:
    """`bevel_gate_omm.build_omm_scene` for the bench (`builder="build_omm"`)."""
    import sys as _sys
    _here = str(Path(__file__).resolve().parent)
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import bevel_gate_omm

    return bevel_gate_omm.build_omm_scene(variant, (res_x, res_y), samples, **kwargs)
# BEVEL: BV-B10-0 end


def shot_set(machine: str, local_json: Path) -> list[ShotSpec]:
    """Procedural shots for `machine` plus production shots that list it."""
    shots = [s for s in PROCEDURAL_SHOTS.values() if machine in s.machines]
    shots += [s for s in load_shots(local_json).values() if machine in s.machines]
    return shots


# ==============================================================================
# Shared helpers
# ==============================================================================

def _new_scene(res_x: int, res_y: int, samples: int) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    return scene


def _simple_world(scene: bpy.types.Scene, color, strength: float) -> None:
    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (*color, 1.0)
            bg.inputs[1].default_value = strength
    scene.world = world


def _add_camera(scene: bpy.types.Scene, location, target, lens: float) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    direction = Vector(target) - Vector(location)
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj
    return cam_obj


def _make_diffuse_mat(name: str, color) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_plane(name: str, location, rotation, scale, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def _shade_smooth(obj: bpy.types.Object) -> None:
    for poly in obj.data.polygons:
        poly.use_smooth = True


# ==============================================================================
# pinhole / pinhole_nee
# ==============================================================================

def _add_box(name: str, location, scale, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def build_pinhole_room(
    res_x: int = 1536, res_y: int = 1536, samples: int = 64, world_sampling: str = "NONE"
) -> bpy.types.Scene:
    """Closed Cornell box lit only by exterior sky through a narrow right-wall pinhole."""
    scene = _new_scene(res_x, res_y, samples)
    c = scene.cycles
    c.use_guiding = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 8
    c.diffuse_bounces = 6
    c.glossy_bounces = 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.shading_system = False
    _simple_world(scene, (1.0, 0.94, 0.84), 40.0)
    scene.world.cycles.sampling_method = world_sampling

    mat_white = _make_diffuse_mat("White", (0.72, 0.72, 0.72))
    mat_red = _make_diffuse_mat("Red", (0.75, 0.18, 0.16))
    mat_green = _make_diffuse_mat("Green", (0.18, 0.72, 0.22))
    mat_baffle = _make_diffuse_mat("Baffle", (0.65, 0.65, 0.65))

    # Room interior spans x in [-2, 2], y in [-2, 2], z in [0, 3].
    _add_box("Floor", (0.0, 0.0, -0.05), (2.2, 2.2, 0.05), mat_white)
    _add_box("Ceiling", (0.0, 0.0, 3.05), (2.2, 2.2, 0.05), mat_white)
    _add_box("BackWall", (0.0, 2.05, 1.5), (2.2, 0.05, 1.6), mat_white)
    _add_box("FrontWall", (0.0, -2.05, 1.5), (2.2, 0.05, 1.6), mat_white)
    _add_box("LeftWall", (-2.05, 0.0, 1.5), (0.05, 2.2, 1.6), mat_red)
    # Right wall at x = 2.0 with a 0.36 x 0.36 pinhole centred at (y = 0.4, z = 1.8).
    _add_box("RightWall_Bottom", (2.05, 0.0, 0.81), (0.05, 2.2, 0.81), mat_green)
    _add_box("RightWall_Top", (2.05, 0.0, 2.49), (0.05, 2.2, 0.51), mat_green)
    _add_box("RightWall_Front", (2.05, -0.89, 1.80), (0.05, 1.11, 0.18), mat_green)
    _add_box("RightWall_Back", (2.05, 1.29, 1.80), (0.05, 0.71, 0.18), mat_green)
    _add_box("CenterBlock", (-0.55, 0.35, 0.55), (0.45, 0.45, 0.55), mat_baffle)

    _add_camera(scene, (0.0, -1.75, 1.45), (0.0, 0.6, 1.25), lens=26.0)
    return scene


# ==============================================================================
# many120 / many960
# ==============================================================================

def _make_glossy_floor_mat(name: str, roughness: float = 0.14) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.38, 0.40, 0.44, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.25
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _setup_directional_sky_world(scene: bpy.types.Scene) -> None:
    """Procedural high-contrast sky with a bright directional hotspot."""
    world = bpy.data.worlds.new("ManyLightSky")
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    dot_node = nt.nodes.new("ShaderNodeVectorMath")
    dot_node.operation = 'DOT_PRODUCT'
    dot_node.inputs[1].default_value = (0.75, 0.20, 0.63)
    clamp_node = nt.nodes.new("ShaderNodeClamp")
    clamp_node.inputs["Min"].default_value = 0.0
    clamp_node.inputs["Max"].default_value = 1.0
    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = 'POWER'
    pow_node.inputs[1].default_value = 8.0
    mul_node = nt.nodes.new("ShaderNodeMath")
    mul_node.operation = 'MULTIPLY_ADD'
    mul_node.inputs[1].default_value = 18.0
    mul_node.inputs[2].default_value = 0.6
    bg.inputs["Color"].default_value = (0.75, 0.85, 1.0, 1.0)
    nt.links.new(tex_coord.outputs["Generated"], dot_node.inputs[0])
    nt.links.new(dot_node.outputs["Value"], clamp_node.inputs["Value"])
    nt.links.new(clamp_node.outputs["Result"], pow_node.inputs[0])
    nt.links.new(pow_node.outputs["Value"], mul_node.inputs[0])
    nt.links.new(mul_node.outputs["Value"], bg.inputs["Strength"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world


def build_many_lights(
    res_x: int = 1920, res_y: int = 1080, samples: int = 32, num_local_lights: int = 120
) -> bpy.types.Scene:
    """Interior with many local lights, glossy floor, bright sun and a window portal."""
    scene = _new_scene(res_x, res_y, samples)
    c = scene.cycles
    c.use_light_tree = True
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.shading_system = False
    _setup_directional_sky_world(scene)
    _add_camera(scene, (0.0, -7.2, 2.1), (0.0, 1.0, 1.2), lens=28.0)

    mat_floor = _make_glossy_floor_mat("GlossyFloor", roughness=0.14)
    mat_wall = _make_diffuse_mat("MatteWall", (0.62, 0.60, 0.58))
    mat_baffle = _make_diffuse_mat("PillarWall", (0.45, 0.46, 0.50))

    _add_plane("Floor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (7.0, 7.0, 1.0), mat_floor)
    _add_plane("Ceiling", (0.0, 0.0, 4.2), (math.pi, 0.0, 0.0), (7.0, 7.0, 1.0), mat_wall)
    _add_plane("BackWall", (0.0, 5.5, 2.1), (math.pi / 2.0, 0.0, 0.0), (7.0, 2.1, 1.0), mat_wall)
    _add_plane("LeftWall", (-5.5, 0.0, 2.1), (0.0, math.pi / 2.0, 0.0), (2.1, 7.0, 1.0), mat_wall)
    # Right wall around a 2.8 x 2.0 window opening at x = +4.5.
    _add_plane("RightWallLow", (4.5, 0.0, 0.5), (0.0, -math.pi / 2.0, 0.0), (0.5, 7.0, 1.0), mat_wall)
    _add_plane("RightWallHigh", (4.5, 0.0, 3.6), (0.0, -math.pi / 2.0, 0.0), (0.6, 7.0, 1.0), mat_wall)
    _add_plane("RightWallFront", (4.5, -3.7, 2.0), (0.0, -math.pi / 2.0, 0.0), (1.0, 3.3, 1.0), mat_wall)
    _add_plane("RightWallBack", (4.5, 4.7, 2.0), (0.0, -math.pi / 2.0, 0.0), (1.0, 2.3, 1.0), mat_wall)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.0, 1.2, 2.1))
    col_l = bpy.context.active_object
    col_l.name = "ColumnLeft"
    col_l.scale = (0.45, 0.45, 2.1)
    col_l.data.materials.append(mat_baffle)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.8, 2.8, 2.1))
    col_r = bpy.context.active_object
    col_r.name = "ColumnRight"
    col_r.scale = (0.45, 0.45, 2.1)
    col_r.data.materials.append(mat_baffle)

    portal_data = bpy.data.lights.new("WindowPortal", type='AREA')
    portal_data.shape = 'RECTANGLE'
    portal_data.size = 2.8
    portal_data.size_y = 2.0
    portal_data.cycles.is_portal = True
    portal_obj = bpy.data.objects.new("WindowPortal", portal_data)
    scene.collection.objects.link(portal_obj)
    portal_obj.location = (4.45, 1.0, 2.0)
    portal_obj.rotation_euler = Vector((-1.0, 0.0, 0.0)).to_track_quat('-Z', 'Y').to_euler()

    sun_data = bpy.data.lights.new("DominantSun", type='SUN')
    sun_data.energy = 12.0
    sun_data.angle = math.radians(1.0)
    sun_data.color = (1.0, 0.94, 0.84)
    sun_obj = bpy.data.objects.new("DominantSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (6.0, 0.5, 4.0)
    sun_dir = Vector((-1.0, 0.12, -0.52)).normalized()
    sun_obj.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()

    cols = 12
    rows = max(1, num_local_lights // cols)
    idx = 0
    for r in range(rows):
        y = -3.8 + 8.6 * (r / max(rows - 1, 1))
        for col in range(cols):
            if idx >= num_local_lights:
                break
            x = -4.6 + 8.4 * (col / max(cols - 1, 1))
            z = 3.55 if (idx % 3 != 0) else 2.45
            is_area = (idx % 4 == 0)
            ldata = bpy.data.lights.new(f"CityLight_{idx:03d}", type='AREA' if is_area else 'POINT')
            if idx % 19 == 0:
                ldata.energy = 45.0
            else:
                ldata.energy = 3.5 + float((idx * 7) % 11) * 0.6
            if is_area:
                ldata.shape = 'SQUARE'
                ldata.size = 0.28
            else:
                ldata.shadow_soft_size = 0.08
            tint = idx % 3
            if tint == 0:
                ldata.color = (1.0, 0.78, 0.55)
            elif tint == 1:
                ldata.color = (0.72, 0.86, 1.0)
            else:
                ldata.color = (1.0, 0.92, 0.82)
            lobj = bpy.data.objects.new(f"CityLight_{idx:03d}", ldata)
            scene.collection.objects.link(lobj)
            lobj.location = (x, y, z)
            idx += 1
    return scene


# ==============================================================================
# cornell
# ==============================================================================

def _make_matte_principled_mat(name: str, color) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.90
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_mirror_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.95, 0.95, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.05
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_cornell_interior(res_x: int = 1920, res_y: int = 1440, samples: int = 64) -> bpy.types.Scene:
    """Multi-bounce Cornell-style room with soft window light, corner crease block and mirror."""
    scene = _new_scene(res_x, res_y, samples)
    c = scene.cycles
    c.max_bounces = 8
    c.diffuse_bounces = 6
    c.glossy_bounces = 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 10.0
    _simple_world(scene, (0.01, 0.01, 0.012), 0.05)

    mat_white = _make_matte_principled_mat("PlasterWhite", (0.76, 0.75, 0.72))
    mat_red = _make_matte_principled_mat("WallRed", (0.72, 0.14, 0.12))
    mat_green = _make_matte_principled_mat("WallGreen", (0.14, 0.62, 0.20))
    mat_crease = _make_matte_principled_mat("CreaseBlock", (0.65, 0.63, 0.58))
    mat_mirror = _make_mirror_mat("HeroMirror")

    _add_plane("Floor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.5, 1.5, 1.0), mat_white)
    _add_plane("Ceiling", (0.0, 0.0, 2.6), (math.pi, 0.0, 0.0), (1.5, 1.5, 1.0), mat_white)
    _add_plane("BackWall", (0.0, 1.5, 1.3), (math.pi * 0.5, 0.0, 0.0), (1.5, 1.3, 1.0), mat_white)
    _add_plane("FrontWall", (0.0, -1.5, 1.3), (-math.pi * 0.5, 0.0, 0.0), (1.5, 1.3, 1.0), mat_white)
    _add_plane("LeftWall", (-1.5, 0.0, 1.3), (0.0, math.pi * 0.5, 0.0), (1.3, 1.5, 1.0), mat_red)
    _add_plane("RightWall", (1.5, 0.0, 1.3), (0.0, -math.pi * 0.5, 0.0), (1.3, 1.5, 1.0), mat_green)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.75, 0.92, 0.45))
    crease_box = bpy.context.active_object
    crease_box.name = "CornerCreaseBlock"
    crease_box.scale = (0.55, 0.45, 0.45)
    crease_box.data.materials.append(mat_crease)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.75, 1.05, 1.03))
    shelf = bpy.context.active_object
    shelf.name = "CreaseShelf"
    shelf.scale = (0.60, 0.35, 0.04)
    shelf.data.materials.append(mat_white)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.32, location=(0.55, 0.55, 0.32))
    sphere = bpy.context.active_object
    sphere.name = "MirrorSphere"
    sphere.data.materials.append(mat_mirror)

    light_data = bpy.data.lights.new("WindowLight", type='AREA')
    light_data.shape = 'RECTANGLE'
    light_data.size = 1.1
    light_data.size_y = 0.9
    light_data.energy = 140.0
    light_data.color = (1.0, 0.96, 0.90)
    light_obj = bpy.data.objects.new("WindowLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0.45, 0.10, 2.52)
    light_obj.rotation_euler = (0.18, 0.25, 0.0)

    _add_camera(scene, (0.0, -1.35, 1.25), (0.0, 0.85, 1.00), lens=26.0)
    return scene


# ==============================================================================
# sphere / ring
# ==============================================================================

def _caustic_scene(res_x: int, res_y: int, samples: int) -> bpy.types.Scene:
    scene = _new_scene(res_x, res_y, samples)
    c = scene.cycles
    c.use_light_tree = True
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.0
    c.max_bounces = 8
    c.diffuse_bounces = 2
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.transparent_max_bounces = 4
    c.shading_system = False

    world = bpy.data.worlds.new("DarkWorld")
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world
    return scene


def _make_smooth_glass_mat(name: str, ior: float = 1.5) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
    bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = ior
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_smooth_chrome_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlossy")
    bsdf.inputs["Color"].default_value = (0.95, 0.95, 0.95, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_glass_sphere(
    res_x: int = 1024, res_y: int = 1024, samples: int = 128, light_radius: float = 0.08
) -> bpy.types.Scene:
    """Smooth IOR 1.5 glass sphere focusing a small overhead point light onto a matte floor."""
    scene = _caustic_scene(res_x, res_y, samples)
    _add_camera(scene, (0.0, -3.2, 2.2), (0.0, 0.0, 0.25), lens=45.0)

    mat_floor = _make_diffuse_mat("MatteFloor", (0.75, 0.75, 0.75))
    mat_glass = _make_smooth_glass_mat("SmoothGlass", ior=1.5)

    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.data.materials.append(mat_floor)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.45, location=(0.0, 0.0, 0.75))
    sphere = bpy.context.active_object
    sphere.name = "GlassSphere"
    # Rotate UV poles off the vertical optical axis.
    sphere.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    sphere.data.materials.append(mat_glass)
    _shade_smooth(sphere)

    light_data = bpy.data.lights.new("CausticPoint", type='POINT')
    light_data.energy = 120.0
    light_data.shadow_soft_size = light_radius
    light_obj = bpy.data.objects.new("CausticPoint", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0.0, 0.0, 3.0)
    return scene


def build_chrome_ring(
    res_x: int = 1024, res_y: int = 1024, samples: int = 128, light_radius: float = 0.05
) -> bpy.types.Scene:
    """Open smooth chrome cylinder on a matte floor producing a cardioid reflective caustic."""
    scene = _caustic_scene(res_x, res_y, samples)
    _add_camera(scene, (0.0, -2.2, 2.6), (0.0, 0.0, 0.0), lens=42.0)

    mat_floor = _make_diffuse_mat("RingFloor", (0.75, 0.75, 0.75))
    mat_chrome = _make_smooth_chrome_mat("SmoothChrome")

    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.data.materials.append(mat_floor)

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=64, radius=0.85, depth=0.45, end_fill_type='NOTHING', location=(0.0, 0.0, 0.225)
    )
    ring = bpy.context.active_object
    ring.name = "ChromeRing"
    ring.data.materials.append(mat_chrome)
    _shade_smooth(ring)

    light_data = bpy.data.lights.new("RingLight", type='POINT')
    light_data.energy = 160.0
    light_data.shadow_soft_size = light_radius
    light_obj = bpy.data.objects.new("RingLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (-1.6, 0.0, 1.4)
    return scene


# ==============================================================================
# foliage
# ==============================================================================

def _make_packed_leaf_cutout_image(name: str = "LeafCutoutRGBA", size: int = 256) -> bpy.types.Image:
    """Packed RGBA leaf cutout: alpha 0 corners, alpha 1 blade, anti-aliased fringe."""
    ys = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    xs = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    u, v = np.meshgrid(xs, ys)

    du = (u - 0.5) / 0.22
    dv = (v - 0.5) / 0.34
    taper = 1.0 - 0.35 * np.clip((v - 0.5) / 0.34, -1.0, 1.0) ** 2
    r = np.sqrt((du / np.maximum(taper, 0.35)) ** 2 + dv ** 2)

    alpha = np.zeros((size, size), dtype=np.float32)
    alpha[r <= 0.84] = 1.0
    fringe = (r > 0.84) & (r < 1.04)
    alpha[fringe] = (1.04 - r[fringe]) / (1.04 - 0.84)

    vein = 0.5 + 0.5 * np.cos(18.0 * (u - 0.5) + 6.0 * np.abs(v - 0.5))
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[..., 0] = 0.08 + 0.08 * vein
    rgba[..., 1] = 0.34 + 0.16 * vein
    rgba[..., 2] = 0.06 + 0.04 * vein
    rgba[..., 3] = alpha

    img = bpy.data.images.new(name=name, width=size, height=size, alpha=True, float_buffer=False)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _make_principled_leaf_mat(name: str, img: bpy.types.Image) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.45
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = 'CLIP'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_mix_transparent_leaf_mat(name: str, img: bpy.types.Image) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = 'CLIP'
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(diff.outputs["BSDF"], mix.inputs[2])
    nt.links.new(tex.outputs["Color"], diff.inputs["Color"])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_leaf_card_stack_mesh(
    scene: bpy.types.Scene,
    name: str,
    mat: bpy.types.Material,
    num_layers: int,
    grid_n: int,
    z_start: float,
    z_step: float,
    card_half_size: float,
    seed: int,
) -> bpy.types.Object:
    """One mesh of `num_layers * grid_n**2` overlapping UV-mapped leaf cards."""
    rng = np.random.default_rng(seed)
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    base_corners = [
        Vector((-card_half_size, -card_half_size, 0.0)),
        Vector((card_half_size, -card_half_size, 0.0)),
        Vector((card_half_size, card_half_size, 0.0)),
        Vector((-card_half_size, card_half_size, 0.0)),
    ]
    base_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

    for layer in range(num_layers):
        z = z_start + layer * z_step
        for gy in range(grid_n):
            for gx in range(grid_n):
                cx = (gx - 0.5 * (grid_n - 1)) * 0.72 + float(rng.uniform(-0.18, 0.18))
                cy = (gy - 0.5 * (grid_n - 1)) * 0.72 + float(rng.uniform(-0.18, 0.18))
                cz = z + float(rng.uniform(-0.02, 0.02))
                rot = Euler(
                    (
                        float(rng.uniform(-0.22, 0.22)),
                        float(rng.uniform(-0.22, 0.22)),
                        float(rng.uniform(0.0, 2.0 * math.pi)),
                    ),
                    'XYZ',
                ).to_matrix().to_4x4()
                tfm = Matrix.Translation(Vector((cx, cy, cz))) @ rot
                verts = [bm.verts.new(tfm @ corner) for corner in base_corners]
                face = bm.faces.new(verts)
                for loop, uv in zip(face.loops, base_uvs):
                    loop[uv_layer].uv = uv

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def build_foliage(
    res_x: int = 1536, res_y: int = 1536, samples: int = 64, num_layers: int = 40, grid_n: int = 16
) -> bpy.types.Scene:
    """Dense stack of overlapping alpha-cutout leaf cards over a sunlit ground plane."""
    scene = _new_scene(res_x, res_y, samples)
    c = scene.cycles
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 64
    c.shading_system = False
    _simple_world(scene, (0.18, 0.28, 0.45), 0.8)

    leaf_img = _make_packed_leaf_cutout_image("LeafRGBA", size=256)
    mat_principled = _make_principled_leaf_mat("LeafPrincipled", leaf_img)
    mat_mix = _make_mix_transparent_leaf_mat("LeafMixTransparent", leaf_img)

    _build_leaf_card_stack_mesh(
        scene, "FoliagePrincipledStack", mat_principled, num_layers=num_layers, grid_n=grid_n,
        z_start=0.45, z_step=0.14, card_half_size=0.58, seed=101,
    )
    _build_leaf_card_stack_mesh(
        scene, "FoliageMixStack", mat_mix, num_layers=max(4, num_layers // 2), grid_n=grid_n,
        z_start=0.52, z_step=0.22, card_half_size=0.52, seed=202,
    )

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    ground.data.materials.append(_make_diffuse_mat("GroundMat", (0.72, 0.68, 0.60)))

    sun_data = bpy.data.lights.new("Sun", type='SUN')
    sun_data.energy = 4.5
    sun_data.angle = math.radians(2.0)
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (2.0, -2.0, 6.0)
    sun_obj.rotation_euler = Euler((math.radians(24.0), math.radians(16.0), 0.0), 'XYZ')

    _add_camera(scene, (0.0, -0.35, 5.2), (0.0, 0.0, 0.6), lens=35.0)
    return scene


# ==============================================================================
# vase / alu / product
# ==============================================================================

def _set_camera_look_at(cam_obj: bpy.types.Object, loc, target, lens: float = 55.0) -> None:
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam_obj.data.lens = lens


def _add_area_light(scene, name, loc, target, energy, size, size_y=None, color=(1.0, 1.0, 1.0)):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.color = color
    if size_y is not None:
        ld.shape = 'RECTANGLE'
        ld.size = size
        ld.size_y = size_y
    else:
        ld.size = size
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = Vector(loc)
    d = Vector(target) - lo.location
    lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return lo


def _showcase_scene(res_x: int, res_y: int, samples: int, use_denoising: bool, look: str) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = look
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = use_denoising
    if use_denoising:
        c.denoiser = 'OPENIMAGEDENOISE'
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        c.denoising_prefilter = 'ACCURATE'
    c.seed = 42
    return scene


def _world_bg(scene: bpy.types.Scene, name: str, color, strength: float) -> None:
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (*color, 1.0)
    bg.inputs[1].default_value = strength
    scene.world = world


def _principled_mat(name: str, color, roughness: float, specular: float | None = None) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if specular is not None:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _glass_mat(name: str, color, roughness: float, ior: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_bead_blasted_alu_mat(name: str, base_color, roughness: float, grain_scale: float, bump_strength: float):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = roughness

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = grain_scale
    vor.inputs["Randomness"].default_value = 1.0

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = grain_scale * 1.45
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    mix_h = nt.nodes.new("ShaderNodeMath")
    mix_h.operation = 'ADD'
    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = 'MULTIPLY'
    mul_v.inputs[1].default_value = 0.55
    mul_n = nt.nodes.new("ShaderNodeMath")
    mul_n.operation = 'MULTIPLY'
    mul_n.inputs[1].default_value = 0.45

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0018

    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.inputs["From Min"].default_value = 0.2
    r_map.inputs["From Max"].default_value = 0.8
    r_map.inputs["To Min"].default_value = max(roughness - 0.025, 0.06)
    r_map.inputs["To Max"].default_value = roughness + 0.025

    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], mul_v.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul_n.inputs[0])
    nt.links.new(mul_v.outputs["Value"], mix_h.inputs[0])
    nt.links.new(mul_n.outputs["Value"], mix_h.inputs[1])
    nt.links.new(mix_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(mix_h.outputs["Value"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_cnc_brushed_dial_mat(name: str):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.87, 0.89, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.15
    bsdf.inputs["Anisotropic"].default_value = 0.65

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Unlinked nodes kept from the source so the node tree is unchanged.
    nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.nodes.new("ShaderNodeCombineXYZ")
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = 'LENGTH'

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'RINGS'
    wave.rings_direction = 'Z'
    wave.inputs["Scale"].default_value = 95.0
    wave.inputs["Distortion"].default_value = 1.8
    wave.inputs["Detail"].default_value = 6.0
    wave.inputs["Detail Scale"].default_value = 3.0

    map_n = nt.nodes.new("ShaderNodeMapping")
    map_n.inputs["Scale"].default_value = (180.0, 180.0, 22.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 8.0

    add = nt.nodes.new("ShaderNodeMath")
    add.operation = 'MULTIPLY_ADD'
    add.inputs[1].default_value = 0.65

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.0012

    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], map_n.inputs["Vector"])
    nt.links.new(map_n.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], add.inputs[0])
    nt.links.new(noise.outputs["Fac"], add.inputs[2])
    nt.links.new(add.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _bevelled_block(name: str, location, scale, rot_z_deg: float, width: float, mat) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    bpy.ops.object.transform_apply(scale=True)
    mod = obj.modifiers.new("Bevel", 'BEVEL')
    mod.width = width
    mod.segments = 5
    bpy.ops.object.modifier_apply(modifier="Bevel")
    _shade_smooth(obj)
    obj.data.materials.append(mat)
    return obj


def build_alu(res_x: int = 1920, res_y: int = 1080, samples: int = 64, use_denoising: bool = True,
              dof_fstop: float | None = None) -> bpy.types.Scene:
    """Bead-blasted and CNC-brushed aluminium objects under a studio softbox rig.

    `dof_fstop` (alu_dof): camera depth of field at that f-stop, focused on the CNC dial.
    """
    scene = _showcase_scene(res_x, res_y, samples, use_denoising, look='None')
    c = scene.cycles
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    scene.view_layers[0].cycles.denoising_store_passes = True

    _world_bg(scene, "AluWorld", (0.14, 0.145, 0.155), 0.85)

    cam_obj = bpy.data.objects.new("AluCam", bpy.data.cameras.new("AluCam"))
    scene.collection.objects.link(cam_obj)
    _set_camera_look_at(cam_obj, (0.08, -2.55, 1.48), (0.04, 0.05, 0.16), lens=62.0)
    scene.camera = cam_obj

    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(_principled_mat("SweepFloor", (0.42, 0.43, 0.45), 0.72))

    _bevelled_block(
        "BeadBlastedSlab", (-0.44, -0.02, 0.085), (1.18, 0.92, 0.17), -14.0, 0.032,
        _make_bead_blasted_alu_mat("BeadBlastedSilver", (0.88, 0.89, 0.91), roughness=0.15,
                                   grain_scale=340.0, bump_strength=0.14),
    )
    _bevelled_block(
        "SpaceGreyBlock", (0.44, 0.34, 0.22), (0.58, 0.52, 0.44), 12.0, 0.036,
        _make_bead_blasted_alu_mat("SpaceGreyAlu", (0.52, 0.54, 0.58), roughness=0.14,
                                   grain_scale=380.0, bump_strength=0.16),
    )

    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.32, depth=0.26, location=(0.50, -0.26, 0.13))
    dial = bpy.context.active_object
    dial.name = "CNCBrushedDial"
    bev3 = dial.modifiers.new("Bevel", 'BEVEL')
    bev3.width = 0.018
    bev3.segments = 4
    bpy.ops.object.modifier_apply(modifier="Bevel")
    _shade_smooth(dial)
    dial.data.materials.append(_make_cnc_brushed_dial_mat("CNCBrushedAlu"))
    if dof_fstop is not None:
        cam_obj.data.dof.use_dof = True
        cam_obj.data.dof.aperture_fstop = float(dof_fstop)
        cam_obj.data.dof.focus_object = dial

    _add_area_light(scene, "KeySoftbox", (-1.8, -1.5, 2.3), (0.0, 0.0, 0.15), energy=260.0, size=2.4,
                    size_y=1.6, color=(1.0, 0.99, 0.97))
    _add_area_light(scene, "OverheadStrip", (0.2, 1.4, 2.6), (0.0, 0.0, 0.15), energy=190.0, size=3.2,
                    size_y=0.9, color=(0.94, 0.97, 1.0))
    _add_area_light(scene, "RightKick", (2.6, -1.2, 1.5), (0.3, -0.1, 0.15), energy=150.0, size=1.4,
                    size_y=1.4, color=(1.0, 0.96, 0.92))
    return scene


def _build_fluted_crystal_vase(scene: bpy.types.Scene, center, height: float = 1.05, flutes: int = 16):
    """Solid fluted, spiral-ribbed cut-crystal amphora whose flutes act as cylindrical lenses."""
    bm = bmesh.new()
    n_u = flutes * 12
    n_v = 56

    def profile_r(t: float) -> float:
        base = 0.24
        belly = 0.24 * math.sin(math.pi * min(t / 0.72, 1.0)) ** 1.25
        neck_pinch = -0.13 * math.exp(-((t - 0.76) / 0.14) ** 2)
        lip_flare = 0.08 * max((t - 0.82) / 0.18, 0.0) ** 1.5
        return max(base + belly + neck_pinch + lip_flare, 0.14)

    outer_rings = []
    for iv in range(n_v):
        t = iv / (n_v - 1)
        z = t * height
        r0 = profile_r(t)
        flute_env = math.sin(math.pi * t) ** 0.7
        twist = t * 0.95
        o_ring = []
        for iu in range(n_u):
            theta = 2.0 * math.pi * iu / n_u
            r_out = r0 + 0.036 * flute_env * math.cos(flutes * (theta + twist))
            o_ring.append(bm.verts.new((r_out * math.cos(theta), r_out * math.sin(theta), z)))
        outer_rings.append(o_ring)

    for iv in range(n_v - 1):
        for iu in range(n_u):
            inext = (iu + 1) % n_u
            bm.faces.new((outer_rings[iv][iu], outer_rings[iv][inext],
                          outer_rings[iv + 1][inext], outer_rings[iv + 1][iu]))

    c_top = bm.verts.new((0.0, 0.0, height - 0.03))
    c_bot = bm.verts.new((0.0, 0.0, 0.0))
    for iu in range(n_u):
        inext = (iu + 1) % n_u
        bm.faces.new((outer_rings[-1][iu], outer_rings[-1][inext], c_top))
        bm.faces.new((c_bot, outer_rings[0][inext], outer_rings[0][iu]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("FlutedCrystalVaseMesh")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.update()

    obj = bpy.data.objects.new("FlutedCrystalVase", mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(center)
    return obj


def _build_crystal_trefoil_sculpture(scene: bpy.types.Scene, center, scale: float = 0.20, tube_r: float = 0.088):
    """Smooth sculpted (2,3) trefoil-knot glass statue standing upright on Z = 0."""
    bm = bmesh.new()
    n_u = 160
    n_v = 28

    def knot_pt(u: float) -> Vector:
        x = (math.sin(u) + 2.0 * math.sin(2.0 * u)) * scale
        z = (math.cos(u) - 2.0 * math.cos(2.0 * u)) * scale
        y = (-math.sin(3.0 * u)) * scale * 0.85
        return Vector((x, y, z))

    pts = [knot_pt(2.0 * math.pi * i / n_u) for i in range(n_u)]
    min_z = min(p.z for p in pts) - tube_r
    pts = [Vector((p.x, p.y, p.z - min_z)) for p in pts]

    rings = []
    for i in range(n_u):
        p_prev = pts[(i - 1) % n_u]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n_u]
        tang = (p_next - p_prev).normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        norm = tang.cross(up).normalized()
        binorm = tang.cross(norm).normalized()
        ring = []
        for j in range(n_v):
            phi = 2.0 * math.pi * j / n_v
            r = tube_r * (1.0 + 0.07 * math.cos(6.0 * phi))
            ring.append(bm.verts.new(p_curr + r * (math.cos(phi) * norm + math.sin(phi) * binorm)))
        rings.append(ring)

    for i in range(n_u):
        inext = (i + 1) % n_u
        for j in range(n_v):
            jnext = (j + 1) % n_v
            bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("CrystalSculptureMesh")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.update()

    obj = bpy.data.objects.new("CrystalSculpture", mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(center)
    return obj


def build_vase(res_x: int = 1920, res_y: int = 1080, samples: int = 64, use_denoising: bool = False) -> bpy.types.Scene:
    """Fluted crystal vase and trefoil glass statue casting caustics on a stone table."""
    scene = _showcase_scene(res_x, res_y, samples, use_denoising, look='AgX - Medium High Contrast')
    c = scene.cycles
    c.max_bounces = 12
    c.diffuse_bounces = 4
    c.glossy_bounces = 6
    c.transmission_bounces = 12
    c.transparent_max_bounces = 8
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0

    _world_bg(scene, "VaseWorld", (0.015, 0.018, 0.024), 0.45)

    cam_obj = bpy.data.objects.new("VaseCam", bpy.data.cameras.new("VaseCam"))
    scene.collection.objects.link(cam_obj)
    _set_camera_look_at(cam_obj, (-0.15, -3.95, 2.35), (-0.18, -0.15, 0.36), lens=48.0)
    scene.camera = cam_obj

    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(
        _principled_mat("TravertineTable", (0.68, 0.65, 0.60), 0.86, specular=0.20))

    vase = _build_fluted_crystal_vase(scene, center=(-0.48, 0.35, 0.0), height=1.12, flutes=16)
    vase.data.materials.append(_glass_mat("FlutedCrystalGlass", (0.94, 0.99, 0.97), 0.0, 1.54))

    statue = _build_crystal_trefoil_sculpture(scene, center=(0.68, 0.15, 0.0), scale=0.18, tube_r=0.082)
    statue.data.materials.append(_glass_mat("AmberSculptureGlass", (1.0, 0.86, 0.62), 0.0, 1.58))

    key_data = bpy.data.lights.new("SunSpotKey", type='POINT')
    key_data.energy = 2400.0
    key_data.shadow_soft_size = 0.03
    key_data.color = (1.0, 0.96, 0.90)
    key_obj = bpy.data.objects.new("SunSpotKey", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.location = (1.8, 3.2, 2.25)

    _add_area_light(scene, "CoolRim", (-3.5, 1.8, 2.4), (0.0, 0.2, 0.45), energy=75.0, size=2.6,
                    color=(0.76, 0.88, 1.0))
    return scene


def build_product(res_x: int = 1920, res_y: int = 1080, samples: int = 64, use_denoising: bool = True) -> bpy.types.Scene:
    """Studio product mockup: anodized aluminium with Bevel-node edges, glass prop, 8-light rig."""
    scene = _showcase_scene(res_x, res_y, samples, use_denoising, look='AgX - Medium High Contrast')
    c = scene.cycles
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.adaptive_min_samples = 16
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.transparent_max_bounces = 8

    _world_bg(scene, "ProdWorld", (0.04, 0.045, 0.055), 0.8)

    cam_obj = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam_obj)
    _set_camera_look_at(cam_obj, (2.2, -2.7, 1.55), (0.0, 0.05, 0.36), lens=50.0)
    scene.camera = cam_obj

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(_principled_mat("DeskMat", (0.18, 0.175, 0.17), 0.52))

    m = bpy.data.materials.new("SpaceGrayAluminum")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.48, 0.50, 0.54, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Roughness"].default_value = 0.22
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 320.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.0014
    bev = nt.nodes.new("ShaderNodeBevel")
    bev.samples = 8
    bev.inputs["Radius"].default_value = 0.024
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bev.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    alu_mat = m

    for loc, scale, rot_x in (
        ((0.0, 0.0, 0.03), (1.6, 1.1, 0.06), None),
        ((0.0, 0.54, 0.58), (1.6, 0.04, 1.05), -14.0),
        ((1.18, -0.15, 0.045 * 0.5), (0.36, 0.72, 0.045), None),
        ((-1.12, 0.25, 0.14 * 0.5), (0.42, 0.42, 0.14), None),
    ):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.scale = scale
        if rot_x is not None:
            obj.rotation_euler = (math.radians(rot_x), 0.0, 0.0)
        bpy.ops.object.transform_apply(scale=True)
        obj.data.materials.append(alu_mat)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.515, 0.58))
    scr = bpy.context.active_object
    scr.scale = (1.48, 0.94, 1.0)
    scr.rotation_euler = (math.radians(76.0), 0.0, 0.0)
    smat = bpy.data.materials.new("DisplayUI")
    smat.use_nodes = True
    snt = smat.node_tree
    snt.nodes.clear()
    sout = snt.nodes.new("ShaderNodeOutputMaterial")
    grad = snt.nodes.new("ShaderNodeTexGradient")
    ramp = snt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.06, 0.12, 0.32, 1.0)
    ramp.color_ramp.elements[1].color = (0.58, 0.22, 0.76, 1.0)
    emis = snt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 3.0
    snt.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
    snt.links.new(ramp.outputs["Color"], emis.inputs["Color"])
    snt.links.new(emis.outputs["Emission"], sout.inputs["Surface"])
    scr.data.materials.append(smat)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.25, location=(-1.12, -0.30, 0.25))
    glass_obj = bpy.context.active_object
    _shade_smooth(glass_obj)
    glass_obj.data.materials.append(_glass_mat("GlassProp", (0.96, 0.98, 1.0), 0.01, 1.5))

    for name, loc, tgt, energy, sz, col in (
        ("KeySoftbox", (2.6, -2.0, 2.8), (0.0, 0.0, 0.3), 360.0, 2.2, (1.0, 0.96, 0.92)),
        ("FillSoftbox", (-3.2, -1.6, 1.9), (0.0, 0.0, 0.3), 130.0, 3.0, (0.85, 0.92, 1.0)),
        ("TopStrip", (0.0, 0.4, 3.4), (0.0, 0.0, 0.3), 200.0, 2.6, (1.0, 1.0, 1.0)),
        ("RimAccentL", (-2.2, 2.8, 1.8), (0.0, 0.0, 0.3), 160.0, 1.5, (1.0, 0.85, 0.72)),
        ("RimAccentR", (2.4, 2.4, 1.6), (0.0, 0.0, 0.3), 120.0, 1.4, (0.78, 0.86, 1.0)),
        ("Cove1", (-1.5, 3.5, 0.8), (0.0, 0.0, 0.2), 60.0, 1.2, (1.0, 0.9, 0.8)),
        ("Cove2", (1.5, 3.5, 0.8), (0.0, 0.0, 0.2), 60.0, 1.2, (0.8, 0.9, 1.0)),
        ("BackKick", (0.0, 3.8, 2.2), (0.0, 0.0, 0.4), 90.0, 2.0, (1.0, 0.98, 0.95)),
    ):
        _add_area_light(scene, name, loc, tgt, energy, sz, color=col)
    return scene


# ==============================================================================
# chrome_pattern (Block 2: detail-true denoise guides)
# ==============================================================================

CHROME_BUMP_SCALE = 400.0
CHROME_BUMP_STRENGTH = 0.08
CHROME_BUMP_DISTANCE = 0.001


def _chrome_height(nt):
    """Shared fine height field: Noise (Object coords, scale 400) Fac."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = CHROME_BUMP_SCALE
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    return noise.outputs["Fac"]


def _make_chrome_mat(name: str, roughness: float, bump: str | None):
    """Principled chrome (metallic 1). `bump`: None (smooth), 'SURFACE' (Bump node -> Normal) or
    'DISPLACEMENT' (the same height field through the output's Displacement socket, method Bump)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.92, 0.92, 0.93, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if bump == 'SURFACE':
        node = nt.nodes.new("ShaderNodeBump")
        node.inputs["Strength"].default_value = CHROME_BUMP_STRENGTH
        node.inputs["Distance"].default_value = CHROME_BUMP_DISTANCE
        nt.links.new(_chrome_height(nt), node.inputs["Height"])
        nt.links.new(node.outputs["Normal"], bsdf.inputs["Normal"])
    elif bump == 'DISPLACEMENT':
        mat.displacement_method = 'BUMP'
        node = nt.nodes.new("ShaderNodeDisplacement")
        node.inputs["Midlevel"].default_value = 0.5
        # Small-slope equivalent of the Bump node above (strength x distance).
        node.inputs["Scale"].default_value = CHROME_BUMP_STRENGTH * CHROME_BUMP_DISTANCE
        nt.links.new(_chrome_height(nt), node.inputs["Height"])
        nt.links.new(node.outputs["Displacement"], out.inputs["Displacement"])
    return mat


def _make_checker_wall_mat(name: str):
    """Diffuse 16 x 16 checker (0.05 / 0.85) over the plane's UVs."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (0.05, 0.05, 0.05, 1.0)
    checker.inputs["Color2"].default_value = (0.85, 0.85, 0.85, 1.0)
    checker.inputs["Scale"].default_value = 16.0
    nt.links.new(tc.outputs["UV"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _chrome_slab(name: str, location, mat) -> bpy.types.Object:
    """1.6 x 0.85 m chrome slab, 4 cm thick, yawed 45 deg so a +Y camera ray reflects to -X."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (1.6, 0.04, 0.85)
    bpy.ops.object.transform_apply(scale=True)  # Object coords in metres for the height field.
    obj.rotation_euler = (0.0, 0.0, math.radians(-45.0))
    obj.data.materials.append(mat)
    return obj


def build_chrome_pattern(res_x: int = 1920, res_y: int = 1080, samples: int = 64,
                         use_denoising: bool = True) -> bpy.types.Scene:
    """Two 45-deg chrome slabs (fine noise bump: surface Bump node on the top slab, the same
    height field through the Displacement socket on the bottom one) reflecting a vertical diffuse
    checker wall lit by one area light, plus an unbumped mirror sphere as control. The camera
    looks along +Y; the slabs fold its view sideways onto the wall, which the camera cannot see
    directly. The checker must survive denoising in both slabs."""
    scene = _showcase_scene(res_x, res_y, samples, use_denoising, look='None')
    _world_bg(scene, "ChromePatternWorld", (0.03, 0.03, 0.035), 1.0)

    cam_obj = bpy.data.objects.new("ChromeCam", bpy.data.cameras.new("ChromeCam"))
    scene.collection.objects.link(cam_obj)
    _set_camera_look_at(cam_obj, (0.0, -5.0, 1.0), (0.0, 0.0, 1.0), lens=50.0)
    scene.camera = cam_obj

    _chrome_slab("ChromeSlabBump", (0.0, 0.0, 1.47), _make_chrome_mat("ChromeBump", 0.05, 'SURFACE'))
    _chrome_slab("ChromeSlabDisp", (0.0, 0.0, 0.53), _make_chrome_mat("ChromeDisp", 0.05, 'DISPLACEMENT'))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.35, location=(1.0, -1.0, 1.0))
    sphere = bpy.context.active_object
    sphere.name = "ChromeControlSphere"  # In front of the slabs, so its -X reflection reaches the wall.
    _shade_smooth(sphere)
    sphere.data.materials.append(_make_chrome_mat("ChromeSmooth", 0.0, None))

    # 3 x 3 m wall at x = -2.5 facing +X (outside the camera frustum).
    _add_plane("CheckerWall", (-2.5, -0.5, 1.0), (0.0, math.radians(90.0), 0.0), (1.5, 1.5, 1.0),
               _make_checker_wall_mat("CheckerWall"))
    _add_area_light(scene, "WallKey", (-0.8, -1.5, 2.6), (-2.5, -0.5, 1.0), energy=150.0, size=1.5)
    return scene


# ==============================================================================
# temporal_dolly (Block 3 sequence gate: CPU tests and smoke)
# ==============================================================================

def _make_emission_mat(name: str, color, strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


TEMPORAL_DOLLY_FRAMES = (1, 16)  # scored 3..14 plus a halo of 2
TEMPORAL_DOLLY_PUSH = 0.02  # camera-to-wall distance shrinks 2 % per frame


def build_temporal_dolly(res_x: int = 128, res_y: int = 128, samples: int = 16) -> bpy.types.Scene:
    """Textured (checker) diffuse back wall, a glossy floor (metallic, roughness 0.05) reflecting an
    emissive marker, a camera pushing in 2 %/frame toward the wall and a box crossing the view
    (disocclusions). Every animated channel is keyed on every frame of 1..16, so the motion at
    integer frames does not depend on the keyframe interpolation default."""
    scene = _new_scene(res_x, res_y, samples)
    scene.frame_start, scene.frame_end = TEMPORAL_DOLLY_FRAMES
    _world_bg(scene, "DollyWorld", (0.30, 0.32, 0.36), 0.6)

    _add_plane("DollyWall", (0.0, 4.0, 1.5), (math.radians(90.0), 0.0, 0.0), (3.0, 1.5, 1.0),
               _make_checker_wall_mat("DollyChecker"))
    floor_mat = _principled_mat("DollyGlossyFloor", (0.55, 0.56, 0.58), 0.05)
    floor_mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    _add_plane("DollyFloor", (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (3.0, 3.0, 1.0), floor_mat)
    _add_box("DollyMarker", (0.6, 3.6, 0.35), (0.08, 0.08, 0.08),
             _make_emission_mat("DollyMarkerEmit", (1.0, 0.55, 0.2), 25.0))
    box = _add_box("DollyBox", (-2.0, 1.6, 0.5), (0.3, 0.3, 0.5),
                   _make_diffuse_mat("DollyBoxMat", (0.2, 0.35, 0.7)))
    _add_area_light(scene, "DollyKey", (-1.5, 0.5, 3.0), (0.0, 3.0, 0.5), energy=300.0, size=1.5)

    cam = _add_camera(scene, (0.0, -4.0, 1.2), (0.0, 4.0, 1.0), lens=35.0)
    wall_y, d0 = 4.0, 8.0
    f0, f1 = TEMPORAL_DOLLY_FRAMES
    for f in range(f0, f1 + 1):
        t = (f - f0) / float(f1 - f0)
        cam.location = (0.0, wall_y - d0 * (1.0 - TEMPORAL_DOLLY_PUSH) ** (f - f0), 1.2)
        cam.keyframe_insert(data_path="location", frame=f)
        box.location = (-2.0 + 4.0 * t, 1.6, 0.5)
        box.keyframe_insert(data_path="location", frame=f)
    scene.frame_set(f0)
    return scene