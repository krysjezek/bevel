# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

"""Bevel engine mode, switch registry, override reporting, and system info."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
import platform
import struct
from typing import Any

try:
    import bpy
except ImportError:  # pragma: no cover - allows static inspection outside Blender.
    bpy = None

BEVEL_VERSION: tuple[int, int, int] = (0, 1, 0)
BEVEL_VERSION_STRING: str = "0.1.0"

VALID_CATEGORIES: frozenset[str] = frozenset({
    "foundation",
    "auto",
    "turbo",
    "override",
    "opt_in",
})

# Canonical owner keys mapped to Blender 5.3 Cycles PropertyGroup class names.
# Note: ViewLayer Cycles settings are named `CyclesRenderLayerSettings` in Blender 5.3.
OWNER_CLASS_NAMES: dict[str, tuple[str, ...]] = {
    "scene": ("CyclesRenderSettings",),
    "material": ("CyclesMaterialSettings",),
    "light": ("CyclesLightSettings",),
    "object": ("CyclesObjectSettings",),
    "world": ("CyclesWorldSettings",),
    "view_layer": ("CyclesRenderLayerSettings", "CyclesViewLayerSettings"),
}

_CLASS_NAME_TO_OWNER_KEY: dict[str, str] = {
    "CyclesRenderSettings": "scene",
    "CyclesMaterialSettings": "material",
    "CyclesLightSettings": "light",
    "CyclesObjectSettings": "object",
    "CyclesWorldSettings": "world",
    "CyclesRenderLayerSettings": "view_layer",
    "CyclesViewLayerSettings": "view_layer",
}


@dataclass(frozen=True)
class BevelSwitch:
    """Declarative specification for a Bevel Cycles setting."""

    feature_id: str
    owner: str
    prop: str
    default_bevel: Any
    default_stock: Any
    category: str
    non_physical: bool = False
    panel: str = ""


# Master registry of Bevel switches. Feature phases append their switches here.
BEVEL_SWITCHES: tuple[BevelSwitch, ...] = (
    BevelSwitch(
        feature_id="F0",
        owner="scene",
        prop="bevel_mode",
        default_bevel="BEVEL",
        default_stock="STOCK",
        category="foundation",
        non_physical=False,
        panel="",
    ),
    # BEVEL: BV-B1-1 -- default off (opt-in: lowers adaptive min_samples, can darken foliage).
    BevelSwitch(
        feature_id="BV-B1-1",
        owner="scene",
        prop="bevel_adaptive_budget",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B1-4 -- on by default in Bevel mode.
    BevelSwitch(
        feature_id="BV-B1-4",
        owner="scene",
        prop="bevel_path_pool",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B2-1 -- on by default in Bevel mode.
    BevelSwitch(
        feature_id="BV-B2-1",
        owner="scene",
        prop="bevel_denoise_bump_normal",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B3-3 -- off by default; runs only through the temporal render operator/CLI.
    BevelSwitch(
        feature_id="BV-B3-3",
        owner="scene",
        prop="bevel_temporal",
        default_bevel=False,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="bevel",
    ),
    # BEVEL: BV-B5-7 -- on by default in Bevel mode; only in Render Temporal Animation
    # whole-range runs, and acts as off under 48 GB of system memory.
    BevelSwitch(
        feature_id="BV-B5-7",
        owner="scene",
        prop="bevel_temporal_overlap",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="bevel",
    ),
    # BEVEL: BV-B5-5 -- on by default in Bevel mode; final renders only.
    BevelSwitch(
        feature_id="BV-B5-5",
        owner="scene",
        prop="bevel_animated_seed",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B5-1 -- on by default in Bevel mode; final renders only.
    BevelSwitch(
        feature_id="BV-B5-1",
        owner="scene",
        prop="bevel_balanced_tiles",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B9-0 begin
    # VRAM hygiene, auto-evict, and image deduplication switches.
    # Hygiene and image dedupe are enabled by default; F12/viewport auto-evict is opt-in.
    BevelSwitch(
        feature_id="BV-B9-1",
        owner="scene",
        prop="bevel_pipe_vram_hygiene",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-B9-2",
        owner="scene",
        prop="bevel_pipe_auto_evict",
        default_bevel=False,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-B9-3",
        owner="scene",
        prop="bevel_pipe_image_dedupe",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B9-0 end
    # BEVEL: BV-B10-1 begin
    # Look-neutral speed-up; on by default in Bevel mode, forced off in Stock Cycles mode.
    BevelSwitch(
        feature_id="BV-B10-1",
        owner="scene",
        prop="bevel_omm",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-B10-1 end
    # BEVEL: BV-P1-4 begin
    # Bounded VNDF GGX sampling; look-neutral grazing-angle glossy variance reduction, opt-in
    # override (off by default in Bevel mode, forced off in Stock Cycles mode).
    BevelSwitch(
        feature_id="BV-P1-4",
        owner="scene",
        prop="bevel_bounded_vndf",
        default_bevel=False,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-P1-4 end
    # BEVEL: BV-LT02 begin
    BevelSwitch(
        feature_id="BV-LT02",
        owner="scene",
        prop="bevel_light_mixer_denoise",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-LT02 end
    # BEVEL: BV-DISP begin
    BevelSwitch(
        feature_id="BV-DISP",
        owner="scene",
        prop="bevel_disp_shot_freeze",
        default_bevel=False,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="scene",
        prop="bevel_disp_vram_budget_mb",
        default_bevel=1024,
        default_stock=1024,
        category="override",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="material",
        prop="bevel_disp_one_switch",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="material",
        prop="bevel_disp_linked",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="material",
        prop="bevel_disp_max_subdivisions",
        default_bevel=10,
        default_stock=10,
        category="override",
        non_physical=False,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="material",
        prop="bevel_disp_dicing_rate",
        default_bevel=1.0,
        default_stock=1.0,
        category="override",
        non_physical=False,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-DISP",
        owner="material",
        prop="bevel_disp_residual_bump",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="",
    ),
    # BEVEL: BV-DISP end
    # BEVEL: BV-TRANSPORT begin
    BevelSwitch(
        feature_id="BV-GLASS-SHADOW",
        owner="scene",
        prop="bevel_glass_shadow",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-TURBO-TRANSPORT",
        owner="scene",
        prop="bevel_turbo_transport",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-FAST-VOLUME-INDIRECT",
        owner="scene",
        prop="bevel_fast_volume_indirect",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=True,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-SMART-UPSCALE",
        owner="scene",
        prop="bevel_smart_upscale",
        default_bevel="OFF",
        default_stock="OFF",
        category="turbo",
        non_physical=True,
        panel="bevel",
    ),
    BevelSwitch(
        feature_id="BV-OPTIX-UPSCALE2X",
        owner="scene",
        prop="bevel_optix_upscale2x",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-SMART-UPSCALE",
        owner="scene",
        prop="bevel_optix_upscale2x_sharpen",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=True,
        panel="bevel",
    ),
    # BEVEL: BV-TRANSPORT end
    # BEVEL: BV-CRAFT begin
    BevelSwitch(
        feature_id="BV-LT03",
        owner="scene",
        prop="bevel_lt03_glass_shadows",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=True,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-MAT08",
        owner="scene",
        prop="bevel_mat08_round_edges",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-MAT08",
        owner="material",
        prop="bevel_round_edges_cache",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_camera_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_diffuse_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_glossy_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_transmission_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_volume_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="light",
        prop="bevel_shadow_opacity",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_camera_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_diffuse_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_glossy_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_transmission_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_volume_mult",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    BevelSwitch(
        feature_id="BV-LT04",
        owner="world",
        prop="bevel_shadow_opacity",
        default_bevel=1.0,
        default_stock=1.0,
        category="opt_in",
        non_physical=True,
        panel="",
    ),
    # BEVEL: BV-CRAFT end
    # BEVEL: BV-PACKED-MIP begin
    BevelSwitch(
        feature_id="BV-PACKED-MIP",
        owner="scene",
        prop="bevel_packed_mip_streaming",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-PACKED-MIP end
    # BEVEL: BV-MG01 begin
    BevelSwitch(
        feature_id="BV-MG01",
        owner="scene",
        prop="bevel_multi_work_steal",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-MG01 end
    # BEVEL: BV-AUTO-PORTALS begin
    BevelSwitch(
        feature_id="BV-AUTO-PORTALS",
        owner="scene",
        prop="bevel_auto_portals",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    BevelSwitch(
        feature_id="BV-SMART-CLAMP",
        owner="scene",
        prop="bevel_smart_clamp",
        default_bevel=False,
        default_stock=False,
        category="opt_in",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-AUTO-PORTALS end
    # BEVEL: BV-SHADOW-DIRECT begin
    BevelSwitch(
        feature_id="BV-SHADOW-DIRECT",
        owner="scene",
        prop="bevel_shadow_direct",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-SHADOW-DIRECT end
    # BEVEL: BV-PERCEPTUAL-AS begin
    BevelSwitch(
        feature_id="BV-PERCEPTUAL-AS",
        owner="scene",
        prop="bevel_perceptual_as",
        default_bevel=True,
        default_stock=False,
        category="auto",
        non_physical=False,
        panel="overrides",
    ),
    # BEVEL: BV-PERCEPTUAL-AS end
    # BEVEL: BV-LOOKDEV-CLAY begin
    BevelSwitch(
        feature_id="BV-LOOKDEV-CLAY",
        owner="scene",
        prop="bevel_lookdev_override",
        default_bevel="OFF",
        default_stock="OFF",
        category="opt_in",
        non_physical=True,
        panel="bevel",
    ),
    # BEVEL: BV-LOOKDEV-CLAY end
)


def _normalize_owner_key(owner: str) -> str:
    if owner in OWNER_CLASS_NAMES:
        return owner
    return _CLASS_NAME_TO_OWNER_KEY.get(owner, owner)


def _get_cycles_properties_module():
    try:
        from . import properties as cycles_properties
        return cycles_properties
    except ImportError:
        try:
            from cycles import properties as cycles_properties
            return cycles_properties
        except ImportError:
            return None


def resolve_owner_class(owner: str):
    """Resolve a Bevel switch owner to its Cycles PropertyGroup class.

    In Blender 5.3, Cycles add-on PropertyGroup subclasses live on
    `cycles.properties` rather than `bpy.types`.
    """
    if owner in OWNER_CLASS_NAMES:
        candidates = OWNER_CLASS_NAMES[owner]
    elif owner == "CyclesViewLayerSettings":
        candidates = ("CyclesViewLayerSettings", "CyclesRenderLayerSettings")
    else:
        candidates = (owner,)

    bpy_types = getattr(bpy, "types", None) if bpy is not None else None
    cycles_properties = _get_cycles_properties_module()

    for name in candidates:
        cls = (
            (getattr(bpy_types, name, None) if bpy_types is not None else None)
            or (getattr(cycles_properties, name, None) if cycles_properties is not None else None)
        )
        if cls is not None:
            return cls
    return None


def _validate_default_against_rna(rna_prop, value: Any, label: str, sw: BevelSwitch) -> str | None:
    prop_type = getattr(rna_prop, "type", None)
    if prop_type == "BOOLEAN":
        if not isinstance(value, bool):
            return f"{sw.feature_id}.{sw.prop}: {label} must be bool, got {type(value).__name__}"
    elif prop_type == "INT":
        if not isinstance(value, int) or isinstance(value, bool):
            return f"{sw.feature_id}.{sw.prop}: {label} must be int, got {type(value).__name__}"
    elif prop_type == "FLOAT":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"{sw.feature_id}.{sw.prop}: {label} must be float, got {type(value).__name__}"
    elif prop_type == "STRING":
        if not isinstance(value, str):
            return f"{sw.feature_id}.{sw.prop}: {label} must be str, got {type(value).__name__}"
    elif prop_type == "ENUM":
        if not isinstance(value, str):
            return f"{sw.feature_id}.{sw.prop}: {label} must be str enum id, got {type(value).__name__}"
        enum_items = getattr(rna_prop, "enum_items", None)
        if enum_items:
            valid_ids = {item.identifier for item in enum_items}
            if value not in valid_ids:
                return (
                    f"{sw.feature_id}.{sw.prop}: {label}={value!r} not in enum items "
                    f"{sorted(valid_ids)}"
                )
    return None


def validate_registry(switches: Sequence[BevelSwitch] | None = None) -> bool:
    """Validate that every registered BevelSwitch resolves cleanly and has valid defaults."""
    items = BEVEL_SWITCHES if switches is None else switches
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()

    for sw in items:
        if not isinstance(sw, BevelSwitch):
            errors.append(f"Registry entry is not a BevelSwitch: {sw!r}")
            continue
        if not sw.feature_id:
            errors.append(f"Switch {sw.owner}.{sw.prop} has empty feature_id")
        if sw.category not in VALID_CATEGORIES:
            errors.append(
                f"{sw.feature_id}.{sw.prop}: invalid category {sw.category!r} "
                f"(expected one of {sorted(VALID_CATEGORIES)})"
            )
        if not isinstance(sw.panel, str):
            errors.append(f"{sw.feature_id}.{sw.prop}: panel must be str")

        owner_key = _normalize_owner_key(sw.owner)
        dedupe_key = (owner_key, sw.prop)
        if dedupe_key in seen:
            errors.append(f"Duplicate switch registration for {owner_key}.{sw.prop}")
        seen.add(dedupe_key)

        cls = resolve_owner_class(sw.owner)
        if cls is None:
            errors.append(f"{sw.feature_id}.{sw.prop}: could not resolve owner {sw.owner!r}")
            continue

        rna_props = getattr(getattr(cls, "bl_rna", None), "properties", None)
        annotations = getattr(cls, "__annotations__", {})

        if rna_props is not None and sw.prop in rna_props:
            rna_prop = rna_props[sw.prop]
            for label, val in (("default_bevel", sw.default_bevel), ("default_stock", sw.default_stock)):
                err = _validate_default_against_rna(rna_prop, val, label, sw)
                if err:
                    errors.append(err)
        elif sw.prop in annotations:
            continue
        else:
            errors.append(
                f"{sw.feature_id}.{sw.prop}: property {sw.prop!r} not found on {cls.__name__}"
            )

    if errors:
        raise ValueError("Invalid Bevel switch registry:\n- " + "\n- ".join(errors))
    return True


def is_bevel_mode(scene) -> bool:
    """Return True when the scene is running in Bevel Engine mode."""
    if scene is None:
        return True
    cscene = getattr(scene, "cycles", None)
    if cscene is None:
        return True
    return getattr(cscene, "bevel_mode", "BEVEL") == "BEVEL"


def switches_for_category(
    category: str,
    switches: Sequence[BevelSwitch] | None = None,
) -> tuple[BevelSwitch, ...]:
    items = BEVEL_SWITCHES if switches is None else switches
    return tuple(sw for sw in items if sw.category == category)


def switches_for_panel(
    panel: str,
    switches: Sequence[BevelSwitch] | None = None,
) -> tuple[BevelSwitch, ...]:
    items = BEVEL_SWITCHES if switches is None else switches
    return tuple(sw for sw in items if sw.panel == panel)


# BEVEL: UX-PRESETS begin
# Artist-friendly Bevel presets (never alter standalone tools: Smart Upscale,
# Viewport Lookdev Override, or Temporal Denoising).
BEVEL_STANDALONE_PROPS: frozenset[str] = frozenset({
    "bevel_mode",
    "bevel_smart_upscale",
    "bevel_optix_upscale2x",
    "bevel_optix_upscale2x_sharpen",
    "bevel_lookdev_override",
    "bevel_temporal",
    "bevel_temporal_overlap",
})

BEVEL_BIASED_PRESET_VALUES: dict[str, Any] = {
    "bevel_lt03_glass_shadows": True,
    "bevel_smart_clamp": True,
    "bevel_turbo_transport": True,
    "bevel_fast_volume_indirect": True,
    "bevel_adaptive_budget": True,
    "bevel_bounded_vndf": True,
}


def detect_bevel_preset(scene) -> str:
    """Return 'DEFAULT', 'BIASED', or 'CUSTOM' for the active scene's Bevel switches.

    Ignores standalone tools (Smart Upscale, Viewport Lookdev Override, Temporal Denoising)
    and non-scene datablocks so presets stay predictable for artists.
    """
    if scene is None:
        return "DEFAULT"
    cscene = getattr(scene, "cycles", None)
    if cscene is None:
        return "DEFAULT"

    scene_switches = [
        sw for sw in BEVEL_SWITCHES
        if _normalize_owner_key(sw.owner) == "scene"
        and sw.prop not in BEVEL_STANDALONE_PROPS
        and hasattr(cscene, sw.prop)
    ]

    matches_default = True
    matches_biased = True
    for sw in scene_switches:
        cur = getattr(cscene, sw.prop)
        if _values_differ(cur, sw.default_bevel):
            matches_default = False
        biased_target = BEVEL_BIASED_PRESET_VALUES.get(sw.prop, sw.default_bevel)
        if _values_differ(cur, biased_target):
            matches_biased = False

    if matches_default:
        return "DEFAULT"
    if matches_biased:
        return "BIASED"
    return "CUSTOM"


def apply_bevel_preset(scene, preset: str) -> int:
    """Apply 'DEFAULT' (look-neutral) or 'BIASED' (faster, slight bias) preset to scene.cycles.

    Standalone tools (Smart Upscale, Viewport Lookdev Override, Temporal Denoising) are
    intentionally preserved. Returns the number of scene properties updated.
    """
    if scene is None:
        return 0
    cscene = getattr(scene, "cycles", None)
    if cscene is None:
        return 0
    preset_key = str(preset).upper()
    if preset_key not in {"DEFAULT", "BIASED"}:
        raise ValueError(f"Unknown Bevel preset: {preset!r}")

    changed = 0
    for sw in BEVEL_SWITCHES:
        if _normalize_owner_key(sw.owner) != "scene":
            continue
        if sw.prop in BEVEL_STANDALONE_PROPS or not hasattr(cscene, sw.prop):
            continue
        target = (
            BEVEL_BIASED_PRESET_VALUES.get(sw.prop, sw.default_bevel)
            if preset_key == "BIASED"
            else sw.default_bevel
        )
        cur = getattr(cscene, sw.prop)
        if _values_differ(cur, target):
            setattr(cscene, sw.prop, target)
            changed += 1
    return changed
# BEVEL: UX-PRESETS end


def _values_differ(current: Any, default: Any) -> bool:
    if isinstance(current, float) and isinstance(default, (int, float)) and not isinstance(default, bool):
        return not math.isclose(current, float(default), rel_tol=1e-6, abs_tol=1e-6)
    return current != default


def _datablock_key(db: Any) -> int:
    as_ptr = getattr(db, "as_pointer", None)
    if callable(as_ptr):
        try:
            return int(as_ptr())
        except Exception:
            pass
    return id(db)


def _iter_owner_targets(scene, owner_key: str) -> list[tuple[str, Any]]:
    if owner_key == "scene":
        return [(getattr(scene, "name", "Scene"), getattr(scene, "cycles", None))]
    if owner_key == "object":
        return [
            (getattr(obj, "name", "<Object>"), getattr(obj, "cycles", None))
            for obj in getattr(scene, "objects", ())
        ]
    if owner_key == "view_layer":
        return [
            (getattr(vl, "name", "<ViewLayer>"), getattr(vl, "cycles", None))
            for vl in getattr(scene, "view_layers", ())
        ]
    if owner_key == "world":
        world = getattr(scene, "world", None)
        if world is None:
            return []
        return [(getattr(world, "name", "<World>"), getattr(world, "cycles", None))]
    if owner_key == "material":
        targets: list[tuple[str, Any]] = []
        seen: set[int] = set()
        for obj in getattr(scene, "objects", ()):
            for slot in getattr(obj, "material_slots", ()):
                mat = getattr(slot, "material", None)
                if mat is None:
                    continue
                key = _datablock_key(mat)
                if key not in seen:
                    seen.add(key)
                    targets.append((getattr(mat, "name", "<Material>"), getattr(mat, "cycles", None)))
        for vl in getattr(scene, "view_layers", ()):
            override_mat = getattr(vl, "material_override", None)
            if override_mat is None:
                continue
            key = _datablock_key(override_mat)
            if key not in seen:
                seen.add(key)
                targets.append(
                    (getattr(override_mat, "name", "<Material>"), getattr(override_mat, "cycles", None))
                )
        return targets
    if owner_key == "light":
        targets = []
        seen = set()
        for obj in getattr(scene, "objects", ()):
            if getattr(obj, "type", None) != "LIGHT":
                continue
            light = getattr(obj, "data", None)
            if light is None:
                continue
            key = _datablock_key(light)
            if key not in seen:
                seen.add(key)
                targets.append((getattr(light, "name", "<Light>"), getattr(light, "cycles", None)))
        return targets
    return []


def active_overrides_report(
    scene,
    switches: Sequence[BevelSwitch] | None = None,
) -> list[dict[str, Any]]:
    """Return all non-default Bevel overrides active for a scene.

    Returns an empty list when `scene.cycles.bevel_mode == 'STOCK'` or on a
    clean default scene.
    """
    if scene is None or not is_bevel_mode(scene):
        return []

    items = BEVEL_SWITCHES if switches is None else switches
    report: list[dict[str, Any]] = []

    for sw in items:
        owner_key = _normalize_owner_key(sw.owner)
        for datablock_name, container in _iter_owner_targets(scene, owner_key):
            if container is None or not hasattr(container, sw.prop):
                continue
            current = getattr(container, sw.prop)
            if _values_differ(current, sw.default_bevel):
                report.append({
                    "feature_id": sw.feature_id,
                    "owner": owner_key,
                    "datablock": datablock_name,
                    "prop": sw.prop,
                    "value": current,
                    "default": sw.default_bevel,
                    "category": sw.category,
                    "non_physical": sw.non_physical,
                })

    return report


# BEVEL: BV-B3-3 begin
TEMPORAL_RENDER_HINT: str = "Bevel temporal is on: use Render Temporal Animation"

# Armed once per render job (`render_init`), consumed by the job's first animation frame, so the
# hint prints once per Render Animation however many frames, view layers or views it has.
_temporal_hint_armed: bool = False


def _temporal_stage() -> str:
    try:
        import _cycles
        return str(_cycles.bevel_temporal_status().get("stage", "NONE"))
    except Exception:
        return "NONE"


def temporal_render_hint(engine, scene) -> bool:
    """Print the temporal hint for an animation render outside the temporal operator.

    Called from the engine's final render; returns True when the hint was printed.
    """
    global _temporal_hint_armed
    if not _temporal_hint_armed:
        return False
    if engine is None or scene is None or engine.is_preview or not engine.is_animation:
        return False
    _temporal_hint_armed = False
    cscene = getattr(scene, "cycles", None)
    if cscene is None or not is_bevel_mode(scene) or not getattr(cscene, "bevel_temporal", False):
        return False
    if _temporal_stage() != "NONE":
        return False
    print(TEMPORAL_RENDER_HINT)
    return True


def _temporal_render_init(*_args) -> None:
    global _temporal_hint_armed
    _temporal_hint_armed = True


# BEVEL: BV-B9-2 begin
# Auto-evict debug operator, for UI-less tests: asks the session arbiter to park the idle F12
# Persistent Data sessions as a rendered viewport becoming active would. Registered only when
# Blender starts with `--debug-value 9191`; never shown in the UI.
BEVEL_ARBITER_DEBUG_VALUE: int = 9191

if bpy is not None:
    class CYCLES_OT_bevel_debug_arbiter_viewport_active(bpy.types.Operator):
        """Bevel debug: park idle F12 sessions as a rendered viewport would"""
        bl_idname = "cycles.bevel_debug_arbiter_viewport_active"
        bl_label = "Bevel Debug: Arbiter Viewport Active"
        bl_options = {'INTERNAL'}

        action: bpy.props.EnumProperty(
            name="Action",
            items=(
                ('ACTIVE', "Active", "A rendered viewport becomes active (parks now)"),
                ('REGISTER', "Register", "A debug viewport registers (its first sync)"),
                ('DRAW', "Draw", "The debug viewport redraws (deferred park after the grace)"),
                ('UNREGISTER', "Unregister", "The debug viewport goes away"),
            ),
            default='ACTIVE',
        )

        def execute(self, _context):
            import _cycles
            parked = _cycles.bevel_debug_arbiter_viewport_active(self.action)
            self.report({'INFO'}, f"Bevel arbiter: {parked} session(s) parked")
            return {'FINISHED'}
else:  # pragma: no cover - static inspection outside Blender.
    CYCLES_OT_bevel_debug_arbiter_viewport_active = None

_arbiter_debug_registered: bool = False


def _register_arbiter_debug() -> None:
    global _arbiter_debug_registered
    if bpy.app.debug_value != BEVEL_ARBITER_DEBUG_VALUE or _arbiter_debug_registered:
        return
    bpy.utils.register_class(CYCLES_OT_bevel_debug_arbiter_viewport_active)
    _arbiter_debug_registered = True


def _unregister_arbiter_debug() -> None:
    global _arbiter_debug_registered
    if _arbiter_debug_registered:
        bpy.utils.unregister_class(CYCLES_OT_bevel_debug_arbiter_viewport_active)
        _arbiter_debug_registered = False
# BEVEL: BV-B9-2 end


def register() -> None:
    if bpy is None:
        return
    # Persistent: the handler must survive loading another .blend.
    bpy.app.handlers.persistent(_temporal_render_init)
    handlers = bpy.app.handlers.render_init
    if _temporal_render_init not in handlers:
        handlers.append(_temporal_render_init)
    _register_arbiter_debug()  # BEVEL: BV-B9-2


def unregister() -> None:
    if bpy is None:
        return
    handlers = bpy.app.handlers.render_init
    while _temporal_render_init in handlers:
        handlers.remove(_temporal_render_init)
    _unregister_arbiter_debug()  # BEVEL: BV-B9-2
# BEVEL: BV-B3-3 end


# BEVEL: BV-B10-1 begin
def last_cutout_status() -> str:
    """Fast Cut-Out Shadows status of the last render synchronized in this process:
    'on (B4)', 'off (<reason>)', ..., or '' before any render."""
    try:
        import _cycles
        status = _cycles.bevel_cutout_status()
    except Exception:
        return ""
    if not status.get("has_status", False):
        return ""
    return str(status.get("text", ""))


def cutout_status_label(status: dict) -> str:
    """Overrides drawer status line for Fast Cut-Out Shadows from a `bevel_cutout_status()` dict:
    'Active (3 images, 0.4 MB)', 'Off: OSL', etc.; '' before any render."""
    if not status or not status.get("has_status", False):
        return ""
    if not status.get("active", False):
        reason = str(status.get("reason", ""))
        return f"Off: {reason}" if reason else "Off"
    grids = int(status.get("baked_grids", 0)) + int(status.get("cached_grids", 0))
    resident = int(status.get("resident_bytes", 0))
    if grids > 0:
        img_word = "image" if grids == 1 else "images"
        mb = resident / 1e6
        mem_text = f"{mb:.1f} MB" if mb >= 0.1 else f"{resident / 1e3:.0f} KB"
        parts = [f"Active ({grids} {img_word}, {mem_text})"]
    else:
        parts = ["Active"]
    for seg in str(status.get("text", "")).split(", ")[1:]:
        parts.append(seg[:1].upper() + seg[1:])
    return ". ".join(parts)


def last_cutout_label() -> str:
    """`cutout_status_label` of the last render synchronized in this process."""
    try:
        import _cycles
        return cutout_status_label(_cycles.bevel_cutout_status())
    except Exception:
        return ""


last_omm_status = last_cutout_status
omm_status_label = cutout_status_label
last_omm_label = last_cutout_label
# BEVEL: BV-B10-1 end


def _decode_bytes(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def build_system_info_text(context=None) -> str:
    """Build a privacy-safe system, GPU, and Bevel summary for bug reports.

    Never includes local user paths, hostnames, or .blend file paths.
    """
    lines: list[str] = [
        "Bevel System Info",
        "-----------------",
    ]

    bevel_ver_str = BEVEL_VERSION_STRING
    if bpy is not None and hasattr(bpy.app, "bevel_version_string"):
        bevel_ver_str = str(bpy.app.bevel_version_string)
    lines.append(f"Bevel Version: {bevel_ver_str}")

    if bpy is not None:
        base_ver = getattr(bpy.app, "version_string", "unknown")
        build_hash = _decode_bytes(getattr(bpy.app, "build_hash", b"unknown"))
        build_date = _decode_bytes(getattr(bpy.app, "build_date", b"unknown"))
        build_type = _decode_bytes(getattr(bpy.app, "build_type", b"unknown"))
        build_platform = _decode_bytes(getattr(bpy.app, "build_platform", b"unknown"))
        lines.append(
            f"Blender Base: {base_ver} "
            f"(hash {build_hash}, {build_date}, {build_type}, {build_platform})"
        )

    lines.append(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    lines.append(f"Python: {platform.python_version()}")

    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None and bpy is not None:
        scene = getattr(getattr(bpy, "context", None), "scene", None)

    if scene is not None and getattr(scene, "cycles", None) is not None:
        cscene = scene.cycles
        lines.append(f"Engine Mode: {getattr(cscene, 'bevel_mode', 'BEVEL')}")
        lines.append(f"Scene Render Device: {getattr(cscene, 'device', 'UNKNOWN')}")

    compute_backend = "UNKNOWN"
    enabled_devices: list[str] = []
    try:
        prefs = getattr(context, "preferences", None) if context is not None else None
        if prefs is None and bpy is not None:
            prefs = getattr(getattr(bpy, "context", None), "preferences", None)
        if prefs is not None and __package__ in prefs.addons:
            cprefs = prefs.addons[__package__].preferences
            compute_backend = str(getattr(cprefs, "compute_device_type", "NONE"))
            if compute_backend != "NONE":
                backend_devices: list[str] = []
                cpu_devices: list[str] = []
                for dev in getattr(cprefs, "devices", ()):
                    if not getattr(dev, "use", False):
                        continue
                    dev_name = str(getattr(dev, "name", "Unknown"))
                    dev_type = str(getattr(dev, "type", "UNKNOWN"))
                    if dev_type == compute_backend:
                        backend_devices.append(f"{dev_name} ({dev_type})")
                    elif dev_type == "CPU":
                        cpu_devices.append(f"{dev_name} ({dev_type})")
                if backend_devices:
                    enabled_devices = backend_devices + cpu_devices
                elif compute_backend == "CPU":
                    enabled_devices = cpu_devices
    except Exception:
        pass

    lines.append(f"Cycles Compute Backend: {compute_backend}")
    if compute_backend == "NONE":
        lines.append("Cycles Enabled Devices: CPU")
    elif enabled_devices:
        lines.append(f"Cycles Enabled Devices: {', '.join(enabled_devices)}")
    else:
        lines.append("Cycles Enabled Devices: CPU")

    overrides = active_overrides_report(scene) if scene is not None else []
    if overrides:
        summary = ", ".join(
            f"{entry['feature_id']}:{entry['prop']}={entry['value']}"
            for entry in overrides
        )
        lines.append(f"Active Bevel Overrides ({len(overrides)}): {summary}")
    else:
        lines.append("Active Bevel Overrides: None")

    # BEVEL: BV-B10-6: the last render's Fast Cut-Out Shadows status.
    cutout = last_cutout_status()
    lines.append(f"Fast Cut-Out Shadows: {cutout or 'no render yet'}")

    # BEVEL: BV-B5-7 -- the system memory, and whether Blend During the Bake is skipped for it.
    try:
        from . import bevel_temporal
        lines.append(f"System Memory: {bevel_temporal.system_memory_text()}")
        if (scene is not None and is_bevel_mode(scene)
                and getattr(scene.cycles, "bevel_temporal_overlap", False)):
            skip = bevel_temporal.overlap_memory_skip()
            if skip:
                lines.append(skip)
    except Exception:
        pass

    return "\n".join(lines)


# BEVEL: Phase 5.2 begin
def _query_nvrtc_status() -> dict[str, Any]:
    """Query lightweight NVRTC status without loading NVRTC DLLs."""
    try:
        import _cycles
        if hasattr(_cycles, "bevel_nvrtc_status"):
            raw = _cycles.bevel_nvrtc_status()
            if isinstance(raw, dict):
                return raw
    except Exception:
        pass
    return {
        "cuda_available": False,
        "driver_version": 0,
        "nvrtc_available": False,
        "nvrtc_version": 0,
        "nvrtc_version_str": "",
        "disabled": False,
        "loaded": False,
    }


def _format_cuda_version(version_code: int) -> str:
    if version_code <= 0:
        return "unknown"
    return f"{version_code // 1000}.{(version_code % 1000) // 10}"


def _parse_image_header_dimensions(data: bytes | memoryview) -> tuple[int, int] | None:
    """Parse (width, height) from raw image header bytes without decoding pixels.

    Supports PNG, JPEG, WebP, BMP, TGA, TIFF, and OpenEXR. Returns None if unrecognized.
    """
    if not data or len(data) < 16:
        return None
    buf = bytes(data[:65536])

    # PNG: 8-byte signature + IHDR chunk (width, height at bytes 16..24).
    if len(buf) >= 24 and buf[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", buf[16:24])
        if w > 0 and h > 0:
            return (int(w), int(h))

    # JPEG: SOI (FF D8), scan segments for SOF0..SOF15 (excluding DHT/JPG/DAC).
    if buf[:2] == b"\xff\xd8":
        idx = 2
        n = len(buf)
        while idx + 4 <= n:
            if buf[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and buf[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = buf[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", buf[idx:idx + 2])[0]
            if seg_len < 2:
                break
            if marker in (
                0xC0, 0xC1, 0xC2, 0xC3,
                0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB,
                0xCD, 0xCE, 0xCF,
            ):
                if idx + 7 <= n:
                    h, w = struct.unpack(">HH", buf[idx + 3:idx + 7])
                    if w > 0 and h > 0:
                        return (int(w), int(h))
                break
            idx += seg_len

    # WebP: RIFF....WEBP + VP8 / VP8L / VP8X.
    if len(buf) >= 30 and buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
        chunk = buf[12:16]
        if chunk == b"VP8X" and len(buf) >= 30:
            w = 1 + int.from_bytes(buf[24:27], "little")
            h = 1 + int.from_bytes(buf[27:30], "little")
            if w > 0 and h > 0:
                return (w, h)
        elif chunk == b"VP8L" and len(buf) >= 25 and buf[20] == 0x2F:
            bits = struct.unpack("<I", buf[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                return (w, h)
        elif chunk == b"VP8 " and len(buf) >= 30 and buf[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", buf[26:30])
            w &= 0x3FFF
            h &= 0x3FFF
            if w > 0 and h > 0:
                return (int(w), int(h))

    # OpenEXR: magic 0x01312f76, header attributes contain `dataWindow` (box2i).
    if len(buf) >= 32 and buf[:4] == b"\x76\x2f\x31\x01":
        pos = 8
        n = len(buf)
        while pos < n:
            end_name = buf.find(b"\x00", pos)
            if end_name <= pos:
                break
            attr_name = buf[pos:end_name]
            pos = end_name + 1
            end_type = buf.find(b"\x00", pos)
            if end_type < 0:
                break
            attr_type = buf[pos:end_type]
            pos = end_type + 1
            if pos + 4 > n:
                break
            attr_size = struct.unpack("<I", buf[pos:pos + 4])[0]
            pos += 4
            if attr_name == b"dataWindow" and attr_type == b"box2i" and attr_size == 16:
                if pos + 16 <= n:
                    xmin, ymin, xmax, ymax = struct.unpack("<iiii", buf[pos:pos + 16])
                    w = xmax - xmin + 1
                    h = ymax - ymin + 1
                    if w > 0 and h > 0:
                        return (int(w), int(h))
                break
            pos += attr_size

    # BMP: "BM" + DIB header width/height.
    if len(buf) >= 26 and buf[:2] == b"BM":
        dib_size = struct.unpack("<I", buf[14:18])[0]
        if dib_size >= 40:
            w, h = struct.unpack("<ii", buf[18:26])
            w, h = abs(w), abs(h)
            if w > 0 and h > 0:
                return (int(w), int(h))
        elif dib_size == 12 and len(buf) >= 22:
            w, h = struct.unpack("<HH", buf[18:22])
            if w > 0 and h > 0:
                return (int(w), int(h))

    # Radiance HDR (#?RADIANCE or #?RGBE) -> resolution line "-Y <H> +X <W>".
    if buf[:2] == b"#?":
        nl2 = buf.find(b"\n\n")
        if nl2 > 0:
            res_end = buf.find(b"\n", nl2 + 2)
            res_line = buf[nl2 + 2:res_end if res_end > 0 else nl2 + 64]
            parts = res_line.split()
            if len(parts) >= 4:
                try:
                    if parts[0] in (b"-Y", b"+Y") and parts[2] in (b"+X", b"-X"):
                        h, w = int(parts[1]), int(parts[3])
                        if w > 0 and h > 0:
                            return (w, h)
                    elif parts[0] in (b"-X", b"+X") and parts[2] in (b"+Y", b"-Y"):
                        w, h = int(parts[1]), int(parts[3])
                        if w > 0 and h > 0:
                            return (w, h)
                except ValueError:
                    pass

    # TIFF: little-endian ("II*\x00") or big-endian ("MM\x00*").
    if len(buf) >= 16 and buf[:4] in (b"II*\x00", b"MM\x00*"):
        endian = "<" if buf[:2] == b"II" else ">"
        ifd_ofs = struct.unpack(endian + "I", buf[4:8])[0]
        if ifd_ofs + 2 <= len(data):
            if ifd_ofs + 2 <= len(buf):
                ifd_slice = buf[ifd_ofs:ifd_ofs + 2 + 128 * 12]
            else:
                ifd_slice = bytes(data[ifd_ofs:ifd_ofs + 2 + 128 * 12])
            if len(ifd_slice) >= 2:
                num_entries = struct.unpack(endian + "H", ifd_slice[:2])[0]
                w = 0
                h = 0
                pos = 2
                for _ in range(min(num_entries, 128)):
                    if pos + 12 > len(ifd_slice):
                        break
                    tag, typ, _cnt = struct.unpack(endian + "HHI", ifd_slice[pos:pos + 8])
                    if tag in (256, 257):
                        if typ == 3:  # SHORT
                            val = struct.unpack(endian + "H", ifd_slice[pos + 8:pos + 10])[0]
                        elif typ == 4:  # LONG
                            val = struct.unpack(endian + "I", ifd_slice[pos + 8:pos + 12])[0]
                        else:
                            val = 0
                        if tag == 256:
                            w = val
                        else:
                            h = val
                        if w > 0 and h > 0:
                            return (int(w), int(h))
                    pos += 12

    return None


def _probe_image_dimensions(img) -> tuple[int, int] | None:
    """Return (width, height) for a Blender Image without forcing full-image pixel decode.

    For already-loaded images (`img.has_data`) or generated images, reads `img.size` directly.
    For unloaded packed/external images, reads only the header bytes first (zero pixel decode).
    """
    if img is None:
        return None

    # Fast path: image is already decoded in memory or procedurally generated.
    if getattr(img, "has_data", False) or getattr(img, "source", "") == "GENERATED":
        size = getattr(img, "size", None)
        if size and len(size) >= 2:
            w, h = int(size[0]), int(size[1])
            if w > 0 and h > 0:
                return (w, h)
        return None

    # Fast header-only probe for packed images (avoids decoding 4K/8K pixels on UI thread).
    packed = getattr(img, "packed_file", None)
    if packed is not None:
        try:
            raw = packed.data
            if raw:
                dims = _parse_image_header_dimensions(memoryview(raw))
                if dims is not None:
                    return dims
        except Exception:
            pass

    # Fast header-only probe for external files on disk.
    filepath = getattr(img, "filepath", "") or ""
    if filepath and bpy is not None:
        try:
            abs_path = bpy.path.abspath(filepath, library=getattr(img, "library", None))
            if abs_path and os.path.isfile(abs_path):
                with open(abs_path, "rb") as fh:
                    head = fh.read(65536)
                    dims = _parse_image_header_dimensions(head)
                    if dims is None and len(head) >= 8 and head[:4] in (b"II*\x00", b"MM\x00*"):
                        endian = "<" if head[:2] == b"II" else ">"
                        ifd_ofs = struct.unpack(endian + "I", head[4:8])[0]
                        if ifd_ofs >= len(head):
                            fh.seek(ifd_ofs)
                            ifd_bytes = fh.read(2 + 128 * 12)
                            if len(ifd_bytes) >= 2:
                                synth = head[:4] + struct.pack(endian + "I", 8) + ifd_bytes
                                dims = _parse_image_header_dimensions(synth)
                if dims is not None:
                    return dims
        except Exception:
            pass

    # Fallback: ask Blender directly (e.g., uncommon format or UDIM).
    size = getattr(img, "size", None)
    if size and len(size) >= 2:
        w, h = int(size[0]), int(size[1])
        if w > 0 and h > 0:
            return (w, h)
    return None


def _iter_scene_image_candidates(scene) -> list[Any]:
    """Return non-internal Image datablocks to inspect (without decoding pixels)."""
    if bpy is None:
        return []
    images = getattr(getattr(bpy, "data", None), "images", None)
    if images is None:
        return []
    result: list[Any] = []
    for img in images:
        if img is None:
            continue
        img_type = getattr(img, "type", "")
        if img_type in {"RENDER_RESULT", "COMPOSITING"}:
            continue
        name = getattr(img, "name", "")
        if name in {"Render Result", "Viewer Node"}:
            continue
        result.append(img)
    return result


def _iter_scene_images(scene) -> list[Any]:
    """Return non-internal images with valid dimensions (read-only)."""
    result: list[Any] = []
    for img in _iter_scene_image_candidates(scene):
        dims = _probe_image_dimensions(img)
        if dims is not None:
            result.append(img)
    return result


def analyze_scene_check(
    scene,
    nvrtc_status: dict[str, Any] | None = None,
    precomputed_image_dims: Sequence[tuple[str, int, int]] | None = None,
) -> list[dict[str, str]]:
    """Run lightweight, strictly read-only Cycles scene diagnostics for Bevel.

    Returns a list of finding dicts:
        {"id": str, "severity": "OK" | "INFO" | "WARNING", "title": str, "detail": str}
    Checks:
      1. Oversized textures (>4K / >8K) when Simplify Render Texture Limit is uncapped.
      2. Excessive light-path bounces (max > 12, diffuse > 6, glossy > 6, transmission > 12).
      3. Heavy transparent bounce stacks (transparent_max_bounces > 16).
      4. Persistent Data disabled on multi-frame animations (frame_end > frame_start).
      5. NVRTC CUDA shader specialization availability (lightweight, zero DLL load).
    """
    findings: list[dict[str, str]] = []
    render = getattr(scene, "render", None) if scene is not None else None
    cscene = getattr(scene, "cycles", None) if scene is not None else None

    # 1. Oversized textures (>4K / >8K) without Simplify texture_limit_render cap.
    if scene is not None and render is not None and cscene is not None:
        use_simplify = bool(getattr(render, "use_simplify", False))
        limit_raw = str(getattr(cscene, "texture_limit_render", "OFF"))
        capped_px = 0
        if use_simplify and limit_raw != "OFF":
            try:
                capped_px = int(limit_raw)
            except ValueError:
                capped_px = 0

        over_8k: list[str] = []
        over_4k: list[str] = []
        if precomputed_image_dims is not None:
            image_entries = precomputed_image_dims
        else:
            image_entries = []
            for img in _iter_scene_image_candidates(scene):
                dims = _probe_image_dimensions(img)
                if dims is not None:
                    image_entries.append((getattr(img, "name", "Image"), dims[0], dims[1]))

        for name, w, h in image_entries:
            max_dim = max(int(w), int(h))
            if max_dim > 8192:
                over_8k.append(f"{name} ({w}x{h})")
            elif max_dim > 4096:
                over_4k.append(f"{name} ({w}x{h})")

        total_oversized = len(over_8k) + len(over_4k)
        if total_oversized > 0 and (capped_px <= 0 or capped_px > 4096):
            parts: list[str] = []
            if over_8k:
                parts.append(f"{len(over_8k)} >8K")
            if over_4k:
                parts.append(f"{len(over_4k)} >4K")
            sample_names = (over_8k + over_4k)[:3]
            sample_suffix = f" (e.g. {', '.join(sample_names)})" if sample_names else ""
            findings.append({
                "id": "oversized_textures",
                "severity": "WARNING",
                "title": f"Oversized textures ({', '.join(parts)})",
                "detail": (
                    f"{total_oversized} texture(s) exceed 4K without Simplify Render Texture Limit"
                    f"{sample_suffix}. Enable Render -> Simplify -> Texture Limit (Render) to "
                    f"reduce VRAM usage."
                ),
            })

    # 2. Excessive light-path bounces.
    if cscene is not None:
        bounce_limits = (
            ("Max Bounces", "max_bounces", 12),
            ("Diffuse", "diffuse_bounces", 6),
            ("Glossy", "glossy_bounces", 6),
            ("Transmission", "transmission_bounces", 12),
        )
        exceeded: list[str] = []
        for label, prop, limit in bounce_limits:
            val = int(getattr(cscene, prop, 0))
            if val > limit:
                exceeded.append(f"{label}={val} (rec <={limit})")
        if exceeded:
            findings.append({
                "id": "excessive_bounces",
                "severity": "WARNING",
                "title": "High light-path bounce counts",
                "detail": (
                    "Light Paths exceed typical production ceilings: "
                    + ", ".join(exceeded)
                    + ". Lowering bounces cuts render time with minimal visual change."
                ),
            })

        # 3. Heavy transparent stacks.
        transparent_bounces = int(getattr(cscene, "transparent_max_bounces", 0))
        if transparent_bounces > 16:
            findings.append({
                "id": "transparent_bounces",
                "severity": "WARNING",
                "title": f"Heavy transparent stack ({transparent_bounces} bounces)",
                "detail": (
                    f"Transparent Max Bounces is {transparent_bounces} (>16). Deep alpha-card "
                    f"stacks slow shadow and transparency rays; keep Fast Cut-Out Shadows enabled "
                    f"or lower Transparent Max Bounces."
                ),
            })

    # 4. Persistent Data OFF on multi-frame animations.
    if scene is not None and render is not None:
        frame_start = int(getattr(scene, "frame_start", 1))
        frame_end = int(getattr(scene, "frame_end", 1))
        use_persistent = bool(getattr(render, "use_persistent_data", False))
        if frame_end > frame_start and not use_persistent:
            frame_count = frame_end - frame_start + 1
            findings.append({
                "id": "persistent_data_animation",
                "severity": "INFO",
                "title": f"Persistent Data off for {frame_count}-frame animation",
                "detail": (
                    f"Frame range {frame_start}..{frame_end} has Persistent Data disabled. "
                    f"Enabling Render -> Performance -> Persistent Data avoids rebuilding static "
                    f"scene data on every frame."
                ),
            })

    # 5. NVRTC CUDA shader specialization status (all 4 states).
    status = _query_nvrtc_status() if nvrtc_status is None else nvrtc_status
    disabled = bool(status.get("disabled", False))
    cuda_available = bool(status.get("cuda_available", False))
    nvrtc_available = bool(status.get("nvrtc_available", False))
    driver_version = int(status.get("driver_version", 0))
    nvrtc_ver_str = str(status.get("nvrtc_version_str", "") or "")

    if disabled:
        findings.append({
            "id": "nvrtc_status",
            "severity": "INFO",
            "title": "CUDA shader specialization disabled",
            "detail": (
                "BEVEL_DISABLE_CUDA_SPEC is set; using precompiled Cycles kernels."
            ),
        })
    elif not cuda_available:
        findings.append({
            "id": "nvrtc_status",
            "severity": "INFO",
            "title": "CUDA shader specialization not active",
            "detail": (
                "No NVIDIA CUDA driver detected (NVRTC shader specialization applies to "
                "CUDA/OptiX renders)."
            ),
        })
    elif nvrtc_available:
        ver_label = f"NVRTC {nvrtc_ver_str}" if nvrtc_ver_str else "NVRTC"
        drv_label = _format_cuda_version(driver_version)
        findings.append({
            "id": "nvrtc_status",
            "severity": "OK",
            "title": f"CUDA shader specialization ready ({ver_label})",
            "detail": (
                f"{ver_label} detected for CUDA {drv_label} driver. Per-scene shader "
                f"specialization is cached automatically after the first render."
            ),
        })
    else:
        drv_label = _format_cuda_version(driver_version)
        findings.append({
            "id": "nvrtc_status",
            "severity": "WARNING",
            "title": "NVRTC not found for CUDA shader specialization",
            "detail": (
                f"CUDA {drv_label} driver detected, but no compatible NVRTC runtime was found. "
                f"Bevel renders cleanly with precompiled kernels; install a matching CUDA "
                f"Toolkit for faster per-scene shaders."
            ),
        })

    return findings
# BEVEL: Phase 5.2 end
