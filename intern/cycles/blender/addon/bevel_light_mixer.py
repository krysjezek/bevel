# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

"""Interactive Light Mixer panel, compositor graph builder, and scene-apply operators for Bevel Cycles."""

from __future__ import annotations

import hashlib

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup


BEVEL_LIGHT_MIXER_GROUP_NAME = "Bevel Light Mixer"
BEVEL_LIGHT_MIXER_NODE_NAME = "Bevel Light Mixer"
BEVEL_LIGHT_MIXER_RLAYERS_NAME = "Bevel Light Mixer Render Layers"
BEVEL_LIGHT_MIXER_OUTPUT_NAME = "Bevel Light Mixer Output"
BEVEL_LIGHT_MIXER_WORLD_GROUP = "World"
BEVEL_LIGHT_MIXER_GROUP_PROP = "bevel_lightgroup"
BEVEL_LIGHT_MIXER_RESIDUAL_MULT_NAME = "LM_Residual_Mult"
_BLENDER_MAX_NAME_BYTES = 63

_SUPPRESS_LIVE_UPDATE = False


def _light_mixer_group_name(scene: bpy.types.Scene) -> str:
    """Return a scene-namespaced compositor node group name fitting Blender's 63-byte MAX_NAME."""
    base = f"{BEVEL_LIGHT_MIXER_GROUP_NAME} ({scene.name})"
    if len(base.encode("utf-8")) <= _BLENDER_MAX_NAME_BYTES:
        return base
    digest = hashlib.sha1(scene.name.encode("utf-8")).hexdigest()[:8]
    prefix = f"{BEVEL_LIGHT_MIXER_GROUP_NAME} ("
    suffix = f"_{digest})"
    max_scene_bytes = max(
        0,
        _BLENDER_MAX_NAME_BYTES - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8")),
    )
    clipped = scene.name.encode("utf-8")[:max_scene_bytes].decode("utf-8", errors="ignore")
    return f"{prefix}{clipped}{suffix}"


def _find_rgba_socket(sockets, name: str):
    """Locate an RGBA socket by name cleanly on Blender 5.3 ShaderNodeMix."""
    for sock in sockets:
        if sock.name == name and sock.type == 'RGBA':
            return sock
    for sock in sockets:
        if sock.name == name:
            return sock
    return None


def _effective_group_rgb(scene: bpy.types.Scene, item) -> tuple[float, float, float]:
    """Return effective linear RGB multiplier for a Light Mixer group honoring mute/solo."""
    groups = getattr(scene, "bevel_light_mixer_groups", ())
    any_solo = any(g.solo for g in groups)
    if item.mute or (any_solo and not item.solo):
        return (0.0, 0.0, 0.0)
    gain = max(float(item.gain), 0.0)
    return (
        gain * max(float(item.color[0]), 0.0),
        gain * max(float(item.color[1]), 0.0),
        gain * max(float(item.color[2]), 0.0),
    )


def sync_light_mixer_groups(scene: bpy.types.Scene, view_layer: bpy.types.ViewLayer) -> int:
    """Synchronize `scene.bevel_light_mixer_groups` from `view_layer.lightgroups`."""
    global _SUPPRESS_LIVE_UPDATE
    existing: dict[str, tuple[float, tuple[float, float, float], bool, bool]] = {}
    for item in scene.bevel_light_mixer_groups:
        existing[item.name] = (
            float(item.gain),
            (float(item.color[0]), float(item.color[1]), float(item.color[2])),
            bool(item.mute),
            bool(item.solo),
        )

    lg_names = [lg.name for lg in view_layer.lightgroups if lg.name]
    prev_suppress = _SUPPRESS_LIVE_UPDATE
    _SUPPRESS_LIVE_UPDATE = True
    try:
        scene.bevel_light_mixer_groups.clear()
        for name in lg_names:
            item = scene.bevel_light_mixer_groups.add()
            item.name = name
            if name in existing:
                gain, color, mute, solo = existing[name]
                item.gain = gain
                item.color = color
                item.mute = mute
                item.solo = solo
            else:
                item.gain = 1.0
                item.color = (1.0, 1.0, 1.0)
                item.mute = False
                item.solo = False
        if scene.bevel_light_mixer_active_index >= len(scene.bevel_light_mixer_groups):
            scene.bevel_light_mixer_active_index = max(0, len(scene.bevel_light_mixer_groups) - 1)
    finally:
        _SUPPRESS_LIVE_UPDATE = prev_suppress
    return len(lg_names)


def update_light_mixer_compositor_values(scene: bpy.types.Scene) -> bool:
    """Fast O(N) live update of Light Mixer multiply node values without rebuilding links."""
    group_tree = bpy.data.node_groups.get(_light_mixer_group_name(scene))
    if group_tree is None or group_tree.bl_idname != 'CompositorNodeTree':
        return False

    mult_nodes: dict[str, bpy.types.Node] = {}
    for node in group_tree.nodes:
        lg_key = node.get(BEVEL_LIGHT_MIXER_GROUP_PROP)
        if isinstance(lg_key, str) and lg_key:
            mult_nodes[lg_key] = node

    updated = False
    for item in scene.bevel_light_mixer_groups:
        node = mult_nodes.get(item.name)
        if node is None:
            node = group_tree.nodes.get(f"LM_Mult_{item.name}")
        if node is None:
            return False
        sock_b = _find_rgba_socket(node.inputs, "B")
        if sock_b is None:
            return False
        r, g, b = _effective_group_rgb(scene, item)
        sock_b.default_value = (r, g, b, 1.0)
        updated = True

    res_mult = group_tree.nodes.get(BEVEL_LIGHT_MIXER_RESIDUAL_MULT_NAME)
    if res_mult is not None:
        sock_b = _find_rgba_socket(res_mult.inputs, "B")
        if sock_b is None:
            return False
        any_solo = any(g.solo for g in scene.bevel_light_mixer_groups)
        res_w = 0.0 if any_solo else 1.0
        sock_b.default_value = (res_w, res_w, res_w, 1.0)
        updated = True
    elif any(
        item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name == "Combined"
        for item in group_tree.interface.items_tree
    ):
        return False

    if updated:
        group_tree.update_tag()
        main_tree = getattr(scene, "compositing_node_group", None)
        if main_tree is not None:
            main_tree.update_tag()
    return updated


def _ensure_compositor_tree(scene: bpy.types.Scene) -> bpy.types.NodeTree:
    """Return or create the scene's Blender 5.3 compositor node group."""
    scene.render.use_compositing = True
    tree = getattr(scene, "compositing_node_group", None)
    if tree is None:
        tree = bpy.data.node_groups.new(name="Compositor Nodes", type='CompositorNodeTree')
        scene.compositing_node_group = tree

    has_image_out = any(
        item.item_type == 'SOCKET' and item.in_out == 'OUTPUT' and item.socket_type == 'NodeSocketColor'
        for item in tree.interface.items_tree
    )
    if not has_image_out:
        tree.interface.new_socket(
            name="Image",
            in_out='OUTPUT',
            socket_type='NodeSocketColor',
        )
    return tree


def _rebuild_light_mixer_node_group(
    scene: bpy.types.Scene,
    has_combined: bool = True,
) -> bpy.types.NodeTree:
    """Build or rebuild the scene-namespaced `Bevel Light Mixer` compositor node group."""
    group_name = _light_mixer_group_name(scene)
    group_tree = bpy.data.node_groups.get(group_name)
    if group_tree is None or group_tree.bl_idname != 'CompositorNodeTree':
        group_tree = bpy.data.node_groups.new(
            name=group_name,
            type='CompositorNodeTree',
        )

    group_tree.nodes.clear()
    group_tree.interface.clear()

    group_tree.interface.new_socket(
        name="Image",
        in_out='OUTPUT',
        socket_type='NodeSocketColor',
    )

    items = list(scene.bevel_light_mixer_groups)
    for item in items:
        group_tree.interface.new_socket(
            name=f"Combined_{item.name}",
            in_out='INPUT',
            socket_type='NodeSocketColor',
        )
    if has_combined:
        group_tree.interface.new_socket(
            name="Combined",
            in_out='INPUT',
            socket_type='NodeSocketColor',
        )
    group_tree.interface.new_socket(
        name="Alpha",
        in_out='INPUT',
        socket_type='NodeSocketFloat',
    )

    in_node = group_tree.nodes.new('NodeGroupInput')
    in_node.location = (-600.0, 0.0)

    out_node = group_tree.nodes.new('NodeGroupOutput')
    out_node.is_active_output = True
    out_node.location = (900.0, 0.0)

    def _new_rgba_mix(name: str, blend_type: str, location: tuple[float, float]):
        node = group_tree.nodes.new('ShaderNodeMix')
        node.name = name
        node.data_type = 'RGBA'
        node.blend_type = blend_type
        node.clamp_factor = False
        node.clamp_result = False
        node.location = location
        node.inputs["Factor"].default_value = 1.0
        return node

    def _sum_sockets(sockets, prefix: str, base_x: float, base_y: float):
        accum = sockets[0]
        for idx, next_sock in enumerate(sockets[1:], start=1):
            add_node = _new_rgba_mix(
                f"{prefix}_{idx}",
                'ADD',
                (base_x + (idx - 1) * 180.0, base_y - idx * 100.0),
            )
            sock_a = _find_rgba_socket(add_node.inputs, "A")
            sock_b = _find_rgba_socket(add_node.inputs, "B")
            sock_res = _find_rgba_socket(add_node.outputs, "Result")
            if sock_a is not None and sock_b is not None and sock_res is not None:
                group_tree.links.new(accum, sock_a)
                group_tree.links.new(next_sock, sock_b)
                accum = sock_res
        return accum

    raw_inputs = []
    scaled_outputs = []
    for idx, item in enumerate(items):
        mult = _new_rgba_mix(f"LM_Mult_{idx:03d}", 'MULTIPLY', (-250.0, -idx * 220.0))
        mult.label = item.name
        mult[BEVEL_LIGHT_MIXER_GROUP_PROP] = item.name

        sock_a = _find_rgba_socket(mult.inputs, "A")
        sock_b = _find_rgba_socket(mult.inputs, "B")
        sock_res = _find_rgba_socket(mult.outputs, "Result")

        r, g, b = _effective_group_rgb(scene, item)
        if sock_b is not None:
            sock_b.default_value = (r, g, b, 1.0)
        in_sock = in_node.outputs.get(f"Combined_{item.name}")
        if in_sock is None and idx < len(in_node.outputs):
            in_sock = in_node.outputs[idx]
        if in_sock is not None:
            raw_inputs.append(in_sock)
            if sock_a is not None:
                group_tree.links.new(in_sock, sock_a)
        if sock_res is not None:
            scaled_outputs.append(sock_res)

    combined_in = in_node.outputs.get("Combined") if has_combined else None

    if not scaled_outputs:
        if combined_in is None:
            group_tree.update_tag()
            return group_tree
        accum_sock = combined_in
    else:
        accum_sock = _sum_sockets(scaled_outputs, "LM_Add", 60.0, 0.0)

        # Preserve ungrouped emitters (emissive meshes, ungrouped lights, ungrouped world) by
        # adding the ungrouped residual `Combined - sum(raw Combined_group_i)`. At neutral
        # settings (all gains=1, tint=white) the output is mathematically equal to `Combined`.
        if combined_in is not None and raw_inputs:
            raw_sum = _sum_sockets(raw_inputs, "LM_RawAdd", 60.0, -max(len(items), 1) * 240.0)

            res_sub = _new_rgba_mix("LM_Residual_Sub", 'SUBTRACT', (320.0, -320.0))
            sub_a = _find_rgba_socket(res_sub.inputs, "A")
            sub_b = _find_rgba_socket(res_sub.inputs, "B")
            sub_res = _find_rgba_socket(res_sub.outputs, "Result")
            if sub_a is not None and sub_b is not None and sub_res is not None:
                group_tree.links.new(combined_in, sub_a)
                group_tree.links.new(raw_sum, sub_b)

                res_mult = _new_rgba_mix(
                    BEVEL_LIGHT_MIXER_RESIDUAL_MULT_NAME,
                    'MULTIPLY',
                    (480.0, -320.0),
                )
                rm_a = _find_rgba_socket(res_mult.inputs, "A")
                rm_b = _find_rgba_socket(res_mult.inputs, "B")
                rm_res = _find_rgba_socket(res_mult.outputs, "Result")
                any_solo = any(g.solo for g in items)
                res_w = 0.0 if any_solo else 1.0
                if rm_b is not None:
                    rm_b.default_value = (res_w, res_w, res_w, 1.0)
                if rm_a is not None and rm_res is not None:
                    group_tree.links.new(sub_res, rm_a)

                    res_add = _new_rgba_mix("LM_Residual_Add", 'ADD', (620.0, 0.0))
                    ra_a = _find_rgba_socket(res_add.inputs, "A")
                    ra_b = _find_rgba_socket(res_add.inputs, "B")
                    ra_res = _find_rgba_socket(res_add.outputs, "Result")
                    if ra_a is not None and ra_b is not None and ra_res is not None:
                        group_tree.links.new(accum_sock, ra_a)
                        group_tree.links.new(rm_res, ra_b)
                        accum_sock = ra_res

    set_alpha = group_tree.nodes.new('CompositorNodeSetAlpha')
    set_alpha.name = "LM_SetAlpha"
    set_alpha.location = (740.0, 0.0)
    if "Type" in set_alpha.inputs:
        set_alpha.inputs["Type"].default_value = 'Replace Alpha'
    group_tree.links.new(accum_sock, set_alpha.inputs["Image"])
    alpha_in = in_node.outputs.get("Alpha")
    if alpha_in is not None and "Alpha" in set_alpha.inputs:
        group_tree.links.new(alpha_in, set_alpha.inputs["Alpha"])

    out_image = out_node.inputs.get("Image")
    if out_image is None and len(out_node.inputs) > 0:
        out_image = out_node.inputs[0]
    if out_image is not None:
        group_tree.links.new(set_alpha.outputs["Image"], out_image)

    group_tree.update_tag()
    return group_tree


def build_or_update_light_mixer_compositor(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
) -> bpy.types.NodeTree:
    """Build or update the full scene compositor Light Mixer pipeline."""
    sync_light_mixer_groups(scene, view_layer)
    main_tree = _ensure_compositor_tree(scene)

    rlayers = main_tree.nodes.get(BEVEL_LIGHT_MIXER_RLAYERS_NAME)
    if rlayers is None:
        for node in main_tree.nodes:
            if node.bl_idname == 'CompositorNodeRLayers':
                rlayers = node
                break
    if rlayers is None:
        rlayers = main_tree.nodes.new('CompositorNodeRLayers')
        rlayers.name = BEVEL_LIGHT_MIXER_RLAYERS_NAME
        rlayers.location = (-400.0, 0.0)
    rlayers.scene = scene
    rlayers.layer = view_layer.name

    combined_src = rlayers.outputs.get("Image")
    group_tree = _rebuild_light_mixer_node_group(scene, has_combined=(combined_src is not None))

    lm_node = main_tree.nodes.get(BEVEL_LIGHT_MIXER_NODE_NAME)
    if lm_node is None or lm_node.bl_idname != 'CompositorNodeGroup':
        lm_node = main_tree.nodes.new('CompositorNodeGroup')
        lm_node.name = BEVEL_LIGHT_MIXER_NODE_NAME
        lm_node.label = BEVEL_LIGHT_MIXER_NODE_NAME
        lm_node.location = (0.0, 0.0)
    lm_node.node_tree = group_tree

    out_node = None
    for node in main_tree.nodes:
        if node.bl_idname == 'NodeGroupOutput' and getattr(node, "is_active_output", False):
            out_node = node
            break
    if out_node is None:
        out_node = main_tree.nodes.new('NodeGroupOutput')
        out_node.name = BEVEL_LIGHT_MIXER_OUTPUT_NAME
        out_node.is_active_output = True
        out_node.location = (350.0, 0.0)

    # Clear existing links into lm_node so stale sockets never linger.
    for link in list(main_tree.links):
        if link.to_node == lm_node:
            main_tree.links.remove(link)

    for item in scene.bevel_light_mixer_groups:
        pass_name = f"Combined_{item.name}"
        src_sock = rlayers.outputs.get(pass_name)
        dst_sock = lm_node.inputs.get(pass_name)
        if src_sock is not None and dst_sock is not None:
            main_tree.links.new(src_sock, dst_sock)

    combined_dst = lm_node.inputs.get("Combined")
    if combined_src is not None and combined_dst is not None:
        main_tree.links.new(combined_src, combined_dst)

    alpha_src = rlayers.outputs.get("Alpha")
    alpha_dst = lm_node.inputs.get("Alpha")
    if alpha_src is not None and alpha_dst is not None:
        main_tree.links.new(alpha_src, alpha_dst)

    lm_out = lm_node.outputs.get("Image")
    out_img = out_node.inputs.get("Image")
    if out_img is None and len(out_node.inputs) > 0:
        out_img = out_node.inputs[0]
    if lm_out is not None and out_img is not None:
        main_tree.links.new(lm_out, out_img)

    main_tree.update_tag()
    return main_tree


def _on_light_mixer_item_update(self, context):
    """Live compositor update callback when a Light Mixer slider or toggle changes."""
    if _SUPPRESS_LIVE_UPDATE or context is None:
        return
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    if not update_light_mixer_compositor_values(scene):
        view_layer = getattr(context, "view_layer", None)
        if view_layer is not None:
            build_or_update_light_mixer_compositor(scene, view_layer)


class BEVEL_PG_light_mixer_group(PropertyGroup):
    name: StringProperty(
        name="Light Group",
        description="Name of the View Layer light group",
        default="",
    )
    gain: FloatProperty(
        name="Gain",
        description="Linear intensity multiplier for this light group",
        default=1.0,
        min=0.0,
        soft_max=4.0,
        update=_on_light_mixer_item_update,
    )
    color: FloatVectorProperty(
        name="Color",
        description="Linear RGB tint multiplier for this light group",
        subtype='COLOR',
        size=3,
        default=(1.0, 1.0, 1.0),
        min=0.0,
        soft_max=2.0,
        update=_on_light_mixer_item_update,
    )
    mute: BoolProperty(
        name="Mute",
        description="Mute this light group in Light Mixer",
        default=False,
        update=_on_light_mixer_item_update,
    )
    solo: BoolProperty(
        name="Solo",
        description="Solo this light group in Light Mixer",
        default=False,
        update=_on_light_mixer_item_update,
    )


class BEVEL_OT_light_mixer_auto_groups(Operator):
    bl_idname = "bevel.light_mixer_auto_groups"
    bl_label = "Auto Light Groups"
    bl_description = (
        "Create per-light and World light groups on the active View Layer, "
        "assign scene lights, and build the Light Mixer compositor graph"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        view_layer = context.view_layer
        view_layer.use_pass_combined = True

        existing_names = {lg.name for lg in view_layer.lightgroups}

        def ensure_lightgroup(group_name: str) -> str:
            # Blender's BKE_view_layer_add_lightgroup replaces '.' with '_' and deduplicates
            # names; sanitize before lookup and capture the actual name created by Blender.
            sanitized = group_name.replace(".", "_")
            if sanitized in existing_names:
                return sanitized
            lg = view_layer.lightgroups.add(name=sanitized)
            actual_name = lg.name if lg is not None and getattr(lg, "name", "") else sanitized
            existing_names.add(actual_name)
            return actual_name

        for obj in scene.objects:
            if obj.type != 'LIGHT':
                continue
            target_name = obj.lightgroup if obj.lightgroup else obj.name
            obj.lightgroup = ensure_lightgroup(target_name)

        if scene.world is not None:
            world_group = (
                scene.world.lightgroup if scene.world.lightgroup else BEVEL_LIGHT_MIXER_WORLD_GROUP
            )
            scene.world.lightgroup = ensure_lightgroup(world_group)

        build_or_update_light_mixer_compositor(scene, view_layer)
        self.report({'INFO'}, f"Configured {len(scene.bevel_light_mixer_groups)} Light Mixer groups")
        return {'FINISHED'}


class BEVEL_OT_light_mixer_sync_groups(Operator):
    bl_idname = "bevel.light_mixer_sync_groups"
    bl_label = "Sync Light Groups"
    bl_description = "Sync Light Mixer controls from the active View Layer's light groups"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        count = sync_light_mixer_groups(context.scene, context.view_layer)
        self.report({'INFO'}, f"Synced {count} Light Mixer groups")
        return {'FINISHED'}


class BEVEL_OT_light_mixer_update_compositor(Operator):
    bl_idname = "bevel.light_mixer_update_compositor"
    bl_label = "Update Light Mixer Compositor"
    bl_description = "Build or refresh the non-destructive Light Mixer compositor node group"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        build_or_update_light_mixer_compositor(context.scene, context.view_layer)
        return {'FINISHED'}


class BEVEL_OT_light_mixer_reset(Operator):
    bl_idname = "bevel.light_mixer_reset"
    bl_label = "Reset Light Mixer"
    bl_description = "Reset all Light Mixer gains, tints, mute, and solo states to neutral"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _SUPPRESS_LIVE_UPDATE
        scene = context.scene
        prev_suppress = _SUPPRESS_LIVE_UPDATE
        _SUPPRESS_LIVE_UPDATE = True
        try:
            for item in scene.bevel_light_mixer_groups:
                item.gain = 1.0
                item.color = (1.0, 1.0, 1.0)
                item.mute = False
                item.solo = False
        finally:
            _SUPPRESS_LIVE_UPDATE = prev_suppress
        if not update_light_mixer_compositor_values(scene):
            build_or_update_light_mixer_compositor(scene, context.view_layer)
        return {'FINISHED'}


def _apply_world_tint(world: bpy.types.World, gain: float, tint: tuple[float, float, float], is_muted: bool) -> bool:
    """Apply Light Mixer gain/tint/mute back to a Blender World datablock."""
    if world is None:
        return False
    node_tree = world.node_tree if getattr(world, "use_nodes", True) else None
    if node_tree is not None:
        bg_node = None
        for node in node_tree.nodes:
            if node.bl_idname == 'ShaderNodeBackground':
                bg_node = node
                break
        if bg_node is not None:
            strength_sock = bg_node.inputs.get("Strength")
            color_sock = bg_node.inputs.get("Color")
            if is_muted:
                if strength_sock is not None:
                    strength_sock.default_value = 0.0
                world.update_tag()
                return True
            if strength_sock is not None:
                strength_sock.default_value = float(strength_sock.default_value) * gain
            if color_sock is not None:
                if not color_sock.is_linked:
                    c = color_sock.default_value
                    color_sock.default_value = (
                        float(c[0]) * tint[0],
                        float(c[1]) * tint[1],
                        float(c[2]) * tint[2],
                        float(c[3]),
                    )
                elif tint != (1.0, 1.0, 1.0):
                    # Insert or update a multiply node before Background.Color when linked (e.g. HDRI).
                    orig_link = color_sock.links[0]
                    from_sock = orig_link.from_socket
                    tint_node = node_tree.nodes.get("Bevel Light Mixer World Tint")
                    if tint_node is None or tint_node.bl_idname != 'ShaderNodeMix':
                        tint_node = node_tree.nodes.new('ShaderNodeMix')
                        tint_node.name = "Bevel Light Mixer World Tint"
                        tint_node.data_type = 'RGBA'
                        tint_node.blend_type = 'MULTIPLY'
                        tint_node.clamp_factor = False
                        tint_node.clamp_result = False
                        tint_node.inputs["Factor"].default_value = 1.0
                        sock_a = _find_rgba_socket(tint_node.inputs, "A")
                        sock_b = _find_rgba_socket(tint_node.inputs, "B")
                        sock_res = _find_rgba_socket(tint_node.outputs, "Result")
                        if sock_b is not None:
                            sock_b.default_value = (tint[0], tint[1], tint[2], 1.0)
                        node_tree.links.remove(orig_link)
                        if sock_a is not None:
                            node_tree.links.new(from_sock, sock_a)
                        if sock_res is not None:
                            node_tree.links.new(sock_res, color_sock)
                    else:
                        sock_b = _find_rgba_socket(tint_node.inputs, "B")
                        if sock_b is not None:
                            prev = sock_b.default_value
                            sock_b.default_value = (
                                float(prev[0]) * tint[0],
                                float(prev[1]) * tint[1],
                                float(prev[2]) * tint[2],
                                1.0,
                            )
            world.update_tag()
            return True

    if is_muted:
        world.color = (0.0, 0.0, 0.0)
    else:
        world.color = (
            float(world.color[0]) * gain * tint[0],
            float(world.color[1]) * gain * tint[1],
            float(world.color[2]) * gain * tint[2],
        )
    world.update_tag()
    return True


class BEVEL_OT_light_mixer_apply_to_scene(Operator):
    bl_idname = "bevel.light_mixer_apply_to_scene"
    bl_label = "Apply to Scene"
    bl_description = (
        "Write Light Mixer gains, tints, and mute/solo states back to matching scene lights and World, "
        "then reset Light Mixer controls to neutral"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _SUPPRESS_LIVE_UPDATE
        scene = context.scene
        groups = list(scene.bevel_light_mixer_groups)
        if not groups:
            self.report({'WARNING'}, "No Light Mixer groups to apply")
            return {'CANCELLED'}

        any_solo = any(g.solo for g in groups)
        visited_light_ptrs: set[int] = set()
        updated_objects = 0

        for item in groups:
            is_muted = bool(item.mute) or (any_solo and not bool(item.solo))
            gain = max(float(item.gain), 0.0)
            tint = (
                max(float(item.color[0]), 0.0),
                max(float(item.color[1]), 0.0),
                max(float(item.color[2]), 0.0),
            )

            for obj in scene.objects:
                if obj.type != 'LIGHT' or obj.lightgroup != item.name:
                    continue
                if is_muted:
                    if not obj.hide_render:
                        obj.hide_render = True
                        updated_objects += 1
                    continue
                if obj.hide_render:
                    continue
                light_data = obj.data
                if light_data is not None and (gain != 1.0 or tint != (1.0, 1.0, 1.0)):
                    ptr = light_data.as_pointer()
                    if ptr not in visited_light_ptrs:
                        visited_light_ptrs.add(ptr)
                        light_data.energy = float(light_data.energy) * gain
                        light_data.color = (
                            float(light_data.color[0]) * tint[0],
                            float(light_data.color[1]) * tint[1],
                            float(light_data.color[2]) * tint[2],
                        )
                        light_data.update_tag()
                    updated_objects += 1

            if scene.world is not None and scene.world.lightgroup == item.name:
                if is_muted or gain != 1.0 or tint != (1.0, 1.0, 1.0):
                    if _apply_world_tint(scene.world, gain, tint, is_muted):
                        updated_objects += 1

        prev_suppress = _SUPPRESS_LIVE_UPDATE
        _SUPPRESS_LIVE_UPDATE = True
        try:
            for item in scene.bevel_light_mixer_groups:
                item.gain = 1.0
                item.color = (1.0, 1.0, 1.0)
                item.mute = False
                item.solo = False
        finally:
            _SUPPRESS_LIVE_UPDATE = prev_suppress

        update_light_mixer_compositor_values(scene)
        self.report({'INFO'}, f"Applied Light Mixer changes to {updated_objects} scene light(s)")
        return {'FINISHED'}


class IMAGE_PT_bevel_light_mixer(Panel):
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Bevel"
    bl_label = "Light Mixer"

    @classmethod
    def poll(cls, context):
        scene = getattr(context, "scene", None)
        return scene is not None and scene.render.engine == 'CYCLES'

    def draw(self, context):
        from . import bevel_engine

        layout = self.layout
        scene = context.scene
        cscene = scene.cycles

        row = layout.row(align=True)
        row.operator("bevel.light_mixer_auto_groups", icon='LIGHT')
        row.operator("bevel.light_mixer_sync_groups", text="", icon='FILE_REFRESH')

        if hasattr(cscene, "bevel_light_mixer_denoise"):
            denoise_row = layout.row()
            denoise_row.enabled = bevel_engine.is_bevel_mode(scene)
            denoise_row.prop(cscene, "bevel_light_mixer_denoise")

        groups = scene.bevel_light_mixer_groups
        if not groups:
            layout.label(text="Click 'Auto Light Groups' to set up Light Mixer.", icon='INFO')
            return

        col = layout.column(align=True)
        for item in groups:
            box = col.box()
            header = box.row(align=True)
            header.label(text=item.name, icon='OUTLINER_OB_LIGHT')
            header.prop(item, "mute", text="M", toggle=True)
            header.prop(item, "solo", text="S", toggle=True)

            controls = box.row(align=True)
            controls.prop(item, "gain", text="Gain")
            controls.prop(item, "color", text="")

        layout.separator()
        actions = layout.row(align=True)
        actions.operator("bevel.light_mixer_update_compositor", text="Compositor", icon='NODE_COMPOSITING')
        actions.operator("bevel.light_mixer_reset", text="Reset", icon='LOOP_BACK')
        layout.operator("bevel.light_mixer_apply_to_scene", icon='CHECKMARK')


_CLASSES = (
    BEVEL_PG_light_mixer_group,
    BEVEL_OT_light_mixer_auto_groups,
    BEVEL_OT_light_mixer_sync_groups,
    BEVEL_OT_light_mixer_update_compositor,
    BEVEL_OT_light_mixer_reset,
    BEVEL_OT_light_mixer_apply_to_scene,
    IMAGE_PT_bevel_light_mixer,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bevel_light_mixer_groups = CollectionProperty(
        type=BEVEL_PG_light_mixer_group,
        name="Bevel Light Mixer Groups",
        description="Per-light-group interactive Light Mixer controls",
    )
    bpy.types.Scene.bevel_light_mixer_active_index = IntProperty(
        name="Active Light Mixer Group",
        default=0,
    )


def unregister():
    if hasattr(bpy.types.Scene, "bevel_light_mixer_active_index"):
        del bpy.types.Scene.bevel_light_mixer_active_index
    if hasattr(bpy.types.Scene, "bevel_light_mixer_groups"):
        del bpy.types.Scene.bevel_light_mixer_groups
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
