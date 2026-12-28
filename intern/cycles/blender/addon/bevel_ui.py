# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

"""Bevel 90/10 UI panels and system-info operator for Cycles."""

from __future__ import annotations

import bpy
from bpy.types import Operator, Panel

from . import bevel_engine
from . import bevel_temporal


_OVERRIDE_BIASED_PROPS: tuple[str, ...] = (
    "bevel_lt03_glass_shadows",
    "bevel_smart_clamp",
    "bevel_turbo_transport",
    "bevel_fast_volume_indirect",
    "bevel_adaptive_budget",
    "bevel_bounded_vndf",
)

_OVERRIDE_WORKFLOW_PROPS: tuple[str, ...] = (
    "bevel_disp_shot_freeze",
    "bevel_disp_vram_budget_mb",
    "bevel_light_mixer_denoise",
    "bevel_pipe_auto_evict",
    "bevel_multi_work_steal",
)

# Shared findings handoff between modal Scene Check and its popup dialog.
_LAST_SCENE_CHECK_FINDINGS: list[dict[str, str]] = []


class BEVEL_OT_copy_system_info(Operator):
    """Copy Bevel version, OS, and Cycles device summary to the clipboard."""

    bl_idname = "bevel.copy_system_info"
    bl_label = "Copy System Info"
    bl_description = (
        "Copy Bevel version, OS, and Cycles device information to the clipboard "
        "for bug reports"
    )

    def execute(self, context):
        info_text = bevel_engine.build_system_info_text(context)
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is not None:
            wm.clipboard = info_text
        self.report({'INFO'}, "Bevel system info copied to clipboard")
        return {'FINISHED'}


# BEVEL: UX-PRESETS begin
class CYCLES_OT_bevel_apply_preset(Operator):
    """Apply an artist-friendly Bevel speed preset (leaves Smart Upscale standalone)."""

    bl_idname = "cycles.bevel_apply_preset"
    bl_label = "Apply Bevel Preset"
    bl_description = (
        "Switch between Bevel Default (look-neutral) and Bevel Biased (faster with slight "
        "artistic bias). Smart Upscale, Viewport Lookdev Override, and Temporal Denoising stay "
        "independent"
    )
    bl_options = {'REGISTER', 'UNDO'}

    preset: bpy.props.EnumProperty(
        name="Preset",
        items=(
            (
                'DEFAULT',
                "Bevel Default",
                "Look-neutral Cycles acceleration matching Stock Cycles",
            ),
            (
                'BIASED',
                "Bevel Biased",
                "Enable biased speedups (Energy-True Glass Shadows, Smart Clamp, Turbo Transport, "
                "Fast Volume Indirect, Adaptive Budget, Bounded VNDF) for maximum speed",
            ),
        ),
        default='DEFAULT',
    )

    def execute(self, context):
        scene = getattr(context, "scene", None) if context is not None else None
        if scene is None or getattr(scene, "cycles", None) is None:
            return {'CANCELLED'}
        bevel_engine.apply_bevel_preset(scene, self.preset)
        label = "Bevel Default (look-neutral)" if self.preset == 'DEFAULT' else "Bevel Biased (max speed)"
        self.report({'INFO'}, f"Applied {label} preset")
        return {'FINISHED'}
# BEVEL: UX-PRESETS end


# BEVEL: Phase 5.2 begin
def _draw_scene_check_findings(layout, findings: list[dict[str, str]]) -> None:
    scene_items = [item for item in findings if item.get("id") != "nvrtc_status"]
    nvrtc_items = [item for item in findings if item.get("id") == "nvrtc_status"]

    if not scene_items:
        ok_box = layout.box()
        ok_box.label(text="No scene bottlenecks detected.", icon='CHECKMARK')

    severity_icons = {
        "WARNING": 'ERROR',
        "INFO": 'INFO',
        "OK": 'CHECKMARK',
    }
    for item in scene_items + nvrtc_items:
        box = layout.box()
        col = box.column(align=True)
        icon = severity_icons.get(item.get("severity", "INFO"), 'INFO')
        col.label(text=item.get("title", ""), icon=icon)
        detail = item.get("detail", "")
        if detail:
            sub = col.column(align=True)
            sub.scale_y = 0.85
            words = detail.split()
            line = ""
            for word in words:
                candidate = f"{line} {word}".strip()
                if len(candidate) > 74 and line:
                    sub.label(text=line)
                    line = word
                else:
                    line = candidate
            if line:
                sub.label(text=line)


class CYCLES_OT_bevel_scene_check_report(Operator):
    """Display results of the most recent Bevel Scene Check (read-only)."""

    bl_idname = "cycles.bevel_scene_check_report"
    bl_label = "Bevel Scene Check"
    bl_options = {'INTERNAL'}

    def invoke(self, context, _event):
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is not None:
            return wm.invoke_props_dialog(self, width=500)
        return self.execute(context)

    def draw(self, _context):
        _draw_scene_check_findings(self.layout, _LAST_SCENE_CHECK_FINDINGS)

    def execute(self, _context):
        findings = _LAST_SCENE_CHECK_FINDINGS
        warnings = [f for f in findings if f.get("severity") == "WARNING"]
        infos = [f for f in findings if f.get("severity") == "INFO"]
        self.report(
            {'INFO'},
            f"Bevel Scene Check: {len(warnings)} warning(s), {len(infos)} note(s)",
        )
        return {'FINISHED'}


class CYCLES_OT_bevel_scene_check(Operator):
    """Inspect the active scene for common Cycles render bottlenecks (read-only)."""

    bl_idname = "cycles.bevel_scene_check"
    bl_label = "Scene Check"
    bl_description = (
        "Check textures, light-path bounces, Persistent Data, and NVRTC availability "
        "(read-only; makes no changes to your scene)"
    )

    _findings: list[dict[str, str]] = []
    _timer = None
    _images: list = []
    _image_idx: int = 0
    _image_dims: list[tuple[str, int, int]] = []
    _BATCH_SIZE: int = 8

    def _cleanup_modal(self, context) -> None:
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is not None:
            if self._timer is not None:
                wm.event_timer_remove(self._timer)
                self._timer = None
            try:
                wm.progress_end()
            except Exception:
                pass
        workspace = getattr(context, "workspace", None) if context is not None else None
        if workspace is not None:
            workspace.status_text_set(None)

    def invoke(self, context, _event):
        scene = getattr(context, "scene", None) if context is not None else None
        wm = getattr(context, "window_manager", None) if context is not None else None
        window = getattr(context, "window", None) if context is not None else None
        if wm is None or window is None:
            return self.execute(context)

        self._images = bevel_engine._iter_scene_image_candidates(scene)
        self._image_idx = 0
        self._image_dims = []
        total = max(len(self._images), 1)
        wm.progress_begin(0, total)
        wm.progress_update(0)
        workspace = getattr(context, "workspace", None)
        if workspace is not None:
            workspace.status_text_set(
                f"Bevel Scene Check: inspecting textures (0/{len(self._images)})... [Esc to cancel]"
            )
        self._timer = wm.event_timer_add(0.01, window=window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self._cleanup_modal(context)
            self.report({'INFO'}, "Bevel Scene Check cancelled")
            return {'CANCELLED'}

        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        wm = getattr(context, "window_manager", None)
        workspace = getattr(context, "workspace", None)
        total = len(self._images)
        end_idx = min(self._image_idx + self._BATCH_SIZE, total)
        while self._image_idx < end_idx:
            img = self._images[self._image_idx]
            dims = bevel_engine._probe_image_dimensions(img)
            if dims is not None:
                self._image_dims.append((getattr(img, "name", "Image"), dims[0], dims[1]))
            self._image_idx += 1

        if wm is not None:
            wm.progress_update(self._image_idx)
        if workspace is not None:
            workspace.status_text_set(
                f"Bevel Scene Check: inspecting textures ({self._image_idx}/{total})... "
                "[Esc to cancel]"
            )

        if self._image_idx < total:
            return {'RUNNING_MODAL'}

        scene = getattr(context, "scene", None)
        findings = bevel_engine.analyze_scene_check(
            scene,
            precomputed_image_dims=self._image_dims,
        )
        self._findings = findings
        _LAST_SCENE_CHECK_FINDINGS[:] = findings
        self._cleanup_modal(context)
        bpy.ops.cycles.bevel_scene_check_report('INVOKE_DEFAULT')
        return {'FINISHED'}

    def draw(self, _context):
        _draw_scene_check_findings(self.layout, self._findings or [])

    def execute(self, context):
        scene = getattr(context, "scene", None) if context is not None else None
        findings = self._findings if self._findings else bevel_engine.analyze_scene_check(scene)
        _LAST_SCENE_CHECK_FINDINGS[:] = findings
        warnings = [f for f in findings if f.get("severity") == "WARNING"]
        infos = [f for f in findings if f.get("severity") == "INFO"]
        summary = (
            f"Bevel Scene Check: {len(warnings)} warning(s), {len(infos)} note(s)"
        )
        self.report({'INFO'}, summary)
        self._findings = []
        return {'FINISHED'}
# BEVEL: Phase 5.2 end


# BEVEL: BV-B3-7 begin
def draw_temporal(layout, cscene):
    """Temporal denoising rows: the switch, then its mode, radius, cache folder, the render button
    and the last run's status."""
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(cscene, "bevel_temporal")
    if not cscene.bevel_temporal:
        return
    sub = col.column(align=True)
    sub.prop(cscene, "bevel_temporal_mode", text="Mode")
    sub.prop(cscene, "bevel_temporal_radius", text="Radius")
    sub.prop(cscene, "bevel_temporal_cache_dir", text="Cache")
    # BEVEL: BV-B5-7
    sub.prop(cscene, "bevel_temporal_overlap")
    col.operator("bevel.render_temporal_animation", icon='RENDER_ANIMATION')
    if bevel_temporal.last_status:
        col.label(text=bevel_temporal.last_status, icon='INFO')
# BEVEL: BV-B3-7 end


class CYCLES_RENDER_PT_bevel(Panel):
    """Top-level Bevel Hero Panel in Render Properties."""

    bl_label = "Bevel"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_order = 0
    COMPAT_ENGINES = {'CYCLES'}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        cscene = scene.cycles
        bevel_active = bevel_engine.is_bevel_mode(scene)

        # BEVEL: Subtle GitHub Releases update banner (zero telemetry; respects online_access).
        try:
            import bevel_update_check

            bevel_update_check.start_background_check()
            update_info = bevel_update_check.get_available_update()
        except Exception:
            update_info = None

        if update_info is not None:
            upd_box = layout.box()
            upd_row = upd_box.row(align=True)
            upd_row.label(
                text=f"Bevel {update_info['version']} is available",
                icon='INFO',
            )
            upd_op = upd_row.operator("wm.url_open", text="Download Now", icon='URL')
            upd_op.url = update_info["url"]

        row = layout.row(align=True)
        row.prop(cscene, "bevel_mode", expand=True)

        # BEVEL: UX-PRESETS begin
        active_preset = bevel_engine.detect_bevel_preset(scene) if bevel_active else "STOCK"
        if bevel_active:
            preset_row = layout.row(align=True)
            op_default = preset_row.operator(
                "cycles.bevel_apply_preset",
                text="Bevel Default",
                depress=(active_preset == "DEFAULT"),
            )
            op_default.preset = 'DEFAULT'
            op_biased = preset_row.operator(
                "cycles.bevel_apply_preset",
                text="Bevel Biased",
                depress=(active_preset == "BIASED"),
            )
            op_biased.preset = 'BIASED'
        # BEVEL: UX-PRESETS end

        status_row = layout.row()
        status_row.active = bevel_active
        if bevel_active:
            if active_preset == "BIASED":
                status_row.label(
                    text="Biased speed preset active (faster, slight look bias)",
                    icon='PLAY',
                )
            elif active_preset == "CUSTOM":
                status_row.label(
                    text="Custom Bevel overrides active",
                    icon='PREFERENCES',
                )
            else:
                status_row.label(
                    text="Look-neutral Cycles acceleration active",
                    icon='CHECKMARK',
                )
        else:
            status_row.label(
                text="Stock Cycles 5.3 fallback (all Bevel hooks disabled)",
                icon='INFO',
            )

        # Render optional turbo toggles only as they are registered in later phases.
        turbo_switches = [
            sw for sw in bevel_engine.switches_for_category("turbo")
            if bevel_engine._normalize_owner_key(sw.owner) == "scene" and hasattr(cscene, sw.prop)
        ]
        if bevel_active and turbo_switches:
            col = layout.column(align=True)
            col.use_property_split = True
            col.use_property_decorate = False
            for sw in turbo_switches:
                col.prop(cscene, sw.prop)
                # BEVEL: BV-SMART-UPSCALE begin
                if (
                    sw.prop == "bevel_smart_upscale"
                    and cscene.bevel_smart_upscale != 'OFF'
                    and hasattr(cscene, "bevel_optix_upscale2x_sharpen")
                ):
                    sub = col.column(align=True)
                    sub.prop(cscene, "bevel_optix_upscale2x_sharpen")
                # BEVEL: BV-SMART-UPSCALE end

        # BEVEL: BV-LOOKDEV-CLAY begin
        if bevel_active and hasattr(cscene, "bevel_lookdev_override"):
            lookdev_col = layout.column(align=True)
            lookdev_col.use_property_split = True
            lookdev_col.use_property_decorate = False
            lookdev_col.prop(cscene, "bevel_lookdev_override")
            if cscene.bevel_lookdev_override != 'OFF':
                lookdev_col.label(
                    text="Viewport only (F12 renders normal materials)",
                    icon='INFO',
                )
        # BEVEL: BV-LOOKDEV-CLAY end

        # BEVEL: BV-B3-7 begin
        if bevel_active and hasattr(cscene, "bevel_temporal"):
            draw_temporal(layout, cscene)
        # BEVEL: BV-B3-7 end

        row = layout.row(align=True)
        row.operator("cycles.bevel_scene_check", icon='CHECKMARK')
        row.operator("bevel.copy_system_info", icon='COPYDOWN')


class CYCLES_RENDER_PT_bevel_overrides(Panel):
    """Collapsed per-feature override drawer under the Bevel Hero Panel."""

    bl_label = "Bevel Overrides (Advanced)"
    bl_parent_id = "CYCLES_RENDER_PT_bevel"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_options = {'DEFAULT_CLOSED'}
    COMPAT_ENGINES = {'CYCLES'}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def _draw_override_section(self, layout, heading, switches, cscene, bevel_active):
        if not switches:
            return
        box = layout.box()
        header = box.row()
        header.use_property_split = False
        header.label(text=heading)
        col = box.column(align=True)
        col.use_property_split = True
        col.use_property_decorate = False
        for sw in switches:
            col.prop(cscene, sw.prop)
            # BEVEL: BV-B10-6: live Fast Cut-Out Shadows status under the toggle (Bevel mode only).
            if sw.prop == "bevel_omm" and bevel_active and cscene.bevel_omm:
                label = bevel_engine.last_cutout_label()
                if label:
                    if label == "Off: not enough memory":
                        display_label = "Fast Cut-Out Shadows: Off (VRAM reserve tight)"
                    else:
                        display_label = f"Fast Cut-Out Shadows: {label}"
                    col.label(text=display_label, icon='INFO')

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        cscene = scene.cycles
        bevel_active = bevel_engine.is_bevel_mode(scene)

        override_switches = [
            sw for sw in bevel_engine.switches_for_panel("overrides")
            if bevel_engine._normalize_owner_key(sw.owner) == "scene" and hasattr(cscene, sw.prop)
        ]

        root = layout.column()
        root.enabled = bevel_active
        if override_switches:
            active_preset = bevel_engine.detect_bevel_preset(scene) if bevel_active else "DEFAULT"
            preset_bar = root.row(align=True)
            op_def = preset_bar.operator(
                "cycles.bevel_apply_preset",
                text="Bevel Default",
                depress=(active_preset == "DEFAULT"),
            )
            op_def.preset = 'DEFAULT'
            op_bia = preset_bar.operator(
                "cycles.bevel_apply_preset",
                text="Bevel Biased",
                depress=(active_preset == "BIASED"),
            )
            op_bia.preset = 'BIASED'

            by_prop = {sw.prop: sw for sw in override_switches}
            biased_switches = [
                by_prop[prop] for prop in _OVERRIDE_BIASED_PROPS if prop in by_prop
            ]
            workflow_switches = [
                by_prop[prop] for prop in _OVERRIDE_WORKFLOW_PROPS if prop in by_prop
            ]
            grouped_props = frozenset(_OVERRIDE_BIASED_PROPS) | frozenset(_OVERRIDE_WORKFLOW_PROPS)
            internal_switches = [
                sw for sw in override_switches
                if sw.prop not in grouped_props
            ]

            self._draw_override_section(
                root, "Biased Speedups (Bevel Biased Preset)", biased_switches, cscene, bevel_active,
            )
            self._draw_override_section(
                root, "Workflow & Memory Controls", workflow_switches, cscene, bevel_active,
            )
            self._draw_override_section(
                root,
                "Engine Internals (Look-Neutral, On by Default)",
                internal_switches,
                cscene,
                bevel_active,
            )
        else:
            root.label(text="No per-feature overrides registered yet.", icon='INFO')


classes = (
    BEVEL_OT_copy_system_info,
    CYCLES_OT_bevel_apply_preset,
    CYCLES_OT_bevel_scene_check_report,
    CYCLES_OT_bevel_scene_check,
    CYCLES_RENDER_PT_bevel,
    CYCLES_RENDER_PT_bevel_overrides,
)


def register():
    from bpy.utils import register_class

    for cls in classes:
        register_class(cls)


def unregister():
    from bpy.utils import unregister_class

    for cls in reversed(classes):
        unregister_class(cls)
