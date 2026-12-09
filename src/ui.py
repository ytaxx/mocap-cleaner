# the sidebar panel. shows up in the 3d view and in the graph editor too.
# the graph editor one is handy cause you can see the before and after curves right there
#                                                              - ytax

import bpy
from bpy.types import Panel, UIList

from . import anim


class MOCAPCLEANER_UL_skip_bones(UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active, _propname):
        layout.label(text=item.name, icon="BONE_DATA")


def _draw(layout, context):
    props = context.scene.mocap_cleaner
    ob = context.active_object

    # what's selected and how heavy it is right now
    box = layout.box()
    if ob and ob.animation_data and ob.animation_data.action:
        curves, keys = anim.count_keys(ob)
        box.label(text=ob.animation_data.action.name, icon="ACTION")
        box.label(text=f"{curves} curves, {keys:,} keys")
    else:
        box.label(text="Pick something with an action", icon="INFO")

    # eight of them don't fit side by side in the sidebar, so it's a dropdown.
    # hover an entry for what it does
    layout.prop(props, "preset", text="Preset")

    col = layout.column(align=True)
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(props, "tol_location")
    col.prop(props, "max_angle")
    col.prop(props, "tol_rotation")
    col.prop(props, "tol_scale")

    col = layout.column(align=True)
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(props, "use_key_budget")
    sub = col.column()
    sub.active = props.use_key_budget
    sub.prop(props, "target_keys")

    row = layout.row(align=True)
    row.scale_y = 1.5
    row.operator("mocap_cleaner.clean", icon="BRUSH_DATA").analyze = False
    row.operator("mocap_cleaner.clean", text="", icon="VIEWZOOM").analyze = True

    head, body = layout.panel("mocap_cleaner_cleanup", default_closed=True)
    head.label(text="Cleanup")
    if body:
        body.use_property_split = True
        body.use_property_decorate = False
        col = body.column(heading="Spikes")
        col.prop(props, "despike", text="Remove")
        sub = col.column()
        sub.active = props.despike
        sub.prop(props, "spike_strength", text="Threshold")

        col = body.column(heading="Jitter")
        col.prop(props, "smooth", text="Smooth")
        sub = col.column()
        sub.active = props.smooth
        sub.prop(props, "smooth_auto")
        sub.prop(props, "smooth_cutoff", text="Min Cutoff (Hz)" if props.smooth_auto
                 else "Cutoff (Hz)")

        col = body.column(heading="Keep")
        col.prop(props, "keep_extremes")
        col.prop(props, "fix_flips")

    head, body = layout.panel("mocap_cleaner_contacts", default_closed=True)
    head.label(text="Pose & Contacts")
    if body:
        body.use_property_split = True
        body.use_property_decorate = False
        body.prop(props, "check_pose")
        col = body.column()
        col.active = props.check_pose
        col.prop(props, "protect_contacts")
        sub = col.column()
        sub.active = props.protect_contacts
        sub.prop(props, "lock_contacts")
        sub.prop(props, "contact_tightness")

    head, body = layout.panel("mocap_cleaner_bones", default_closed=True)
    head.label(text="Bones")
    if body:
        body.prop(props, "only_selected")
        body.prop(props, "object_channels")
        body.label(text="Leave these alone:")
        row = body.row()
        row.template_list("MOCAPCLEANER_UL_skip_bones", "", props, "skip_bones",
                          props, "skip_index", rows=3)
        side = row.column(align=True)
        side.operator("mocap_cleaner.skip_add", text="", icon="ADD")
        side.operator("mocap_cleaner.skip_remove", text="", icon="REMOVE")
        side.separator()
        side.operator("mocap_cleaner.skip_clear", text="", icon="X")

    head, body = layout.panel("mocap_cleaner_output", default_closed=True)
    head.label(text="Output")
    if body:
        body.use_property_split = True
        body.use_property_decorate = False
        body.prop(props, "make_copy")
        body.prop(props, "key_layout")
        if props.key_layout == "POSE" and not (ob and ob.type == "ARMATURE" and props.check_pose):
            why = "Check Pose is off" if props.check_pose is False else "not a rig"
            note = body.box()
            note.label(text=f"Per Pose: {why}, so Per Curve keys", icon="INFO")
        if props.key_layout == "TIMELINE":
            body.prop(props, "bone_rows")
        body.prop(props, "handle_mode")
        if props.key_layout == "POSE" and props.handle_mode == "AUTO":
            note = body.box()
            note.label(text="Per Pose: no Blender Auto, so Fitted handles", icon="INFO")
        body.prop(props, "remove_static")
        body.prop(props, "deep_prune")
        body.prop(props, "tol_other")


class _Base:
    bl_region_type = "UI"
    bl_category = "Mocap Cleaner"
    bl_label = "Mocap Cleaner"

    def draw(self, context):
        _draw(self.layout, context)


class VIEW3D_PT_mocap_cleaner(_Base, Panel):
    bl_space_type = "VIEW_3D"


class GRAPH_PT_mocap_cleaner(_Base, Panel):
    bl_space_type = "GRAPH_EDITOR"


classes = (
    MOCAPCLEANER_UL_skip_bones,
    VIEW3D_PT_mocap_cleaner,
    GRAPH_PT_mocap_cleaner,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
