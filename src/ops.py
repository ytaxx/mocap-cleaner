# the buttons. the clean one does the work, the skip ones manage the bones to leave alone
#                                                              - ytax

import bpy
from bpy.props import BoolProperty
from bpy.types import Operator

from . import anim


def _targets(context):
    # every selected object that has an action. if none of them do, we
    # fall back to the active object
    found = [ob for ob in context.selected_objects
             if ob.animation_data and ob.animation_data.action]
    if not found:
        ob = context.active_object
        if ob and ob.animation_data and ob.animation_data.action:
            found = [ob]
    return found


class MOCAPCLEANER_OT_clean(Operator):
    bl_idname = "mocap_cleaner.clean"
    bl_label = "Clean Mocap"
    bl_description = ("Remove spikes, smooth jitter and cut the keys down to as few as "
                      "possible while staying inside your tolerances")
    bl_options = {"REGISTER", "UNDO"}

    analyze: BoolProperty(
        name="Just Analyze",
        description="Work out what would happen without touching anything",
        default=False,
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        return bool(_targets(context))

    def execute(self, context):
        settings = anim.Settings.from_props(context.scene.mocap_cleaner, context.scene)
        stats = anim.Stats()
        objects = _targets(context)

        wm = context.window_manager
        wm.progress_begin(0, 100 * len(objects))
        try:
            for n, ob in enumerate(objects):
                def tick(done, total, base=n * 100):
                    wm.progress_update(base + int(100 * done / max(1, total)))
                anim.clean_object(ob, settings, stats,
                                  write=not self.analyze, progress=tick)
        finally:
            wm.progress_end()

        for problem in stats.problems:
            self.report({"WARNING"}, problem)
        if not stats.objects:
            return {"CANCELLED"}

        msg = stats.summary(analyze=self.analyze)
        if not self.analyze and settings.make_copy:
            msg += f" | now on {', '.join(stats.actions)}"
        self.report({"INFO"}, msg)
        print("[mocap cleaner]", msg)
        return {"FINISHED"}


class MOCAPCLEANER_OT_skip_add(Operator):
    bl_idname = "mocap_cleaner.skip_add"
    bl_label = "Skip Selected Bones"
    bl_description = "Leave the selected pose bones alone when cleaning"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "ARMATURE" and ob.pose is not None

    def execute(self, context):
        props = context.scene.mocap_cleaner
        have = {b.name for b in props.skip_bones}
        added = 0
        for pb in context.active_object.pose.bones:
            if pb.select and pb.name not in have:
                props.skip_bones.add().name = pb.name
                added += 1
        if not added:
            self.report({"WARNING"}, "Select some bones in pose mode first")
            return {"CANCELLED"}
        return {"FINISHED"}


class MOCAPCLEANER_OT_skip_remove(Operator):
    bl_idname = "mocap_cleaner.skip_remove"
    bl_label = "Remove"
    bl_description = "Take this bone off the skip list"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.mocap_cleaner.skip_bones) > 0

    def execute(self, context):
        props = context.scene.mocap_cleaner
        if 0 <= props.skip_index < len(props.skip_bones):
            props.skip_bones.remove(props.skip_index)
            props.skip_index = min(props.skip_index, len(props.skip_bones) - 1)
        return {"FINISHED"}


class MOCAPCLEANER_OT_skip_clear(Operator):
    bl_idname = "mocap_cleaner.skip_clear"
    bl_label = "Clear"
    bl_description = "Empty the skip list"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.mocap_cleaner.skip_bones) > 0

    def execute(self, context):
        context.scene.mocap_cleaner.skip_bones.clear()
        return {"FINISHED"}


classes = (
    MOCAPCLEANER_OT_clean,
    MOCAPCLEANER_OT_skip_add,
    MOCAPCLEANER_OT_skip_remove,
    MOCAPCLEANER_OT_skip_clear,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
