# all the settings. they live on the scene as scene.mocap_cleaner
#                                                              - ytax

import math

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup


# what each preset sets. touch any of these by hand and it flips to Custom.
# they're just starting points, not the law. if stuff looks soft in engine,
# drop the numbers a bit.
#
# a preset sets everything that decides how the result looks: drift, cleanup,
# contacts and how the keys are laid out. what it leaves alone is what's
# about the job, not the look: key budget, working on a copy, which bones.
_PRECISE = dict(tol_location=0.0005, tol_rotation=math.radians(0.1),
                max_angle=math.radians(0.5), tol_scale=0.001, tol_other=0.0005,
                spike_strength=6.0, smooth=False, smooth_cutoff=12.0)
_GAME = dict(tol_location=0.002, tol_rotation=math.radians(0.35),
             max_angle=math.radians(1.5), tol_scale=0.004, tol_other=0.001,
             spike_strength=5.0, smooth=True, smooth_cutoff=6.0)
_AGGRESSIVE = dict(tol_location=0.005, tol_rotation=math.radians(1.0),
                   max_angle=math.radians(3.0), tol_scale=0.01, tol_other=0.003,
                   spike_strength=4.0, smooth=True, smooth_cutoff=4.0)
# the rest of a preset, unless it says otherwise
# contact drift 0.5: tested 0.25 to 1 on the timeline. foot slide stayed the
# same the whole way (the lock does that job, not this), while 0.25 cost 15%
# more frames and 10% more keys than 0.5
_COMMON = dict(keep_extremes=True, fix_flips=True, despike=True, smooth_auto=True,
               check_pose=True, protect_contacts=True, lock_contacts=True,
               contact_tightness=0.5, remove_static=True,
               key_layout="CURVE", bone_rows=True, handle_mode="FITTED", deep_prune=True)

PRESETS = {
    "PRECISE": {**_COMMON, **_PRECISE},
    "PRECISE_TIMELINE": {**_COMMON, **_PRECISE, "key_layout": "TIMELINE"},
    "GAME": {**_COMMON, **_GAME},
    "GAME_TIMELINE": {**_COMMON, **_GAME, "key_layout": "TIMELINE"},
    "GAME_EDIT": {**_COMMON, **_GAME, "key_layout": "POSE"},
    "AGGRESSIVE": {**_COMMON, **_AGGRESSIVE},
    "PERFORMANCE": {**_COMMON, **_GAME, "deep_prune": False},
}

_applying = False  # see _apply_preset


def _apply_preset(self, _context):
    global _applying
    values = PRESETS.get(self.preset)
    if not values:
        return
    # the flag stops the preset writing its own numbers and flipping us to Custom
    _applying = True
    try:
        for name, value in values.items():
            setattr(self, name, value)
    finally:
        _applying = False


def _went_custom(self, _context):
    if not _applying and self.preset != "CUSTOM":
        self.preset = "CUSTOM"


class MOCAPCLEANER_PG_skip_bone(PropertyGroup):
    name: StringProperty(name="Bone")


class MOCAPCLEANER_PG_settings(PropertyGroup):
    preset: EnumProperty(
        name="Preset",
        items=[
            ("PRECISE", "Precise", "Tiny error, still a big key cut. Hero stuff, cutscenes"),
            ("PRECISE_TIMELINE", "Precise + Timeline", "Closest to the mocap (well under a mm "
                                                       "off on average), laid out like Game + "
                                                       "Timeline. About twice its keys"),
            ("GAME", "Game", "Gameplay limits, every curve keyed on its own frames. Fewest "
                             "keys, but they spread over most of the dope sheet"),
            ("GAME_TIMELINE", "Game + Timeline", "Game, with every key on one short row of "
                                                 "frames for the whole rig (a third of the "
                                                 "frames), and every bone keyed as one clean "
                                                 "row under it. The default"),
            ("GAME_EDIT", "Game + Editing", "Game, with every bone keyed on the same frames: "
                                            "one row of whole-body poses, easiest to fix by "
                                            "hand. About 4-5x the keys of Game"),
            ("AGGRESSIVE", "Aggressive", "Smallest files. Background characters, far LODs"),
            ("PERFORMANCE", "Performance", "Fastest clean. Game limits, but skips the deep "
                                           "prune: seconds instead of minutes, about twice "
                                           "the keys. For previews and big batches"),
            ("CUSTOM", "Custom", "Your own numbers"),
        ],
        default="GAME_TIMELINE",
        update=_apply_preset,
    )

    # the knobs below are the ones you'll actually touch. each one is a hard
    # limit, the solver checks it instead of hoping.
    tol_location: FloatProperty(
        name="Body Drift",
        description="How far any point on the body (skin, not curves) may end up from where "
                    "it should be, in world units. On a rig this is the main quality knob",
        default=0.002, min=0.00001, soft_max=0.05,
        precision=4, step=0.01, unit="LENGTH",
        update=_went_custom,
    )
    tol_rotation: FloatProperty(
        name="Rotation",
        description="Max drift on rotation curves that aren't part of a rig check "
                    "(objects, or with Check Whole Pose off)",
        default=math.radians(0.35), min=math.radians(0.001), soft_max=math.radians(5.0),
        precision=3, step=1, subtype="ANGLE",
        update=_went_custom,
    )
    max_angle: FloatProperty(
        name="Max Angle",
        description="Hard cap on how far any bone may turn off its target, even where "
                    "nobody would see it on the body (fingers, small helper bones)",
        default=math.radians(1.5), min=math.radians(0.01), soft_max=math.radians(10.0),
        precision=2, step=10, subtype="ANGLE",
        update=_went_custom,
    )
    tol_scale: FloatProperty(
        name="Scale",
        description="Max drift allowed on scale curves",
        default=0.004, min=0.00001, soft_max=0.1,
        precision=4, step=0.01,
        update=_went_custom,
    )
    tol_other: FloatProperty(
        name="Other",
        description="Max drift on anything else (custom props, constraint influence and so on)",
        default=0.001, min=0.00001, soft_max=0.1,
        precision=4, step=0.01,
        update=_went_custom,
    )

    keep_extremes: BoolProperty(
        name="Lock Peaks",
        description="Always key the real highs and lows with flat tangents. "
                    "Stops feet sinking into the floor and hits losing their snap",
        default=True,
        update=_went_custom,
    )
    fix_flips: BoolProperty(
        name="Fix Rotation Flips",
        description="Unwrap euler jumps (179 to -179) and keep quaternions on one side, "
                    "so nothing spins the long way round in engine",
        default=True,
        update=_went_custom,
    )
    despike: BoolProperty(
        name="Remove Spikes",
        description="Find single-frame pops (lost markers, solver glitches) and fill them in",
        default=True,
        update=_went_custom,
    )
    spike_strength: FloatProperty(
        name="Spike Threshold",
        description="How far past the normal jitter a frame has to be to count as a spike. "
                    "Lower catches more, too low starts eating real fast motion",
        default=5.0, min=2.0, max=20.0,
        update=_went_custom,
    )
    smooth: BoolProperty(
        name="Smooth Jitter",
        description="Zero-lag low-pass filter. Takes out the buzz without making anything land late",
        default=True,
        update=_went_custom,
    )
    smooth_auto: BoolProperty(
        name="Auto Cutoff",
        description="Measure the noise on every bone and smooth only as hard as it takes to "
                    "remove it. Fast moves (heel strikes, punches) stay sharp, clean data is "
                    "left alone. Cutoff becomes the lowest it may go",
        default=True,
        update=_went_custom,
    )
    smooth_cutoff: FloatProperty(
        name="Cutoff",
        description="Anything wobbling faster than this gets filtered out. "
                    "6-8 Hz for slow stuff, 10-14 Hz for combat. With Auto Cutoff on, "
                    "the lowest it's allowed to pick",
        default=6.0, min=1.0, max=60.0,
        precision=1, subtype="NONE",
        update=_went_custom,
    )

    only_selected: BoolProperty(
        name="Selected Bones Only",
        description="Only touch bones selected in pose mode",
        default=False,
    )
    object_channels: BoolProperty(
        name="Object Channels",
        description="Also clean the object's own transform curves, not just bones",
        default=True,
    )
    skip_bones: CollectionProperty(type=MOCAPCLEANER_PG_skip_bone)
    skip_index: IntProperty()

    check_pose: BoolProperty(
        name="Check Whole Pose",
        description="Measure error on the body instead of per curve, and solve all the curves "
                    "of the rig together so they cover for each other. Fewer keys, less drift",
        default=True,
        update=_went_custom,
    )
    protect_contacts: BoolProperty(
        name="Protect Contacts",
        description="Find feet (or hands) touching the floor and hold them much tighter "
                    "while they're down",
        default=True,
        update=_went_custom,
    )
    lock_contacts: BoolProperty(
        name="Lock Contacts",
        description="Where a planted foot moves in a clean straight line (standing still, "
                    "or sliding back on an in-place walk), snap it exactly onto that line. "
                    "Takes out the jitter that was already in the mocap",
        default=True,
        update=_went_custom,
    )
    contact_tightness: FloatProperty(
        name="Contact Drift",
        description="Planted points get this fraction of Body Drift",
        default=0.5, min=0.01, max=1.0,
        subtype="FACTOR",
        update=_went_custom,
    )

    use_key_budget: BoolProperty(
        name="Key Budget",
        description="Instead of a fixed drift, find the best quality that fits in a number of "
                    "keys. Runs the whole clean several times, so it's slow",
        default=False,
    )
    target_keys: IntProperty(
        name="Max Keys",
        description="Total keys the cleaned action may have (per object)",
        default=4000, min=10, soft_max=50000,
    )
    remove_static: BoolProperty(
        name="Remove Static Channels",
        description="Delete curves that never move and sit at the rest pose (location 0, "
                    "scale 1, no rotation). They change nothing and fbx is full of them",
        default=True,
        update=_went_custom,
    )
    key_layout: EnumProperty(
        name="Keys",
        items=[
            ("CURVE", "Per Curve", "Every curve picks its own frames. Fewest keys for the "
                                   "quality, but a rotation's channels get keyed on "
                                   "different frames"),
            ("BONE", "Per Bone", "All of a bone's rotation (or location) channels keyed on "
                                 "the same frames, so a bone's rotation is one key and easy "
                                 "to edit by hand. Costs about 1.5x the keys for the same quality"),
            ("TIMELINE", "Timeline", "One short row of key frames for the whole rig, so the "
                                     "dope sheet isn't a key on nearly every frame. Under it, "
                                     "every bone keys only the frames on that row it needs "
                                     "(see Bone Rows)"),
            ("POSE", "Per Pose", "Every animated bone keyed on the same frames, so each key "
                                 "is a whole-body pose and the timeline is one clean row. "
                                 "Easiest to edit by hand, costs the most keys. Rigs with "
                                 "Check Pose on only, anything else gets Per Curve keys"),
        ],
        default="TIMELINE",
        update=_went_custom,
    )
    handle_mode: EnumProperty(
        name="Handles",
        items=[
            ("FITTED", "Fitted", "Aligned handles with tangents solved by the cleaner. "
                                 "Fewest keys for the quality"),
            ("AUTO", "Blender Auto", "Solved for Blender's Auto Clamped handles from the start, "
                                     "so Blender works out the tangents itself and keys edit "
                                     "like hand placed ones. Needs about 1.7x the keys for the "
                                     "same quality. A key only stays fitted where nothing "
                                     "else holds the budget"),
        ],
        default="FITTED",
        update=_went_custom,
    )
    bone_rows: BoolProperty(
        name="Bone Rows",
        description="Timeline on a rig: all of a bone's curves keyed on the same frames, so "
                    "under the main row every bone has one clean row of keys. About 1.7x "
                    "the keys. Off: every curve only keeps the frames it needs",
        default=True,
        update=_went_custom,
    )
    deep_prune: BoolProperty(
        name="Deep Prune",
        description="After solving, try taking out every key and keep it out if the body "
                    "stays inside the drift budget. Slower, a lot fewer keys",
        default=True,
        update=_went_custom,
    )

    make_copy: BoolProperty(
        name="Work on a Copy",
        description="Clean a copy of the action (name_clean) and keep the original safe",
        default=True,
    )


classes = (
    MOCAPCLEANER_PG_skip_bone,
    MOCAPCLEANER_PG_settings,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mocap_cleaner = PointerProperty(type=MOCAPCLEANER_PG_settings)


def unregister():
    del bpy.types.Scene.mocap_cleaner
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
