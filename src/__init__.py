# Mocap Cleaner by ytax
#
# raw mocap is a key on every single frame and it's usually a mess: jitter,
# the odd pop, feet that wiggle when they should be planted. this thing
# cleans that up and then cuts the keys way down, while every frame still
# stays inside the tolerance you picked. you can also just give it a key
# count and it'll find the best quality that fits.
#
# started out as RE:JEMS-Alter (TearTyr / L / Meri), then i basically
# rewrote the whole thing for blender 5.x.
#
# the files, roughly in the order they matter:
#   core.py      curve math. plain numpy, no bpy in it
#   fk.py        tiny forward kinematics thing so we can measure the body
#   contacts.py  finds feet that are planted and snaps them to a line
#   posesolve.py the big one. decides where keys go, judged by the body
#   anim.py      reads and writes curves on blender's layered actions
#   props.py     all the settings
#   ops.py       the buttons
#   ui.py        the sidebar panel

# this bl_info is only for the old zip-as-legacy-addon install. when it's
# installed as an extension, blender reads blender_manifest.toml instead.
bl_info = {
    "name": "Mocap Cleaner",
    "author": "ytax",
    "version": (3, 2, 0),
    "blender": (4, 4, 0),
    "location": "3D View / Graph Editor > Sidebar > Mocap Cleaner",
    "description": "Despike, smooth and key-reduce mocap for game export",
    "category": "Animation",
}

if "bpy" in locals():
    # F3 > reload scripts. saves restarting blender every time you tweak something
    import importlib
    for _mod in (core, fk, contacts, posesolve, anim, props, ops, ui):  # noqa: F821
        importlib.reload(_mod)
else:
    from . import core, fk, contacts, posesolve, anim, props, ops, ui

import bpy  # noqa: E402,F401


_modules = (props, ops, ui)


def register():
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
