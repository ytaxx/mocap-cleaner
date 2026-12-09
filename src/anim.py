# the blender side. reads curves out of the action, runs them through core,
# and writes the keys back. this is written for the layered actions (slots and
# channelbags) that 4.4 added and 5.x needs. action.fcurves is gone now, so
# don't go looking for it
#                                                              - ytax

import math
import re
from dataclasses import dataclass, field

import numpy as np
from bpy_extras import anim_utils

from . import contacts, core, fk, posesolve


# blender's enum ints for keyframe stuff, so we can foreach_set them in bulk
_INTERP_CONSTANT = 0
_INTERP_BEZIER = 2
_HANDLE_ALIGNED = 3
_HANDLE_AUTO_CLAMPED = 4

_BONE_PATH = re.compile(r'^pose\.bones\["((?:[^"\\]|\\.)*)"\]')

CLEAN_SUFFIX = "_clean"


@dataclass
class Settings:
    # a plain copy of the scene settings. saves the loop from poking at rna
    # properties a few hundred thousand times
    tol_location: float = 0.002
    tol_rotation: float = math.radians(0.35)  # radians
    tol_scale: float = 0.004
    tol_other: float = 0.001
    keep_extremes: bool = True
    fix_flips: bool = True
    despike: bool = True
    spike_strength: float = 5.0
    smooth: bool = True
    smooth_cutoff: float = 12.0
    smooth_auto: bool = True
    smooth_cap: float = 0.0       # how far auto smoothing can move the body. 0 means use Body Drift
    only_selected: bool = False
    object_channels: bool = True
    skip_bones: frozenset = frozenset()
    make_copy: bool = True
    check_pose: bool = True
    max_angle: float = math.radians(1.5)  # radians
    protect_contacts: bool = True
    lock_contacts: bool = True
    contact_tightness: float = 0.5
    target_keys: int = 0          # 0 = off. otherwise we search for the best quality that fits this many keys
    remove_static: bool = True
    layout: str = "CURVE"         # CURVE, BONE, TIMELINE or POSE
    bone_rows: bool = True        # timeline: a bone's curves share their frames
    handles: str = "FITTED"       # FITTED or AUTO
    deep_prune: bool = True
    fps: float = 30.0

    def scaled(self, q):
        # same settings, but q times looser. contacts only loosen by sqrt(q),
        # because a sliding foot is the first thing anyone notices
        out = Settings(**{k: getattr(self, k) for k in self.__dataclass_fields__})
        out.tol_location = self.tol_location * q
        out.tol_rotation = self.tol_rotation * q
        out.tol_scale = self.tol_scale * q
        out.tol_other = self.tol_other * q
        out.max_angle = self.max_angle * q
        out.contact_tightness = min(1.0, self.contact_tightness / math.sqrt(max(q, 1e-9)))
        out.target_keys = 0
        # smoothing stays as careful as the preset says. a looser key budget
        # isn't a reason to round off a heel strike
        out.smooth_cap = self.smooth_cap or self.tol_location
        return out

    @classmethod
    def from_props(cls, props, scene):
        return cls(
            tol_location=props.tol_location,
            tol_rotation=props.tol_rotation,
            tol_scale=props.tol_scale,
            tol_other=props.tol_other,
            keep_extremes=props.keep_extremes,
            fix_flips=props.fix_flips,
            despike=props.despike,
            spike_strength=props.spike_strength,
            smooth=props.smooth,
            smooth_cutoff=props.smooth_cutoff,
            smooth_auto=props.smooth_auto,
            only_selected=props.only_selected,
            object_channels=props.object_channels,
            skip_bones=frozenset(b.name for b in props.skip_bones),
            make_copy=props.make_copy,
            check_pose=props.check_pose,
            max_angle=props.max_angle,
            protect_contacts=props.protect_contacts,
            lock_contacts=props.lock_contacts,
            contact_tightness=props.contact_tightness,
            target_keys=props.target_keys if props.use_key_budget else 0,
            remove_static=props.remove_static,
            layout=props.key_layout,
            bone_rows=props.bone_rows,
            handles=props.handle_mode,
            deep_prune=props.deep_prune,
            fps=scene.render.fps / (scene.render.fps_base or 1.0),
        )


@dataclass
class Stats:
    objects: int = 0
    curves: int = 0
    keys_before: int = 0
    keys_after: int = 0
    spikes: int = 0
    worst_ratio: float = 0.0  # worst error / tolerance. should stay <= 1
    pose_ratio: float = 0.0   # same thing, but for the body (skin points)
    planted: int = 0          # skin points that touch the floor at some point
    locked: int = 0           # ...and got snapped onto a clean line
    removed: int = 0          # static curves sitting at rest, deleted
    frames_before: int = 0    # frames with a key on them (the dope sheet summary row)
    frames_after: int = 0
    auto_keys: int = 0        # keys on blender's auto clamped handles
    cutoffs: list = field(default_factory=list)   # what auto smoothing picked
    budget_scale: float = 0.0  # how much looser than the preset the key budget had to go
    skipped: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    actions: list = field(default_factory=list)

    def skip(self, why):
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def summary(self, analyze=False):
        if not self.curves:
            msg = "Nothing to clean"
        else:
            saved = 1.0 - self.keys_after / max(1, self.keys_before)
            msg = (f"{'Would go' if analyze else 'Keys'} "
                   f"{self.keys_before:,} -> {self.keys_after:,} "
                   f"({saved:.1%} fewer) on {self.curves} curves")
            if self.frames_after:
                msg += f", timeline {self.frames_before:,} -> {self.frames_after:,} frames"
            if self.auto_keys:
                msg += f", {self.auto_keys:,} on auto handles"
            if self.removed:
                msg += f", {self.removed} static curves removed"
            if self.budget_scale:
                msg += f", budget needed {self.budget_scale:.2g}x the preset drift"
            if self.spikes:
                msg += f", {self.spikes} spikes fixed"
            if self.cutoffs:
                lo, hi = min(self.cutoffs), max(self.cutoffs)
                msg += (f", jitter smoothed at {lo:.1f} Hz" if hi - lo < 0.5 else
                        f", jitter smoothed at {lo:.1f}-{hi:.1f} Hz")
            if self.planted:
                msg += f", {self.planted} contact points ({self.locked} locked)"
            if self.pose_ratio > 1.0:
                msg += f", body drift {self.pose_ratio:.1f}x over budget somewhere"
        if self.skipped:
            bits = ", ".join(f"{n} {why}" for why, n in self.skipped.items())
            msg += f" | skipped: {bits}"
        return msg


# ---------------------------------------------------------------------------
# little helpers
# ---------------------------------------------------------------------------

def channelbag_for(obj):
    ad = obj.animation_data
    if ad is None or ad.action is None or ad.action_slot is None:
        return None
    return anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)


def count_keys(obj):
    bag = channelbag_for(obj)
    if bag is None:
        return 0, 0
    return len(bag.fcurves), sum(len(fc.keyframe_points) for fc in bag.fcurves)


def bone_name(data_path):
    m = _BONE_PATH.match(data_path)
    if not m:
        return None
    return m.group(1).replace('\\"', '"').replace("\\\\", "\\")


def channel_kind(data_path, index):
    prop = data_path.rsplit(".", 1)[-1]
    if prop.endswith("location"):
        return "LOC"
    if prop.endswith("rotation_euler"):
        return "EULER"
    if prop.endswith("rotation_quaternion"):
        return "QUAT"
    if prop == "rotation_axis_angle":
        return "ANGLE" if index == 0 else "OTHER"
    if prop.endswith("scale"):
        return "SCALE"
    return "OTHER"


def tolerance_for(kind, s, obj_scale):
    if kind == "LOC":
        # bone locations live in armature space. if the rig came in from an fbx
        # at 0.01 scale, a "millimetre" in the curve is way smaller on screen,
        # so we scale the tolerance to match what you actually see
        return s.tol_location / obj_scale
    if kind in ("EULER", "ANGLE"):
        return s.tol_rotation
    if kind == "QUAT":
        # a quat component moving by e turns things by roughly 2e
        return s.tol_rotation * 0.5
    if kind == "SCALE":
        return s.tol_scale
    return s.tol_other


def _why_skip(fc):
    if fc.lock:
        return "locked"
    if any(not m.mute for m in fc.modifiers):
        # evaluate() bakes the modifier in, so it would get applied twice
        return "with modifiers"
    kp = fc.keyframe_points
    if len(kp) < 3:
        return None  # too short to bother with. not really a skip either
    interp = np.empty(len(kp), dtype=np.int32)
    kp.foreach_get("interpolation", interp)
    if (interp == _INTERP_CONSTANT).all():
        return "stepped"
    return ""


def _key_times(fc):
    kp = fc.keyframe_points
    co = np.empty(len(kp) * 2)
    kp.foreach_get("co", co)
    return co[0::2]


def _sample_grid(curves):
    # one shared set of frames for the whole group (a quat needs all four
    # curves on the same frames). normally that's every frame, but if the
    # source is denser (120fps mocap on a 30fps timeline, say) we follow the
    # source instead of throwing the detail away
    times = [_key_times(fc) for fc in curves]
    start = min(t.min() for t in times)
    end = max(t.max() for t in times)
    gaps = np.concatenate([np.diff(np.sort(t)) for t in times])
    gaps = gaps[gaps > 1e-6]
    step = 1.0
    if len(gaps) and np.median(gaps) < 0.999:
        step = max(float(np.median(gaps)), 0.01)

    count = int(math.floor((end - start) / step + 1e-6)) + 1
    x = start + np.arange(count) * step
    if end - x[-1] > 1e-4:
        x = np.append(x, end)
    return x, 1.0 / step


def _write(fc, keys):
    kp = fc.keyframe_points
    kp.clear()
    kx, kv, km = keys.x, keys.v, keys.m
    k = len(kx)
    kp.add(k)

    # fitted keys: handles a third of the way to the next key, same slope on
    # both sides. that's exactly the curve core.py fitted, and since they're
    # aligned it still edits nicely by hand afterwards. auto keys get auto
    # clamped and blender redoes their handles in fc.update(). we still write
    # where they'll end up (core.blender_handles), it's the same numbers
    auto = keys.auto if (keys.auto is not None and k > 1 and keys.auto.any()) else None
    hlx, hly, hrx, hry = core.blender_handles(kx, kv, km, auto, keys.flat)
    kind = np.full(k, _HANDLE_ALIGNED, dtype=np.int32)
    if auto is not None:
        kind[auto] = _HANDLE_AUTO_CLAMPED
    kp.foreach_set("co", np.column_stack([kx, kv]).ravel())
    kp.foreach_set("handle_left", np.column_stack([hlx, hly]).ravel())
    kp.foreach_set("handle_right", np.column_stack([hrx, hry]).ravel())
    kp.foreach_set("interpolation", np.full(k, _INTERP_BEZIER, dtype=np.int32))
    kp.foreach_set("handle_left_type", kind)
    kp.foreach_set("handle_right_type", kind)
    if auto is not None:
        # what core.AutoCurve copies. has to come after the array writes,
        # setting it kicks off an update that trips up foreach_set
        fc.auto_smoothing = "NONE"
    fc.update()


# ---------------------------------------------------------------------------
# the actual work
# ---------------------------------------------------------------------------

_BONE_PROP = re.compile(
    r'^pose\.bones\["(?:[^"\\]|\\.)*"\]\.'
    r'(location|rotation_quaternion|rotation_euler|rotation_axis_angle|scale)$')

_ROT_PROP = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}
_SLOT = {"location": "loc", "rotation_quaternion": "rot", "rotation_euler": "rot",
         "rotation_axis_angle": "rot", "scale": "scale"}


class _Chan:
    # one curve on its way through. lo:hi is the slice of the shared frame grid
    # this curve actually covers
    __slots__ = ("fc", "kind", "bone", "prop", "index", "lo", "hi",
                 "raw", "clean", "spikes", "target", "keys", "keys_before")

    def __init__(self, fc, kind):
        self.fc = fc
        self.kind = kind
        self.bone = bone_name(fc.data_path)
        m = _BONE_PROP.match(fc.data_path)
        self.prop = m.group(1) if m else None
        self.index = fc.array_index
        self.keys_before = len(fc.keyframe_points)
        self.keys = None


def _span(x, fcurves):
    times = np.concatenate([_key_times(fc) for fc in fcurves])
    lo = int(np.searchsorted(x, times.min() - 1e-4))
    hi = int(np.searchsorted(x, times.max() + 1e-4, side="right"))
    return lo, max(hi, lo + 1)


def _padded(c, n, values):
    # the curve's values over the whole grid. holds the end values, same as
    # blender does
    out = np.empty(n)
    out[:c.lo] = values[0]
    out[c.lo:c.hi] = values
    out[c.hi:] = values[-1]
    return out


# --- stage 1: sample, flips, spikes, smoothing ------------------------------

def _prepare_group(chans, x, s, obj_scale):
    # sample the curves, then fix flips and spikes. smoothing happens later in
    # _finish, after the pose has had its say on which spikes are real
    lo, hi = _span(x, [c.fc for c in chans])
    xs = x[lo:hi]
    ys = np.array([[c.fc.evaluate(f) for f in xs] for c in chans])

    if s.fix_flips and chans[0].kind == "QUAT" and len(chans) == 4:
        ys = core.fix_quaternion_hemisphere(ys.T).T

    for c, y in zip(chans, ys):
        tol = tolerance_for(c.kind, s, obj_scale)
        if s.fix_flips and c.kind in ("EULER", "ANGLE"):
            y = core.unwrap_euler(y)
        c.lo, c.hi = lo, hi
        c.raw = y
        if s.despike:
            c.clean, c.spikes = core.despike(
                y, strength=s.spike_strength,
                floor=max(3.0 * tol, _spike_floor(c.kind, obj_scale)))
        else:
            c.clean, c.spikes = y, np.zeros(len(y), dtype=bool)


def _finish(members, s, rate, stats, limit):
    # members is every channel of one property (all four of a rotation, all
    # three of a location). they all get smoothed with the same cutoff
    sr = s.fps * rate
    cut = s.smooth_cutoff
    if s.smooth and s.smooth_auto:
        cut = core.auto_cutoff([c.clean for c in members], sr, s.smooth_cutoff,
                               limits=[limit(c) for c in members])
        if cut > 0.0:
            stats.cutoffs.append(cut)
    for c in members:
        stats.spikes += int(c.spikes.sum())
        y = c.clean
        if s.smooth and cut > 0.0:
            y = core.lowpass(y, cut, sr)
        c.target = y


def _spike_floor(kind, obj_scale):
    # the smallest jump we'll ever call a spike. real pops are big (lost
    # marker, solver flip). without this floor, clean data has so little noise
    # that a hard heel strike starts looking like a spike. and despiking one
    # joint but not its neighbours is exactly what makes a planted foot twitch
    if kind == "LOC":
        return 0.015 / obj_scale
    if kind in ("EULER", "ANGLE"):
        return math.radians(2.0)
    if kind == "QUAT":
        return math.radians(2.0) * 0.5
    if kind == "SCALE":
        return 0.02
    return 0.0


# --- the rig ----------------------------------------------------------------

def _build_rig(obj):
    arm = obj.data
    order = []
    stack = [b for b in arm.bones if b.parent is None][::-1]
    while stack:
        b = stack.pop()
        order.append(b)
        stack.extend(list(b.children)[::-1])

    for b in order:
        # the numpy fk only knows the default way bones inherit stuff. if a
        # rig does something fancier we'd be checking the wrong pose, so
        # better to not check at all than to check wrong.
        if not b.use_inherit_rotation or b.inherit_scale != "FULL" or not b.use_local_location:
            return None, (f"{obj.name}: bone '{b.name}' uses custom inheritance, "
                          "pose solve and bone despike skipped")

    index = {b.name: i for i, b in enumerate(order)}
    rest_rel, parents, lengths, modes = [], [], [], []
    for b in order:
        m = b.matrix_local
        if b.parent is not None:
            m = b.parent.matrix_local.inverted() @ m
        rest_rel.append(np.array(m))
        parents.append(index[b.parent.name] if b.parent else -1)
        lengths.append(b.length)
        modes.append(obj.pose.bones[b.name].rotation_mode)
    rig = fk.Rig([b.name for b in order], parents, rest_rel, lengths, modes)

    # skin points sit about a quarter of the bone length out to the side,
    # but never less than ~1cm or more than ~10cm on a human sized rig. that
    # way tiny helper bones and long ones both stand in for real skin
    pts = np.array([b.head_local for b in order] + [b.tail_local for b in order])
    size = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    radius = np.clip(0.25 * rig.lengths, 0.006 * size, 0.06 * size)
    rig.set_points(radius)
    return rig, None


def _pose_inputs(obj, rig, n, chans, frozen, x, pick):
    # loc/rot/scale arrays for every bone over the whole grid. stuff that
    # isn't animated is just whatever the bone is set to. curves we're not
    # touching come in as they are. the curves we're cleaning use whatever
    # pick(c) hands back (raw, target or the current fit, all over the grid)
    loc, rot, scale = [], [], []
    slots = {}
    for i, name in enumerate(rig.names):
        pb = obj.pose.bones[name]
        mode = rig.modes[i]
        rprop = _ROT_PROP.get(mode, "rotation_euler")
        loc.append(np.tile(np.array(pb.location), (n, 1)))
        rot.append(np.tile(np.array(getattr(pb, rprop)), (n, 1)))
        scale.append(np.tile(np.array(pb.scale), (n, 1)))
        slots[(name, "location")] = loc[i]
        slots[(name, rprop)] = rot[i]
        slots[(name, "scale")] = scale[i]

    for fc, bone, prop in frozen:
        arr = slots.get((bone, prop))
        if arr is not None and fc.array_index < arr.shape[1]:
            arr[:, fc.array_index] = [fc.evaluate(f) for f in x]

    for c in chans:
        arr = slots.get((c.bone, c.prop))
        if arr is not None and c.index < arr.shape[1]:
            arr[:, c.index] = pick(c)
    return loc, rot, scale


def _drives_pose(obj, rig, c):
    # true if the rig actually reads this curve (the rotation curves for the
    # mode the bone is in, plus location and scale)
    if c.bone not in rig.index or c.prop is None:
        return False
    if c.prop.startswith("rotation"):
        mode = rig.modes[rig.index[c.bone]]
        return c.prop == _ROT_PROP.get(mode, "rotation_euler")
    return True


def _gate_spikes(obj, rig, chans, frozen, x, s, obj_scale):
    # a curve spike only gets fixed if the pose backs it up.
    #
    # mocap solvers do this thing where the knee pops for a frame and the
    # shin pops the other way, so the foot stays planted. per curve that
    # looks like two spikes. but "fixing" them one curve at a time undoes the
    # solver's compensation, and then the planted foot jumps
    #
    # so: run the raw pose, look for pops in the actual bone positions, and
    # only keep a curve fix on a bone if that bone AND everything hanging off
    # it popped on that frame. if the foot stayed put, the chain above it is
    # left alone
    n = len(x)
    by_bone = {}
    for c in chans:
        if c.spikes.any() and c.bone in rig.index and c.prop:
            by_bone.setdefault(rig.index[c.bone], []).append(c)
    if not by_bone:
        return

    heads, tails = rig.solve(*_pose_inputs(obj, rig, n, chans, frozen, x,
                                           lambda c: _padded(c, n, c.raw)))
    floor = 0.015 / obj_scale
    cache = {}

    def popped(b):
        if b not in cache:
            hit = np.zeros(n, dtype=bool)
            for track in (heads[b], tails[b]):
                for axis in range(3):
                    hit |= core.despike(track[:, axis], strength=s.spike_strength,
                                        floor=floor)[1]
            cache[b] = np.convolve(hit.astype(float), np.ones(3), mode="same") > 0
        return cache[b]

    below = {b: [] for b in range(len(rig.names))}
    for d in range(len(rig.names)):
        for a in rig.ancestors(d)[1:]:
            below[a].append(d)

    for b, cs in by_bone.items():
        ok = popped(b).copy()
        for d in below[b]:
            if not ok.any():
                break
            ok &= popped(d)
        for c in cs:
            keep = c.spikes & ok[c.lo:c.hi]
            if (keep != c.spikes).any():
                c.clean = np.where(keep, c.clean, c.raw)
                c.spikes = keep


# --- stage 2: the pose solve -------------------------------------------------

def _solve_rig(obj, rig, chans, frozen, x, rate, s, obj_scale, stats, progress):
    # everything the rig reads goes to the solver. whatever's left over
    # (custom props, curves for a rotation mode the bone isn't using) gets
    # reduced on its own afterwards
    n = len(x)
    driving = [c for c in chans if _drives_pose(obj, rig, c)]
    base = _pose_inputs(obj, rig, n, [], frozen, x, None)
    base = [[base[0][b], base[1][b], base[2][b]] for b in range(len(rig.names))]

    sc = []
    for c in driving:
        slot = _SLOT[c.prop]
        if slot == "rot":
            # hard cap on how far any bone may turn off target, even where the
            # skin points say nobody would notice (fingers, twist)
            cap = s.max_angle * (0.5 if c.kind == "QUAT" else 1.0)
            if c.prop == "rotation_axis_angle" and c.index > 0:
                cap = 0.5 * s.max_angle
            movable = True
        elif slot == "loc":
            cap = 1e9
            movable = float(np.ptp(c.target)) > 1e-6
        else:
            cap = s.tol_scale
            movable = False
        # peaks only mean something on location. the high point of one quat
        # component isn't a pose anybody actually hit, and the body check
        # already covers the real poses
        sc.append(posesolve.Channel(rig.index[c.bone], slot, c.index, c.lo, c.hi,
                                    c.target, cap, user=c, movable=movable,
                                    extremes=s.keep_extremes and slot == "loc",
                                    flat=c.fc.extrapolation == "CONSTANT"))

    handles = s.handles
    if s.layout == "POSE" and handles == "AUTO":
        # dropping a pose moves the tangents of every curve around it at once.
        # the solve crawls and the repair can't keep up, so poses get fitted
        handles = "FITTED"
        stats.problems.append(f"{obj.name}: Per Pose can't do Blender Auto handles, "
                              f"so it got Fitted ones")
    solver = posesolve.Solver(rig, x, base, sc, progress=progress, layout=s.layout,
                              handles=handles, prune=s.deep_prune, bone_rows=s.bone_rows)

    # where the skin should be. we go into world space to find the floor and
    # the planted feet, then come back out
    M = np.array(obj.matrix_world)
    target = solver.T
    world = target @ M[:3, :3].T + M[:3, 3]
    allowed = np.full(target.shape[:2], s.tol_location / obj_scale)
    if s.protect_contacts:
        protect, lockable = contacts.detect(world, s.fps * rate)
        allowed[protect] *= s.contact_tightness
        stats.planted += int(protect.any(axis=1).sum())
        if s.lock_contacts and lockable.any():
            world, weight = contacts.lock(world, lockable)
            goal = (world - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
            target = solver.lock_contacts(goal, weight, protect.any(axis=1))
            stats.locked += int(lockable.any(axis=1).sum())
    solver.set_goal(target, allowed)

    stats.pose_ratio = max(stats.pose_ratio, solver.run())
    for ch in sc:
        ch.user.keys = ch.keys
    frames = np.zeros(n, dtype=bool)
    frames[solver.timeline] = True
    return set(id(c) for c in driving), frames


def _shared_frames(chans, x, s, obj_scale):
    # timeline layout without a rig to solve: pick one set of frames for
    # everything (shared reduce, so every curve fits on them), then each curve
    # only keys the ones it needs
    frames = np.zeros(len(x), dtype=bool)
    spans = {}
    for c in chans:
        spans.setdefault((c.lo, c.hi), []).append(c)
    for (lo, hi), cs in spans.items():
        tol = np.array([[tolerance_for(c.kind, s, obj_scale)] for c in cs])
        ks, _ = core.reduce_shared(x[lo:hi], np.array([c.target for c in cs]), tol)
        frames[ks[0].idx + lo] = True
    return frames


def _reduce_alone(c, x, s, obj_scale, stats, frames=None):
    tol = tolerance_for(c.kind, s, obj_scale)
    xs = x[c.lo:c.hi]
    allowed = None if frames is None else frames[c.lo:c.hi]
    flat = c.fc.extrapolation == "CONSTANT"
    if s.handles == "AUTO":
        c.keys, worst = core.reduce_auto(xs, c.target, tol, keep_extremes=s.keep_extremes,
                                         allowed=allowed, flat=flat)
    else:
        c.keys, worst = core.reduce_keys(xs, c.target, tol, keep_extremes=s.keep_extremes,
                                         allowed=allowed)
    c.keys.flat = flat
    stats.worst_ratio = max(stats.worst_ratio, worst)


_REST = {"location": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0),
         "rotation_quaternion": (1.0, 0.0, 0.0, 0.0), "rotation_euler": (0.0, 0.0, 0.0),
         "rotation_axis_angle": (0.0, 0.0, 1.0, 0.0)}


def _static_at_rest(chans):
    # data paths where every channel never moves and sits at its rest value.
    # a curve like that does nothing (the bone is at rest without it), and fbx
    # exports love them. on the test file 309 of 520 curves were exactly this.
    # only whole properties get removed, never a single quat component
    by_path = {}
    for c in chans:
        if c.prop is None:
            continue
        by_path.setdefault(c.fc.data_path, []).append(c)
    out = set()
    for path, cs in by_path.items():
        rest = _REST.get(cs[0].prop)
        if rest is None or len(cs) != len(rest):
            continue
        ok = True
        for c in cs:
            r = c.raw
            if float(np.ptp(r)) > 1e-5 or abs(float(r[0]) - rest[c.index]) > 1e-5:
                ok = False
                break
        if ok:
            out.add(path)
    return out


def _copy_action(obj):
    ad = obj.animation_data
    src = ad.action
    slot_id = ad.action_slot.identifier

    base = src.name[:-len(CLEAN_SUFFIX)] if src.name.endswith(CLEAN_SUFFIX) else src.name
    new = src.copy()
    new.name = base + CLEAN_SUFFIX
    # once we swap the original out it drops to zero users, and blender would
    # bin it on save. so we keep it around in case the clean goes sideways
    src.use_fake_user = True

    ad.action = new
    slot = new.slots.get(slot_id)
    if slot is not None:
        ad.action_slot = slot
    return new


def _selected_bones(obj):
    if obj.pose is None:
        return set()
    return {pb.name for pb in obj.pose.bones if pb.select}


def clean_object(obj, s, stats, write=True, progress=None):
    if s.target_keys > 0:
        return _clean_to_budget(obj, s, stats, write, progress)
    return _clean_once(obj, s, stats, write, progress)


def _clean_to_budget(obj, s, stats, write, progress):
    # "give me the best you can do in N keys". keys go down as the drift
    # budget goes up. it's close enough to a power law (keys ~ scale^-a, with
    # a around 0.4 on real mocap), so we do a secant search on log-log: guess
    # a scale, see what count comes out, fit the slope from the last two, go
    # again. usually 3 to 5 full cleans. every try is the exact same solve
    # that gets written, so the count you ask for is the count you get
    target = s.target_keys
    aim = 0.98 * target              # a hair under, so the final one fits
    tries = {}

    def count(q):
        q = float(q)
        if q not in tries:
            st = Stats()
            _clean_once(obj, s.scaled(q), st, write=False, progress=None)
            tries[q] = st.keys_after
            if progress:
                progress(min(len(tries), 7), 8)
        return tries[q]

    # and a ceiling. past ~25mm of drift or 15 degrees of slack on any bone,
    # it stops being a cleanup and starts being a different animation. so
    # instead of handing back mush to hit a number, we stop there and say so
    q_max = max(1.0, min(0.025 / max(s.tol_location, 1e-9),
                         math.radians(15.0) / max(s.max_angle, 1e-9)))

    q, slope = 1.0, 0.4
    c = count(q)
    for _ in range(7):
        fits = [t for t, k in tries.items() if k <= target]
        # close enough under the line. after a few tries, closer than 15% is
        # fine: on the timeline layouts the count is noisy (a looser scale can
        # land a few % higher), so the search hops around the line instead of
        # closing in, and every hop is a full clean
        close = 0.93 if len(tries) < 4 else 0.85
        if fits and tries[min(fits)] >= close * target:
            break
        if not fits and q >= q_max:
            break                    # as loose as we're willing to go
        step = (c / aim) ** (1.0 / slope)
        q_new = q * min(max(step, 1.0 / 8.0), 8.0)
        q_new = min(max(q_new, 1.0 / 64.0), q_max)
        if q_new in tries:
            break
        c_new = count(q_new)
        if c_new != c and q_new != q:
            # keep the slope sane. the curve flattens out at the extremes
            slope = min(max(math.log(c / c_new) / math.log(q_new / q), 0.1), 1.5)
        q, c = q_new, c_new

    fits = [t for t, k in tries.items() if k <= target]
    q_best = min(fits) if fits else max(tries)   # can't get there: loosest we tried
    if not fits:
        stats.problems.append(
            f"{obj.name}: can't get under {target:,} keys without the motion visibly "
            f"changing, stopped at {tries[q_best]:,}. Per Curve keys or a higher Max Keys "
            f"will do it")
    stats.budget_scale = q_best
    return _clean_once(obj, s.scaled(q_best), stats, write=write, progress=None)


def _clean_once(obj, s, stats, write=True, progress=None):
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return
    if ad.use_tweak_mode:
        stats.problems.append(f"{obj.name}: leave NLA tweak mode first")
        return
    if channelbag_for(obj) is None:
        stats.problems.append(f"{obj.name}: action has no slot for this object")
        return

    if write and s.make_copy:
        _copy_action(obj)
    bag = channelbag_for(obj)
    stats.objects += 1
    stats.actions.append(ad.action.name)

    picked = _selected_bones(obj) if s.only_selected else None
    scale = max(abs(v) for v in obj.matrix_world.to_scale())
    scale = scale if scale > 1e-6 else 1.0

    # sort the curves. quats go in fours so the flip fix can see the whole
    # rotation, everything else is on its own. bone transforms we're not
    # cleaning go in `frozen` anyway, because the rig still needs them
    groups = {}
    frozen = []
    for fc in bag.fcurves:
        bone = bone_name(fc.data_path)
        why = _why_skip(fc)
        take = bool(why == "")
        if bone is not None:
            if bone in s.skip_bones or (picked is not None and bone not in picked):
                take = False
                why = None
        elif not s.object_channels or picked is not None:
            continue

        if not take:
            if why:
                stats.skip(why)
            m = _BONE_PROP.match(fc.data_path)
            if bone is not None and m:
                frozen.append((fc, bone, m.group(1)))
            continue

        kind = channel_kind(fc.data_path, fc.array_index)
        key = fc.data_path if kind == "QUAT" else (fc.data_path, fc.array_index)
        groups.setdefault(key, []).append(_Chan(fc, kind))

    if not groups:
        return

    chans = []
    for members in groups.values():
        members.sort(key=lambda c: c.index)
        chans.extend(members)
    x, rate = _sample_grid([c.fc for c in chans])

    def tick(a, b, done, span):
        if progress:
            progress(done + span * a / max(1, b), 1.0)

    for i, members in enumerate(groups.values()):
        _prepare_group(members, x, s, scale)
        tick(i + 1, len(groups), 0.0, 0.15)

    rig = None
    if obj.type == "ARMATURE" and obj.pose is not None and (s.check_pose or s.despike):
        rig, why = _build_rig(obj)
        if rig is None:
            stats.problems.append(why)

    if s.despike:
        if rig is not None:
            _gate_spikes(obj, rig, chans, frozen, x, s, scale)
        elif obj.type == "ARMATURE":
            # can't check the pose, so we don't risk despiking joints one at a
            # time (see _gate_spikes for why that goes wrong)
            for c in chans:
                if c.bone is not None:
                    c.clean, c.spikes = c.raw, np.zeros(len(c.raw), dtype=bool)
    # how far auto smoothing may move a channel. it's the drift budget, turned
    # into an angle using the bone's reach when there's a rig
    reach = rig.reach() if rig is not None else None
    cap = s.smooth_cap or s.tol_location

    def limit(c):
        if c.kind == "LOC":
            return cap / scale
        if c.kind == "SCALE":
            return s.tol_scale
        if c.kind in ("QUAT", "EULER", "ANGLE"):
            if reach is not None and c.bone in rig.index:
                ang = cap / (reach[rig.index[c.bone]] * scale)
            else:
                ang = s.tol_rotation
            return ang * (0.5 if c.kind == "QUAT" else 1.0)
        return s.tol_other

    by_prop = {}
    for c in chans:
        by_prop.setdefault(c.fc.data_path, []).append(c)
    for members in by_prop.values():
        _finish(members, s, rate, stats, limit)

    solved, frames = set(), None
    if rig is not None and s.check_pose:
        solved, frames = _solve_rig(obj, rig, chans, frozen, x, rate, s, scale, stats,
                                    lambda a, b: tick(a, b, 0.2, 0.75))
    elif s.layout == "POSE":
        # a pose only means something with the whole body solved together
        stats.problems.append(f"{obj.name}: Per Pose needs a rig with Check Pose on, "
                              f"so it got Per Curve keys")
    rest = [c for c in chans if id(c) not in solved]
    if s.layout != "TIMELINE":
        frames = None
    elif rest and frames is None:
        frames = _shared_frames(rest, x, s, scale)
    for c in rest:
        _reduce_alone(c, x, s, scale, stats, frames)

    drop = _static_at_rest(chans) if s.remove_static else set()
    before, after = set(), set()
    for c in chans:
        stats.curves += 1
        stats.keys_before += c.keys_before
        before.update(np.round(_key_times(c.fc), 3).tolist())
        if c.fc.data_path in drop:
            stats.removed += 1
            if write:
                bag.fcurves.remove(c.fc)
            continue
        stats.keys_after += len(c.keys)
        after.update(np.round(c.keys.x, 3).tolist())
        if c.keys.auto is not None and len(c.keys) > 1:
            stats.auto_keys += int(c.keys.auto.sum())
        if write:
            _write(c.fc, c.keys)
    stats.frames_before += len(before)
    stats.frames_after += len(after)
