# the pose solver. this is the bit that decides where the keys go on a rig.
#
# the old way was: reduce every curve on its own with some tolerance, then
# check the pose and squeeze everything above a bad bone by half. it kind of
# worked, but it was dumb about it. a 0.1 degree budget is nothing on a 3cm
# finger and way too loose on the hips, and halving a whole chain just buys
# keys on curves that weren't the problem.
#
# so this does it properly, in a few steps:
#
# 1. error is measured on the body. every bone carries a few "skin" points
#    (fk.Rig.set_points), and what counts is how far those land from where
#    they should be. for every curve we work out, frame by frame, how much
#    changing that curve moves those points (the jacobian). that turns the
#    body-space budget into a per-frame tolerance for the curve. fingers get
#    loose, hips get tight, and a planted foot makes the whole leg careful
#    while it's planted.
#
# 2. joint refit. once the keys are in, all the values and tangents get
#    re-solved together, so the curves cover for each other. the knee picks
#    up what the hip got wrong. that's exactly what the mocap solver did in
#    the raw data, and what reducing curves one at a time throws away.
#    it's gauss-seidel on a weighted least squares problem. for one curve,
#    with everything else held still, minimising body error is the same
#    weighted fit core.fit_keys already does, with the weight being how much
#    each frame moves the body. so we sweep through the curves a couple times
#
# 3. keys go where they buy the most. if the body is still off somewhere,
#    then for every curve that could help we work out how much error a key
#    at each frame would remove (g^2/s, a newton step on that one value),
#    and put keys on the best few. no blanket tightening
#
# then we go round again until every skin point on every frame is inside
# budget.
#
# 4. deep prune. the budget split in step 1 has to guess how errors from
#    different curves add up, and it guesses safe. so the first pass always
#    lands well inside budget with keys to spare. so then we try removing
#    every key: refit its neighbours (pulled towards whatever the body needs),
#    predict what that does to every skin point through the jacobians, and if
#    nothing goes over budget, the key is gone. then an exact check, and
#    steps 2+3 to patch whatever the linear guess got wrong. repeat until it
#    stops paying off. this is what actually spends the budget, instead of
#    using a quarter of it.
#
# keys can also be shared per bone: all of a bone's channels keyed on the
# same frames, so a rotation is one thing and stays easy to edit by hand.
#
# 5. timeline (optional). per curve keys are the fewest keys, but they land
#    on a different frame for every curve, so the dope sheet has a key on
#    nearly every frame. this picks one list of frames up front (a shared
#    reduce over every curve that moves) and then everything above runs on
#    just those frames. every curve still only keys the ones it needs.
#
# 6. blender auto handles (optional). the curve model can mix fitted keys
#    with keys that blender computes the tangents for itself (auto clamped,
#    see core.AutoCurve), and everything above works on either. in auto mode
#    every key starts out auto, and only goes back to a fitted tangent where
#    there's no room left for another key. costs more keys, since a tangent
#    isn't free anymore.
#
#    (tried converting a fitted solve afterwards too, keeping the key count.
#    after the deep prune every tangent is pulling its weight, so about 2% of
#    keys could switch. not worth an option)
#
# 7. per pose (optional). every curve that moves shares one list of key
#    frames, so a key is the whole body on that frame and the dope sheet is
#    one clean row of poses. it's the per bone sharing taken all the way: one
#    key group for the whole rig, error checked on every skin point at once.
#    costs the most keys, since every curve keys every pose.
#
# numpy only. anim.py builds the problem and writes the result back
#                                                              - ytax

import time

import numpy as np

from . import core

# set this to print (or any callable) to watch the solver work. off by default
LOG = None


def _log(*parts):
    if LOG is not None:
        LOG(" ".join(str(p) for p in parts))


def _norm(e):
    # length of the 3-vectors on the last axis. np.linalg.norm does the same
    # but spends most of its time checking arguments, and the prune calls
    # this a couple million times
    return np.sqrt(np.einsum("...k,...k->...", e, e))


def _bend(e):
    # how hard the error turns frame to frame (2nd difference), per point
    return _norm(e[:, 2:] - 2.0 * e[:, 1:-1] + e[:, :-2])


def _rot_log(R):
    # rotation matrices (F, 3, 3) -> rotation vectors (F, 3), axis * angle
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    ang = np.arccos(cos)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    sin = np.sin(ang)
    k = np.where(sin > 1e-9, ang / np.maximum(2.0 * sin, 1e-30), 0.5)
    return v * k[:, None]


def _rot_exp(w):
    # rotation vectors (F, 3) -> matrices, rodrigues
    ang = np.linalg.norm(w, axis=1)
    k = w / np.maximum(ang, 1e-30)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _nearest_rotation(M):
    # closest proper rotation to a 3x3 (or a stack of them), using svd
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.broadcast_to(np.eye(3), M.shape).copy()
    D[..., 2, 2] = np.where(d == 0, 1.0, d)
    return U @ D @ Vt


def _off_line(seg):
    # how far a path strays from its own least squares line (the worst point)
    t = np.arange(len(seg), dtype=float)
    dt = t - t.mean()
    slope = (dt[:, None] * (seg - seg.mean(axis=0))).sum(axis=0) / max(float((dt * dt).sum()), 1e-30)
    line = seg.mean(axis=0) + dt[:, None] * slope
    return float(np.linalg.norm(seg - line, axis=1).max())


def _line_fit(y):
    # least squares straight line through rows of y (F, k), evaluated back
    t = np.arange(len(y), dtype=float)
    dt = t - t.mean()
    slope = (dt[:, None] * (y - y.mean(axis=0))).sum(axis=0) / max(float((dt * dt).sum()), 1e-30)
    return y.mean(axis=0) + dt[:, None] * slope


class Channel:
    # one curve as the solver sees it. bone, slot and comp say which number on
    # which bone it drives. lo:hi is the slice of the frame grid it covers
    __slots__ = ("bone", "slot", "comp", "lo", "hi", "target", "cap",
                 "tol", "keys", "fit", "movable", "extremes", "user", "flat")

    def __init__(self, bone, slot, comp, lo, hi, target, cap, user=None,
                 movable=True, extremes=True, flat=True):
        self.bone, self.slot, self.comp = bone, slot, comp
        self.lo, self.hi = lo, hi
        self.target = np.asarray(target, dtype=float)
        self.cap = cap
        self.user = user
        self.movable = movable
        self.extremes = extremes
        self.flat = flat        # holds its end values. auto end keys go flat then
        self.tol = None
        self.keys = None
        self.fit = None


def _runs(mask):
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


def _has_auto(k):
    return k.auto is not None and bool(k.auto.any())


class Solver:
    PRUNE_AIM = 0.9      # a removal can use up to this much of the budget
    # ...and it also can't bend the motion too hard. this is the 2nd difference
    # of the error (how much the velocity changes frame to frame, compared to
    # the target), per unit of budget. fewer keys means each one has to carry
    # more, and without this check the curve takes corners. a hand that ticks
    # instead of swinging
    POP_AIM = 0.7
    # what the bend check looks at. "error": how hard the error bends. that
    # also fires when a curve simply doesn't follow jitter in the target,
    # which is the opposite of a pop. "motion": how much harder the new
    # motion accelerates than the target does anywhere within 2 frames.
    # motion won on the test clip: 24-30% fewer keys, the real pops topped
    # out at 0.7 instead of 1.2, and the smoothed error looked the same
    POP_MODE = "motion"
    # few plain prune passes, more slide rounds. sliding opens up removals the
    # prune can't find on its own, so 2+6 ends with fewer keys than 6+4, and
    # it's quicker too
    PRUNE_PASSES = 2
    SLIDE_PASSES = 6
    # timeline layout: find the frames the per pose way (fewest frames the
    # whole body can live on), then let every curve drop what it doesn't
    # need on them. off: pick the frames up front from the curves alone
    TIMELINE_POSES = True
    # how the timeline thins the poses: "ROW" keeps every curve of a bone on
    # the same frames (a clean row per bone under the main row), "CURVE"
    # lets each curve go its own way (fewest keys, messier rows)
    THIN_GROUPS = "ROW"
    # last step: every key refits where it stands (no moving, no dropping)
    # and takes any gain over half a percent. same keys, less drift
    SETTLE_PASSES = 2
    SETTLE_GAIN = 0.995

    def __init__(self, rig, x, base, channels, share=0.5, mu=0.01,
                 max_rounds=16, sweeps=2, per_run=3, progress=None, layout="CURVE",
                 handles="FITTED", prune=True, bone_rows=None):
        # base is per bone [loc, rot, scale] arrays over the whole grid, with
        # everything we're not cleaning already filled in. call set_goal
        # before run()
        #
        # layout is CURVE (every curve picks its own frames), BONE (a bone's
        # channels share frames), TIMELINE (per curve, but only on one
        # shared list of frames) or POSE (every moving curve on the same
        # frames). handles is FITTED or AUTO (solved for blender's auto
        # clamped handles)
        self.rig = rig
        self.x = np.asarray(x, dtype=float)
        self.n = len(self.x)
        self.channels = list(channels)
        self.allowed = None
        self.share = share
        self.mu = mu
        self.max_rounds = max_rounds
        self.sweeps = sweeps
        self.per_run = per_run
        self.progress = progress
        self.worst = 0.0

        self.cur = [[np.array(v, dtype=float) for v in b] for b in base]
        self._slot = {"loc": 0, "rot": 1, "scale": 2}
        for c in self.channels:
            self._put(c, self._padded(c, c.target))
        self.target_pose = rig.pose(*self._split())
        self.T = self.target_pose.points

        # depth order, roots first. that way a parent settles before its kids
        # start trying to cover for it
        self.channels.sort(key=lambda c: rig.depth(c.bone))
        self.by_bone = {}
        for c in self.channels:
            self.by_bone.setdefault(c.bone, []).append(c)

        # key groups: channels that share their key frames. per bone when
        # shared (only the movable ones, and only if they cover the same
        # frames). otherwise every curve is on its own
        self.prune = prune
        self.layout = layout
        if bone_rows is not None:
            self.THIN_GROUPS = "ROW" if bone_rows else "CURVE"
        self.handles = handles
        self.auto_mode = handles == "AUTO"
        self.frames = None       # when set, new keys go on these frames if they can
        self.timeline = None     # the frames that ended up with keys (TIMELINE)
        self.auto_keys = 0
        self._win = {}           # per-stretch values for _plan, see there
        self._fails = {}         # (group, keys around it) -> how badly a removal failed
        self._make_groups(layout)

    def _make_groups(self, layout):
        # POSE: every movable curve together. BONE: per bone and slot (its
        # rotation is one key). ROW: per bone, every slot, so the bone's row
        # in the dope sheet is one clean set of keys. else every curve alone
        shared = layout == "BONE"
        poses = layout == "POSE"
        rows = layout == "ROW"
        gmap = {}
        for c in self.channels:
            if poses and c.movable:
                key = ("pose", c.lo, c.hi)
            elif rows and c.movable:
                key = (c.bone, c.lo, c.hi)
            elif shared and c.movable:
                key = (c.bone, c.slot, c.lo, c.hi)
            else:
                key = ("solo", id(c))
            gmap.setdefault(key, []).append(c)
        self.groups = list(gmap.values())
        self._group_of = {id(c): g for g in self.groups for c in g}
        # both of these are keyed by id() of groups, which can come back on
        # new lists once the old ones are gone
        self._win.clear()
        self._fails.clear()

        # the skin points a group can move. one bone: that bone's points. a
        # pose group spans the whole rig, so it's every point any of its
        # bones moves, and each curve remembers which rows of that are its own
        self._gsub = {}
        self._rows = {}
        for g in self.groups:
            bones = sorted({c.bone for c in g})
            if len(bones) == 1:
                self._gsub[id(g)] = self.rig.sub_points[bones[0]]
                for c in g:
                    self._rows[id(c)] = slice(None)
                continue
            sub = np.unique(np.concatenate([self.rig.sub_points[b] for b in bones]))
            self._gsub[id(g)] = sub
            for c in g:
                self._rows[id(c)] = np.searchsorted(sub, self.rig.sub_points[c.bone])

    def set_goal(self, points, allowed):
        # where every skin point should be on every frame (the target pose,
        # maybe with feet snapped onto their contact lines), and how far each
        # one may drift. both are (points, frames) in armature space
        self.T = np.asarray(points, dtype=float)
        self.allowed = np.maximum(np.asarray(allowed, dtype=float), 1e-9)
        # the target's own acceleration, and the biggest it gets within two
        # frames, for the "motion" bend check
        T = self.T
        self._accT = T[:, 2:] - 2.0 * T[:, 1:-1] + T[:, :-2]
        mag = _norm(self._accT)
        pad = np.pad(mag, ((0, 0), (2, 2)), mode="edge")
        self._accW = np.max([pad[:, i:i + mag.shape[1]] for i in range(5)], axis=0)

    # --- plumbing ----------------------------------------------------------

    def _padded(self, c, values):
        out = np.empty(self.n)
        out[:c.lo] = values[0]
        out[c.lo:c.hi] = values
        out[c.hi:] = values[-1]
        return out

    def _put(self, c, full):
        self.cur[c.bone][self._slot[c.slot]][:, c.comp] = full

    def _split(self):
        return ([b[0] for b in self.cur], [b[1] for b in self.cur], [b[2] for b in self.cur])

    def _jac(self, pose, c):
        return self.rig.jacobian(pose, c.bone, self.cur[c.bone], c.slot, c.comp)

    def _tick(self, done, total):
        if self.progress:
            self.progress(done, total)

    # --- step 0: put locked contacts exactly on their lines -----------------

    def lock_contacts(self, goal, lockw, touching, iters=8):
        # goal is (points, frames, 3): where the locked points should be.
        # lockw is (points, frames): how much of the lock is in effect (1 on a
        # plant, fading at the edges). touching is (points,): which points
        # ever touch the floor, so the limb climb knows where to stop
        #
        # solve, then check every plant against the smoothed motion it
        # replaced (what the solve aims for without a lock). raw isn't the bar,
        # it's jittery, so a lock could slide more than the smoothed foot and
        # still beat it. two rounds of checks:
        #
        # a plant whose own lock left it less straight gets dropped, and the
        # limb is solved again without it
        #
        # a plant that still came out worse after that got dragged: the heel's
        # lock straightened the heel and pulled the toe along. dropping the
        # toe's lock doesn't help with that, so it gets held instead: its goal
        # becomes its smoothed path, and the bone can turn a bit to manage it.
        # on the test clip that took the mean slide on the planted stretches
        # from 2.4 mm to 2.0. (tried giving the whole leg back to the smoothed
        # motion when a plant gets dragged: fixes that plant, but throws away
        # every good lock around it, mean went up to 2.8)
        before = self.T.copy()
        saved = [c.target.copy() for c in self.channels]
        goal = np.array(goal, dtype=float)
        lockw = lockw.copy()
        plants = [(p, a, b) for p in range(lockw.shape[0])
                  for a, b in _runs(lockw[p] >= 1.0 - 1e-9) if b - a >= 3]
        worse = lambda p, a, b: _off_line(self.T[p, a:b]) > 1.05 * _off_line(before[p, a:b]) + 1e-9
        held, dropped, rounds = set(), 0, 0
        for _ in range(10):
            self._lock_once(goal, lockw, touching, iters)
            mine = [pl for pl in plants if (lockw[pl[0], pl[1]:pl[2]] >= 1.0 - 1e-9).all() and worse(*pl)]
            if mine:
                for p, a, b in mine:
                    lockw[p, max(0, a - 3):b + 3] = 0.0
                dropped += len(mine)
                self._restore_targets(saved)
                continue
            drag = [pl for pl in plants if pl not in held and worse(*pl)]
            if drag and rounds < 2:
                rounds += 1
                for p, a, b in drag:
                    held.add((p, a, b))
                    lo, hi = max(0, a - 3), min(self.n, b + 3)
                    goal[p, lo:hi] = before[p, lo:hi]
                    lockw[p, lo:hi] = self.HELD
                self._restore_targets(saved)
                continue
            _log(f"contact lock: {len(plants)} plants, {dropped} dropped, {len(held)} held")
            return self.T
        # still not clean after a few tries: give up on locking this group
        self._restore_targets(saved)
        _log("contact lock: gave up, plants left raw")
        return self.T

    def _restore_targets(self, saved):
        for c, t in zip(self.channels, saved):
            c.target[:] = t
            self._put(c, self._padded(c, c.target))
        self.target_pose = self.rig.pose(*self._split())
        self.T = self.target_pose.points

    def _lock_once(self, goal, lockw, touching, iters=8):
        # the ik bit. moving the target point isn't enough, the curves have to
        # actually put it there. so per frame we run damped least squares on
        # the limb: nudge the rotations of the bones from the contact up to
        # (not including) the first bone that also carries another limb's
        # contact (the hips, for a leg), until the locked points sit on their
        # lines. that edits the curve targets, so everything after just follows
        rig = self.rig
        contact_bones = set(rig.point_bone[touching].tolist())
        subset = [set(t.tolist()) for t in rig.subtree]

        def chain_of(b):
            # keep climbing until the next bone up also has a contact from a
            # different branch (the other leg). contacts on bones along our own
            # path don't count, because fbx tails put "contacts" on shins
            chain, top, a = [b], b, rig.parents[b]
            while a >= 0 and len(chain) < 5:
                if (subset[a] - subset[top] - {a}) & contact_bones:
                    break
                chain.append(a)
                top, a = a, rig.parents[a]
            return tuple(chain)

        # one group per limb (keyed by the top bone), so the heel and the toe
        # of the same foot get solved together instead of fighting each other
        groups, chains = {}, {}
        for p in np.nonzero((lockw > 0.0).any(axis=1))[0]:
            ch = chain_of(int(rig.point_bone[p]))
            groups.setdefault(ch[-1], []).append(int(p))
            chains.setdefault(ch[-1], set()).update(ch)

        for top, locked in groups.items():
            chain = chains[top]
            chans = [c for c in self.channels if c.bone in chain and c.slot == "rot" and c.movable]
            if not chans:
                continue
            # every skin point on the limb takes part. bones with a locked point
            # get a rigid goal (see _rigid_goals). everything else on the limb
            # holds where it was, so the knee doesn't wander off
            pts = rig.sub_points[top]
            want, wfull = self._rigid_goals(goal, lockw, pts)
            frames = np.nonzero((wfull > self.HOLD_WEIGHT).any(axis=0))[0]
            want = want[:, frames]
            wmask = wfull[:, frames]
            count = len(chans)
            for _ in range(iters):
                pose = rig.pose(*self._split())
                r = (want - pose.points[pts][:, frames]) * wmask[..., None]
                if np.abs(r).max() < 1e-9:
                    break
                Jm = np.zeros((len(frames), 3 * len(pts), count))
                for k, c in enumerate(chans):
                    J = self._jac(pose, c)
                    sub = rig.sub_points[c.bone]
                    at = np.minimum(np.searchsorted(sub, pts), len(sub) - 1)
                    for j in np.nonzero(sub[at] == pts)[0]:
                        Jm[:, 3 * j:3 * j + 3, k] = J[at[j], frames] * wmask[j][:, None]
                rv = r.transpose(1, 0, 2).reshape(len(frames), -1)
                jtj = np.einsum("fai,faj->fij", Jm, Jm)
                jtr = np.einsum("fai,fa->fi", Jm, rv)
                lam = 1e-4 * np.trace(jtj, axis1=1, axis2=2)[:, None, None] / count + 1e-12
                delta = np.linalg.solve(jtj + lam * np.eye(count), jtr[..., None])[..., 0]
                for k, c in enumerate(chans):
                    fr = frames - c.lo
                    ok = (fr >= 0) & (fr < len(c.target))
                    c.target[fr[ok]] += delta[ok, k]
                    self._put(c, self._padded(c, c.target))
            _log(f"  limb {rig.names[top]}: {len(chans)} curves, {len(locked)} locked points, "
                 f"{len(frames)} frames")

        self.target_pose = rig.pose(*self._split())
        self.T = self.target_pose.points

    @staticmethod
    def _kabsch(w, src, dst, pivot_src=None, pivot_dst=None, turn=None, max_angle=None):
        # best rotation R and shift t (x -> R x + t) taking the weighted src
        # points onto dst, batched over frames. w (k, F), src/dst (k, F, 3).
        # with pivots given, the pivot is pinned (pivot_src lands exactly on
        # pivot_dst) and only the rotation around it is free.
        cnt = w.sum(axis=0)
        if pivot_src is None:
            cs = np.einsum("kf,kfi->fi", w, src) / np.maximum(cnt, 1e-30)[:, None]
            cd = np.einsum("kf,kfi->fi", w, dst) / np.maximum(cnt, 1e-30)[:, None]
            need = 3
        else:
            cs, cd, need = pivot_src, pivot_dst, 2
        H = np.einsum("kf,kfi,kfj->fij", w, src - cs, dst - cd)
        U, S, Vt = np.linalg.svd(H)
        V = Vt.transpose(0, 2, 1)
        d = np.sign(np.linalg.det(V @ U.transpose(0, 2, 1)))
        D = np.broadcast_to(np.eye(3), H.shape).copy()
        D[:, 2, 2] = np.where(d == 0, 1.0, d)
        R = V @ D @ U.transpose(0, 2, 1)
        # too few points, or all on one line: the twist isn't pinned down,
        # so don't turn at all, just shift
        weak = (cnt < need) | (S[:, 1] < 1e-2 * np.maximum(S[:, 0], 1e-30))
        if turn is not None:
            weak |= ~turn
        R[weak] = np.eye(3)
        if max_angle is not None:
            # a few points close together can ask for a big turn to fix a
            # small disagreement, and the far end of the bone (or the whole
            # leg above a foot) swings for it. cap it.
            v = _rot_log(R)
            ang = np.linalg.norm(v, axis=1)
            big = ang > max_angle
            if big.any():
                R[big] = _rot_exp(v[big] * (max_angle / ang[big])[:, None])
        t = cd - np.einsum("fij,fj->fi", R, cs)
        return R, t

    FREEZE_ANGLE = np.radians(2.5)   # a bone that turns less than this while planted is frozen
    # most a partly planted bone may turn to meet its lines. 4 measured best:
    # 2.5 left more slide (2.2 mm mean), 6 no better than 4 and the odd
    # dragged toe got worse
    TURN_CAP = np.radians(4.0)
    HOLD_WEIGHT = 2.0                # how hard a bone that isn't locked is held in place
    # lock weight for a point held on its smoothed path (see lock_contacts).
    # just under 1, so it counts for turning the bone but never freezes it
    HELD = 0.999
    LOCK_WEIGHT = 10.0               # how hard a locked point is pulled onto its line

    def _rigid_goals(self, goal, lockw, pts, ease=3):
        # every locked point has its own straight line. but points on the same
        # bone can't move independently, a foot is rigid. if you chase each
        # line on its own, the targets disagree with each other, and the solve
        # compromises by bending the whole leg. so:
        #
        # two cases per bone and frame:
        #
        # fully planted (3+ of its points locked): the bone freezes. it keeps
        # one orientation for the whole plant (the average of its raw
        # orientations, projected back onto a rotation), and its head moves on
        # a straight line (least squares through the raw head path, or wherever
        # the parent put it if the parent is planted too). every point on the
        # bone then runs on exactly parallel lines. no slide, no wobble, and
        # still rigid. the frames either side blend the correction out, in
        # rotation space so nothing shears
        #
        # partly planted (heel down, toe coming up): per frame, the rigid motion
        # that gets the locked points closest to their lines (kabsch). a child
        # of a moved bone can only turn around where the parent put its head,
        # so the joint can't get pulled apart
        #
        # bones with nothing locked just ride along with their parent
        rig = self.rig
        T = self.T
        n = self.n
        mask = lockw > 0.0
        full = lockw >= 1.0 - 1e-9
        firm = lockw >= self.HELD - 1e-9
        want = T[pts].copy()
        weight = np.full((len(pts), n), self.HOLD_WEIGHT)
        owner = rig.point_bone[pts]
        owners = set(owner.tolist())
        eye = np.broadcast_to(np.eye(3), (n, 3, 3))
        W = self.target_pose.W
        motion = {}                                   # bone -> (R, t, moved)
        for b in sorted(owners | set(rig.subtree[int(owner.min())].tolist())):
            p = rig.parents[b]
            if b not in owners and p not in motion:
                continue
            if p in motion:
                R, t, moved = (m.copy() for m in motion[p])
            else:
                R, t, moved = eye.copy(), np.zeros((n, 3)), np.zeros(n, dtype=bool)
            pmoved = moved.copy()
            rows = np.nonzero(owner == b)[0]
            if rows.size:
                m = mask[pts[rows]]
                head = W[b][:, :3, 3]
                frames = np.nonzero(m.any(axis=0))[0]
                if frames.size:
                    # partly planted, frame by frame
                    w = lockw[pts[rows]][:, frames]
                    src = T[pts[rows]][:, frames]
                    dst = goal[pts[rows]][:, frames]
                    carried = pmoved[frames]
                    # turning is only allowed where enough of the bone is
                    # properly planted, not on the fade frames
                    turn = firm[pts[rows]][:, frames].sum(axis=0) >= 3
                    Rf, tf = self._kabsch(w, src, dst, turn=turn, max_angle=self.TURN_CAP)
                    if carried.any():
                        h2 = np.einsum("fij,fj->fi", R[frames], head[frames]) + t[frames]
                        turn2 = firm[pts[rows]][:, frames].sum(axis=0) >= 2
                        Rp, tp = self._kabsch(w, src, dst, head[frames], h2, turn=turn2,
                                              max_angle=self.TURN_CAP)
                        Rf[carried], tf[carried] = Rp[carried], tp[carried]
                    R[frames], t[frames] = Rf, tf
                    moved[frames] = True
                    weight[rows[:, None], frames[None, :]] = np.where(w > 0, self.LOCK_WEIGHT, 3.0)

                # fully planted stretches override that
                planted = full[pts[rows]].sum(axis=0) >= min(3, len(rows))
                for a, e in _runs(planted):
                    if e - a < 2:
                        continue
                    F = np.arange(a, e)
                    Rb = _nearest_rotation(W[b][F, :3, :3])
                    Rbar = _nearest_rotation(Rb.sum(axis=0))
                    # only freeze it if it really was holding still. a foot
                    # rolling onto its toes can have all its points low and
                    # slow, but it's turning, and freezing that kills the roll
                    spread = np.linalg.norm(_rot_log(Rbar[None] @ Rb.transpose(0, 2, 1)), axis=1)
                    if spread.max() > self.FREEZE_ANGLE:
                        continue
                    if pmoved[F].any():
                        # the parent decided where our head goes
                        h2 = np.einsum("fij,fj->fi", motion[p][0][F], head[F]) + motion[p][1][F]
                    else:
                        h2 = _line_fit(head[F])
                    Rc = Rbar[None] @ Rb.transpose(0, 2, 1)
                    R[F] = Rc
                    t[F] = h2 - np.einsum("fij,fj->fi", Rc, head[F])
                    moved[F] = True
                    weight[rows[:, None], F[None, :]] = self.LOCK_WEIGHT
                    # fade the correction out either side, pivoting on the head
                    for edge, step in ((a, -1), (e - 1, 1)):
                        wv = _rot_log(Rc[[edge - a]])[0]
                        dh = h2[edge - a] - head[edge]
                        for j in range(1, ease + 1):
                            f = edge + step * j
                            if not (0 <= f < n) or planted[f] or pmoved[f]:
                                continue
                            fade = 1.0 - j / (ease + 1.0)
                            fade = fade * fade * (3.0 - 2.0 * fade)
                            Rf = _rot_exp((fade * wv)[None])[0]
                            R[f] = Rf
                            t[f] = head[f] + fade * dh - Rf @ head[f]
                            moved[f] = True
                            weight[rows, f] = np.maximum(weight[rows, f], 3.0)

                go = np.nonzero(moved)[0]
                X = T[pts[rows]][:, go]
                want[rows[:, None], go[None, :]] = np.einsum("fij,kfj->kfi", R[go], X) + t[go]
                weight[rows[:, None], go[None, :]] = np.maximum(weight[rows[:, None], go[None, :]],
                                                               max(3.0, self.HOLD_WEIGHT))
            motion[b] = (R, t, moved)
        return want, weight

    # --- step 1: per-frame tolerances from the body --------------------------

    def _initial_tolerances(self):
        rig = self.rig
        # how many curves can push each point around. the budget for a point
        # gets split between them. it's a sqrt-ish split because their errors
        # mostly don't line up (and the check afterwards catches it when they do)
        per_bone = np.zeros(len(rig.names))
        for c in self.channels:
            if c.movable:
                per_bone[c.bone] += 1
        reach = np.array([per_bone[rig.ancestors(b)].sum() for b in range(len(rig.names))])
        split = np.maximum(reach[rig.point_bone], 1.0) ** self.share

        pose = self.target_pose
        for i, c in enumerate(self.channels):
            sub = rig.sub_points[c.bone]
            J = _norm(self._jac(pose, c))              # (points, frames)
            budget = self.allowed[sub] / (split[sub][:, None] * np.maximum(J, 1e-12))
            tol = budget.min(axis=0)[c.lo:c.hi]
            c.tol = np.clip(tol, 1e-7, c.cap)
            self._tick(i, len(self.channels))

    def _reduce(self, g, allowed=None):
        c0 = g[0]
        xs = self.x[c0.lo:c0.hi]
        if len(g) == 1 and self.auto_mode:
            c0.keys, _ = core.reduce_auto(xs, c0.target, c0.tol, keep_extremes=c0.extremes,
                                          allowed=allowed, flat=c0.flat)
        elif len(g) == 1:
            # early pins only, see core.reduce_keys
            c0.keys, _ = core.reduce_keys(xs, c0.target, c0.tol, keep_extremes=c0.extremes,
                                          allowed=allowed, both_pins=False)
        else:
            ks, _ = core.reduce_shared(xs, np.array([c.target for c in g]),
                                       np.array([c.tol for c in g]), both_pins=False)
            for c, k in zip(g, ks):
                if self.auto_mode and len(k) >= 2:
                    # no shared auto reducer, so take the fitted frames and let
                    # the repair add whatever the auto curves need on top
                    auto = np.ones(len(k), dtype=bool)
                    curve = core.AutoCurve(xs, k.x, auto, c.flat)
                    v, m = core.fit_auto(curve, c.target, k.v, k.m, ~np.isfinite(k.val_pin),
                                         weights=1.0 / (c.tol * c.tol))
                    k = core.Keys(k.idx, k.x, v, m, k.val_pin, np.full(len(k), np.nan), auto, c.flat)
                c.keys = k
        for c in g:
            c.keys.flat = c.flat
            c.fit = self._padded(c, c.keys.eval(xs))
            self._put(c, c.fit)

    # --- checking ----------------------------------------------------------

    def _evaluate(self):
        pose = self.rig.pose(*self._split())
        E = pose.points - self.T
        ratio = _norm(E) / self.allowed
        return pose, E, ratio

    def _involved(self, ratio):
        bad_bones = np.unique(self.rig.point_bone[(ratio > 1.0).any(axis=1)])
        ups = set()
        for b in bad_bones:
            ups.update(self.rig.ancestors(int(b)))
        return [c for c in self.channels if c.movable and c.bone in ups]

    # --- step 2: joint refit -------------------------------------------------
    #
    # the thing we minimise is only the error *over budget*: the sum over every
    # skin point and frame of max(0, ratio - aim)^2, with aim a bit under 1 for
    # some margin. plain least squares would happily push a hundred points
    # slightly over just to pull one big one in, which is the opposite of what
    # we want. as a gauss-newton step that works out to: points over aim get
    # their error shrunk back to aim, and points under aim get left alone
    # (small weight, nothing to fix)

    AIM = 0.85

    def _hinge(self, E, sub=None):
        a = self.allowed if sub is None else self.allowed[sub]
        r = _norm(E) / a
        return float((np.maximum(r - self.AIM, 0.0) ** 2).sum())

    def _pull(self, E, sub):
        # per point/frame weight, and the bit of the error we want gone
        a = self.allowed[sub]
        r = _norm(E[sub]) / a
        over = r > self.AIM
        w = np.where(over, 1.0, 0.02) / (a * a)
        shrink = np.where(over, 1.0 - self.AIM / np.maximum(r, 1e-12), 0.0)
        return w, E[sub] * shrink[..., None]

    def _refit(self, chans, pose, E):
        for c in chans:
            sub = self.rig.sub_points[c.bone]
            J = self._jac(pose, c)
            w, R = self._pull(E, sub)
            if not (w > 1.0 / (self.allowed[sub] ** 2) * 0.5).any():
                continue  # nothing of this curve's is over aim
            s = np.einsum("pn,pnk,pnk->n", w, J, J)
            g = -np.einsum("pn,pnk,pnk->n", w, J, R)

            sl = slice(c.lo, c.hi)
            reg = self.mu / (c.tol * c.tol)
            wt = s[sl] + reg
            z = c.fit[sl] + (g[sl] + reg * (c.target - c.fit[sl])) / wt
            xs = self.x[sl]
            k = c.keys
            try:
                v, m, curve = self._fit(c, xs, z, wt)
            except np.linalg.LinAlgError:
                continue
            new = self._padded(c, self._curve(c, xs, v, m, curve))
            dy = new - c.fit

            # only take the step if it actually helps (on the linear model),
            # halving it a few times if the full step overshoots. fitted keys
            # are linear so the half step is just half of dy. auto ones get
            # evaluated for real, the clamping isn't linear
            before = self._hinge(E[sub], sub)
            step = 1.0
            for _ in range(4):
                vv, mm = k.v + step * (v - k.v), k.m + step * (m - k.m)
                if curve is not None and step < 1.0:
                    new = self._padded(c, curve.eval(vv, mm))
                elif curve is None:
                    new = c.fit + step * dy
                trial = E[sub] + J * (new - c.fit)[None, :, None]
                if self._hinge(trial, sub) < before:
                    break
                step *= 0.5
            else:
                continue
            E[sub] = trial
            k.v, k.m = vv, mm
            c.fit = new
            self._put(c, c.fit)

    def _fit(self, c, xs, z, wt):
        # least squares for one whole curve, keys where they are. gives back
        # (values, slopes, the AutoCurve or None for plain fitted keys)
        k = c.keys
        if not _has_auto(k):
            v, m = core.fit_keys(xs, z, k.idx, k.val_pin, k.slope_pin, weights=wt)
            return v, m, None
        curve = core.AutoCurve(xs, k.x, k.auto, k.flat)
        v, m = core.fit_auto(curve, z, k.v, k.m, ~np.isfinite(k.val_pin), weights=wt,
                             free_m=~np.isfinite(k.slope_pin))
        return v, m, curve

    def _curve(self, c, xs, v, m, curve=None):
        if curve is None:
            return core.evaluate(xs, c.keys.x, v, m)
        return curve.eval(v, m)

    def _snapshot(self):
        return [(c.keys.idx.copy(), c.keys.x.copy(), c.keys.v.copy(), c.keys.m.copy(),
                 c.keys.val_pin.copy(), c.keys.slope_pin.copy(),
                 None if c.keys.auto is None else c.keys.auto.copy(), c.keys.flat, c.fit.copy())
                for c in self.channels]

    @staticmethod
    def _unpack(entry):
        idx, x, v, m, vp, sp, au, fl, fit = entry
        return (core.Keys(idx.copy(), x.copy(), v.copy(), m.copy(), vp.copy(), sp.copy(),
                          None if au is None else au.copy(), fl), fit.copy())

    def _restore(self, snap):
        for c, entry in zip(self.channels, snap):
            c.keys, c.fit = self._unpack(entry)
            self._put(c, c.fit)

    def _restore_some(self, snap, chans):
        # put the snapshot back for these channels, and for everyone sharing keys with them
        want = set()
        for c in chans:
            want.update(id(cc) for cc in self._group_of[id(c)])
        for c, entry in zip(self.channels, snap):
            if id(c) in want:
                c.keys, c.fit = self._unpack(entry)
                self._put(c, c.fit)

    # --- step 3: keys where they help most ---------------------------------

    def _insert(self, chans, pose, E, ratio):
        viol = ratio > 1.0
        union = viol.any(axis=0)
        runs = _runs(union)
        involved = {id(c) for c in chans}

        # gains add up across a group. a key frame on a bone lets all of its
        # channels move there at once
        #
        # a curve with auto keys has a second option: flip the keys around
        # the bad frame to fitted tangents. that's what happens when there's
        # no room for a new key there
        offers = {}
        seen = set()
        for c in chans:
            g = self._group_of[id(c)]
            if id(g) in seen:
                continue
            seen.add(id(g))
            c0 = g[0]
            if not viol[self._gsub[id(g)]].any():
                continue
            pulls = {}
            total = np.zeros(self.n)
            for cc in g:
                if id(cc) not in involved:
                    continue
                if cc.bone not in pulls:
                    pulls[cc.bone] = self._pull(E, self.rig.sub_points[cc.bone])
                w, R = pulls[cc.bone]
                J = self._jac(pose, cc)
                s_ = np.einsum("pn,pnk,pnk->n", w, J, J)
                g_ = -np.einsum("pn,pnk,pnk->n", w, J, R)
                total += np.where(union, g_ * g_ / np.maximum(s_, 1e-30), 0.0)
            total[:c0.lo] = 0.0
            total[c0.hi:] = 0.0
            free = total.copy()
            free[c0.keys.idx + c0.lo] = 0.0        # already a key there
            flippable = any(_has_auto(cc.keys) for cc in g)
            for r, (a, b) in enumerate(runs):
                seg = total[a:b]
                if not seg.size or seg.max() <= 0.0:
                    continue
                fs = free[a:b]
                if self.frames is not None:
                    # timeline: stick to the picked frames, unless none of
                    # them can help here
                    on = fs * self.frames[a:b]
                    if on.max() > 0.0:
                        fs = on
                if fs.max() > 0.0:
                    offers.setdefault(r, []).append((float(fs.max()), "key", a + int(fs.argmax()), g))
                    continue
                if flippable:
                    offers.setdefault(r, []).append((float(seg.max()), "flip", a + int(seg.argmax()), g))

        added = 0
        for r, lst in offers.items():
            lst.sort(key=lambda t: -t[0])
            best = lst[0][0]
            for gain, kind, f, g in lst[:self.per_run]:
                if gain < 0.2 * best:
                    break
                if kind == "key":
                    for cc in g:
                        self._add_key(cc, f - cc.lo)
                    added += 1
                elif any([self._flip(cc, f) for cc in g]):
                    added += 1
        return added

    def _flip(self, c, f):
        # the auto keys either side of frame f become fitted keys, starting
        # from the tangent blender gave them so the curve barely moves
        k = c.keys
        if not _has_auto(k) or len(k) < 2:
            return False
        i = f - c.lo
        s = int(np.clip(np.searchsorted(k.idx, i, side="right") - 1, 0, len(k) - 2))
        cand = []
        for pick in ((s, s + 1), (s - 1, s + 2)):
            cand = [j for j in pick if 0 <= j < len(k) and k.auto[j]]
            if cand:
                break
        if not cand:
            return False
        xs = self.x[c.lo:c.hi]
        curve = core.AutoCurve(xs[:1], k.x, k.auto, k.flat)
        hly, hry = curve.handles_y(k.v, k.m)
        m = k.m.copy()
        auto = k.auto.copy()
        for j in cand:
            m[j] = (hry[j] - k.v[j]) / max(float(curve.off_r[j]), 1e-12)
            auto[j] = False
        c.keys = core.Keys(k.idx, k.x, k.v, m, k.val_pin, k.slope_pin, auto, k.flat)
        c.fit = self._padded(c, c.keys.eval(xs))
        self._put(c, c.fit)
        return True

    def _add_key(self, c, i):
        k = c.keys
        if i in set(k.idx.tolist()):
            return
        xs = self.x[c.lo:c.hi]
        # drop the key onto the curve exactly as it is right now (value and
        # slope), so nothing changes until the next refit gives it something
        # to do. with auto keys around it does change a bit (the neighbours'
        # tangents now see the new key), so the fit gets redone
        t = xs[i]
        e = 1e-3
        v, lo, hi = k.eval(np.array([t, t - e, t + e]))
        m = float((hi - lo) / (2 * e))
        at = int(np.searchsorted(k.idx, i))
        auto = None if k.auto is None else np.insert(k.auto, at, True)
        c.keys = core.Keys(np.insert(k.idx, at, i), np.insert(k.x, at, t),
                           np.insert(k.v, at, float(v)), np.insert(k.m, at, m),
                           np.insert(k.val_pin, at, np.nan), np.insert(k.slope_pin, at, np.nan),
                           auto, k.flat)
        if _has_auto(c.keys):
            c.fit = self._padded(c, c.keys.eval(xs))
            self._put(c, c.fit)

    # --- step 4: pose-space prune -------------------------------------------

    def _prune_pose(self):
        pose, E, _ = self._evaluate()
        removed = 0
        # densest groups first. they're the likeliest to be over-keyed
        order = sorted((g for g in self.groups if all(c.movable for c in g)),
                       key=lambda g: -len(g[0].keys) / max(1, g[0].hi - g[0].lo))
        for g in order:
            c0 = g[0]
            if len(c0.keys) < 3:
                continue
            sub = self._gsub[id(g)]
            self._win.clear()
            self._gacc = (self._accT[sub], self._accW[sub])
            Js = [self._jac(pose, c) for c in g]
            Esub = E[sub]
            Asub = self.allowed[sub]
            j = 1
            while j < len(c0.keys) - 1:
                if self._drop_or_merge(g, Js, Esub, Asub, j):
                    removed += 1
                else:
                    j += 1
            E[sub] = Esub
        return removed

    # --- step 4b: slide keys -------------------------------------------------
    #
    # greedy insertion drops a key on the worst frame, which is rarely the
    # best frame for it once its neighbours exist. so every key gets to try a
    # frame or two either way (and staying put), its neighbours refit around
    # it, and it goes wherever the body error in that stretch comes out
    # lowest. same bend guard and budget check as the prune. a key that moved
    # to a better spot often lets the prune after it take out a neighbour

    SLIDE_GAIN = 0.97   # has to beat the current error by 3%, or it's churn
    SLIDE_REACH = 2     # how many frames a key may move each way per pass
    DROP_REACH = 2      # keys either side that get refit when one is dropped
    # a key that failed by a lot last time, with the same keys around it, gets
    # skipped. measured on the test clip: none of ~14k such retries from 2 up
    # ever won. (1.5 skips twice as many, but the few it loses snowball into
    # 2% more keys)
    SKIP_SCORE = 2.0

    def _settle(self, t0):
        # the slide only takes a refit that wins by 3%, so it doesn't churn.
        # that leaves some easy error on the table. here every key just refits
        # in place and anything over half a percent counts
        for p in range(self.SETTLE_PASSES):
            snap = self._snapshot()
            self._slide_pose(reach=0, gain=self.SETTLE_GAIN)
            worst = self._repair(t0, f"settle {p}")
            if worst > 1.0 + 1e-6:
                self._restore(snap)
                _, _, ratio = self._evaluate()
                self.worst = float(ratio.max()) if ratio.size else 0.0
                _log(f"settle {p}: couldn't hold it, undone")
                return
            _log(f"settle {p}: keys {self._keys()} worst {worst:.2f} t {time.time() - t0:.1f}s")

    def _slide_pose(self, reach=None, gain=None):
        pose, E, _ = self._evaluate()
        moved = 0
        for g in self.groups:
            c0 = g[0]
            if not all(c.movable for c in g) or len(c0.keys) < 3:
                continue
            sub = self._gsub[id(g)]
            self._win.clear()
            self._gacc = (self._accT[sub], self._accW[sub])
            Js = [self._jac(pose, c) for c in g]
            Esub = E[sub]
            Asub = self.allowed[sub]
            r = reach
            if r is None:
                r = 1 if any(_has_auto(c.keys) for c in g) else self.SLIDE_REACH
            for j in range(1, len(c0.keys) - 1):
                if self._locked(g, j) or any(np.isfinite(c.keys.val_pin[j]) for c in g):
                    continue
                if self._slide(g, Js, Esub, Asub, j, r, gain):
                    moved += 1
            E[sub] = Esub
        return moved

    def _slide(self, g, Js, Esub, Asub, j, reach, gain=None):
        c0 = g[0]
        k = c0.keys
        n = len(k)
        lo_i, hi_i = max(j - 2, 0), min(j + 2, n - 1)
        f0, fa, fb = int(k.idx[j]), int(k.idx[j - 1]), int(k.idx[j + 1])
        # staying put (just the refit) is one of the options
        options = [(set(), [])]
        for f in range(f0 - reach, f0 + reach + 1):
            if f == f0 or not fa < f < fb:
                continue
            if self.frames is not None and not self.frames[f + c0.lo]:
                continue
            options.append(({j}, [f]))
        best, old = None, None
        for drop, add in options:
            score, plan = self._plan(g, Js, Esub, Asub, lo_i, hi_i, drop, add)
            if plan is None or score > 1.0:
                continue
            if old is None:
                old = self._slide_cost(Esub, Asub, plan[0])
            e = self._slide_cost(Esub, Asub, plan[0], plan[3])
            if best is None or e < best[0]:
                best = (e, plan, bool(add))
        if best is None or best[0] >= (self.SLIDE_GAIN if gain is None else gain) * old:
            return False
        self._commit(g, Esub, best[1])
        return best[2]

    def _slide_once(self, t0, label):
        # one slide pass and the patch after it. undone if it can't hold the budget
        before = self._keys()
        snap = self._snapshot()
        moved = self._slide_pose()
        worst = self._repair(t0, label)
        if worst > 1.0 + 1e-6:
            self._restore(snap)
            _, _, ratio = self._evaluate()
            self.worst = float(ratio.max()) if ratio.size else 0.0
            _log(f"{label}: couldn't hold it, undone")
            return 0
        _log(f"{label}: {moved} moved, keys {before} -> {self._keys()} "
             f"worst {worst:.2f} t {time.time() - t0:.1f}s")
        return moved

    @staticmethod
    def _slide_cost(Esub, Asub, fr, Ew=None):
        # how bad a stretch is: sum of squared error over budget. (tried adding
        # how hard the error bends frame to frame, to go after pops. it didn't
        # touch the worst ones and let the big errors grow, so no)
        e = Esub[:, fr] if Ew is None else Ew
        return float(((_norm(e) / Asub[:, fr]) ** 2).sum())

    def _polish(self, t0, final=True):
        # slide, then prune what the better spots freed up. round and round
        # while it keeps paying. the last slide has no prune after it, so
        # whatever it gains stays as lower error instead of fewer keys.
        # (no point in that last one when another solve comes after anyway)
        for p in range(self.SLIDE_PASSES):
            before = self._keys()
            if not self._slide_once(t0, f"slide pass {p}"):
                break
            self._passes(t0, self._prune_pose, f"prune after slide {p}", self._keys, 2)
            if self._keys() >= before - max(1, before // 100):
                break   # under 1%, not worth another round
        if final:
            self._slide_once(t0, "final slide")

    def _locked(self, g, i):
        # peaks keep their key (their flat slope is pinned on purpose)
        return any(np.isfinite(c.keys.slope_pin[i]) for c in g)

    def _drop_or_merge(self, g, Js, Esub, Asub, j):
        # two ways to lose a key at j. either just drop it, or if that's too
        # much, swap it and the next one for a single key somewhere between
        # them. the second one is really knot relocation: the key that's left
        # ends up where it does the most work
        c0 = g[0]
        n = len(c0.keys)
        if self._locked(g, j):
            return False
        sig = (id(g), tuple(c0.keys.idx[max(j - 3, 0):min(j + 5, n)].tolist()))
        if self._fails.get(sig, 0.0) >= self.SKIP_SCORE:
            return False
        r = self.DROP_REACH
        score, plan = self._plan(g, Js, Esub, Asub, max(j - r, 0), min(j + r, n - 1), {j}, [])
        if score <= 1.0:
            self._commit(g, Esub, plan)
            return True
        low = score
        if j + 1 >= n - 1 or self._locked(g, j + 1):
            self._fails[sig] = low
            return False
        fa, fb = int(c0.keys.idx[j]), int(c0.keys.idx[j + 1])
        # auto curves cost about 10x more per try, so they get fewer spots
        spots = 3 if any(_has_auto(c.keys) for c in g) else 5
        cands = np.unique(np.round(np.linspace(fa, fb, min(fb - fa + 1, spots))).astype(int))
        if self.frames is not None:
            cands = cands[self.frames[cands + c0.lo]]
        best = None
        for f in cands:
            score, plan = self._plan(g, Js, Esub, Asub, max(j - r, 0), min(j + 1 + r, n - 1),
                                     {j, j + 1}, [int(f)])
            if best is None or score < best[0]:
                best = (score, plan)
        if best is not None and best[0] <= 1.0:
            self._commit(g, Esub, best[1])
            return True
        self._fails[sig] = min(low, best[0]) if best is not None else low
        return False

    def _plan(self, g, Js, Esub, Asub, lo_i, hi_i, drop, add, off=0):
        # what the body would look like if the keys strictly inside lo_i..hi_i
        # lost the ones in drop and got new ones at frames add (local to the
        # curve). the two end keys stay exactly as they are, everything between
        # gets refit towards what the body needs, and the error change goes
        # through the jacobians. score <= 1 means nothing in that stretch goes
        # over the prune aim (or gets worse where it already was)
        #
        # Js, Esub and Asub can be just a stretch of frames starting at off.
        #
        # auto keys reach further: the end keys' tangents use the values next
        # to them, so the curve changes one segment past each end too. so for
        # those the window grows by a key each side, and the curve is built
        # from one more key past that, just so the edge tangents come out right
        c0 = g[0]
        k0 = c0.keys
        nk = len(k0)
        auto = any(_has_auto(c.keys) for c in g)
        ext = 1 if auto else 0
        wl, wh = max(lo_i - ext, 0), min(hi_i + ext, nk - 1)
        kl, kh = max(lo_i - 2 * ext, 0), min(hi_i + 2 * ext, nk - 1)
        a = int(k0.idx[wl]) + c0.lo
        b = int(k0.idx[wh]) + c0.lo
        fr = slice(a, b + 1)
        wr = slice(a - off, b + 1 - off)
        frames = sorted([(int(k0.idx[i]), i) for i in range(kl, kh + 1) if i not in drop]
                        + [(f, None) for f in add])
        ftimes = np.array([f for f, _ in frames])
        xs = self.x[fr]
        # everything that only depends on the stretch of frames (not on which
        # keys are in it) is the same for every option tried on that stretch.
        # so it's worked out once and kept until something gets committed
        win = self._win.get((a, b, off))
        if win is None:
            A = Asub[:, wr]
            win = {"A": A, "inv": 1.0 / (A * A)}
            self._win[(a, b, off)] = win
        A, inv = win["A"], win["inv"]
        Ew = Esub[:, wr].copy()
        plans = []
        for ci, (c, J) in enumerate(zip(g, Js)):
            k = c.keys
            rows = self._rows[id(c)]
            ent = win.get(ci)
            if ent is None:
                Jw = J[:, wr]
                ir = inv[rows]
                s_ = np.einsum("pn,pnk,pnk->n", ir, Jw, Jw)
                loc = slice(a - c.lo, b + 1 - c.lo)
                reg = self.mu / (c.tol[loc] * c.tol[loc])
                fitw = c.fit[fr]
                pull = reg * (c.target[loc] - fitw)
                z0 = None
                if ci == 0:
                    # the first curve sees the error before anyone moved, so its
                    # target is fixed too. the rest see what the earlier ones did
                    z0 = fitw + (-np.einsum("pn,pnk,pnk->n", ir, Jw, Ew[rows]) + pull) / (s_ + reg)
                ent = (Jw, ir, s_ + reg, fitw, pull, z0)
                win[ci] = ent
            Jw, ir, wt, fitw, pull, z = ent
            if z is None:
                g_ = -np.einsum("pn,pnk,pnk->n", ir, Jw, Ew[rows])
                z = fitw + (g_ + pull) / wt
            fixed = [i is not None and (i <= lo_i or i >= hi_i) for _, i in frames]
            nv = np.array([k.v[i] if (fx or (i is not None and np.isfinite(k.val_pin[i])))
                           else np.nan for fx, (_, i) in zip(fixed, frames)])
            ns = np.array([k.m[i] if fx else (k.slope_pin[i] if i is not None else np.nan)
                           for fx, (_, i) in zip(fixed, frames)])
            au = None
            try:
                if _has_auto(k):
                    au = np.array([k.auto[i] if i is not None else True for _, i in frames])
                    kx = self.x[c.lo + ftimes]
                    curve = core.AutoCurve(xs, kx, au, k.flat)
                    if kl > 0:
                        curve._ends[0] = False
                    if kh < nk - 1:
                        curve._ends[-1] = False
                    # free values start where the curve is right now: a
                    # key's own value, or the fitted curve on a new frame
                    now = np.array([k.v[i] if i is not None else c.fit[c.lo + f]
                                    for f, i in frames])
                    v0 = np.where(np.isfinite(nv), nv, now)
                    m0 = np.array([k.m[i] if i is not None else 0.0 for _, i in frames])
                    m0 = np.where(np.isfinite(ns), ns, m0)
                    fv, fm = core.fit_auto(curve, z, v0, m0, ~np.isfinite(nv), weights=wt,
                                           free_m=~np.isfinite(ns))
                    neww = curve.eval(fv, fm)
                else:
                    # plain keys never reach past the fixed ends, so only the
                    # keys inside the window take part
                    lo_f, hi_f = a - c.lo, b - c.lo
                    sel = (ftimes >= lo_f) & (ftimes <= hi_f)
                    local = ftimes[sel] - lo_f
                    fv, fm = np.where(np.isfinite(nv), nv, 0.0), np.where(np.isfinite(ns), ns, 0.0)
                    sv, sm = core.fit_keys(xs, z, local, nv[sel], ns[sel], weights=wt)
                    fv[sel], fm[sel] = sv, sm
                    neww = core.evaluate(xs, xs[local], sv, sm)
            except np.linalg.LinAlgError:
                return np.inf, None
            Ew[rows] += Jw * (neww - fitw)[None, :, None]
            plans.append((fv, fm, neww, au))

        if "r_den" not in win:
            win["r_den"] = np.maximum(self.PRUNE_AIM, _norm(Esub[:, wr]) / A)
        score = float((_norm(Ew) / A / win["r_den"]).max()) if Ew.size else 0.0

        # bend check. we look one frame past each end too, so the joins count
        lo, hi = max(a - 1, 0, off), min(b + 2, self.n, off + Esub.shape[1])
        if hi - lo >= 3:
            if "b_den" not in win:
                old_e = Esub[:, lo - off:hi - off]
                Am = Asub[:, lo + 1 - off:hi - 1 - off]
                win["old_e"], win["Am"] = old_e, Am
                if self.POP_MODE == "motion":
                    # target accel for the inside frames lo+1..hi-2
                    win["aT"] = self._gacc[0][:, lo:hi - 2]
                    win["aW"] = self._gacc[1][:, lo:hi - 2]
                win["b_den"] = np.maximum(self.POP_AIM, self._pop(old_e, win) / Am)
            new_e = win["old_e"].copy()
            new_e[:, a - lo:b + 1 - lo] = Ew
            score = max(score, float((self._pop(new_e, win) / win["Am"] / win["b_den"]).max()))
        return score, (fr, frames, plans, Ew, kl, kh)

    def _pop(self, e, win):
        # how much of a pop a stretch of error makes, per point and inside frame
        if self.POP_MODE != "motion":
            return _bend(e)
        d2 = e[:, 2:] - 2.0 * e[:, 1:-1] + e[:, :-2]
        return _norm(win["aT"] + d2) - win["aW"]

    def _commit(self, g, Esub, plan, off=0):
        self._win.clear()
        fr, frames, plans, Ew, kl, kh = plan
        mid = np.array([f for f, _ in frames], dtype=int)
        for c, (fv, fm, neww, au) in zip(g, plans):
            k = c.keys
            idx = np.concatenate([k.idx[:kl], mid, k.idx[kh + 1:]]).astype(int)
            vp = np.array([k.val_pin[i] if i is not None else np.nan for _, i in frames])
            sp = np.array([k.slope_pin[i] if i is not None else np.nan for _, i in frames])
            auto = None
            if k.auto is not None:
                if au is None:
                    au = np.array([k.auto[i] if i is not None else False for _, i in frames])
                auto = np.concatenate([k.auto[:kl], au, k.auto[kh + 1:]])
            c.keys = core.Keys(idx, self.x[c.lo + idx],
                               np.concatenate([k.v[:kl], fv, k.v[kh + 1:]]),
                               np.concatenate([k.m[:kl], fm, k.m[kh + 1:]]),
                               np.concatenate([k.val_pin[:kl], vp, k.val_pin[kh + 1:]]),
                               np.concatenate([k.slope_pin[:kl], sp, k.slope_pin[kh + 1:]]),
                               auto, k.flat)
            c.fit[fr] = neww
            self._put(c, c.fit)
        Esub[:, fr.start - off:fr.stop - off] = Ew

    # --- the loop ------------------------------------------------------------

    def _keys(self):
        return sum(len(c.keys) for c in self.channels)

    def _repair(self, t0, label, rounds=None):
        # steps 2 and 3, again and again, until everything is inside budget
        pose, E, ratio = self._evaluate()
        for rnd in range(rounds or self.max_rounds):
            self.worst = float(ratio.max()) if ratio.size else 0.0
            if self.worst <= 1.0:
                break
            chans = self._involved(ratio)
            if not chans:
                break
            for sweep in range(self.sweeps):
                before = self._hinge(E)
                snap = self._snapshot()
                self._refit(chans, pose, E)
                pose, E, ratio = self._evaluate()
                after = self._hinge(E)
                if after >= before:
                    # the linear model lied (big nonlinear step). undo it
                    self._restore(snap)
                    pose, E, ratio = self._evaluate()
                    break
            self.worst = float(ratio.max())
            if self.worst <= 1.0:
                break
            added = self._insert(chans, pose, E, ratio)
            _log(f"  {label} round {rnd}: worst {self.worst:.2f} +{added} -> {self._keys()} "
                 f"t {time.time() - t0:.1f}s")
            if not added:
                break
            if any(_has_auto(c.keys) for c in chans):
                # new auto keys (or flipped ones) move the curve right away
                pose, E, ratio = self._evaluate()
        self.worst = float(ratio.max()) if ratio.size else 0.0
        return self.worst

    def _passes(self, t0, step, label, measure, passes):
        # run a step that takes keys away, patch up after it, keep going while
        # it pays off. measure is what "pays off" means (fewer keys, or fewer
        # timeline frames)
        for p in range(passes):
            before = measure()
            snap = self._snapshot()
            gone = step()
            worst = self._repair(t0, f"{label} {p}")
            # couldn't patch everything back up (big budgets, where the linear
            # guesses get shaky). don't throw the whole pass away though. give
            # the old keys back to the bones above whatever is still over,
            # patch, and widen the ring until it holds
            tries = 0
            while worst > 1.0 + 1e-6 and tries < 6:
                _, _, ratio = self._evaluate()
                self._restore_some(snap, self._involved(ratio))
                worst = self._repair(t0, f"undo {p}")
                tries += 1
            after = measure()
            _log(f"{label} pass {p}: -{gone}, now {after} (was {before}), "
                 f"worst {worst:.2f} t {time.time() - t0:.1f}s")
            if worst > 1.0 + 1e-6 or after >= before:
                # didn't pay off, or couldn't be patched back up. undo it
                self._restore(snap)
                pose, E, ratio = self._evaluate()
                self.worst = float(ratio.max()) if ratio.size else 0.0
                break
            self._done += 1
            self._tick(self._done, self._total)

    def run(self):
        # not with auto handles: a whole-body removal moves every neighbour's
        # tangent at once and the repair can't keep up. those pick up front
        poses_first = (self.layout == "TIMELINE" and self.prune and self.TIMELINE_POSES
                       and not self.auto_mode)
        rounds = 2 if poses_first else 1
        self._total = 3 + ((self.PRUNE_PASSES + 2 * self.SLIDE_PASSES) * rounds if self.prune else 0)
        self._done = 0
        t0 = time.time()
        self._initial_tolerances()
        if poses_first:
            self._make_groups("POSE")
        elif self.layout == "TIMELINE":
            self.frames = self._pick_frames()
            _log(f"timeline: {int(self.frames.sum())} frames picked t {time.time() - t0:.1f}s")
        for g in self.groups:
            self._reduce(g, None if self.frames is None else self.frames[g[0].lo:g[0].hi])
        self._done += 1
        self._tick(self._done, self._total)
        _log(f"first reduce: keys {self._keys()} t {time.time() - t0:.1f}s")
        self._repair(t0, "fix")
        self._done += 1
        self._tick(self._done, self._total)

        if self.prune:
            self._passes(t0, self._prune_pose, "prune", self._keys, self.PRUNE_PASSES)
            if self.SLIDE_PASSES:
                self._polish(t0, final=not poses_first)
        poses = self._pose_rows()
        if poses_first:
            self._thin(t0, poses)
        if self.prune and self.SETTLE_PASSES:
            self._settle(t0)
        self.frames = None
        if self.layout == "POSE" or poses_first:
            self._fixed_on_poses(t0, poses)

        self.auto_keys = sum(int(c.keys.auto.sum()) for c in self.channels
                             if c.keys.auto is not None)
        cnt = np.zeros(self.n, dtype=int)
        for c in self.channels:
            np.add.at(cnt, c.keys.idx + c.lo, 1)
        self.timeline = np.nonzero(cnt)[0]
        _log(f"done: keys {self._keys()}, {len(self.timeline)} frames, {self.auto_keys} auto, "
             f"worst {self.worst:.2f} t {time.time() - t0:.1f}s")
        return self.worst

    # --- step 7: per pose ------------------------------------------------------

    def _pose_rows(self):
        # the frames each pose group ended up on, per (lo, hi) span
        poses = {}
        for g in self.groups:
            if len(g) > 1 and all(c.movable for c in g):
                mask = np.zeros(self.n, dtype=bool)
                mask[g[0].keys.idx + g[0].lo] = True
                poses[(g[0].lo, g[0].hi)] = mask
        return poses

    def _thin(self, t0, poses):
        # the pose solve found the fewest frames the whole body can live on.
        # but a full pose on each of them is a lot of keys (fingers that sit
        # still still get a key every pose). so now every curve goes solo and
        # drops whatever it doesn't need, only ever keying those frames. the
        # dope sheet keeps the short row, the curves keep only what they use
        if not poses:
            return
        frames = np.zeros(self.n, dtype=bool)
        for m in poses.values():
            frames |= m
        before = self._keys()
        self._make_groups(self.THIN_GROUPS)
        self.frames = frames
        self._passes(t0, self._prune_pose, "thin", self._keys, self.PRUNE_PASSES)
        if self.SLIDE_PASSES:
            self._polish(t0)
        _log(f"thin: {before} -> {self._keys()} keys on {int(frames.sum())} frames "
             f"t {time.time() - t0:.1f}s")

    def _fixed_on_poses(self, t0, poses):
        # curves the solver doesn't move (scale, mostly) got reduced on their
        # own. if one of them actually animates, its keys go onto the pose
        # frames too, so the row of poses stays one row
        moved = False
        for g in self.groups:
            c = g[0]
            if len(g) > 1 or c.movable or len(c.keys) <= 2:
                continue
            mask = poses.get((c.lo, c.hi))
            if mask is None:
                continue
            mine = mask[c.lo:c.hi]
            if mine[c.keys.idx].all():
                continue
            self._reduce(g, mine)
            moved = True
        if moved:
            self._repair(t0, "poses")

    # --- step 5: timeline ------------------------------------------------------

    def _pick_frames(self):
        # one set of frames for every curve that moves. it's a shared reduce
        # on the curves themselves, each one with the per frame tolerance the
        # body gave it, so every curve can make its budget on these frames.
        # the solve after that only ever picks keys from this list (the
        # repair can still go off it if nothing on it helps)
        #
        # tried the other way round first: solve per curve, then empty the
        # least used frames by moving keys around. doesn't work. once the
        # prune is done every key is right at the edge of the budget, and
        # some curve always refuses to move, so not one frame came free
        frames = np.zeros(self.n, dtype=bool)
        spans = {}
        for c in self.channels:
            frames[c.lo] = frames[c.hi - 1] = True
            if c.movable:
                spans.setdefault((c.lo, c.hi), []).append(c)
        for (lo, hi), cs in spans.items():
            ks, _ = core.reduce_shared(self.x[lo:hi], np.array([c.target for c in cs]),
                                       np.array([c.tol for c in cs]))
            frames[ks[0].idx + lo] = True
        return frames
