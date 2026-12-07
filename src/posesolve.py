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
                 "tol", "keys", "fit", "movable", "extremes", "user")

    def __init__(self, bone, slot, comp, lo, hi, target, cap, user=None,
                 movable=True, extremes=True):
        self.bone, self.slot, self.comp = bone, slot, comp
        self.lo, self.hi = lo, hi
        self.target = np.asarray(target, dtype=float)
        self.cap = cap
        self.user = user
        self.movable = movable
        self.extremes = extremes
        self.tol = None
        self.keys = None
        self.fit = None


def _runs(mask):
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


class Solver:
    PRUNE_AIM = 0.9      # a removal can use up to this much of the budget
    # ...and it also can't bend the motion too hard. this is the 2nd difference
    # of the error (how much the velocity changes frame to frame, compared to
    # the target), per unit of budget. fewer keys means each one has to carry
    # more, and without this check the curve takes corners. a hand that ticks
    # instead of swinging
    POP_AIM = 0.7
    PRUNE_PASSES = 6

    def __init__(self, rig, x, base, channels, share=0.5, mu=0.01,
                 max_rounds=16, sweeps=2, per_run=3, progress=None, shared=True,
                 prune=True):
        # base is per bone [loc, rot, scale] arrays over the whole grid, with
        # everything we're not cleaning already filled in. call set_goal
        # before run()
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
        gmap = {}
        for c in self.channels:
            key = (c.bone, c.slot, c.lo, c.hi) if (shared and c.movable) else ("solo", id(c))
            gmap.setdefault(key, []).append(c)
        self.groups = list(gmap.values())
        self._group_of = {id(c): g for g in self.groups for c in g}

    def set_goal(self, points, allowed):
        # where every skin point should be on every frame (the target pose,
        # maybe with feet snapped onto their contact lines), and how far each
        # one may drift. both are (points, frames) in armature space
        self.T = np.asarray(points, dtype=float)
        self.allowed = np.maximum(np.asarray(allowed, dtype=float), 1e-9)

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

    def lock_contacts(self, goal, lockw, touching, raw_T, iters=8):
        # goal is (points, frames, 3): where the locked points should be.
        # lockw is (points, frames): how much of the lock is in effect (1 on a
        # plant, fading at the edges). touching is (points,): which points
        # ever touch the floor, so the limb climb knows where to stop
        #
        # solve, then check every plant against the raw motion it replaced. a
        # plant that came out less straight than the raw curve gets dropped,
        # and the limb is solved again without it. so a lock can only ever
        # leave a plant straighter than it was
        raw_T = np.asarray(raw_T)
        saved = [c.target.copy() for c in self.channels]
        lockw = lockw.copy()
        for _ in range(3):
            self._lock_once(goal, lockw, touching, iters)
            bad = self._worse_plants(raw_T, lockw)
            if not bad:
                _log(f"contact lock: {int((lockw >= 1.0 - 1e-9).sum())} plant frames locked")
                return self.T
            _log(f"contact lock: dropping {len(bad)} plants that came out worse than raw")
            for p, a, b in bad:
                lockw[p, max(0, a - 3):b + 3] = 0.0
            self._restore_targets(saved)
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

    def _worse_plants(self, raw_T, lockw):
        bad = []
        for p in range(lockw.shape[0]):
            for a, b in _runs(lockw[p] >= 1.0 - 1e-9):
                if b - a < 3:
                    continue
                if _off_line(self.T[p, a:b]) > _off_line(raw_T[p, a:b]):
                    bad.append((p, a, b))
        return bad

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
    HOLD_WEIGHT = 2.0                # how hard a bone that isn't locked is held in place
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
                    turn = full[pts[rows]][:, frames].sum(axis=0) >= 3
                    Rf, tf = self._kabsch(w, src, dst, turn=turn, max_angle=self.FREEZE_ANGLE)
                    if carried.any():
                        h2 = np.einsum("fij,fj->fi", R[frames], head[frames]) + t[frames]
                        turn2 = full[pts[rows]][:, frames].sum(axis=0) >= 2
                        Rp, tp = self._kabsch(w, src, dst, head[frames], h2, turn=turn2,
                                              max_angle=self.FREEZE_ANGLE)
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
            J = np.linalg.norm(self._jac(pose, c), axis=2)              # (points, frames)
            budget = self.allowed[sub] / (split[sub][:, None] * np.maximum(J, 1e-12))
            tol = budget.min(axis=0)[c.lo:c.hi]
            c.tol = np.clip(tol, 1e-7, c.cap)
            self._tick(i, len(self.channels))

    def _reduce(self, g):
        c0 = g[0]
        xs = self.x[c0.lo:c0.hi]
        if len(g) == 1:
            c0.keys, _ = core.reduce_keys(xs, c0.target, c0.tol, keep_extremes=c0.extremes)
        else:
            ks, _ = core.reduce_shared(xs, np.array([c.target for c in g]),
                                       np.array([c.tol for c in g]))
            for c, k in zip(g, ks):
                c.keys = k
        for c in g:
            c.fit = self._padded(c, c.keys.eval(xs))
            self._put(c, c.fit)

    # --- checking ----------------------------------------------------------

    def _evaluate(self):
        pose = self.rig.pose(*self._split())
        E = pose.points - self.T
        ratio = np.linalg.norm(E, axis=2) / self.allowed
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
        r = np.linalg.norm(E, axis=2) / a
        return float((np.maximum(r - self.AIM, 0.0) ** 2).sum())

    def _pull(self, E, sub):
        # per point/frame weight, and the bit of the error we want gone
        a = self.allowed[sub]
        r = np.linalg.norm(E[sub], axis=2) / a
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
                v, m = core.fit_keys(xs, z, k.idx, k.val_pin, k.slope_pin, weights=wt)
            except np.linalg.LinAlgError:
                continue
            new = self._padded(c, core.evaluate(xs, xs[k.idx], v, m))
            dy = new - c.fit

            # only take the step if it actually helps (on the linear model),
            # halving it a few times if the full step overshoots
            before = self._hinge(E[sub], sub)
            step = 1.0
            for _ in range(4):
                trial = E[sub] + J * (step * dy)[None, :, None]
                if self._hinge(trial, sub) < before:
                    break
                step *= 0.5
            else:
                continue
            E[sub] = trial
            k.v = k.v + step * (v - k.v)
            k.m = k.m + step * (m - k.m)
            c.fit = c.fit + step * dy
            self._put(c, c.fit)

    def _snapshot(self):
        return [(c.keys.idx.copy(), c.keys.x.copy(), c.keys.v.copy(), c.keys.m.copy(),
                 c.keys.val_pin.copy(), c.keys.slope_pin.copy(), c.fit.copy())
                for c in self.channels]

    def _restore(self, snap):
        for c, (idx, x, v, m, vp, sp, fit) in zip(self.channels, snap):
            c.keys = core.Keys(idx, x, v, m, vp, sp)
            c.fit = fit
            self._put(c, fit)

    def _restore_some(self, snap, chans):
        # put the snapshot back for these channels, and for everyone sharing keys with them
        want = set()
        for c in chans:
            want.update(id(cc) for cc in self._group_of[id(c)])
        for c, (idx, x, v, m, vp, sp, fit) in zip(self.channels, snap):
            if id(c) in want:
                c.keys = core.Keys(idx, x, v, m, vp, sp)
                c.fit = fit.copy()
                self._put(c, c.fit)

    # --- step 3: keys where they help most ---------------------------------

    def _insert(self, chans, pose, E, ratio):
        viol = ratio > 1.0
        union = viol.any(axis=0)
        runs = _runs(union)
        involved = {id(c) for c in chans}

        # gains add up across a group. a key frame on a bone lets all of its
        # channels move there at once
        offers = {}
        seen = set()
        for c in chans:
            g = self._group_of[id(c)]
            if id(g) in seen:
                continue
            seen.add(id(g))
            c0 = g[0]
            sub = self.rig.sub_points[c0.bone]
            if not viol[sub].any():
                continue
            w, R = self._pull(E, sub)
            total = np.zeros(self.n)
            for cc in g:
                if id(cc) not in involved:
                    continue
                J = self._jac(pose, cc)
                s_ = np.einsum("pn,pnk,pnk->n", w, J, J)
                g_ = -np.einsum("pn,pnk,pnk->n", w, J, R)
                total += np.where(union, g_ * g_ / np.maximum(s_, 1e-30), 0.0)
            total[:c0.lo] = 0.0
            total[c0.hi:] = 0.0
            total[c0.keys.idx + c0.lo] = 0.0       # already a key there
            for r, (a, b) in enumerate(runs):
                seg = total[a:b]
                if seg.size and seg.max() > 0.0:
                    f = a + int(seg.argmax())
                    offers.setdefault(r, []).append((float(seg.max()), f, g))

        added = 0
        for r, lst in offers.items():
            lst.sort(key=lambda t: -t[0])
            best = lst[0][0]
            for gain, f, g in lst[:self.per_run]:
                if gain < 0.2 * best:
                    break
                for cc in g:
                    self._add_key(cc, f - cc.lo)
                added += 1
        return added

    def _add_key(self, c, i):
        k = c.keys
        if i in set(k.idx.tolist()):
            return
        xs = self.x[c.lo:c.hi]
        # drop the key onto the curve exactly as it is right now (value and
        # slope), so nothing changes until the next refit gives it something to do
        t = xs[i]
        v = float(core.evaluate(np.array([t]), k.x, k.v, k.m)[0])
        e = 1e-3
        m = float((core.evaluate(np.array([t + e]), k.x, k.v, k.m)[0]
                   - core.evaluate(np.array([t - e]), k.x, k.v, k.m)[0]) / (2 * e))
        at = int(np.searchsorted(k.idx, i))
        c.keys = core.Keys(np.insert(k.idx, at, i), np.insert(k.x, at, t),
                           np.insert(k.v, at, v), np.insert(k.m, at, m),
                           np.insert(k.val_pin, at, np.nan), np.insert(k.slope_pin, at, np.nan))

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
            sub = self.rig.sub_points[c0.bone]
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
        score, plan = self._plan(g, Js, Esub, Asub, max(j - 2, 0), min(j + 2, n - 1), {j}, [])
        if score <= 1.0:
            self._commit(g, Esub, plan)
            return True
        if j + 1 >= n - 1 or self._locked(g, j + 1):
            return False
        fa, fb = int(c0.keys.idx[j]), int(c0.keys.idx[j + 1])
        cands = np.unique(np.round(np.linspace(fa, fb, min(fb - fa + 1, 5))).astype(int))
        best = None
        for f in cands:
            score, plan = self._plan(g, Js, Esub, Asub, max(j - 2, 0), min(j + 3, n - 1),
                                     {j, j + 1}, [int(f)])
            if best is None or score < best[0]:
                best = (score, plan)
        if best is not None and best[0] <= 1.0:
            self._commit(g, Esub, best[1])
            return True
        return False

    def _plan(self, g, Js, Esub, Asub, lo_i, hi_i, drop, add):
        # what the body would look like if the keys strictly inside lo_i..hi_i
        # lost the ones in drop and got new ones at frames add (local to the
        # curve). the two end keys stay exactly as they are, everything between
        # gets refit towards what the body needs, and the error change goes
        # through the jacobians. score <= 1 means nothing in that stretch goes
        # over the prune aim (or gets worse where it already was)
        c0 = g[0]
        k0 = c0.keys
        a = int(k0.idx[lo_i]) + c0.lo
        b = int(k0.idx[hi_i]) + c0.lo
        fr = slice(a, b + 1)
        frames = sorted([(int(k0.idx[i]), i) for i in range(lo_i, hi_i + 1) if i not in drop]
                        + [(f, None) for f in add])
        xs = self.x[fr]
        A = Asub[:, fr]
        inv = 1.0 / (A * A)
        Ew = Esub[:, fr].copy()
        plans = []
        for c, J in zip(g, Js):
            k = c.keys
            Jw = J[:, fr]
            s_ = np.einsum("pn,pnk,pnk->n", inv, Jw, Jw)
            g_ = -np.einsum("pn,pnk,pnk->n", inv, Jw, Ew)
            loc = slice(a - c.lo, b + 1 - c.lo)
            reg = self.mu / (c.tol[loc] * c.tol[loc])
            wt = s_ + reg
            fitw = c.fit[fr]
            z = fitw + (g_ + reg * (c.target[loc] - fitw)) / wt
            local = np.array([f for f, _ in frames]) - int(k.idx[lo_i])
            nv = np.array([k.v[i] if (i is not None and (i in (lo_i, hi_i)
                                                        or np.isfinite(k.val_pin[i])))
                           else np.nan for _, i in frames])
            ns = np.array([k.m[i] if i in (lo_i, hi_i) else
                           (k.slope_pin[i] if i is not None else np.nan) for _, i in frames])
            try:
                fv, fm = core.fit_keys(xs, z, local, nv, ns, weights=wt)
            except np.linalg.LinAlgError:
                return np.inf, None
            neww = core.evaluate(xs, xs[local], fv, fm)
            Ew += Jw * (neww - fitw)[None, :, None]
            plans.append((fv, fm, neww))

        r_new = np.linalg.norm(Ew, axis=2) / A
        r_old = np.linalg.norm(Esub[:, fr], axis=2) / A
        score = float((r_new / np.maximum(self.PRUNE_AIM, r_old)).max()) if r_new.size else 0.0

        # bend check. we look one frame past each end too, so the joins count
        lo, hi = max(a - 1, 0), min(b + 2, self.n)
        if hi - lo >= 3:
            old_e = Esub[:, lo:hi]
            new_e = old_e.copy()
            new_e[:, a - lo:b + 1 - lo] = Ew
            Am = Asub[:, lo + 1:hi - 1]
            bend = lambda e: np.linalg.norm(e[:, 2:] - 2.0 * e[:, 1:-1] + e[:, :-2], axis=2) / Am
            b_new, b_old = bend(new_e), bend(old_e)
            score = max(score, float((b_new / np.maximum(self.POP_AIM, b_old)).max()))
        return score, (fr, frames, plans, Ew, lo_i, hi_i)

    def _commit(self, g, Esub, plan):
        fr, frames, plans, Ew, lo_i, hi_i = plan
        mid = np.array([f for f, _ in frames], dtype=int)
        for c, (fv, fm, neww) in zip(g, plans):
            k = c.keys
            idx = np.concatenate([k.idx[:lo_i], mid, k.idx[hi_i + 1:]]).astype(int)
            vp = np.array([k.val_pin[i] if i is not None else np.nan for _, i in frames])
            sp = np.array([k.slope_pin[i] if i is not None else np.nan for _, i in frames])
            c.keys = core.Keys(idx, self.x[c.lo + idx],
                               np.concatenate([k.v[:lo_i], fv, k.v[hi_i + 1:]]),
                               np.concatenate([k.m[:lo_i], fm, k.m[hi_i + 1:]]),
                               np.concatenate([k.val_pin[:lo_i], vp, k.val_pin[hi_i + 1:]]),
                               np.concatenate([k.slope_pin[:lo_i], sp, k.slope_pin[hi_i + 1:]]))
            c.fit[fr] = neww
            self._put(c, c.fit)
        Esub[:, fr] = Ew

    # --- the loop ------------------------------------------------------------

    def _keys(self):
        return sum(len(c.keys) for c in self.channels)

    def _repair(self, t0, label):
        # steps 2 and 3, again and again, until everything is inside budget
        pose, E, ratio = self._evaluate()
        for rnd in range(self.max_rounds):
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
        self.worst = float(ratio.max()) if ratio.size else 0.0
        return self.worst

    def run(self):
        total = self.PRUNE_PASSES + 3
        t0 = time.time()
        self._initial_tolerances()
        for g in self.groups:
            self._reduce(g)
        self._tick(1, total)
        _log(f"first reduce: keys {self._keys()} t {time.time() - t0:.1f}s")
        self._repair(t0, "fix")
        self._tick(2, total)

        if self.prune:
            for p in range(self.PRUNE_PASSES):
                before = self._keys()
                snap = self._snapshot()
                gone = self._prune_pose()
                worst = self._repair(t0, f"prune {p}")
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
                after = self._keys()
                _log(f"prune pass {p}: -{gone} keys, repaired to {after} (was {before}), "
                     f"worst {worst:.2f} t {time.time() - t0:.1f}s")
                if worst > 1.0 + 1e-6 or after >= before:
                    # didn't pay off, or couldn't be patched back up. undo it
                    self._restore(snap)
                    pose, E, ratio = self._evaluate()
                    self.worst = float(ratio.max()) if ratio.size else 0.0
                    break
                self._tick(p + 3, total)
        return self.worst
