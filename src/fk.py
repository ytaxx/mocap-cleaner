# forward kinematics in numpy, all frames at once. this is how we check the
# whole pose instead of one curve at a time.
#
# why bother: the hip, knee and ankle angles from mocap have little errors
# that cancel out down at the foot, so the foot sits still. reduce each curve
# on its own and those errors stop cancelling and pile up down the leg. the
# planted foot then buzzes a few mm even though every single curve is "within
# tolerance". so we run the rig, see where the bones actually end up, and
# tighten wherever they drift.
#
# no bpy in here either. anim.py grabs the rest pose from blender and hands
# it over as plain arrays.
#                                                              - ytax

import numpy as np


def _quat_to_mat(q):
    # blender normalizes quats before using them, so we do too. otherwise a
    # quat that's a bit off length (from reducing the curves separately) would
    # act like it has scale here, and not in blender
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - w * z)
    m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y)
    m[:, 2, 1] = 2 * (y * z + w * x)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _axis_mat(angle, axis):
    c, s = np.cos(angle), np.sin(angle)
    m = np.zeros((len(angle), 3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[:, axis, axis] = 1.0
    m[:, i, i] = c
    m[:, j, j] = c
    m[:, i, j] = -s
    m[:, j, i] = s
    return m


def _euler_to_mat(e, order):
    # blender's 'XYZ' applies X first, so the matrix ends up Z @ Y @ X
    mats = {a: _axis_mat(e[:, k], k) for k, a in enumerate("XYZ")}
    return mats[order[2]] @ mats[order[1]] @ mats[order[0]]


def _axis_angle_to_mat(aa):
    angle = aa[:, 0]
    axis = aa[:, 1:] / np.maximum(np.linalg.norm(aa[:, 1:], axis=1, keepdims=True), 1e-12)
    x, y, z = axis.T
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    m = np.empty((len(aa), 3, 3))
    m[:, 0, 0] = t * x * x + c
    m[:, 0, 1] = t * x * y - s * z
    m[:, 0, 2] = t * x * z + s * y
    m[:, 1, 0] = t * x * y + s * z
    m[:, 1, 1] = t * y * y + c
    m[:, 1, 2] = t * y * z - s * x
    m[:, 2, 0] = t * x * z - s * y
    m[:, 2, 1] = t * y * z + s * x
    m[:, 2, 2] = t * z * z + c
    return m


def rotation_matrices(values, mode):
    if mode == "QUATERNION":
        return _quat_to_mat(values)
    if mode == "AXIS_ANGLE":
        return _axis_angle_to_mat(values)
    return _euler_to_mat(values, mode)


def basis_matrices(loc, rot, scale, mode):
    # the bone's local pose matrix (translate @ rotate @ scale), every frame
    n = len(loc)
    m = np.zeros((n, 4, 4))
    m[:, :3, :3] = rotation_matrices(rot, mode) * scale[:, None, :]
    m[:, :3, 3] = loc
    m[:, 3, 3] = 1.0
    return m


class Pose:
    # the rig run over every frame. A is where the bone sits before its own
    # channels do anything (parent world @ rest offset). B is the bone's own
    # channels. W = A @ B is where it actually ends up.
    __slots__ = ("A", "B", "W", "points", "_inv")

    def __init__(self, A, B, W, points):
        self.A, self.B, self.W, self.points = A, B, W, points
        self._inv = {}

    def inv_world(self, b):
        if b not in self._inv:
            self._inv[b] = np.linalg.inv(self.W[b])
        return self._inv[b]


class Rig:
    # bones are stored parents first, so one loop down the list is enough.
    # per bone we keep: parent index (-1 for roots), rest matrix relative to
    # the parent, bone length, rotation mode.
    def __init__(self, names, parents, rest_rel, lengths, modes):
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.parents = list(parents)
        self.rest_rel = np.asarray(rest_rel, dtype=float)
        self.lengths = np.asarray(lengths, dtype=float)
        self.modes = list(modes)
        self.point_bone = np.zeros(0, dtype=int)
        self.point_local = np.zeros((0, 4))
        self.sub_points = []
        self.subtree = []

    def ancestors(self, i):
        out = []
        while i >= 0:
            out.append(i)
            i = self.parents[i]
        return out

    def depth(self, i):
        return len(self.ancestors(i)) - 1

    def set_points(self, radius):
        # the "virtual skin". a few points per bone that stand in for the mesh
        # verts it drags around: the tail, plus two points off to the side at
        # about skin distance. that way twisting a bone shows up as error,
        # even though its tail doesn't move at all. heads only get a point
        # when no parent's tail is already sitting there.
        bones, local = [], []
        for b, length in enumerate(self.lengths):
            r = radius[b]
            pts = [(0.0, length, 0.0), (r, 0.5 * length, 0.0), (0.0, 0.5 * length, r)]
            p = self.parents[b]
            off = self.rest_rel[b][:3, 3]
            if p < 0 or np.linalg.norm(off - np.array([0.0, self.lengths[p], 0.0])) > 1e-4:
                pts.append((0.0, 0.0, 0.0))
            for q in pts:
                bones.append(b)
                local.append((*q, 1.0))
        self.point_bone = np.array(bones, dtype=int)
        self.point_local = np.array(local, dtype=float)

        count = len(self.names)
        children = [[] for _ in range(count)]
        for b, p in enumerate(self.parents):
            if p >= 0:
                children[p].append(b)
        self.subtree = []
        for b in range(count):
            stack, seen = [b], []
            while stack:
                c = stack.pop()
                seen.append(c)
                stack.extend(children[c])
            self.subtree.append(np.array(sorted(seen)))
        member = np.zeros((count, count), dtype=bool)
        for b in range(count):
            member[b, self.subtree[b]] = True
        self.sub_points = [np.nonzero(member[b, self.point_bone])[0] for b in range(count)]

    def reach(self):
        # how far each bone's skin reaches from its head (rest pose). if you
        # twist the bone by `a` radians, the farthest point moves roughly
        # reach * a. that's how an angle turns into a distance on the body
        count = len(self.names)
        W = np.empty((count, 4, 4))
        for b in range(count):
            p = self.parents[b]
            W[b] = self.rest_rel[b] if p < 0 else W[p] @ self.rest_rel[b]
        pts = np.einsum("pij,pj->pi", W[self.point_bone], self.point_local)[:, :3]
        out = np.empty(count)
        for b in range(count):
            sub = self.sub_points[b]
            far = float(np.linalg.norm(pts[sub] - W[b, :3, 3], axis=1).max()) if len(sub) else 0.0
            out[b] = max(far, float(self.lengths[b]), 1e-6)
        return out

    def pose(self, loc, rot, scale):
        count = len(self.names)
        frames = len(loc[0])
        A = np.empty((count, frames, 4, 4))
        B = np.empty((count, frames, 4, 4))
        W = np.empty((count, frames, 4, 4))
        for b in range(count):
            B[b] = basis_matrices(loc[b], rot[b], scale[b], self.modes[b])
            p = self.parents[b]
            A[b] = self.rest_rel[b] if p < 0 else W[p] @ self.rest_rel[b]
            W[b] = A[b] @ B[b]
        pts = np.einsum("pnij,pj->pni", W[self.point_bone], self.point_local)[..., :3]
        return Pose(A, B, W, pts)

    def jacobian(self, pose, b, values, slot, comp, eps=1e-5):
        # how far every point hanging off bone b moves when one of b's
        # channels gets nudged, per frame. shape is (points, frames, 3). it's
        # a central difference on just this bone's basis, the rest is a couple
        # of matmuls so it's cheap
        loc, rot, scale = (v.copy() for v in values)
        arr = {"loc": loc, "rot": rot, "scale": scale}[slot]
        arr[:, comp] += eps
        hi = basis_matrices(loc, rot, scale, self.modes[b])
        arr[:, comp] -= 2.0 * eps
        lo = basis_matrices(loc, rot, scale, self.modes[b])
        dW = pose.A[b] @ ((hi - lo) / (2.0 * eps))
        sub = self.sub_points[b]
        world = np.concatenate([pose.points[sub], np.ones((len(sub), pose.points.shape[1], 1))], axis=2)
        q = np.einsum("nij,pnj->pni", pose.inv_world(b), world)
        return np.einsum("nij,pnj->pni", dW, q)[..., :3]

    def solve(self, loc, rot, scale):
        # heads and tails, (bones, frames, 3), in armature space
        pose = self.pose(loc, rot, scale)
        heads = pose.W[:, :, :3, 3]
        tails = heads + pose.W[:, :, :3, 1] * self.lengths[:, None, None]
        return heads, tails


def planted(points, rate, speed_limit, min_frames=4):
    # frames where a point is basically standing still: foot on the floor,
    # hand on a ledge. points is (frames, 3), rate is samples per second.
    # it has to stay still for a few frames in a row, or every swing would
    # count as "planted" for the split second it turns around.
    if len(points) < 2:
        return np.zeros(len(points), dtype=bool)
    step = np.linalg.norm(np.diff(points, axis=0), axis=1) * rate
    speed = np.concatenate([[step[0]], 0.5 * (step[:-1] + step[1:]), [step[-1]]])
    still = speed < speed_limit

    out = np.zeros_like(still)
    start = None
    for i, v in enumerate(np.append(still, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_frames:
                out[start:i] = True
            start = None
    return out
