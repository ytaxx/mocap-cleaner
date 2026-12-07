# finding planted feet and pinning them down. numpy only.
#
# "planted" doesn't mean "not moving". a lot of game clips are in place:
# the guy walks on the spot and his foot slides backwards like a treadmill.
# so a planted foot is really just: close to the floor, not going up or
# down, and moving in a straight line at a steady speed. a swinging foot is
# always curving and speeding up or slowing down.
#
# so we look for low, flat, straight, steady stretches, fit a line through
# each one, and make that the target. the solver then has to put the foot
# on that line, which kills the jitter too, not only the slide.
#
# everything is measured against the character's own height, so it works
# whether the rig is in metres, centimetres or whatever units the fbx came in.
#                                                              - ytax

import numpy as np


def _runs(mask):
    # (start, end) for every run of True. end is exclusive, like range()
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


def _smooth3(a):
    # quick [1 2 1] blur along the frames. the ends stay put
    if a.shape[1] < 3:
        return a
    pad = np.concatenate([a[:, :1], a, a[:, -1:]], axis=1)
    return 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]


def detect(points, rate, up=2, min_seconds=0.1, straightness=0.004):
    # points is (points, frames, 3) in world space. we give back two masks,
    # both (points, frames):
    #   protect - touching the floor. these get held tight
    #   lock    - the bit that moves in a clean straight line, so we can
    #             snap it onto that line
    # why two? an in-place walk has a foot that's clearly on the floor but
    # speeds up and slows down under the body, so there's no straight line
    # to snap it to. protect catches it, lock doesn't.
    count, frames, _ = points.shape
    protect = np.zeros((count, frames), dtype=bool)
    lockable = np.zeros((count, frames), dtype=bool)
    if frames < 5:
        return protect, lockable

    z = points[..., up]
    height = float(np.ptp(z, axis=0).max())
    if height <= 1e-9:
        return protect, lockable

    zmin = z.min(axis=1)
    floor = float(zmin.min())
    # only stuff that actually gets near the floor at some point: feet,
    # toes, hands if they're crawling. otherwise a head that drifts slowly
    # during an idle would count as "planted", which is dumb
    near_floor = (zmin - floor) <= 0.12 * height
    low = (z - zmin[:, None]) <= 0.03 * height

    p = _smooth3(points.transpose(2, 0, 1)).transpose(1, 2, 0)
    vel = np.gradient(p, axis=1) * rate
    acc = np.linalg.norm(np.gradient(vel, axis=1) * rate, axis=2)
    vz = np.abs(vel[..., up])

    touching = near_floor[:, None] & low & (vz <= 0.3 * height) & (acc <= 10.0 * height)
    straight = touching & (vz <= 0.15 * height) & (acc <= 2.5 * height) & (
        np.linalg.norm(vel, axis=2) <= 3.0 * height)

    shortest = max(3, int(round(min_seconds * rate)))
    for i in np.nonzero(near_floor)[0]:
        for a, b in _runs(touching[i]):
            if b - a >= 3:
                protect[i, a:b] = True
        for a, b in _runs(straight[i]):
            if b - a < shortest:
                continue
            # only lock it if a straight line actually fits. if the raw path
            # wanders more than half a percent of the character's height off
            # the line, it's not a clean plant. the solver double checks every
            # lock afterwards anyway, so this can be a bit generous
            line, _ = _line(points[i, a:b])
            if np.linalg.norm(points[i, a:b] - line, axis=1).max() <= straightness * height:
                lockable[i, a:b] = True
    return protect, lockable


def _line(seg):
    n = len(seg)
    t = np.arange(n, dtype=float)
    dt = t - t.mean()
    denom = float((dt * dt).sum()) or 1.0
    slope = (dt[:, None] * (seg - seg.mean(axis=0))).sum(axis=0) / denom
    return seg.mean(axis=0) + dt[:, None] * slope, slope


def lock(points, mask, ease=3):
    # straight line targets for every planted stretch. the whole stretch sits
    # on its line. the blend back to the raw motion happens in the few frames
    # just outside, while the foot is coming down or lifting off. a mm or two
    # there doesn't show, the foot's moving fast anyway. if we blended inside
    # the stretch, short plants would end up barely locked at all (a 5 frame
    # plant with a 2 frame ease only locks on 1 frame)
    # returns (targets, weight). weight is 0..1 per point per frame, how much
    # of the lock is active (1 on the stretch, fading out around it)
    count, frames, _ = points.shape
    shift = np.zeros_like(points)
    weight = np.zeros(mask.shape)
    for i in range(count):
        for a, b in _runs(mask[i]):
            seg = points[i, a:b]
            line, _ = _line(seg)  # least squares line, all three axes
            shift[i, a:b] += line - seg
            weight[i, a:b] = 1.0
            for j in range(1, ease + 1):
                fade = 1.0 - j / (ease + 1.0)
                fade = fade * fade * (3.0 - 2.0 * fade)  # smoothstep
                for f, edge in ((a - j, a), (b - 1 + j, b - 1)):
                    if 0 <= f < frames and not mask[i, f]:
                        shift[i, f] += fade * (line[edge - a] - seg[edge - a])
                        weight[i, f] = max(weight[i, f], fade)
    return points + shift, weight
