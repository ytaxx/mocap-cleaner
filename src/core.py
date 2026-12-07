# the actual math lives here. no bpy in this file on purpose, so i can poke
# at it from a plain python shell with numpy and not open blender every time
# something looks off.
#                                                              - ytax

import math
import numpy as np


# ---------------------------------------------------------------------------
# spike removal
# ---------------------------------------------------------------------------

def _predict_from_neighbours(y, bad, half_window):
    # for every frame, fit a parabola through the frames around it (skipping
    # the frame itself and anything already marked bad) and see where the
    # parabola says this frame should be. parabola and not a median, because
    # a median chops the tops off real peaks and then every punch looks like
    # a spike.
    n = len(y)
    w = 2 * half_window + 1
    offsets = np.arange(-half_window, half_window + 1, dtype=float)
    powers = np.stack([np.ones(w), offsets, offsets * offsets], axis=1)

    # past the ends there's no data, so the padding is marked bad and never
    # gets a vote. (we used to mirror the data here, but if the very first
    # frame is the glitch, the mirror copies it into its neighbours. oops)
    ypad = np.pad(y, half_window, mode="edge")
    bpad = np.pad(bad, half_window, constant_values=True)
    yw = np.lib.stride_tricks.sliding_window_view(ypad, w)
    mask = ~np.lib.stride_tricks.sliding_window_view(bpad, w)
    mask = mask.astype(float)
    mask[:, half_window] = 0.0  # leave yourself out

    pp = powers[:, :, None] * powers[:, None, :]          # (w, 3, 3)
    ata = np.einsum("nw,wij->nij", mask, pp)
    atb = np.einsum("nw,nw,wi->ni", mask, yw, powers)
    ata += np.eye(3) * 1e-9
    try:
        coef = np.linalg.solve(ata, atb[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    # not enough good neighbours to say anything. nan means "no idea", and
    # whoever called this has to cope without it
    pred = coef[:, 0]
    pred[mask.sum(axis=1) < 3] = np.nan
    return pred


def _extrapolate(y, bad, offsets):
    # straight line through the frames at `offsets` (all on one side of the
    # frame, relative to it), skipping the bad ones, then evaluated at the
    # frame itself
    n = len(y)
    reach = int(np.abs(offsets).max())
    ypad = np.pad(y, reach, mode="edge")
    bpad = np.pad(bad, reach, constant_values=True)  # padding never votes
    cols = np.arange(n)[:, None] + reach + offsets[None, :]
    yw = ypad[cols]
    w = (~bpad[cols]).astype(float)
    o = offsets.astype(float)[None, :]
    sw = w.sum(axis=1)
    so = (w * o).sum(axis=1)
    soo = (w * o * o).sum(axis=1)
    sy = (w * yw).sum(axis=1)
    soy = (w * o * yw).sum(axis=1)
    det = sw * soo - so * so
    ok = (sw >= 2) & (np.abs(det) > 1e-12)
    safe = np.where(ok, det, 1.0)
    intercept = (soo * sy - so * soy) / safe
    return np.where(ok, intercept, np.nan)


_LEFT = np.array([-5, -4, -3, -2])
_RIGHT = -_LEFT


def _spike_score(y, bad, half_window=4):
    # how much a frame sticks out. a real spike pokes out from the line coming
    # in from the left AND the line coming in from the right, in the same
    # direction. a hard stop or a sudden start (foot lands, someone gets hit)
    # only disagrees with one side. the other side lines up fine, so it
    # scores zero. a plain "compare to the neighbours" check gets that wrong,
    # and that's what was eating landings
    #
    # straight lines overshoot the top of a fast swing though, so on their own
    # they'd flag every quick peak. the parabola follows peaks fine but can't
    # tell a kink from a pop. so a frame has to look wrong to both before it
    # counts
    #
    # the lines skip the frame right next door, so a two frame pop can't
    # vouch for itself
    #
    # at the very ends there's only one side to ask, so that side decides
    left = y - _extrapolate(y, bad, _LEFT)
    right = y - _extrapolate(y, bad, _RIGHT)
    lok, rok = np.isfinite(left), np.isfinite(right)
    al, ar = np.abs(np.nan_to_num(left)), np.abs(np.nan_to_num(right))
    same = np.sign(np.nan_to_num(left)) == np.sign(np.nan_to_num(right))
    sides = np.where(lok & rok, np.where(same, np.minimum(al, ar), 0.0),
                     np.where(lok, al, np.where(rok, ar, 0.0)))
    middle = np.abs(y - _predict_from_neighbours(y, bad, half_window))
    middle = np.where(np.isfinite(middle), middle, sides)
    return np.nan_to_num(np.minimum(sides, middle))


def despike(y, half_window=4, strength=5.0, floor=0.0):
    # finds pops, usually a marker that got lost for a frame or two. score
    # every frame on how much it sticks out (see _spike_score), figure out how
    # noisy the curve normally is (median based, so the spikes don't count),
    # and anything way past that gets thrown out and filled in
    #
    # a big spike makes its neighbours look wrong too. so each round we only
    # take the worst frame in each little neighbourhood, mark those, and look
    # again. the neighbours stop looking bad once the real spike is gone
    #
    # floor stops a perfectly still channel from flagging every tiny float
    # wiggle. the caller passes something based on the key tolerance
    #
    # gives back the fixed curve and a mask of which frames got replaced.
    n = len(y)
    if n < 2 * half_window + 1:
        return y.copy(), np.zeros(n, dtype=bool)

    bad = np.zeros(n, dtype=bool)
    resid = _spike_score(y, bad, half_window)
    limit = max(strength * 1.4826 * float(np.median(resid)), floor)
    # and it has to stick out well past how far the curve normally moves in
    # a frame around there. a fast swing at 30fps covers a lot of ground per
    # frame and curves hard, which fools both tests above. a real pop jumps
    # way further than the motion around it.
    step = np.abs(np.diff(y))
    padded = np.pad(step, (half_window, half_window + 1), constant_values=np.nan)
    local = np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, 2 * half_window + 1), axis=1)
    limit = np.maximum(limit, 2.5 * np.nan_to_num(local))

    for _ in range(max(1, n // 4)):
        r = np.where(bad, 0.0, resid)
        left = np.concatenate([[-1.0], r[:-1]])
        right = np.concatenate([r[1:], [-1.0]])
        worst = (r > limit) & (r >= left) & (r >= right)
        if not worst.any():
            break
        bad |= worst
        resid = _spike_score(y, bad, half_window)

    # frames on the edge of a spike can get caught in the same round as the
    # spike itself. now that the real ones are out, let go of anything that
    # looks fine again
    for _ in range(3):
        keep = bad & (resid > limit)
        if (keep == bad).all():
            break
        bad = keep
        resid = _spike_score(y, bad, half_window)

    if not bad.any() or n - bad.sum() < 2:
        return y.copy(), np.zeros(n, dtype=bool)

    # fill the holes from the good frames. we use a smooth fill, not a
    # straight line, so a dropout on a fast swing doesn't leave a flat spot
    out = y.copy()
    out[bad] = _predict_from_neighbours(y, bad, half_window)[bad]
    still = bad & ~np.isfinite(out)
    if still.any():
        idx = np.arange(n)
        out[still] = np.interp(idx[still], idx[~bad], y[~bad])
    return out, bad


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------

def _biquad_pass(x, b0, b1, b2, a1, a2):
    # plain python loop. it's honestly fast enough, a thousand frames across a
    # few hundred curves is still well under a second. the state starts at the
    # first value so it doesn't ramp up from zero
    out = [0.0] * len(x)
    x1 = x2 = y1 = y2 = x[0]
    for i, xi in enumerate(x):
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        out[i] = yi
    return out


def lowpass(y, cutoff_hz, sample_rate):
    # 2nd order butterworth, run forwards then backwards so there's zero phase
    # lag. biomech people do this to mocap all the time (6-12hz is the usual
    # range). a laggy filter would make the feet land late, and that looks
    # awful in game
    n = len(y)
    if n < 6 or cutoff_hz <= 0.0:
        return y.copy()

    # two passes cut harder than one, so we nudge the cutoff up to make up for
    # it (winter's correction, 0.802 for two passes)
    fc = cutoff_hz / 0.802
    if fc >= 0.45 * sample_rate:
        return y.copy()  # cutoff is basically at nyquist, so there's nothing to cut

    k = math.tan(math.pi * fc / sample_rate)
    q = math.sqrt(2.0)
    norm = 1.0 / (1.0 + q * k + k * k)
    b0 = k * k * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - q * k + k * k) * norm

    # mirror the ends (odd reflection) so the filter has stuff to chew on
    # before the clip starts. without this the first and last few frames
    # drift, and that ruins loops
    pad = min(n - 1, max(6, int(3.0 * sample_rate / cutoff_hz)))
    head = 2.0 * y[0] - y[pad:0:-1]
    tail = 2.0 * y[-1] - y[-2:-pad - 2:-1]
    ext = np.concatenate([head, y, tail]).tolist()

    fwd = _biquad_pass(ext, b0, b1, b2, a1, a2)
    back = _biquad_pass(fwd[::-1], b0, b1, b2, a1, a2)[::-1]
    return np.asarray(back[pad:pad + n])


def noise_level(y):
    # how much white noise is sitting on a curve. the k-th difference of white
    # noise with sigma has sigma*sqrt(C(2k, k)) in it, whatever k is, but
    # anything smooth shrinks like sin(w/2)^k. so we try a few k and keep the
    # smallest answer. on long slow clips they all agree. on a short fast one
    # (like a 20 frame run cycle) the low orders think the motion is noise
    # and the high ones don't. median absolute deviation, so the odd fast
    # frame doesn't count either
    y = np.asarray(y, dtype=float)
    best = None
    for k in range(3, 9):
        if len(y) - k < 8:
            break
        d = np.diff(y, k)
        sig = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(math.comb(2 * k, k))
        best = sig if best is None else min(best, sig)
    return 0.0 if best is None else best


def auto_cutoff(curves, sample_rate, floor_hz, limits=None, steps=48):
    # pick how hard to smooth from the data instead of guessing. start at
    # floor_hz and walk the cutoff up. take the first one where what the
    # filter removes looks like noise and nothing else: about sigma rms, and
    # no single frame sticks out further than noise does. that second bit is
    # what stops a heel strike or a punch getting rounded off, which a plain
    # rms would happily average away. curves is every channel of one property.
    # they all get the same cutoff so a rotation stays in one piece
    #
    # limits (one per curve) is a hard stop on top: the most any frame is
    # allowed to move. at 30fps a fast run has real motion right where the
    # noise lives, and no estimate can separate the two there. but mocap noise
    # is small, so if the filter moves the body further than the drift budget
    # it's eating motion, no matter what the stats say
    #
    # returns 0 for "leave it alone": clean data, or nothing low enough fits
    hi = 0.35 * sample_rate              # past this lowpass is a no-op anyway
    if floor_hz >= hi or not curves:
        return 0.0
    sig = np.array([noise_level(y) for y in curves])
    top = float(np.sqrt(np.mean(sig ** 2)))
    if top <= 1e-12:
        return 0.0
    sig = np.maximum(sig, 0.25 * top)    # a quiet component in a noisy group
    n = max(len(y) for y in curves)
    peak = max(4.0, 1.0 + math.sqrt(2.0 * math.log(max(n, 2))))
    for f in np.linspace(floor_hz, hi, steps):
        rms, worst, moved = 0.0, 0.0, False
        for j, (y, sg) in enumerate(zip(curves, sig)):
            r = y - lowpass(y, f, sample_rate)
            if limits is not None and float(np.abs(r).max()) > limits[j]:
                moved = True
                break
            r = r / sg
            rms += float(np.mean(r * r))
            worst = max(worst, float(np.abs(r).max()))
        if not moved and math.sqrt(rms / len(curves)) <= 1.0 and worst <= peak:
            return float(f)
    return 0.0


# ---------------------------------------------------------------------------
# rotation flips
# ---------------------------------------------------------------------------

def unwrap_euler(y):
    # euler channels love to jump from 179 to -179 degrees. same pose, but the
    # curve gets a cliff in it, the reducer needs a ton of keys to follow it,
    # and the game spins the bone the long way round
    return np.unwrap(y)


def fix_quaternion_hemisphere(q):
    # q and -q are the same rotation. exporters flip between them all the
    # time, and every flip is a giant spike across all four curves. so we walk
    # through and flip whenever we'd jump to the other side
    # q is (frames, 4). gives back a fixed copy
    q = np.array(q, dtype=float)
    if len(q) < 2:
        return q
    dots = np.einsum("ij,ij->i", q[1:], q[:-1])
    signs = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= signs[:, None]
    return q


# ---------------------------------------------------------------------------
# key reduction
# ---------------------------------------------------------------------------
#
# the idea: blender's bezier keys, with the handles at 1/3 and 2/3 of the gap
# between keys, are exactly a cubic hermite spline. so a curve is just "key
# times, key values, key slopes". with the key times fixed, the whole curve
# is linear in the values and slopes. that means least squares can solve for
# the best values and slopes in one go, no more gradient descent fiddling.
#
# then it's greedy. start with the ends (and the peaks), fit, find where we're
# still off by more than the tolerance, drop a key there, refit. keep going
# until every single frame is inside tolerance. so the error bound is a
# promise, not a hope

_NUDGE = 1e-6   # tiny pull towards the data so empty gaps don't go weird
_PIN = 1e7      # how hard a pinned value or slope gets held


class Keys:
    # one curve's keys. idx points into the frame grid the curve was fitted
    # on. x, v, m are time, value, slope. val_pin and slope_pin are nan when
    # that thing is free, or hold the number they're nailed to
    __slots__ = ("idx", "x", "v", "m", "val_pin", "slope_pin")

    def __init__(self, idx, x, v, m, val_pin, slope_pin):
        self.idx, self.x, self.v, self.m = idx, x, v, m
        self.val_pin, self.slope_pin = val_pin, slope_pin

    def __len__(self):
        return len(self.idx)

    def eval(self, xs):
        return evaluate(xs, self.x, self.v, self.m)


def _segments(x, kx):
    seg = np.searchsorted(kx, x, side="right") - 1
    return np.clip(seg, 0, len(kx) - 2)


def _basis(x, kx, seg):
    h = kx[seg + 1] - kx[seg]
    s = (x - kx[seg]) / h
    s2 = s * s
    s3 = s2 * s
    return (
        h,
        2.0 * s3 - 3.0 * s2 + 1.0,
        s3 - 2.0 * s2 + s,
        -2.0 * s3 + 3.0 * s2,
        s3 - s2,
    )


def evaluate(x, kx, kv, km):
    # what blender will draw for these keys, sampled at x. outside the keys it
    # holds the end value, same as blender's constant extrapolation
    x = np.clip(np.asarray(x, dtype=float), kx[0], kx[-1])
    if len(kx) == 1:
        return np.full(len(x), kv[0])
    seg = _segments(x, kx)
    h, h00, h10, h01, h11 = _basis(x, kx, seg)
    return (h00 * kv[seg] + h10 * h * km[seg]
            + h01 * kv[seg + 1] + h11 * h * km[seg + 1])


def fit_keys(x, data, idx, val_pin=None, slope_pin=None, weights=None,
             slope_guess=None):
    # weighted least squares for the key values and slopes, key times fixed.
    # unknowns go [v0..vk-1, m0..mk-1]. each sample only touches the two keys
    # around it, so the normal matrix is small and banded
    #
    # weights say how much each frame matters. the plain reducer uses 1. the
    # pose solver passes in "how much this frame moves the body", which is how
    # a curve learns to cover for its neighbours' mistakes
    k = len(idx)
    kx = x[idx]
    if val_pin is None:
        val_pin = np.full(k, np.nan)
    if slope_pin is None:
        slope_pin = np.full(k, np.nan)
    if slope_guess is None:
        slope_guess = np.gradient(data, x) if len(x) > 1 else np.zeros(len(x))
    if k == 1:
        v = val_pin[0] if np.isfinite(val_pin[0]) else (
            np.average(data, weights=weights) if weights is not None and weights.sum() > 0
            else float(np.mean(data)))
        return np.array([v]), np.zeros(1)

    seg = _segments(x, kx)
    h, h00, h10, h01, h11 = _basis(x, kx, seg)
    cols = np.stack([seg, k + seg, seg + 1, k + seg + 1], axis=1)
    coef = np.stack([h00, h10 * h, h01, h11 * h], axis=1)
    w = np.ones(len(x)) if weights is None else weights

    # bincount is way quicker than np.add.at for this
    size = 2 * k
    spot = (cols[:, :, None] * size + cols[:, None, :]).ravel()
    prod = (coef[:, :, None] * coef[:, None, :] * w[:, None, None]).ravel()
    ata = np.bincount(spot, prod, minlength=size * size).reshape(size, size)
    atb = np.bincount(cols.ravel(), (coef * (w * data)[:, None]).ravel(), minlength=size)

    # scale the nudge and the pins to the size of the problem, so they mean
    # the same thing whether the weights are 1 or 1e6
    scale = max(float(np.abs(np.diag(ata)).max()), 1e-12)
    vfree = ~np.isfinite(val_pin)
    sfree = ~np.isfinite(slope_pin)
    w_val = np.where(vfree, _NUDGE * scale, _PIN * scale)
    w_slope = np.where(sfree, _NUDGE * scale, _PIN * scale)
    t_val = np.where(vfree, data[idx], val_pin)
    t_slope = np.where(sfree, slope_guess[idx], slope_pin)

    diag = np.arange(size)
    ata[diag, diag] += np.concatenate([w_val, w_slope])
    atb += np.concatenate([w_val * t_val, w_slope * t_slope])

    sol = np.linalg.solve(ata, atb)
    return sol[:k], sol[k:]


def find_extremes(y, swing):
    # zigzag filter. finds the real peaks and dips and ignores jitter smaller
    # than `swing`. those get a key with a flat tangent, which is what stops
    # feet dipping through the floor at the bottom of a step
    n = len(y)
    pivots = []
    direction = 0
    hi = lo = ext = 0
    for i in range(1, n):
        v = y[i]
        if direction == 0:
            if v > y[hi]:
                hi = i
            if v < y[lo]:
                lo = i
            if y[hi] - y[lo] >= swing:
                if hi > lo:
                    pivots.append(lo)
                    direction, ext = 1, hi
                else:
                    pivots.append(hi)
                    direction, ext = -1, lo
        elif direction == 1:
            if v > y[ext]:
                ext = i
            elif y[ext] - v >= swing:
                pivots.append(ext)
                direction, ext = -1, i
        else:
            if v < y[ext]:
                ext = i
            elif v - y[ext] >= swing:
                pivots.append(ext)
                direction, ext = 1, i
    return [p for p in pivots if 0 < p < n - 1]


def _make(x, idx, v, m, val_pin, slope_pin):
    return Keys(np.asarray(idx), x[idx], np.asarray(v, float), np.asarray(m, float),
                np.asarray(val_pin, float), np.asarray(slope_pin, float))


def prune(x, y, tol, keys):
    # the greedy pass only ever adds keys. the early ones go in before the
    # later ones exist, so some end up doing nothing. so we walk through and
    # try pulling each one out: refit just its two neighbours (everything
    # further out stays put, so the rest of the curve can't get worse). keep
    # the removal if every frame in that stretch is still inside tolerance.
    # a few passes, since removing one key can make its neighbour removable
    idx = list(keys.idx)
    v, m = list(keys.v), list(keys.m)
    vp, sp = list(keys.val_pin), list(keys.slope_pin)
    for _ in range(3):
        removed = False
        j = 1
        while j < len(idx) - 1:
            # keys nailed down on purpose (loop ends, flat peaks) stay put
            if np.isfinite(vp[j]) or np.isfinite(sp[j]):
                j += 1
                continue
            lo = max(j - 2, 0)
            hi = min(j + 2, len(idx) - 1)
            win = [idx[i] for i in range(lo, hi + 1) if i != j]
            a, b = win[0], win[-1]
            xs = x[a:b + 1]
            ys = y[a:b + 1]
            local = np.array(win) - a
            # the outer keys of the window are fully pinned, the middle ones
            # are free (unless they were pinned already)
            nv = np.array([v[i] if (i in (lo, hi) or np.isfinite(vp[i])) else np.nan
                           for i in range(lo, hi + 1) if i != j])
            ns = np.array([m[i] if i in (lo, hi) else sp[i]
                           for i in range(lo, hi + 1) if i != j])
            nv[0], nv[-1] = v[lo], v[hi]
            ns[0], ns[-1] = m[lo], m[hi]
            try:
                fv, fm = fit_keys(xs, ys, local, nv, ns)
            except np.linalg.LinAlgError:
                j += 1
                continue
            err = np.abs(evaluate(xs, xs[local], fv, fm) - ys) / tol[a:b + 1]
            if err.max() <= 1.0:
                keep = [i for i in range(lo, hi + 1) if i != j]
                for slot, i in enumerate(keep):
                    v[i], m[i] = fv[slot], fm[slot]
                del idx[j], v[j], m[j], vp[j], sp[j]
                removed = True
            else:
                j += 1
        if not removed:
            break
    return _make(x, idx, v, m, vp, sp)


def reduce_keys(x, y, tolerance, keep_extremes=True, do_prune=True, max_rounds=80):
    # returns (keys, worst). worst is the biggest error as a fraction of the
    # tolerance, so <= 1 means we made it
    #
    # tolerance can be one number or one per frame. per frame is how the pose
    # solver tells a curve "be careful here, the foot's planted" or "do what
    # you like, nobody can see this"
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    tol = np.broadcast_to(np.asarray(tolerance, dtype=float), (n,))
    tol = np.maximum(tol, 1e-9)

    # flat-ish channel, one key is enough
    lo, hi = float(y.min()), float(y.max())
    if n == 1 or hi - lo <= 2.0 * float(tol.min()):
        mid = 0.5 * (lo + hi)
        k = _make(x, [0], [mid], [0.0], [np.nan], [np.nan])
        return k, float((np.abs(y - mid) / tol).max())

    slope_guess = np.gradient(y, x)
    keys = {0, n - 1}
    pinned = {0, n - 1}  # ends stay exact so loops still line up
    flat = set()
    if keep_extremes:
        peaks = find_extremes(y, 2.0 * float(np.median(tol)))
        keys.update(peaks)
        flat.update(peaks)

    result = None
    for _ in range(max_rounds):
        kidx = np.array(sorted(keys))
        vpin = np.array([y[i] if i in pinned else np.nan for i in kidx])
        spin = np.array([0.0 if i in flat else np.nan for i in kidx])
        kv, km = fit_keys(x, y, kidx, vpin, spin, slope_guess=slope_guess)

        over = np.abs(evaluate(x, x[kidx], kv, km) - y) / tol
        if over.max() <= 1.0:
            result = _make(x, kidx, kv, km, vpin, spin)
            break

        changed = False
        for j in range(len(kidx) - 1):
            a, b = kidx[j], kidx[j + 1]
            if b - a > 1:
                inner = over[a + 1:b]
                i = int(inner.argmax())
                if inner[i] > 1.0:
                    keys.add(a + 1 + i)
                    changed = True
            elif over[a] > 1.0 or over[b] > 1.0:
                # neighbours with nothing in between. the only thing left to
                # try is stopping their values from drifting
                for kk in (a, b):
                    if kk not in pinned:
                        pinned.add(kk)
                        changed = True

        # a key sitting on a bad frame: pin it to the data
        for kk in kidx[over[kidx] > 1.0]:
            if kk not in pinned:
                pinned.add(int(kk))
                changed = True
        # a flat tangent that's making things worse, drop the flat
        if not changed and flat:
            flat.clear()
            changed = True
        if not changed:
            break

    if result is None:
        # shouldn't really happen, but if it does we just key every frame. no
        # savings, but at least we never hand back something wrong
        allk = np.arange(n)
        kv, km = fit_keys(x, y, allk, y.copy(), None, slope_guess=slope_guess)
        result = _make(x, allk, kv, km, y.copy(), np.full(n, np.nan))
    elif do_prune and len(result) > 3:
        result = prune(x, y, tol, result)

    return result, float((np.abs(result.eval(x) - y) / tol).max())


# ---------------------------------------------------------------------------
# shared key times
# ---------------------------------------------------------------------------
#
# same idea as above, but for a few curves that have to share their key
# frames: all the channels of one bone. a quat keyed on different frames per
# component is a pain to touch by hand. drag one key and the rotation goes
# weird until you fix the other three, and the dope sheet turns into confetti.
# so a frame counts as "bad" if any of the curves is off there, and a key goes
# into every curve at once. each curve still gets its own values and slopes

def _fit_shared(x, Y, idx, VP, SP, guesses):
    V, M = [], []
    for j in range(len(Y)):
        v, m = fit_keys(x, Y[j], idx, VP[j], SP[j], slope_guess=guesses[j])
        V.append(v)
        M.append(m)
    return V, M


def reduce_shared(x, Y, TOL, do_prune=True, max_rounds=200):
    # Y is (curves, frames). TOL is the same shape or broadcasts to it. gives
    # back (list of Keys that all share idx, worst ratio)
    x = np.asarray(x, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    m, n = Y.shape
    TOL = np.maximum(np.broadcast_to(np.asarray(TOL, dtype=float), (m, n)), 1e-9)

    flat = all(float(np.ptp(Y[j])) <= 2.0 * float(TOL[j].min()) for j in range(m))
    if n == 1 or flat:
        out, worst = [], 0.0
        for j in range(m):
            mid = 0.5 * (float(Y[j].min()) + float(Y[j].max()))
            out.append(_make(x, [0], [mid], [0.0], [np.nan], [np.nan]))
            worst = max(worst, float((np.abs(Y[j] - mid) / TOL[j]).max()))
        return out, worst

    guesses = [np.gradient(Y[j], x) for j in range(m)]
    keys = {0, n - 1}
    pinned = [{0, n - 1} for _ in range(m)]
    result = None
    for _ in range(max_rounds):
        kidx = np.array(sorted(keys))
        VP = [np.array([Y[j][i] if i in pinned[j] else np.nan for i in kidx]) for j in range(m)]
        SP = [np.full(len(kidx), np.nan) for _ in range(m)]
        V, M = _fit_shared(x, Y, kidx, VP, SP, guesses)
        each = np.array([np.abs(evaluate(x, x[kidx], V[j], M[j]) - Y[j]) / TOL[j]
                         for j in range(m)])
        over = each.max(axis=0)
        if over.max() <= 1.0:
            result = [_make(x, kidx, V[j], M[j], VP[j], SP[j]) for j in range(m)]
            break

        changed = False
        for q in range(len(kidx) - 1):
            a, b = kidx[q], kidx[q + 1]
            if b - a > 1:
                inner = over[a + 1:b]
                i = int(inner.argmax())
                if inner[i] > 1.0:
                    keys.add(a + 1 + i)
                    changed = True
            elif over[a] > 1.0 or over[b] > 1.0:
                for j in range(m):
                    if each[j, a] > 1.0 or each[j, b] > 1.0:
                        for kk in (a, b):
                            if kk not in pinned[j]:
                                pinned[j].add(kk)
                                changed = True
        for kk in kidx:
            for j in range(m):
                if each[j, kk] > 1.0 and kk not in pinned[j]:
                    pinned[j].add(int(kk))
                    changed = True
        if not changed:
            break

    if result is None:
        allk = np.arange(n)
        result = []
        for j in range(m):
            v, mm = fit_keys(x, Y[j], allk, Y[j].copy(), None, slope_guess=guesses[j])
            result.append(_make(x, allk, v, mm, Y[j].copy(), np.full(n, np.nan)))
    elif do_prune and len(result[0]) > 3:
        result = prune_shared(x, Y, TOL, result)

    worst = max(float((np.abs(result[j].eval(x) - Y[j]) / TOL[j]).max()) for j in range(m))
    return result, worst


def prune_shared(x, Y, TOL, keys):
    # prune() but for shared key times. a key frame only goes if every curve
    # still fits without it
    m = len(keys)
    idx = list(keys[0].idx)
    V = [list(k.v) for k in keys]
    Mm = [list(k.m) for k in keys]
    VP = [list(k.val_pin) for k in keys]
    SPn = [list(k.slope_pin) for k in keys]
    for _ in range(3):
        removed = False
        j = 1
        while j < len(idx) - 1:
            if any(np.isfinite(VP[c][j]) or np.isfinite(SPn[c][j]) for c in range(m)):
                j += 1
                continue
            lo = max(j - 2, 0)
            hi = min(j + 2, len(idx) - 1)
            keep = [i for i in range(lo, hi + 1) if i != j]
            win = [idx[i] for i in keep]
            a, b = win[0], win[-1]
            xs = x[a:b + 1]
            local = np.array(win) - a
            fits = []
            for c in range(m):
                nv = np.array([V[c][i] if (i in (lo, hi) or np.isfinite(VP[c][i])) else np.nan
                               for i in keep])
                ns = np.array([Mm[c][i] if i in (lo, hi) else SPn[c][i] for i in keep])
                try:
                    fv, fm = fit_keys(xs, Y[c][a:b + 1], local, nv, ns)
                except np.linalg.LinAlgError:
                    fits = None
                    break
                err = np.abs(evaluate(xs, xs[local], fv, fm) - Y[c][a:b + 1]) / TOL[c][a:b + 1]
                if err.max() > 1.0:
                    fits = None
                    break
                fits.append((fv, fm))
            if fits is None:
                j += 1
                continue
            for c in range(m):
                for slot, i in enumerate(keep):
                    V[c][i], Mm[c][i] = fits[c][0][slot], fits[c][1][slot]
                del V[c][j], Mm[c][j], VP[c][j], SPn[c][j]
            del idx[j]
            removed = True
        if not removed:
            break
    return [_make(x, idx, V[c], Mm[c], VP[c], SPn[c]) for c in range(m)]
