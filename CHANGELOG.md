# Changelog

## 3.1.0

- **Key Budget**: set a max key count and it finds the best quality that fits.
- **Remove Static Channels**: curves that never move and sit at rest get deleted.
- **Deep Prune**: tries removing every key (or merging two into one) and keeps
  the change if the body stays inside budget. Has a bend guard so fast swings
  don't turn into corners.
- **Auto Cutoff**: the jitter filter picks its cutoff from the measured noise,
  per bone. Capped so it can't move the body past Body Drift. Fixes the
  Game preset wrecking fast clips (RUN was 34 mm body error, now ~3.5 mm).
- **Key layout**: Per Curve (default) or Per Bone.
- Lock Peaks now only applies to location curves.
- Budget search warns when it can't reach the number without the motion changing.

## 3.0.0

- Whole pose solve: error is measured on skin points on the body, not per curve.
- Contact detection and locking for planted feet.
- Spike gating on the pose, so the solver's compensation doesn't get undone.
- Rewritten for Blender 5.x layered actions (slots and channelbags).

## 2.1.0

- Fixed the jittery planted leg.

## 2.0.0

- First rewrite from RE:JEMS-Alter.
