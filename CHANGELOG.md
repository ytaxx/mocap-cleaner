# Changelog

## 3.2.0

Test clip: 520 curves, 320 frames at 30 fps, 166,400 keys in. Error is measured against the raw mocap, in mm

### Added
- **Key layout: Timeline** (default). One short row of frames for the whole rig. The body is solved as poses first to find the fewest frames it can live on, then each bone keeps only the keys it needs there. 320 frames down to 104 on the test clip
- **Bone Rows** (on by default, Timeline only). All of a bone's curves share the same frames, so every bone has one clean row under the main row. Costs about 60% more keys. Turn it off for the lowest key count, and for tight Key Budgets
- **Key layout: Per Pose**. Every animated bone keyed on the same frames, so each key is a whole-body pose. Needs Check Pose on a rig. Otherwise it falls back to Per Curve and says so in the panel
- **Handles: Blender Auto**. Keys get Auto Clamped handles, using an exact copy of Blender's tangent math. Costs about 1.7x the keys. Per Pose uses Fitted handles instead
- **Presets**: Precise, Precise + Timeline, Game, Game + Timeline (default), Game + Editing, Aggressive, Performance. A preset sets every setting that changes the look. Key Budget, Work on a Copy and the bone lists stay yours. Touch any covered setting and it switches to Custom. The preset picker is a dropdown
- **Key sliding**: after the deep prune, each key tries a frame or two either way and goes where the body error is lowest. Then the prune runs again on what that freed up
- **Settle pass**: a last pass refits every key in place and takes any gain. Same key count, less drift

### Changed
- **Smarter pop check**: it looks at how hard the motion accelerates compared with the original, not how hard the error bends. A removal is refused only if it makes a pop. Keys dropped by about 20 to 30%, and worst pop went from 1.2 to 0.7 of the budget
- **Foot lock**: a planted foot has to beat the smoothed motion to be accepted. A dragged point is held on its smoothed path, and the bone can turn up to 4 degrees to manage it
- **Contact Drift** default 0.25 -> 0.5. Foot slide is about the same. The lower value cost 15% more frames
- **Key Budget** stops after a few tries when it is within 15% under the target, instead of hunting for an exact fit. About half the full cleans, same result
- Fresh scenes start with their preset's values. The jitter cutoff default was 12 Hz while the Game preset said 6.
- Faster: leaner math in the prune (same keys, about 15 to 20% quicker), plus skipping removals that already failed badly with the same keys around them

### Results on the test clip

| Setting | Keys | Frames | Mean error | Max error |
|---|---|---|---|---|
| Precise + Timeline | 16,818 | 157 | 0.20 mm | 11.6 mm |
| Game + Timeline (default) | 9,327 | 104 | 0.72 mm | 11.7 mm |
| Game + Timeline, Bone Rows off | 5,777 | 104 | 0.85 mm | 11.9 mm |
| Game + Timeline, Key Budget 4000 | 3,690 | 49 | 3.94 mm | 18.7 mm |
| Game + Editing (Per Pose) | 21,944 | 104 | 0.58 mm | 11.7 mm |
| Game (Per Curve) | 5,095 | 320 | 0.79 mm | 11.7 mm |

Foot slide on planted stretches: 5.5 mm raw, 2.2 mm after cleaning (Game + Timeline)

### Known limits
- Timeline with Blender Auto handles picks its frames the older way (about 160 frames) because the new method stalls with Auto handles
- Per Pose stalls with Blender Auto handles, so it uses Fitted ones
- Timeline takes about 6 minutes on the test clip

## 3.1.0

- **Key Budget**: set a max key count and it finds the best quality that fits
- **Remove Static Channels**: curves that never move and sit at rest get deleted
- **Deep Prune**: tries removing every key (or merging two into one) and keeps
  the change if the body stays inside budget. Has a bend guard so fast swings
  don't turn into corners
- **Auto Cutoff**: the jitter filter picks its cutoff from the measured noise,
  per bone. Capped so it can't move the body past Body Drift. Fixes the
  Game preset wrecking fast clips (RUN was 34 mm body error, now ~3.5 mm)
- **Key layout**: Per Curve (default) or Per Bone
- Lock Peaks now only applies to location curves
- Budget search warns when it can't reach the number without the motion changing

## 3.0.0

- Whole pose solve: error is measured on skin points on the body, not per curve.
- Contact detection and locking for planted feet.
- Spike gating on the pose, so the solver's compensation doesn't get undone.
- Rewritten for Blender 5.x layered actions (slots and channelbags).

## 2.1.0

- Fixed the jittery planted leg.

## 2.0.0

- First rewrite from RE:JEMS-Alter.
