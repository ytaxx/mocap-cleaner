# Mocap Cleaner: Blender Motion Capture Keyframe Reducer and Animation Cleanup Add-on

Blender add-on for cleaning up motion capture (mocap) animation and reducing keyframes, so FBX animations are game-ready. Removes jitter, foot sliding and spikes, and cuts a 166,000-key mocap clip down to about 4,000 keys with low error.

Works as a Blender 4.4+ extension

![the sidebar panel](docs/images/panel.png)

## What it's for

- Cleaning raw mocap for games, real-time engines and animation pipelines
- Reducing keyframes / key count on FBX and Blender armature animations
- Fixing jittery animation and foot sliding on mocap-captured characters
- Retargeting-ready, low-poly-friendly animation cleanup for Unity, Unreal, Godot and other engines

## Features

- Keyframe reduction with Bezier handles, still editable by hand
- Key budget mode: set a max keyframe count, it finds the best quality that fits
- Jitter smoothing (low-pass filter) with auto cutoff per bone, sharp on fast moves
- Spike and pop removal, checked against bone positions so planted feet don't jump
- Foot slide fix: planted feet locked onto straight lines
- Whole-pose error check on skin points, not per curve
- Rotation flip fixing (quaternion sign flips, Euler wraps)
- Deep prune: removes redundant keys while the body stays within error budget
- Static rest-pose channel removal
- Per Curve or Per Bone key layout
- Presets: Precise, Game, Aggressive

## Demo

https://github.com/user-attachments/assets/8362295e-ebb1-4d8c-9845-794cacf580d2

[Before video download](docs/videos/before.mp4)

https://github.com/user-attachments/assets/e2235269-9452-4f9a-8252-e1b462c17b30

[After video download](docs/videos/after.mp4)

If the videos don't play here, download them directly

## Benchmarks

Mocap test file: 65 bones, 520 curves, 330 frames at 30fps, **166,400 keys**.

| Mode | Keys | Body error (mean / max) | Foot slide |
|---|---|---|---|
| Game, Key Budget 4000 | 3,861 | 2.1 mm / 14 mm | 5.5 mm -> 2.7 mm |
| Game, default | ~9,000 | 0.8 mm / 13 mm | 5.5 mm -> 2.6 mm |

UnityChan clips, Game preset:

| Clip | Keys before | Keys after | Body error (max) |
|---|---|---|---|
| RUN00_F | 19,830 | ~2,650 | 3.5 mm |
| WALK00_B | 92,290 | ~5,400 | 6.1 mm |
| WAIT02 | 163,570 | ~5,150 | 6.3 mm |
| LOSE00 | 71,310 | ~2,700 | 1.8 mm |

Numbers come from my own runs, not a formal test suite.

> **Disclaimer:** This is a personal project. I'm currently using it to optimize the animations for my
upcoming game. It's provided as-is, with no guarantees, and is still being tested on real production da
ta. (that's the reason for v3.1.0)
> 
