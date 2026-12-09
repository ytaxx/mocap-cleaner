# Mocap Cleaner: Blender Motion Capture Keyframe Reducer and Animation Cleanup Add-on

Blender add-on for cleaning up motion capture (mocap) animation and reducing keyframes, so FBX animations are game-ready. Removes jitter, foot sliding and spikes, and cuts a 166,400-key mocap clip down to about 3,700 to 9,300 keys with low error, depending on the preset.

Works as a Blender 4.4+ extension. Tested on Blender 5.3.

<table>
  <tr>
    <td align="center"><img src="docs/images/main.png" width="200" alt="Main"><br><sub>Main</sub></td>
    <td align="center"><img src="docs/images/cleanup.png" width="200" alt="Cleanup"><br><sub>Cleanup</sub></td>
    <td align="center"><img src="docs/images/pose-and-contacts.png" width="200" alt="Pose & Contacts"><br><sub>Pose & Contacts</sub></td>
    <td align="center"><img src="docs/images/bones.png" width="200" alt="Bones"><br><sub>Bones</sub></td>
    <td align="center"><img src="docs/images/output.png" width="200" alt="Output"><br><sub>Output</sub></td>
  </tr>
</table>

## What it's for

- Cleaning raw mocap for games, real-time engines and animation pipelines
- Reducing keyframes / key count on FBX and Blender armature animations
- Fixing jittery animation and foot sliding on mocap-captured characters
- Animation cleanup for Unity, Unreal, Godot and other engines

## Features

- Keyframe reduction with Fitted (Bezier) or Blender Auto Clamped handles, still editable by hand
- Key Budget: set a max keyframe count, it finds the best quality that fits
- Jitter smoothing (low-pass filter) with auto cutoff per bone, sharp on fast moves
- Spike and pop removal, checked against bone positions so planted feet don't jump
- Foot slide fix: planted feet locked onto straight lines, with a drift limit for contacts
- Whole-pose error check on skin points, not per curve
- Key sliding: each key moves a frame or two to where the body error is lowest
- Rotation flip fixing (quaternion sign flips, Euler wraps)
- Deep prune: removes redundant keys while the body stays within error budget
- Static rest-pose channel removal
- Key layouts: Per Curve, Per Bone, Timeline (one short row of frames, with Bone Rows so each bone has a clean row under it), and Per Pose (one row of whole-body poses)
- Presets: Precise, Precise + Timeline, Game, Game + Timeline (default), Game + Editing, Aggressive, Performance

## Install in Blender

> [!IMPORTANT]
> You need Blender 4.4 or newer. Don't unzip the file, Blender installs the zip directly.

1. Download `mocap_cleaner-3.2.0.zip` from this repository. It's in the top folder, select the files inside it (src) and compress it into a zip. It's easier to download it from the Releases.
2. Open Blender and go to **Edit > Preferences > Get Extensions**.
3. Click the small down arrow at the top right of that page and choose **Install from Disk...**.
4. Select `mocap_cleaner-3.2.0.zip` and confirm. Blender enables it straight away.
5. To use it, select your armature and open the **3D Viewport**, press **N** for the sidebar and pick the **Mocap Cleaner** tab. The same panel is in the **Graph Editor** sidebar.

To update, install the new zip the same way. To remove it, uninstall it from the same page.

## Quick start

1. Select the armature with the animation.
2. Pick a preset. Game + Timeline is the default and a good start for gameplay clips.
3. Press **Clean Mocap**. **Work on a Copy** is on by default, so the original action stays as it was.
4. Check the report in the panel and scrub the timeline.

> [!NOTE]
> The timeline layouts take about 6 minutes on the test clip. Key Budget runs the clean several times, so it takes longer still.

## Demo

https://github.com/user-attachments/assets/97d9693c-3833-4e81-8274-d8fdea508d43

[Before video download](docs/videos/before.mp4)

https://github.com/user-attachments/assets/a7923e3b-babf-4db2-9205-22e2e080ea77

[After video download](docs/videos/after.mp4)

https://github.com/user-attachments/assets/66ef29eb-1ca4-408c-ba3c-94e7af9bfc1e

[Comparing video download](docs/videos/comparing.mp4)

> [!TIP]
> If the videos don't play here, download them directly

## Benchmarks

Test clip: 520 curves, 320 frames at 30 fps, **166,400 keys** in. Error is the distance from the raw mocap, in mm. Foot slide is measured on planted stretches.

| Setting | Keys | Frames | Mean error | Max error |
|---|---|---|---|---|
| Precise + Timeline | 16,818 | 157 | 0.20 mm | 11.6 mm |
| Game + Timeline (default) | 9,327 | 104 | 0.72 mm | 11.7 mm |
| Game + Timeline, Bone Rows off | 5,777 | 104 | 0.85 mm | 11.9 mm |
| Game + Timeline, Key Budget 4000 | 3,690 | 49 | 3.94 mm | 18.7 mm |
| Game + Editing (Per Pose) | 21,944 | 104 | 0.58 mm | 11.7 mm |
| Game (Per Curve) | 5,095 | 320 | 0.79 mm | 11.7 mm |

Foot slide on planted stretches: 5.5 mm raw, 2.2 mm after cleaning (Game + Timeline).

> [!CAUTION]
> This is a personal project. I'm currently using it to optimize the animations for my upcoming game. It's provided as-is, with no guarantees, and is still being tested on real production data.
