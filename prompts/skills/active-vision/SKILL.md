---
name: active-vision
scope: subtask
description: >
  Active perception: plan a bounded sequence of camera viewpoints to reveal occluded
  targets, get close-ups too small for the head camera, or detect a moving target.
  Combine with a task-specific skill when it has stricter evidence or motion rules.
metadata:
  category: perception
  tags: [scan, inspect, camera, snapshot, occlusion, opening]
---

# Active vision

1. **Define what would stop the scan.** From the task, name the target, the evidence it
   needs, and how many distinct observations are necessary. Separate required observations
   (a top **and** a side photo) from alternatives (any one view of a readable label).
   State observable requirements: the correct part fills enough of the frame, the
   requested surface is visible, the image is sharp, or a feature agrees across views.
   A point, a camera move, or a VLM guess alone is not success.
2. **Plan only useful views.** Start with a useful calibrated fixed head camera view if
   one can satisfy a missing requirement. Otherwise choose a wrist viewpoint from observed
   target and support geometry. List viewpoints in order of information per move: prefer
   clear lines of sight, distinct bearings or elevations, and short reachable transits.
   Include a different bearing for likely occlusion, not a series of nearly identical
   images. Never infer that a hidden surface lacks a feature. Don't move the part to get
   a photograph unless the task specifically asks for manipulation.
3. **Capture and check after each view.** For a stationary target with an open hand
   use `inspect_views`. Pass a stable scan ID, the object description, a coarse measured
   world point, named goals, and an ordered sequence. Each goal is
   `(visual criterion, min elevation, max elevation)` in degrees above horizontal.
   Python checks calibration, target projection and the **measured** viewing elevation;
   the configured visual reviewer sees the actual saved snapshot and scores the visible
   criteria. Use paths in `result["evidence"]` as the final photos.

   For a plug on a stand with a top-photo and a side-photo requirement:
   ```python
   goals = {
       "top": ("The whole plug is sharp and its top surface and metal end are distinguishable.", 65, 90),
       "side": ("The plug's side profile is sharp and not hidden by its stand or the robot.", 0, 40),
   }
   views = [
       {"camera": "wrist", "elevation_deg": 90, "stand_off": top_distance},
       {"camera": "wrist", "elevation_deg": side_elevation, "bearing": clear_side, "stand_off": side_distance},
       {"camera": "wrist", "elevation_deg": side_elevation, "bearing": other_clear_side, "stand_off": side_distance},
   ]
   result = inspect_views("plug-top-and-side", plug_description, observed_plug_center, goals, views,
                          clearance_z=observed_clearance_height, max_views=3, wall_budget_s=60)
   print(result)
   ```
   Bearings are world-XY angles from the target toward a clear camera position, in radians.
   Elevation is degrees above horizontal; stand-off is in metres. A near-horizontal request
   might not leave clearance to move the hand; report any unmet angle instead of claiming
   a top view is a side view. Do not send wrist candidates without an observed clear
   transit. If the hand is holding a part, use the task-specific scan that preserves it.
4. **Stop or adapt once.** Stop immediately at `satisfied`, `timeout`, or `view_limit`.
   On `needs_views`, add only a distinct viewpoint addressing a remaining requirement;
   reuse the same scan ID, target, and goal definitions. The same ID keeps snapshots,
   attempted views, count, and original deadline. Do not create another ID to reset it.
   Report captured evidence and missing observations on failure. The deadline prevents
   starting additional work; an external watchdog bounds a blocked motion/provider call.

**Composition: find a matching laptop port while holding a verified plug.** Take the
goal and stopping rules from this skill, then use `touch-guided-insertion` and
`scan_opening` instead of photographing each face with `inspect_views`. The port scan
plans around the measured chassis, obtains calibrated wrist points, and checks a
candidate from a spatially distinct view. Confirming a port ends the scan without
covering unrelated faces. Port confirmation is not tactile seating success.

**Moving target or a target that may enter view.** Watch a calibrated fixed view first
instead of reusing a stale location to move the arm. For example, watch a clearly
described part in the observed workspace around a tray:
```python
observations = watch_target(unique_description, observed_region_center, observed_region_radius,
                            camera="head", max_samples=4, wall_budget_s=20)
```
The VLM reacquires from each fresh frame; Python rejects out-of-region or ambiguous
multi-target results. Stop on `visible`, `sample_limit`, or `timeout`. If the goal is
to establish displacement, supply `min_displacement_m` larger than RGB-D and pointing
uncertainty. Only successive unambiguous detections within the same region can return
`displaced`. Treat this as sampled evidence, not continuous identity tracking or a
prediction. Output timestamps and camera-derived positions; an occluded or ambiguous
frame breaks continuity. A periodic sample may miss a fast object. When task-enabled
`track_objects` is available, seed it from fresh visible points for continuous
trajectory-time tracking; stop or reacquire if tracking is lost. For passive sampling
the scene must advance independently; do not move the robot solely to generate motion
in a paused simulator.
