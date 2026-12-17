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

1. **Define the search.** Name the target, its anchor or search region, the places and
   views that could satisfy the goal, and the evidence that ends it. For a USB-A port,
   the anchor is the laptop chassis and the likely search region is its side faces,
   not the screen, keyboard, table, or loose USB stick. Rank measured clues first
   (a visible opening or an accessible labeled side), then reachable uninspected
   sides. A category prior is not proof of which side holds the port. Separate required
   observations (a top **and** a side photo) from alternatives (either side showing a
   readable label). A point, a camera move, or a VLM guess alone is not success.
2. **Plan only useful viewpoints and snapshot points.** Start with the calibrated fixed
   head camera if it can answer a missing question without moving. When it sees only
   the coarse target, plan wrist poses from its observed geometry: face-relative
   bearing, elevation, stand-off, and the measured clear transit to each pose.
   Prefer short reachable moves with a clear line of sight. Take one snapshot after
   settling at each selected pose, not at every transit waypoint. Capture again only
   for new coverage, a materially different angle or scale, or a fresh temporal
   sample when the target can move. Confirm a plausible hit locally before scanning
   more faces. Never infer that an unseen surface lacks a feature or move the part
   just to get a photograph.
3. **Capture and check after each view.** For a stationary target with an open hand
   use `inspect_views`. Pass a stable scan ID, the object description, a coarse measured
   world point, named goals, and an ordered sequence. Each goal is
   `(visual criterion, min elevation, max elevation)` in degrees above horizontal.
   Python checks calibration, target projection and the **measured** viewing elevation;
   the configured visual reviewer sees the actual saved snapshot and scores the visible
   criteria. Use paths in `result["evidence"]` as the final photos. Label a candidate with
   `helps` when it is only useful for certain goals; it is skipped if those goals are
   already satisfied. If precise coordinates are needed, localize the feature on the
   fresh calibrated RGB-D view where it became visible, not at its earlier occlusion.

   For a plug on a stand with a top-photo and a side-photo requirement:
   ```python
   goals = {
       "top": ("The whole plug is sharp and its top surface and metal end are distinguishable.", 65, 90),
       "side": ("The plug's side profile is sharp and not hidden by its stand or the robot.", 0, 40),
   }
   views = [
       {"camera": "wrist", "elevation_deg": 90, "stand_off": top_distance, "helps": ["top"]},
       {"camera": "wrist", "elevation_deg": side_elevation, "bearing": clear_side,
        "stand_off": side_distance, "helps": ["side"]},
       {"camera": "wrist", "elevation_deg": side_elevation, "bearing": other_clear_side,
        "stand_off": side_distance, "helps": ["side"]},
   ]
   result = inspect_views("plug-top-and-side", plug_description, observed_plug_center, goals, views,
                          clearance_z=observed_clearance_height, max_views=3, wall_budget_s=60)
   print(result)
   ```
   Bearings are world-XY angles from the target toward a clear camera position, in radians.
   Elevation is degrees above horizontal; stand-off is in metres. The commanded hand
   angle is not proof of camera elevation: use live camera pose and target projection,
   especially when the wrist camera is offset. A near-horizontal shot might not leave
   clearance for the hand; report an unmet angle instead of relabeling or weakening the
   requirement. Do not send wrist candidates without an observed clear
   transit. If the hand is holding a part, use the task-specific scan that preserves it.
4. **Stop or adapt once.** Stop immediately at `satisfied`, `timeout`, or `view_limit`.
   On `needs_views`, add only a distinct viewpoint addressing a remaining requirement;
   reuse the same scan ID, target, and goal definitions. The same ID keeps snapshots,
   attempted views, count, and original deadline. Do not create another ID to reset it.
   Report captured evidence and missing observations on failure. The deadline prevents
   starting additional work; an external watchdog bounds a blocked motion/provider call.

**Example: find a hidden laptop port.** Use the dedicated scan instead of photographing
each face with `inspect_views`. Its overview pose looks toward the selected chassis side,
then a closer pose tests a plausible opening from a spatially distinct wrist view. Use
`preferred_sides` only for observed robot-relative priorities (`near`, `right`, `far`,
`left`); it changes the order, not coverage or confirmation. Without a clue, omit it.
```python
port = scan_opening(chassis_description, matching_port_description, opening_width_m,
                    low_deck=True, inspection_only=True, wall_budget_s=60)
print(port["outcome"], port.get("coverage"))
```
This open-hand scan needs no contact. When combining with `touch-guided-insertion`,
scan before pickup. Reuse the same descriptions and width to resume or retrieve a
confirmation after pickup. Omit `inspection_only` only if already holding a verified
plug and no confirmation is cached. Port confirmation is not tactile seating success.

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
