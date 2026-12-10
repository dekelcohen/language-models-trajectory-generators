---
name: verify-precision-grasp
scope: subtask
description: >
  Plan and verify a precise pinch on an observed object or handle before a consequential lift,
  pull, or insertion. Check contact against the visible cross-section and confirm the same
  feature follows a short test motion. Works for held parts and articulated handles.
metadata:
  category: manipulation
  tags: [grasp, pinch, handle, plug, lift, pull, insertion]
---

# Verify a precision grasp

1. **Observe before closing.** At a closer unobstructed view, find two opposing surfaces on the
   cross-section you want the jaws to pinch, and its center. Use camera-derived 3D points on the
   actual part, not points on its support, door panel, or cable. Prefer the narrow dimension for
   an elongated part. For a required free feature, also locate it (e.g. the exposed connector tip).
   For a small or partially occluded object, treat a head-camera point as an approximate search
   center, not a closure target. With an open hand call `focus_wrist_camera(coarse_xyz, clearance_z)`
   where `clearance_z` clears the observed obstacles along the transit. On `centered` or `in_frame`,
   query `locate_with_wrist_camera(description, capture=False, zoom=2)` for each feature. These
   queries share the same calibrated depth frame. Cropping helps the model attend to small details;
   it does not recover occluded pixels. If still occluded or unresolved, use a measured clear
   bearing (`focus_wrist_camera(..., bearing=angle)`, radians from the target toward the viewing
   side), then query that capture. Don't invent a span.
2. **Plan and close.** `g = plan_grasp([side1, side2], center=center, feature=feature,
   section_height_m=height, feature_clearance_m=clearance)` uses world XYZ metres. The last three
   arguments are optional. `require_feature_clearance=True` uses the robot's pad clearance.
   `g["rotation"]` closes across the observed span on a top-down pose (None for a tilted section);
   the equivalent angle plus pi closes along the same axis. Command the *fingertip* center at the
   intended section and measure the settled pose before closing. If a valid touch of the top and
   a section-height estimate exist, use top minus half the height for the center's z.
3. **Check closure.** `c = check_grasp(g)` checks the actual settled center, measured closing
   orientation and jaw gap. For a tilted grasp pass `closing_axis=` from the measured hand
   orientation. With `feature_clearance_m`, the feature must project past the jaws, accounting
   for observation uncertainty. `gripper_holding()` alone only says the jaws stalled.
   If `c["ok"]` is false, don't move to the next task: recover while the part is in view.
4. **Verify a short lift or pull.** Use a short nearly straight lift for a loose object or a
   guarded pull in the allowed direction for a handle. Re-observe the same section center (and
   free feature, if specified) after motion. For deliberate observations of the held object pass
   `include_held=True` to wrist pointing. `verify_grasp(g, observed_center, observed_feature)`
   checks measured motion, stable jaw gap, and that those points followed the hand. A missing
   detection is not success; take one better view. If the object did not follow, or the gap
   changed, stop and reacquire it before closing again.

For connector pickup, `for_insertion=True` on both grasp checks separates measured hold/test
motion from noisy camera geometry. A gap mismatch against an uncertain visual span is a warning;
the same jaw gap changing during the lift is a hard failure. A ready tip needs distinct fresh
housing and tip points from the held object, not an exact match to pre-lift clicks. If the tip
is unresolved but the short lift worked, keep holding and let pickup review judge the object.

On success, `get_grasp_info()["verified"]` carries the grasp ID, measured jaw opening and available
feature direction/offset relative to the hand across subtasks. Opening or losing the grasp
invalidates it. Downstream skills decide which feature must be free and how to use it.
