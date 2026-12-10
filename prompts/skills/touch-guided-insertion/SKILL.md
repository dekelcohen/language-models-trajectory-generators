---
name: touch-guided-insertion
scope: subtask
description: >
  Pick up a small plug / peg / connector (USB-A, USB-C, HDMI, charger cable, peg, mains plug) and
  insert it into a tight opening using a verified grasp, calibrated wrist RGB-D and force feedback.
  Load for both pickup and insertion. APIs: focus_wrist_camera, scan_opening, seat_scanned_opening.
license: MIT
metadata:
  category: manipulation
  tags: [insert, plug, connector, usb, hdmi, socket, peg-in-hole, touch, force]
  requires: [touch]
---

# Touch-guided insertion

1. **Verify the pickup.** Load `verify-precision-grasp`. For a small plug use the head point to
   aim the close-up wrist view, not to close the jaws. Resolve the housing edges, the housing
   center and the metal tip separately. Use the opposing edges across the housing's short axis,
   not the length of the plug or the width of its support. Keep the exposed tip outside the pads.
   `plan_grasp(..., require_feature_clearance=True)` checks tip projection; when picking the
   grasp center, also leave enough free length for the intended insertion depth.

   If depth does not resolve the housing height, use a connector-type height prior checked
   against the close image, never the detection box (it can include the stand or cable).
   When using a top touch, close the empty gripper and probe down from above the highest
   observed surface; reject contact on the support or a neighbor. Then retract and open.
   Choose fingertip center = touched top minus half the housing height. Top-down trajectory
   commands are above the measured fingertip position by the robot's gripper depth offset.
   Correct settling with previous command plus measured error; stop if it does not shrink.
   Check `check_grasp(g)["ok"]` immediately after closing. Lift a short distance, re-observe
   the same center and tip (use `include_held=True`), and require `verify_grasp` to pass before
   carrying. A stall on something is not proof of grip orientation.

2. **Scan a fixed, approximately rectangular device base once.** Use a segmentation description
   for the base alone (e.g. keyboard deck and its chassis, not the lid, table or full scene).
   Supply the observed opening width or a connector-category prior, in metres:
   ```python
   s = scan_opening(base_description, port_description, opening_width_m)
   ```
   The route uses the measured footprint, robot base and observed obstacles. It takes one
   wrist view per feasible side and at most two closer views of plausible openings. Multiple
   dots in one image are not confirmations. A cropped or hidden side is not evidence that
   the port is absent. Use the same descriptions across subtasks; the scan is kept for the
   fixed device and is not repeated on retries. Do not move the device to expose an edge,
   aggregate unrelated points from one face, or repeatedly ask for a top edge. A top-edge
   point is optional rejection evidence, not an insertion target.

3. **Seat the confirmed opening.** Only on `s["outcome"] == "confirmed"`:
   ```python
   r = seat_scanned_opening(s, insertable_tip_length_m, opening_width_m)
   ```
   Use observed insertable depth or a connector-category prior. This rotates the verified
   in-hand tip onto the inward face axis, checks clearances, and uses two low-force touches
   on solid face beside the opening. The projection of visual face point minus mean measured
   contact fingertip position onto the inward axis estimates fingertip-to-tip offset. A
   mismatch with the visual in-hand offset, inconsistent normal, or inadequate pad clearance
   stops the attempt. The remaining time goes to force-guided search around the confirmed
   location. The gripper stays closed. `seated` is verified by the tactile controller; only
   after seating release and retreat along the outward axis for unplug-free withdrawal.

   `timeout`, `unconfirmed`, `no_opening`, and `*_unavailable` are not success. Do not keep
   replaying the scan or reset its budget. If the grasp is lost, only re-pick after fresh
   positive visual localization followed by a new measured closure and test motion. Don't
   open a good grasp on the assumption the item fell. If recovery is not supported by the
   current views, stop and report what is missing.

For openings not on scannable rectangular devices, use a close calibrated view and the same
verified grasp and guarded-touch checks. `insert_with_touch` can take a wall budget, an observed
tool offset and, for along-face uncertainty, a bounded search line. Never use a wide blind sweep
or a single weak point as proof that a matching opening was found.
