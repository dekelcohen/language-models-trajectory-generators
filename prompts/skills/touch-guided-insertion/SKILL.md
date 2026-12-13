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
   aim one close-up wrist view, not to close the jaws. In that capture, resolve the housing
   center and its opposing short-axis surfaces. Locate the tip separately if visible. For
   example, if a tip query returns the same point as the housing, don't average them or sweep
   multiple angles. Take one different bearing only if it can reveal the occluded feature.
   Plan the grasp with the tip outside the pads, leaving enough free length for insertion.

   If depth does not resolve the housing height, use a connector-type height prior checked
   against the close image, never the detection box (it can include the stand or cable).
   When using a top touch, close the empty gripper above the highest observed surface and
   call `move_until_contact([0, 0, -1], max_travel=probe_travel)` with travel bounded by the
   visible surface and its uncertainty. Read `eef_pos` only if `outcome == "contact"`.
   A position trajectory ending or stalling is not touch evidence. Reject a contact
   inconsistent with the visible housing height, such as a contact on the support or
   a neighbor. Then retract and open.
   Choose fingertip center = touched top minus half the housing's **vertical thickness**
   (not its width or length). Check that the target height lies within the housing and
   above its support. Pass
   `fingertip_to_command_pose([*center, g["rotation"]])` to the trajectory generator, not
   the raw fingertip point. It applies the calibrated gripper offset. Convert measured
   fingertip start poses the same way, but never convert `execute_trajectory`'s `pose`
   again (it's already a command pose). Before closing, check measured `eef_pos` against
   the intended housing center. Correct small settling error with previous command plus
   measured error; stop if it does not shrink. Don't close on the table.
   Call `check_grasp(g, for_insertion=True)` after closing. `ok=False` means don't lift;
   a `warning` means reassess the image and measured closure rather than blindly regrasping.
   Make a straight 2-3 cm test lift from closure before carrying farther. This is a
   measurement step, not the full lift to a carry pose. A first lift over 6 cm for a small
   plug is a warning, not a rejection if hold and the latest tip observations are valid.
   After that lift and before turning the wrist, query the same fresh RGB-D frame for two
   distinct landmarks: the thicker housing center and the center of the far end of the
   mating tip (not the base of the metal or a finger). Use `include_held=True` and one
   candidate per query; set `capture=False` on the second query to reuse the frame. Call:
   ```python
   v = verify_grasp(g, held_center, held_tip, for_insertion=True)
   ```
   `ok` checks hold and motion. `tip_status == "ready"` is separate. If the tip is occluded,
   pass `None`, leave the plug held and submit the physical pickup for review. Review verifies
   the intended plug left its support and stayed held, not that a tip point was measured.
   For a top-down seating grasp, the housing-to-tip vector must be nearly horizontal.
   If `tip_not_horizontal` is reported, check whether depth hit a finger or the background
   before deciding that the connector is physically tilted.

2. **Resolve the held tip, then scan the fixed device once.** If the test lift passed but
   the wrist view cannot distinguish both landmarks, use the fixed head camera as a
   different sightline, not another rigid wrist view of the same occlusion. Each capture
   records both cameras. For a missing or suspect wrist landmark, use
   `locate_with_wrist_camera(..., max_points=1, include_held=True, camera="head", zoom=4, capture=False)`
   without moving. A housing seen by the wrist and a tip seen by the head in that same
   capture form a valid 3-D pair; do not throw away the good wrist point. Then call
   `verify_grasp(None, held_center, held_tip, for_insertion=True)`. This updates the same
   live grasp without putting the plug down. If still unresolved, stop before seating.
   For a roughly rectangular device, use a segmentation description
   for the base alone (e.g. the low horizontal keyboard deck/chassis meeting the support,
   excluding the upright screen, lid and table). Don't treat an isolated vertical screen
   as the base. Never switch off the motion guard to reach a blocked or unreachable view.
   Supply the observed opening width or a connector-category prior, in metres:
   ```python
   s = scan_opening(base_description, port_description, opening_width_m, low_deck=True)
   ```
   Use `low_deck=True` for a low horizontal chassis with a separate taller lid or attachment;
   omit it for upright devices.
   This is the port-specific variant of the `active-vision` skill; use this scan instead
   of collecting redundant generic snapshots. The route uses the measured footprint,
   robot base and observed obstacles. It checks a
   plausible opening with a second view before moving to another face, then stops if
   confirmed. Multiple dots in one image are not confirmations. A cropped or hidden side
   is not evidence that the port is absent. Use the same descriptions and width across
   subtasks: an interrupted scan retains inspected views and the two-view refinement budget
   for that fixed device. A blocked move can be retried only from a new measured position.
   `grasp_recheck_required` means the guard stopped a jam but still measured a hold and
   unchanged jaw gap. Do not open the jaws or repeat the blocked move. With the guard
   on, retreat along a checked clear direction for at least 15 mm measured displacement.
   Capture fresh RGB-D and re-point both held landmarks; call
   `verify_grasp(None, held_center, held_tip, for_insertion=True)`. Resume only on `ready`;
   if retreat or re-verification fails, stop rather than accepting the old tip pose.
   Do not move the device to expose an edge,
   aggregate unrelated points from one face, or repeatedly ask for a top edge. A top-edge
   point is optional rejection evidence, not an insertion target.

3. **Seat the confirmed opening.** Only on `s["outcome"] == "confirmed"`:
   ```python
   r = seat_scanned_opening(s, insertable_tip_length_m, opening_width_m)
   ```
   Use observed insertable depth or a connector-category prior. Don't reset yaw to a
   fixed heading: rotating the hand rotates the plug, and a 180-degree error presents
   the housing instead of the tip. This helper rotates the verified
   in-hand tip onto the inward face axis, checks clearances, and uses two low-force touches
   on solid face beside the opening. The projection of visual face point minus mean measured
   contact fingertip position onto the inward axis estimates fingertip-to-tip offset. A
   mismatch with the visual in-hand offset, inconsistent normal, or inadequate pad clearance
   stops the attempt. The remaining time goes to force-guided search around the confirmed
   location. The gripper stays closed. `seated` is verified by the tactile controller; only
   after seating release and retreat along the outward axis for unplug-free withdrawal.

   `timeout`, `scan_incomplete`, `unconfirmed`, `no_opening`, and `*_unavailable` are not
   success. Resume an interrupted scan only after addressing its blocker; do not loop or
   try to reset its budget by rephrasing the request. If the grasp is lost, only re-pick after fresh
   positive visual localization followed by a new measured closure and test motion. Don't
   open a good grasp on the assumption the item fell. If recovery is not supported by the
   current views, stop and report what is missing.

For openings not on scannable rectangular devices, use a close calibrated view and the same
verified grasp and guarded-touch checks. `insert_with_touch` can take a wall budget, an observed
tool offset and, for along-face uncertainty, a bounded search line. Never use a wide blind sweep
or a single weak point as proof that a matching opening was found.
