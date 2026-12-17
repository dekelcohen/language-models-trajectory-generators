# Plug insertion: steps and recovery

1. **Find the port with an empty hand.** Call
   `scan_opening(base_description, port_description, width_m, inspection_only=True, low_deck=True)`.
   Use `low_deck` for a horizontal base with a taller attachment, not for an upright device.
   A depth-backed candidate can get up to four close looks; two consecutive misses stop
   refinement of that candidate. Two spatially distinct agreeing views can return `confirmed`
   without scanning every side. Save the descriptions and width: an identical request retrieves
   the cached result without motion, even after pickup.

   Coverage is per side: `observed` means a frame was usable, not that it contained a port.
   `not_visible` can mean the target was out of frame or that the predicted face failed the depth
   check. If local RGB-D shows an agreeing face at a different depth, the scan can correct
   the footprint and re-aim once on that side. The correction itself isn't an opening vote.
   `route_unavailable` means no checked transit passed before motion; `motion_stalled`
   means the move did not reach its target within controller/tolerance checks. Infeasible poses
   can report reach, hand clearance, or occlusion reasons. `scan_incomplete` means coverage was
   incomplete and no candidate survived; `unconfirmed` means a candidate lacked consensus;
   `no_opening` means observed coverage yielded no candidate. On `timeout` or incomplete coverage,
   address the blocker before resuming the same request. Don't treat an unseen side as empty.
   For example, [214151][scan-first] stalled and saw depth mismatches even with an empty hand.
   Conversely, [local face 06][scan-ok] confirmed from two views on one side.
2. **Plan and check the grasp.** Use head pointing only to aim `focus_wrist_camera`. In the near
   frame, point at the housing and its opposing short-axis surfaces. Use `plan_grasp`,
   `fingertip_to_command_pose`, close, and call `check_grasp`. If it fails, do not lift. If it passes,
   make a straight, short test lift and call `verify_grasp` with fresh held landmarks. A stable
   closure proves a hold, not the identity or alignment of the part. For example, in
   [205128][usb-c] failed pickup attempts reported fingers closed on air.
3. **Resolve the held tip.** `verify_grasp(..., for_insertion=True)` separates measured hold
   (`ok`) from insertion readiness (`tip_status`). `need_housing_and_tip` means one or both
   landmarks are missing; `feature_not_resolved` means the pair is too close for its uncertainty;
   `housing_not_near_jaws` means the estimated housing is inconsistent with the grasp location;
   `tip_not_horizontal` means the resulting line is too tilted for this seating approach. Use a
   different calibrated sightline for occlusion, or recheck depth if a point fell on a finger.
   Only `ready` is usable for seating. The reviewer still checks that the intended plug lifted,
   independent of measured tip readiness. In [203327][tip], the gripper held the plug, but the
   in-hand tip never passed the landmark check.
4. **Seat using the cached scan and live grasp.** On `confirmed` plus a ready held tip, call
   `seat_scanned_opening(scan, insert_depth_m, width_m)`. The guarded approach checks the face
   and tool offset before the bounded tactile search. `seated` is success; `tool_offset_mismatch`
   stops before insertion, and `search_exhausted` means the search ended without seating. If a
   held operation returns `grasp_recheck_required`, retain the grasp, retreat on a checked
   path with the guard enabled, and re-verify both landmarks. `grasp_unavailable` requires a
   new verified grasp before seating. For example, [220551][lost] lost the verified grasp during
   a held scan and did not reach seating. Scan-first avoids carrying the plug during that stage.

[scan-first]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_scan_first_rotated_aws_sonnet55_terra_214151
[scan-ok]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_rotated_local_face_06
[usb-c]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_c_rotated_aws_sonnet55_terra_205128
[tip]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_rotated_aws_sonnet55_terra_203327
[lost]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_reference_aws_sonnet55_terra_220551
