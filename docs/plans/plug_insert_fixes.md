# Plug insertion fixes: code-level plan

Branch: `tactile_plug_insert`. Status log: `docs/status/usb_insert.md`.
Evidence: the five latest HF rollouts (2026-12-13, `plug_*_aws_sonnet55_terra_*`), none seated.
Follow `.github/copilot-instructions.md`: pixels + proprioception only, no sim-state leaks into
prompts or decisions, no scene-tuned numbers, category priors stated as priors.

Dec 17 batch: T0, T4, T6 and T8 are implemented. T3 has scan-first prompts and an
API cache, but the planner did not advance after valid scan confirmations in two
rollouts. Carry the structured confirmation into planner state instead of relying
on the visual reviewer or on regenerating the same cache key. T7 now has checked
ring routes, an off-chassis wrist turn and rejection/stall diagnostics; its IK
preflight and clearance policy changes remain open.
The [implementation status](../status/usb_insert.md#dec-17-implementation-batch) separates
local verification from paid rollout validation.

## Root causes (evidence)

| # | Root cause | Where in code | Runs |
|---|---|---|---|
| R1 | The held tip never reaches `tip_status == "ready"`: tip hidden or too small (256 px cameras, plug ~6-15 px), the 3-D housing point more than `max(span, gap) + u` (~2 cm) from the fingertip, or the plug tilted more than 15 deg during pickup | `touch/grasp_check.py:105` `insertion_tip_pose`; `api.py` `verify_grasp` (~2212) | 203327 (8x `need_housing_and_tip`), 205128, 215547, 220551 (6x `housing_not_near_jaws`) |
| R2 | The port scan never confirms: (a) no transit route, (b) `motion_stalled`, (c) `face_not_depth_verified` (6-12 cm error) because the footprint box is unstable (0.341 x 0.198 vs 0.351 x 0.281 m for the same laptop), (d) at most 2 close refinements, and neighbouring slots make the side `ambiguous` | `touch/scan_route.py` `scan_transit_route`; `api.py` `_move_scan_eef` (~1014), `_observe_opening` (~1050); `touch/port_scan.py` `scan_port`; `touch/scan_opening.py` | 214151, 220551 |
| R3 | Scanning while holding: a stall or contact makes the jaw gap drift more than `GRASP_JAW_DRIFT_M` (3 mm), `get_grasp_info` erases `verified`, then `_scan_pose` is None and every remaining side returns `grasp_unavailable`. Contacts sometimes eject the plug (sim blow-up) | `api.py` `get_grasp_info` (~2272), `_scan_pose` (993), `_record_guard_trip` (2182) | 220551, 205128 |

## Baseline flow (before the fixes)

1. **Pre-grasp.**
   - Head pointing gives a coarse point.
   - `focus_wrist_camera(xyz, clearance_z, stand_off=.14)` (`api.py:749`) hovers the open hand over it.
   - `locate_with_wrist_camera(..., zoom<=4)` (`api.py:584`) points at the housing, its two sides and the tip.
   - `plan_grasp` (`touch/grasp_check.py:33`) plans the pinch.
   - An optional top touch with the closed, empty hand: `move_until_contact`.
2. **Close and test.** `close_gripper` -> `_record_grasp` (`api.py:2144`/2153) -> `check_grasp` -> a 2-3 cm test lift -> `verify_grasp(g, c, f, for_insertion=True)` -> `verify_follow`.
3. **Held tip.** Point the housing and tip again on a fresh held view, then
   `verify_grasp(None, c, f, for_insertion=True)` -> `insertion_tip_pose` -> `feature_offset_hand`.
4. **Scan.** `scan_opening` (`api.py:1131`) -> `scan_port`. Per view: `transit` -> `move` -> `observe`. Confirm when one side has 2 votes.
5. **Seat.** `seat_scanned_opening` (`api.py:1239`) -> `touch/seat_opening.py`: guarded contacts beside the opening, then spiral insertion.

Skills: `prompts/skills/touch-guided-insertion/SKILL.md`, `prompts/skills/verify-precision-grasp/SKILL.md`,
`prompts/skills/active-vision/SKILL.md`.

## Tasks (in implementation order)

Order: T0 → T3, T6, T4, T7, T9 → T1, T8 → T5, T2.

Each task: keep the public API backward compatible. Add focused unit tests to the existing test files.
Add permanent `logger.info` lines at decision points (not inside per-sample loops).

### T0. Flow doc: states and transitions (docs only)
- New `docs/plug_insertion_flow.md`. Content: a numbered flow (pre-grasp -> close/test -> held tip -> scan -> seat).
  For each step give the API calls, the returned outcome/status values, what each value means, and the next action.
- Cover these values:
  - Tip status: `need_housing_and_tip`, `feature_not_resolved`, `housing_not_near_jaws`, `tip_not_horizontal`, `ready`.
  - Scan coverage: `observed`, `not_visible`, `route_unavailable`, `motion_stalled`, plus the infeasible-view reasons from `plan_side_views`.
  - Scan outcome: `confirmed`, `unconfirmed`, `scan_incomplete`, `no_opening`, `timeout`, `grasp_unavailable`, `grasp_recheck_required`.
  - Seating outcomes.
- Give one real example per step from the 2026-12-13 runs (HF links). Link the doc from `document.md` §"Plug insertion" and from `docs/status/usb_insert.md`.

### T3. Scan first with an empty hand (default order)
- `prompts/skills/touch-guided-insertion/SKILL.md`: make the default order
  1. `scan_opening(..., low_deck=True, inspection_only=True)` with an empty open hand;
  2. pick up and get the held tip;
  3. `seat_scanned_opening`.
  Keep the cache rule: identical `device_base` / `description` / `opening_width` re-use the confirmation.
- `api.seat_scanned_opening`: it already looks up `_opening_scans` by key. Verify that an inspection-only confirmed
  scan is accepted when holding later (key equality, `opening_width`). Add a test in `tests/test_port_scan_pipeline.py`.
- Seating transit while holding: reuse `scan_transit_route` with `hand_radius=.05 + _SCAN_POSITION_TOLERANCE_M`.

### T6. Robust footprint and face correction (fixes depth mismatch)
- `touch/scan_route.py` `estimate_low_deck` / `touch/device_scan.py` `estimate_footprint`:
  - Always use the low-deck fit for a horizontal device. The lid and other tall returns go to `obstacles` only.
  - Log both fits.
  - Add `refine_footprint(footprint, face_fits)`. It moves a side's line to a measured vertical plane when the
    normals agree (dot > .97) and the offset along the normal is at most `max_shift_m` (default .10).
    Recompute the corners and midpoints.
- `api._observe_opening`: when the 3 cm check fails, back-project the depth at the projected target (and at ±25 %),
  then run `touch.scan_opening.measure_opening_face` on the local cloud.
  - If a face with a matching normal lies within `max_shift_m` along the normal, return
    `{"face_shift": ...}` instead of `None`. Do not use it as a vote.
  - In `touch/port_scan.py` `visit`, on `face_shift`: update the side via `refine_footprint`, mark the view
    `"face_corrected"` and re-plan that side once (re-aimed view). Only one correction per side.
  - Keep the 3 cm gate for votes. Do **not** simply relax it.
- Log: `[port scan] face corrected side=<id> shift=<m> normal_dot=<d>`.
- Tests: `tests/test_scan_opening.py` / `tests/test_device_scan.py`. A synthetic box with a side 8 cm off gets corrected
  and then verifies. A plane with a wrong normal is not corrected.

### T4. More close refinements per candidate
- `touch/port_scan.py`: replace the global `progress.refinements < 2` with a per-candidate budget, as a new kwarg
  `max_close_per_candidate=4` that is passed through `api.scan_opening`.
  - A candidate is a side estimate with `"position"` from at least one hit on a **depth-verified face** (hit has `"face"`).
    Empty surfaces get no close views.
  - Key the budget by `(side, round(position / width))`.
- Distinct viewpoints: votes need camera positions at least `max(.01, width)` apart (`select_opening`). For each extra close view,
  ask `plan_side_views(mode="close", focus=...)` for alternatives with an elevation/azimuth change (it already
  has `elevation_steps_deg` / `standoff_scales`). Pick the feasible one farthest from the previous close eyes.
  Raise `zoom` 2 -> 3 -> 4 on successive close views (`pointing["zoom"]` in `_observe_opening`).
- Stop early when confirmed, or when two consecutive close views have no hit within `1.25 * width` of the candidate.
- Ambiguity: in `select_local_opening`, close views at zoom 3+ that agree within `width/2` should beat crowded overview hits
  (`_close_consensus` already does this for 2 close views; check that it works with more than 2).
- Tests: `tests/test_port_scan_pipeline.py`. Three close views on a crowded face (3 slots) confirm the one that agrees;
  no close views are spent on a side without face hits.

### T7. Better transit: ring routes, turning at the ring point, IK-checked waypoints
- `touch/scan_route.py` `scan_transit_route`:
  1. **Ring route** (new, try it after the direct route).
     - Inflate the convex hull of `footprint` corners together with the XY of `obstacles` near the deck by `hand_radius + .02`.
     - Ring height `h_ring = max(footprint z_top + hand_radius, min(a[2], b[2]))`.
     - Route: back off from the start along its outward direction to the ring -> walk the ring by the shorter arc
       (hull vertices) -> approach the goal along the side normal.
     - Turn the wrist at the last ring vertex (rotation slerp there), not at the goal.
  2. **Relax the clearance ratchet.** Today `clearance < floor - .003` with
     `floor = max(floor, min(r, clearance))` forbids any approach closer than earlier samples. Replace it with an absolute
     minimum: `clearance >= min(start_clearance, hand_radius * .8)` along the transit. Let only the final approach
     segment go down to the view-pose clearance that `plan_side_views` already checked (`min_face_clear_m`).
  3. Keep the reach and footprint-box checks.
  4. Return `(route, reasons)` internally. Log the rejection reason for each candidate family in `api.scan_opening`'s
     `transit` wrapper: `[port scan] route rejected <family>: <reason> at <xyz>`.
- **IK check**. Uses the robot kinematic model, available on the real arm, so flag it in the summary.
  - Add an env command `CHECK_IK = 30` (`config.py`). Handle it in `env.py` next to `GET_ROBOT_STATE`, using
    `sim_adapter` `inverse_kinematics` (`base.py:349`, `genesis_adapter.py:877`).
  - Return `{ok, max_pos_err, joint_margin_min}` for a list of command poses.
  - In `api._move_scan_eef`, before executing, IK-check the 5 command poses. If not ok, return `False` with a logged reason
    `ik_unreachable` (a new coverage value, `progress.blocked` reason).
  - In `scan_port.visit`, try the next `view["alternatives"]` on `ik_unreachable` before giving up.
- `_move_scan_eef` stall diagnosis: log the commanded vs reached position, the rotation error, and whether the guard fired.
- Tests: `tests/test_device_scan.py` (or a new `tests/test_scan_route.py`):
  - From the near side to the far side of a 0.35 x 0.28 m box with a 0.2 m lid obstacle, a ring route is found.
  - The route never enters the inflated hull.
  - The wrist turn happens at the ring vertex.

### T1. Tip from a close pre-grasp view + post-grasp consistency check
- Problem: in 203327 the pre-grasp wrist frame showed the plug at about 10-15 px with housing and tip 2-4 px apart.
  Post-grasp the tip is hidden by the fingers.
- `api.focus_wrist_camera`: add a `target_px_span` kwarg (e.g. 60). After the first centering, if the target's 3-D span
  measured by the caller is known, lower the stand-off so the projected span is at least `target_px_span`. Use the calibrated
  intrinsics: `span_px = f * span / distance`. Keep `clearance_z` and the existing collision checks.
  Lower limit: `stand_off_min=.08`.
- New `api.record_pre_grasp_feature(center, feature)`. It stores the pre-grasp housing and tip (world) with `trajectory_step`.
  It requires `np.linalg.norm(feature - center) > 2u`, else `feature_not_resolved`.
- `api._record_grasp` (2153): if a pre-grasp feature was recorded since the last open, store
  `pre_grasp_offset_hand = _unrotate(feature - eef_pos_at_close, yaw_at_close)` and `pre_grasp_direction_hand`.
- `verify_grasp(..., for_insertion=True)` after a passing `verify_follow` (stable gap, part followed):
  - If no fresh tip is supplied (`observed_feature is None`) and a pre-grasp offset exists, set
    `tip_status="ready_from_pre_grasp"` with `feature_offset_hand` / `feature_direction_hand` from the pre-grasp record.
    Still require the 15 deg tilt check on the pre-grasp direction.
  - If a fresh post-grasp tip **is** supplied, run `insertion_tip_pose` and then a **consistency check** against the pre-grasp
    direction: the angle must be at most 20 deg and the offset difference at most `2u + 5 mm`.
    - If they agree, `ready`.
    - If they disagree, `tip_inconsistent`. Do not seat; the plug likely pivoted. Go to T2.
  - `seat_scanned_opening` accepts `ready` and `ready_from_pre_grasp`. The guarded contacts beside the opening
    (`touch/seat_opening.py`) remain the final physical check of the tool offset.
- Post-grasp VLM review stays. The reviewer still checks that the plug left its support. Pass the
  `tip_status` text to the review evidence.
- Skill updates (`touch-guided-insertion` step 1 and `verify-precision-grasp`): call
  `focus_wrist_camera(..., target_px_span=60)`, point at the housing and tip, call `record_pre_grasp_feature`, then plan. Keep it short.
- Tests: `tests/test_grasp_check.py`:
  - pre-grasp offset -> `ready_from_pre_grasp`;
  - a consistent post-grasp tip -> `ready`;
  - a 30 deg pivot -> `tip_inconsistent`;
  - housing and tip 2 mm apart -> `feature_not_resolved`.

### T8. Higher-resolution capture for the USB task
- Precedent: `sim_envs/genesis/kettle_mug.py:41,288` sets `config.image_width = config.image_height = CAPTURE_RES` (512)
  and calls `self.sim.reserve_camera(...)`. Do the same in `sim_envs/genesis/usb.py` with `CAPTURE_RES = 512`.
- Check that everything that reads image size uses `config.image_*` or the array shape. Watch for hard-coded 256 in
  `touch/`, `helpers/`, `api.py` pointing crops (`touch/wrist_focus.py`), and the rollout report.
- Measure the extra wall time per capture and VLM cost (log it). Flag the camera spec change (real cameras are 720p+, so this is realistic).

### T5. Single-view confirm (after T4/T6; behind a flag)
- `touch/scan_opening.py` `select_local_opening`: accept `votes == 1` as `confirmed_single` only if all of these hold:
  - the hit has a depth-verified `face`;
  - the view is a close view at zoom 3 or more;
  - there is no competing hit within `3 * width` on that face;
  - the measured slot extent from depth/edges along the face is within ±30 % of `opening_width`.
  Add a helper `measure_slot_extent(points, hit, face, width)` in the same file.
- Enable it via a `scan_opening(..., allow_single_view=False)` kwarg. Seating already searches within `search_half`;
  for single-view confirms set `search_half = max(.003, width / 2)`.
- Flag it as weaker evidence in the summary. Test: one clean close view confirms; a crowded face does not.

### T2. Place-and-regrasp recovery
- New `api.place_and_regrasp(plan_fn=None, wall_budget_s=60)`, or a skill-only sequence. Steps:
  1. Pick clear table space from the head point cloud: a free-space check with no obstacle within 8 cm, inside reach.
  2. Guarded lower until contact (`move_until_contact([0,0,-1], f_contact=4)`), open, and retreat 10 cm.
  3. `_invalidate_grasp()` (already called by open).
  4. Re-observe with a close pre-grasp view (T1).
  5. Re-plan the grasp across the housing short axis with the tip free.
- Trigger in the skill on `tip_not_horizontal`, `tip_inconsistent`, or `housing_not_near_jaws` twice.
  Add the trigger to `prompts/skills/touch-guided-insertion/SKILL.md`.
- Test: unit-test the free-spot selection on a synthetic cloud.

### T9. Reach-limited sides: longer stand-off views instead of "infeasible"
- Gap found while verifying on more runs (see the next section). The far and right sides are often
  rejected before any motion with `awkward_back_reach`, `beyond_reach_xy/3d`,
  `hand_too_close_to_device` or `below_table_clearance`. Examples: `port_visibility_03/04`,
  `distinct_slots_09`, `wrist_deck_07`.
- In `touch/device_scan.py:plan_side_views`, when every candidate for a side fails a reach reason,
  retry that side on a widening grid:
  - stand-off: 1.5x then 2x;
  - elevation: 30° then 50° from above;
  - azimuth: up to ±35° toward the robot.
  Use `WristOptics` to keep the face section's pixel size at or above the close-view minimum (zoom
  or crop as needed). Return the first feasible pose and log which grid step was used.
- If a side is still unreachable, report it as `unreachable` in the coverage, not `not_visible`.
  The confirmation logic must not wait for it (combine with T5).
- Test: in `tests/test_device_scan.py`, a far side beyond reach at the default stand-off gets a
  feasible longer stand-off or oblique view; a side that is truly unreachable returns `unreachable`.

## Verification on more HF rollouts (2026-12-10..13, 45 USB/HDMI runs, sampled)
Signature counts come from `vlm_traj.log` + `env_genesis.log`. The scan coverage and outcomes come
from `summary.md`.

| Root cause | Runs showing it | Signatures | Covered by |
|---|---|---|---|
| R1 held tip not ready | ~15 insert/grasp runs (`live_tip_02`, `rotated_03`, `depth_filter_10`, `depth_section_16/17`, `continuous_wrist_11`, `hdmi/usb_c_generalization`, 203327, 220551, 205128; 12-10 grasp runs end with `tip ready: False`) | `need_housing_and_tip` (most common), `tip_not_horizontal`, `housing_not_near_jaws`; diagnostics `coarse_housing_mask_too_large`, `unusable_pickup_landmarks`, `missing_nearby_housing_width` (13/14/15) | T1, T8 |
| R2 scan never confirms | `optical_scan_rotated_01/02` (near=`motion_stalled`), `head_profile_18`, `whole_laptop_03` (right=`timeout`), `local_face_04`, `port_visibility_02` (`low_deck_unresolved`), `port_visibility_03/04`, 214151 (`face_not_depth_verified` ×3), 211646 (HDMI: tip ready but no confirm in 25 min) | `motion_stalled`, `face_not_depth_verified`, `not_visible`, reach-infeasible sides, `timeout` | T4, T5, T6, T7, **T9 (new)** |
| R3 grasp lost mid-scan | `optical_scan_08` (near=`grasp_unavailable`), `receptacle_shape_19`, 220551; jaw drift in `active_scan_rotated_04`, `live_tip_02`, `hdmi_generalization`, 215547 | `grasp_unavailable`, `jaw_gap_changed`, `closed on air` (205128 ×26), `load fell` | T3 (scan empty-handed), T2 |

Findings:
- All three root causes recur across the wider set; none of them comes from one bad run.
- Scan-only, empty-hand runs do confirm: `rotated_local_face_06` (2 votes, position about
  `[0.091, 0.49, …]`, which matches the true port) and `reference_distinct_slots_09`. Held-plug scans
  never confirmed. This supports T3 (scan first).
- The confirmed runs needed only the left side. This supports T5 (stop early on a high-confidence
  side).
- Gap found: the reach-infeasible sides are not covered by T7, which handles only transit. T9 was
  added for them.
- No `jam` guard trips appear in the sampled logs. The question "does a jam clear the grasp?" stays
  theoretical for now.
- The reference scene also fails (`220551`, `held_diagnostic_13/14`), so R1 is not only a
  rotated-scene problem.

## Validation

- Unit tests: `python -m pytest tests/test_grasp_check.py tests/test_scan_opening.py tests/test_device_scan.py tests/test_port_scan_pipeline.py tests/test_optical_scan.py -q`.
- Rollouts (Genesis, conda env `vlm_traj`), command as in `document.md` §"Plug insertion". Run the reference scene plus the rotated
  scene and one connector variant (USB-C or HDMI), each with an external wall/spend watchdog.
  Package them with `helpers.rollout_report` under `outputs/<date>/`, upload to HF, and update `docs/status/usb_insert.md`.
- Milestones to report per run: `mechanical_grasp`, `held_tip_ready` (including `ready_from_pre_grasp`), `port_confirmed`,
  and `seating_outcomes`. Also count `route_unavailable` / `motion_stalled` / `ik_unreachable` / `face_corrected`.
- Acceptance:
  - The scan confirms the port on both reference and rotated scenes in at least 2/3 runs.
  - The held tip is ready in at least 2/3 runs.
  - At least one seated run per scene.
  - No privileged sim state is used anywhere in the decision path.

## New assumptions to flag in the summary
- T1: the in-hand tip offset comes from the pre-grasp view plus a stable-hold check, while a post-grasp check stays.
- T5: single-view confirmation (weaker evidence, behind a flag).
- T7: IK from the robot kinematic model.
- T8: 512 px capture.
