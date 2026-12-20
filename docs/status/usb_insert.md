# Plug / USB insert (Genesis): status and guide

Task: `python main.py -r franka --sim genesis --task usb --touch --attempts 3 --max-planner-iter 5 -c "Pick up the USB plug and insert it into the laptop's USB port"`
(run in conda env `vlm_traj`; it spawns the `vlm_genesis` server. `-r franka` is required, the default robot is sawyer).
Skill: `prompts/skills/touch-guided-insertion/SKILL.md`. Controller: `touch/insertion.py`.
Current workflow and recovery examples: [Plug insertion flow](../plug_insertion_flow.md).
Detailed grasp checks: [Plug insertion: pickup, in-hand tip, and seating](../../document.md#plug-insertion-pickup-in-hand-tip-and-seating).
Door status: see [`open_door.md`](open_door.md) (door:hidden: PyBullet SUCCESS 2/2 on 2026-11-11;
Genesis SUCCESS 1/1 on 2026-11-12, 71 deg, after the force-limited press / torsional friction fixes).

## Dec 17 evening: Bedrock Sonnet 5.5 reproduction

Genesis CPU, Franka, USB-A scan-first; Bedrock `aws-eu.anthropic.claude-sonnet-5-5`
(medium, 4096 output tokens), Terra low for perception and medium for review.
Reference uses the default scene; rotated variants use a 154-degree port heading,
32-degree plug yaw, and HDMI distractor.

| Trial | Revision | Wall | Terra | Bedrock model | Result |
|---|---|---:|---:|---:|---|
| `usb_reference_v2_aws_sonnet55_terra_200305` | `b8720fe` | 26.34 min | 38.81 AIC | $1.78 | True-port pointing landed near the opening, but none of nine scan calls confirmed it. Planner marked task unreachable. |
| `usb_rotated_v2_aws_sonnet55_terra_200305` | `b8720fe` | 32.46 min | 39.12 AIC | $2.06 | No confirmations in 13 scan calls; repeated route stalls and no usable distinct close views. Next model request exceeded reservation allowance. |
| `usb_rotated_ring_retest_aws_sonnet55_terra_200305` | `dbc4acb` | 23.84 min | 42.16 AIC | $1.96 | Two two-view scanner confirmations, both about 20 mm from the USB-A target offline and consistent with the adjacent distractor. Reviewer did not accept the scan; planner never reached pickup. Next request exceeded reservation allowance. |

**0/3 reached pickup or verified seating.** Total settled Terra usage: 120.51 AIC
including the credentials smoke test; Bedrock model estimate: $5.80 (excludes
guardrails/tax). Reservation cutoffs occurred before another request, not at the
actual spend limit. Local packages are under `outputs/2026-12-17/`; these evening
packages are not yet verified on Hugging Face.

**Handoff:** Fix (1) candidate evidence/identity: keep actual USB-A evidence distinct
from a nearby HDMI opening and diagnose why accurate points fail the second-view gate;
and (2) planner handoff: carry source-tagged, validated scan evidence into review and
planner results instead of relying on prose. Do not promote a raw two-view geometry
vote to task success. Keep reachability failures and command-pose vs. measured
fingertip return errors separate. Then run 2–3 distinct USB-A layouts (not the
original layouts), with a separate 500 Terra AIC / $6 Bedrock model allowance.

Resume preflight: authenticate AWS SSO using the profile configured in `.env`; add
the `llm_providers` and `robotic_perception` checkout roots to `PYTHONPATH`.
Use `vlm_traj` plus the `vlm_genesis` child environment. The command below
under **Reproduction** shows provider selection; for full trials use
`--max-planner-iter 6` and the scan-first command. Keep an external five-minute
progress watchdog and request-time spend reservations.

## Dec 17 implementation batch

- T3: the planner and insertion skill scan before pickup. Seating reuses the cached
  confirmation with a live verified tip and applies the held-hand transit margin.
- T4: depth-backed candidates get their own bounded, resumable close-view retries.
  Camera baselines stay distinct; crops progress through zoom 2, 3, and 4. Two
  consecutive misses stop work on that candidate, not on its neighbors.
- T6: a low horizontal band can exclude lid returns even when the raw fit looks
  shallow. An agreeing local depth plane can move one footprint face and re-aim
  an overview once, without relaxing the opening depth gate or adding a port vote.
  Pointed hits more than 30 mm normal to the current face are rejected even if a
  local plane fit exists. The rotated pre-fix run produced three spurious
  two-vote confirmations on the opposite face, 416.5-417.0 mm from the target.
  The first was 142.9 mm from its modeled face and would have been rejected;
  the later hits were only 27.5 and 14.6 mm from their modeled faces and would
  still pass. Face proximity does not establish connector identity.
- T8: Genesis connector scenes capture both RGB-D views at 512 x 512. The vision
  pipeline uses the captured dimensions even when the env runs in a separate process.
- T7 partial: a failed direct route can try both arcs on an inflated ring around the
  chassis and nearby measured obstacles. The wrist turns on the ring before approach.
  Logs include rejected route families, measured pose errors and guard/reached flags.
  The existing clearance checks remain in force; there is no new IK preflight.

The rollout configuration is `-lm copilot-claude-sonnet-5.5` with
`--planner-perception-vlm copilot-gpt-6.1-terra --wrist-pointing-model copilot-gpt-6.1-terra
--review-provider vlm:copilot-gpt-6.1-terra`. The local regression suite passed
135 tests and 14 subtests, including shared camera and PyBullet regressions.
A CPU Genesis smoke test captured valid 512 x 512 RGB-D and calibration for both
cameras (about 0.06 s per capture after initialization).

The rotated case uses a 154-degree laptop heading, a 32-degree plug yaw, and an
HDMI distractor. The reference case uses a 180-degree heading, a 0-degree plug
yaw, and no distractor. Both use a USB-A target and the same scan-first task.
Port errors in this section compare logged predictions with simulator truth
offline; this truth is never available to the policy.

The reference scan localized the actual port to 2.0 mm with two views, but the
planner continued inspection rather than treating the scanner's confirmation as
a completed inspection subtask. In the rotated retest, one seven-waypoint ring
transit reached the turn waypoint at about 126 mm fingertip height. The wrist
turn then stopped 119 mm and 61 degrees from its goal without reporting a guard
trip. A geometrically clear route was not enough: T7 still needs pose/IK checks
through the wrist turn, and T9 still needs fallback camera views for unreachable sides.

| Private HF rollout | Observed outcome | Metered AIC |
|---|---|---:|
| [Reference v2](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-17/usb_reference_sonnet55_terra_scanfirst_v2) | Correct scan (2.0 mm); no verified pickup or seat. | 228.25 |
| [Rotated v2, before ring and off-face gate](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-17/usb_rotated_sonnet55_terra_scanfirst_v2) | Three wrong-face confirmations; measured lifts passed, but the hold was later lost or the jaw gap changed. No verified held tip or seat. | 231.22 |
| [Rotated ring retest](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-17/usb_rotated_sonnet55_terra_ring_retest) | A four-waypoint ring transit preceded the left-face overview and zoom-2 close vote. Correct scan (2.5 mm); no verified pickup or seat. No off-face rejection count was logged. | 214.44 |
| [Reference preflight abort](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-17/usb_reference_sonnet55_terra_segmentation_preflight_abort) | Segmentation backend setup blocked the trial. | 15.65 |
| [Rotated preflight abort](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-17/usb_rotated_sonnet55_terra_segmentation_preflight_abort) | Same preflight issue; no insertion. | 13.85 |

All three full trials stopped at the 35-minute wall limit without completing the
task. Total reported rollout usage was 703.42 AIC, excluding CLI implementation
work and requests that stopped before reporting usage. The rotated comparison
shows a correct localization in the retest, not isolated evidence for the
off-face gate or an improved seating rate. Next priorities: carry the structured
scan confirmation across planner subtasks, verify connector identity before
treating nearby votes as a match, and continue T7/T9 and T1/T2 for motion and
grasp recovery.

## Dec 12 evidence review: a held plug is not yet a verified tool pose

The two Dec 10 long-lift trials both passed an initial pickup review and measured lift, with
about 16 mm of jaw opening. The main failure was **missing or mislocalized held landmarks**,
not the lift cap. `include_held=True` disabled the post-pointing gripper filter, but the
VLM prompt still forbade pointing at a held object. Dec 10 did not log that flag, so the exact
setting of each historical query is unknown. Several saved pointing overlays are empty;
other views show only a small dark silhouette partly hidden by the pads. A camera rigidly
attached to the wrist does not get a new view of a rigidly held part by carrying it elsewhere.
In an offline Terra replay of long-lift trial 2's wrist frame 80, the old prompt returned
`[]` for the housing and `[137, 102]` for the tip. With the corrected prompt, Terra returned
`[128, 103]` for the housing and the same tip pixel. This isolates an improvement in the
prompt on one frame; the HF PNG has no matching raw depth, so it is not a readiness pass.

| Dec 10 example | What the run could establish | What offline evaluation adds (not policy input) |
|---|---|---|
| [Long lift 1](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_long_lift_01) | An early update called `verify_grasp(None, ...)` before recording a verified lift; later pickup review and measured lift passed, but the held landmark pair was missing (`need_housing_and_tip`). See wrist frames 106 and 169. | At the first approved pickup, the tip was about 35 mm horizontally from the fingertip center and 6 mm below it. The tip-to-plug direction was nearly level. Plausible seating geometry, not a loaded-contact test. |
| [Long lift 2](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_long_lift_02) | The two landmark overlays at step 80 did not provide a usable pair. A later update did pass two points, but the housing failed the near-jaw check (`housing_not_near_jaws`). Review noted a height warning; the next request exceeded the budget reservation. | The tip was about 32 mm ahead of and 3 mm below the fingertip center at both logged endpoints. This was the stronger candidate for seating, but pad clearance under load was never tested. |
| [Split gate 3](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_split_gate_03) | The old long-lift rejection prevented inspection; initial pickup approval did not persist across later reviews. | The logged tip-to-plug vector was about 36 degrees down from horizontal, beyond the seating helper's 15-degree limit. Not every stable-looking pickup was usable. |

Keep the distinct-landmark, stable-gap, and face-contact checks. Fix the held query, record
the short measured lift before recovery calls, and if needed try the existing calibrated head
camera with a crop centered on measured fingertip position. This uses no new detector or
sensor; it needs the fixed head camera to see the jaws and return valid depth at that range.
Reused from `tactile`: pinch the housing with pad clearance, distinguish the two ends before
aligning yaw, and calibrate offset by touching solid face beside the opening. The guarded
seater already implements the last step; do not restore blind contact to compensate for an
unseen tip.

The [first Dec 12 diagnostic](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_grasp_sonnet55_terra_held_prompt_01)
showed why enabling held pointing alone is insufficient. At frame 272, Terra marked the
housing at `(127, 102)` and marked the shadow below it as the tip at `(128, 128)`. The
3-D pair pointed almost straight down (about 49 mm below the fingertip); the previous
readiness check accepted it even though seating would reject it. The slip guard then
confirmed the hold was lost. The first grasp in the same run had also used a raw fingertip
target as a command pose and closed too low. The follow-up changes enforce the seating
helper's existing 15-degree tip tilt limit at readiness and expose a calibrated pose-frame
conversion to the skill. The diagnostic was stopped at its 18-minute wall cap.

The [first full-task run](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_insert_sonnet55_terra_live_tip_01)
closed at the intended height and passed pickup review with a stable 15.7 mm gap. The
wrist marked a finger as the tip, giving an approximately 45-degree vector that was
correctly rejected. The fixed head view then returned a near-horizontal pair (3.7 degrees)
twice; in offline evaluation its tip point was within about 7 mm of the logged tip.
The estimated housing surface was 18.2 mm from the fingertips, just 2.4 mm outside the
old 15.8 mm near-jaw limit. Replaying those measured points passes after adding one
observation-uncertainty margin (3 mm by default) to that distance check. This does not
relax the stable-gap, slope, face-contact or pad-clearance checks.
Frame 113 also showed complementary visibility: the wrist returned the housing but no
tip, and the head returned the tip but no housing. The two good points in the same capture
were 21 mm apart and nearly level. After initially trying each camera on its own, the policy
combined the pair and reached the conditional `scan_opening` call. The skill now explicitly
allows a same-capture cross-camera pair, with no change to depth or calibration requirements.

The next failure was **port-scan transit, before any seating contact**. The first run tried
to cross at 0.70 m fingertip height; its tilted far-side waypoint kept the fingertip inside
the approximate reach envelope but put the flange about 0.818 m from the base shoulder.
The motion guard stopped with a jam while the jaw width was still stable. The scan now
checks the actual commanded flange path against the conservative Franka envelope before
transmitting it. The recordings also show a screen-sized laptop segmentation; confirm
that the fitted low chassis and planned viewpoints are meaningful before attributing a
failed scan to the port detector.

The [second full-task run](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_insert_sonnet55_terra_live_tip_02)
did not establish readiness. It drove a slow position trajectory down toward the
table and treated the stopped height as a housing touch without a force-confirmed
`contact` result. The first low closure was at approximately 11 mm. A 15.8 mm
jaw gap momentarily passed the lift check, but the landmark vector failed the tilt
check; subsequent attempts showed `jaw_gap_changed` or missing landmarks. Offline
state confirms the plug was lost, so retries at the old location could not recover it.
No opening scan or guarded seating ran. The watchdog stopped the trial at 24 minutes
(96.85 robot AIC). The skill now calls for bounded `move_until_contact` travel, a
reported `contact` outcome, and a cross-check against the visible housing height.

The [rotated third run](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_insert_sonnet55_terra_rotated_03)
used a 148-degree port heading and a 20-degree plug yaw offset. Sonnet used an
actual guarded top probe (`contact` at 4.5 N). Pickup passed review, with a 15.8 mm
jaw gap after the test lift. The wrist/head reacquisition later logged `held tip: ready`
explicitly and entered the scan. The first proposed transit targeted a fingertip
height of about 0.696 m. It tripped the jam guard at about 0.638 m while the gap was
still 15.8 mm. No port was confirmed and no guarded seating ran.
The watchdog stopped the trial at 23 minutes (123.25 robot AIC).

The rotated run separates two scanner problems. Moondream included the lid in the
chassis mask despite the explicit exclusion, so its projected footprint had a
height range of 53-344 mm. On saved calibrated RGB-D, fitting only the low deck
band reduced the range to about 53-80 mm, but the full obstacle cloud still set
the transit to about 0.70 m. The nearby returns above 0.50 m project to the arm
region at the top of the head image; there was no robot-exclusion mask for that
capture. Do not treat either lowering the target band or raising the transit
clearance alone as a fix. Refit the low horizontal chassis with depth support,
exclude only verified self-returns using robot geometry and measured joints (or a
validated self-mask), and check a lateral approach against the remaining measured
obstacles and flange path. Replay this captured scan before paying for more trials.
Neither replay changed the live controller or used simulator object poses.

Campaign result: two of three full-task rollouts reached in-hand readiness and the
port scan; zero confirmed an opening or began guarded seating. The grasp-only
diagnostic and three full-task rollouts used 408.18 robot AIC in the campaign ledger
(about 797 AIC including the coding session at the final rollout cutoff). Do not
count the pickup probe or port-scan motions as insertion attempts.

## Dec 12 active-vision scan follow-up

The [active-vision skill](../../prompts/skills/active-vision/SKILL.md) describes the
target, likely region, evidence to stop, and candidate camera poses before motion.
The port-specific scan visits each requested overview once, checks a plausible
hit from a distinct close view before crossing to another face, and retains
observations and its two-view refinement allowance across interruptions. It does
not cache a blocked route as an observation. For the laptop, the low-deck fit
uses the measured horizontal band for the port target and retains the lid and
other points in the obstacle cloud. The Franka route checks direct and alternative
paths against that cloud and the tool's reach; it does not automatically lift to
one global clearance height.

On the earlier rotated trial's saved calibrated RGB-D, the fitted chassis top
was 78 mm instead of 344 mm. The route from the recorded pose started by moving
down to about 215 mm, with reachable alternate viewing endpoints below 350 mm,
instead of commanding a 700 mm lift. No robot mask, privileged object pose, or
hard-coded scene waypoint was used in the replay. This checks measured clearance
and coarse reach, not whole-arm IK or contact in a live rollout.

The [rotated end-to-end rerun](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_insert_sonnet55_terra_active_scan_rotated_04)
did not exercise the new scanner. Several grasp attempts reported jaw-gap changes.
Two short lifts passed the mechanical test (15.4 mm and 20.8 mm jaw gaps), but
neither established an in-hand housing/tip pair and later attempts lost the hold.
The watchdog cut off the trial at 25 minutes (123.06 robot AIC). No port scan or
guarded seating ran.

The [top-and-side photo trial](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_active_vision_sonnet55_terra_top_side_01)
saved wrist snapshots but accepted neither requested view (13.55 min, 105.52 robot AIC).
Nominal 90-degree hand poses gave measured camera elevations of only about 48-49 degrees.
Side attempts at about 6-10 degrees were too wide or occluded, or the motion stalled.
The virtual wrist view follows the tool with pullback, lateral and world-vertical offsets;
commanded hand tilt is not the camera-to-target elevation. Keep the requested view
criteria and check the calibrated view. Unchanged target and goal specifications now
share the same terminal result even when the policy renames the scan ID.

The [open-hand port trial](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_active_vision_sonnet55_terra_port_only_01)
isolated the scanner from pickup (9.37 min, 53.94 robot AIC). It measured a
337 x 280 mm chassis at 53-78 mm above the world origin. The highest command was
544 mm, at the initial hover height, and the next two transits stayed below 338 mm.
Left and near were `not_visible` before any Terra port query; right stalled during
motion, and far was rejected by the reach checks. `safe_z=0.7` in the result was a
reported clearance bound, not a commanded lift. This is a line-of-sight and reach
failure, not evidence that the port is absent. No pickup or seating was attempted.

Two deterministic diagnostics bypassed the policy. The [first replay](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_active_vision_port_visibility_02)
stopped at `low_deck_unresolved` with a different segmentation request. The
[second replay](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_active_vision_port_visibility_03)
reused the original request, reached the left view, and logged `face_out_of_frame`.
Reconstructing its camera projection puts the nominal face center at roughly
`(0.39, -0.38, 0.971)` in normalized clip coordinates. It was well inside the image;
the 5% image margin was mistakenly also applied to nonlinear depth. With a 1 cm
near plane, this clipped observations beyond about 0.4 m even with a 100 m far plane.
The scanner now applies the margin only to image X/Y and keeps the actual near/far
clip planes. The outward-face, depth agreement, and distinct-view checks are unchanged.
No new camera, detector, or privileged geometry is used.

The [post-fix replay](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-12/usb_active_vision_port_visibility_04)
reached Terra on both left and near (4.43 min, 0.71 robot AIC). The left wrist view
returned no point (frame 103); the laptop was crowded against the right edge, with
no clear view of the opening. The near view returned two pixels at the extreme right
(frame 173, x=235 and 247 of 256); they landed on the keyboard/deck region and did
not produce an opening candidate. Right and far were outside the reach checks.
The segmentation was a new capture, not a byte-for-byte replay of the prior mask.
The remaining blocker is an adequately framed and resolved view of the actual
side, not the clip-depth cutoff. Calibrate view planning against the camera optical
pose, not the hand, and validate two agreeing views in open-hand mode before paying
for more full-task trials. The open-hand trial and diagnostics attempted no insertion.

## Dec 13 connector generalization

Ran the same full policy, without changing the skill between trials, on the
reference Genesis laptop with either a [USB-C][usb-c-generalization] or an
[HDMI][hdmi-generalization] plug. Both passed the initial measured test lift,
but neither supplied a verified held tip, reached the port scan, or attempted
seating. Port localization on these connector types remains untested.

| Connector | What stopped the run |
|---|---|
| USB-C | The first closure was 24 mm below the measured housing top. The measured lift passed with an 11.9 mm gap, but the held-tip check rejected the tilted estimate and the plug slipped during the next lift. Recovery found the support, not a confirmed plug. |
| HDMI | The first lift passed with a 19.6 mm gap but no usable held landmark pair. During carry, the slip guard stopped motion; the plug was still near the hand but had pivoted. A later regrasp failed `jaw_gap_changed`. |

The only follow-up change clarifies the pickup target in the skill: use half
the housing's vertical thickness and check that the target is within the body
and above its support. It was not rerun. The grasp and seating gates are
unchanged. The watchdog stopped both trials after roughly 15 minutes of
logged progress; an elapsed-clock jump made its wall counter unreliable.

[usb-c-generalization]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_c_insert_generalization
[hdmi-generalization]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/hdmi_insert_generalization

## Dec 13 optical scan follow-up

Port scan planning now uses the calibrated wrist optics and checks the actual face
framing before asking for a point. It still checks the swept hand route and requires
two distinct, agreeing observations before seating. The [first rotated replay][usb-optical-01]
centered the measured face and Terra pointed within four pixels of the USB opening
(offline evaluation). A [broader segmentation replay][usb-optical-03] still fit the
wrong face normal from the partially visible chassis, and two pointing hits did not
pass the face gate. Local vertical-plane fits on the saved wrist depth recovered
the face orientation without changing the segmentation prompt or adding a sensor.
The [next rotated replay][usb-optical-06] confirmed the opening in two wrist views
and stopped without visiting another face. Offline error was 5.6 mm at the port
center and about 0.4 degrees in the insertion axis; ground truth was not used for
planning or confirmation. No contact or pickup was attempted in this replay.

On the reference bench the lid hid the deck in the head view. The wrist fallback
recovered a visible side, but the [initial fallback replay][usb-optical-07] chose a
look-alike 27 mm from the actual opening. The scanner now asks for an isolated
vote when both views propose multiple slots and rejects competing supported
clusters. Replaying the saved RGB-D preserves the rotated confirmation and
rejects the reference false match. A [fresh reference replay][usb-optical-09]
confirmed the correct slot with a 2.0 mm center error and 1.0 degree axis error
in offline evaluation.

[Full rotated run 08][usb-optical-08] passed pickup review and verified the held tip. The old
image-only jaw filter dropped two close-view hits, including one 2.1 mm from
the true opening in offline evaluation. Both projected near the gripper but
measured 81-86 mm away in 3D. Port scans now use measured depth to distinguish
hits on the held plug from background hits; ordinary wrist pointing keeps
its existing filter. Replaying all three saved views retains the real-port
hit. The two close views independently localize it within half a port width;
the less precise overview also supports a look-alike. The scanner can now
resolve this case using the close pair plus an independent overview vote,
but still rejects competing close pairs. On saved RGB-D this confirms run
08's opening within 2.2 mm and still rejects run 07's false match. The live
run 08 timed out during the scan and lost the grasp on a resumed transit;
the replay did not attempt seating. The watchdog ended the live run at 24 minutes.

[Rotated run 10][usb-optical-10] passed pickup review but did not localize the held tip. It lost
the grasp on its first overview-to-close transit: the scan commanded a
161.5-degree change in hand orientation, the motion guard saw a load spike,
and the jaws closed on air. The virtual look-at camera
does not rotate around the tool's approach axis with the hand. Before route
preflight the scanner now picks the nearer of the two equivalent jaw
orientations for that camera; the recorded transition drops to 29.3 degrees
without changing the camera view. A rigid camera retains its calibrated pose.
The watchdog ended run 10 at 24 minutes; there was no seating attempt.

[Rotated run 11][usb-optical-11] verified the held tip after changing the
inspection angle. It reached the overview without a wrist flip, but the
pointing model selected a look-alike and the motion guard stopped a later
close-view transit. The jaws remained at 15.7 mm at the stop; the guard
invalidated the grasp record, so there was no seating. Offline reconstruction
of the failed goal found only 52.8 mm clearance from the measured face.
Held scans now budget the existing 15 mm arrival tolerance on top of the
nominal 50 mm hand clearance during view planning and route preflight.
Open-hand scan clearance is unchanged. The watchdog ended run 11 at 22 minutes.

[Rotated policy run 12][usb-optical-12] tested the updated build, but reached
its 20-minute wall cap during pickup retries. It did not reach the scanner,
so it neither validates nor disproves the held-scan clearance change.

Three short scripted diagnostics used the same live cameras and grasp guards,
without generated trajectory code. [Run 13][usb-optical-13] stopped at an
oversized pickup mask. [Run 14][usb-optical-14] found the reference housing,
but the wrist tip hit landed on the support. [Run 15][usb-optical-15] resolved
both pickup landmarks in the rotated scene, but the wrist mask did not give
enough depth support for the housing width. Replay of that capture found a
16.1 mm cross-section in calibrated head depth near the wrist housing hit.
None of these three diagnostics closed on the plug or attempted seating.

[Rotated diagnostic 16][usb-optical-16] used that depth cross-section method
live and passed the guarded pickup and measured lift, with a 15.8 mm jaw gap.
The fixed head camera returned no usable held housing/tip pair at the initial
yaw or two alternate yaws. Inspection stopped with `need_housing_and_tip`;
neither the opening scan nor seating ran.

[Reference diagnostic 17][usb-optical-17] passed the same pickup and test lift
with a 16.0 mm gap. A side-on head view based on the observed plug axis and
calibrated camera position returned both points at each of two opposite
yaws. The measured pairs pointed down by about 19 and 32 degrees. Both
failed the existing 15-degree readiness limit; there was no scan or seating.
The images resolve the housing and mating end, but do not establish how much
of the measured tilt came from the grasp versus the few-pixel depth samples.

[Rotated diagnostic 18][usb-optical-18] used the same side-on inspection and
reached `held tip: ready`. It completed both close-view transits with the
updated clearance, but both views returned the true opening and a neighboring
look-alike about 24 mm apart. Offline comparison puts the true close clicks
within 3 mm of the port, while the overview click was about 27 mm away.
The scanner correctly returned `unconfirmed` instead of picking one of the
two repeatable clusters; replaying the three saved RGB-D views reproduced
the rejection. No seating ran. These two completed transits do not
validate every held route: the subsequent far-side search stalled.

[Rotated diagnostic 19][usb-optical-19] kept the side-on inspection and
tested a more specific connector-shape description in the session harness
only. The held tip was ready, but the overview chose the neighboring
look-alike (about 22 mm from the true opening). The first close transit
tripped the jam guard shortly after descending from the overview. The jaw
gap was still about 16 mm when the guard cleared the grasp record, and the
scan returned `grasp_unavailable`. The responsible collision pair is
unknown. The 65 mm hand/face margin alone did not prevent that jam.

The campaign verified opening localization in both layouts with an open
gripper and recovered a held-run opening on offline replay. No run in that campaign
confirmed the opening with a live verified grasp or entered guarded seating.
The next blocker is distinguishing adjacent cutouts without risking another
close transit off an isolated look-alike. No repository prompts or skills
were changed.

## Dec 13 evening: rotated connector generalization

Genesis/Franka, AWS Bedrock Sonnet 5.5 (medium) for planning and trajectory code,
Copilot Terra (low) for scene/wrist perception and Terra for review. The laptop
port faced 148 degrees and each plug had a 20-degree yaw offset. These were
scene settings only, not inputs to the policy.

| Trial | Observed outcome |
| --- | --- |
| [USB-A, grasp first][dec13-evening-a] | Visual pickup passed, including an elevated plug and a stable jaw gap. Wrist and head checks repeatedly returned `need_housing_and_tip`. No scan or seating. Planner reached its iteration limit (17.8 min, 31.10 Terra AIC). |
| [USB-C, grasp first][dec13-evening-c] | Two mechanical checks passed, but the held landmarks failed `housing_not_near_jaws` or `tip_not_horizontal`. Offline state snapshots showed the intended plug still at its starting pose after those checks; a held gap and arm travel did not establish pickup. No scan or seating. External watchdog stopped at 25 min (9.63 Terra AIC). |
| [HDMI, grasp first][dec13-evening-hdmi] | Pickup passed review and held-tip verification reached `ready`. Two scans returned `scan_incomplete`: no reachable route to the relevant face, only the near-face overview acquired. A later back-off jammed; the reviewer still saw the plug held, but recovery could not restore the grasp record. No seating. Stopped at 25 min (31.65 Terra AIC). |
| [USB-A, scan first][dec13-evening-scan] | Open-gripper overview and close frames 549, 558 and 667 each proposed two adjacent points. The scanner returned `unconfirmed`, so the policy did not start pickup. No seating (13.9 min, 22.88 Terra AIC). |
| [HDMI, recovery build][dec13-evening-recovery] | The first lift changed the jaw gap and tripped the separate load-loss-plus-jaw-motion guard. The plug was later seen held but tilted about 48 degrees in offline snapshots. No ready tip or port scan; the new jam recovery was not exercised (9.4 min, 6.21 Terra AIC). |
| [USB-A, reference layout][dec13-evening-ref] | Verified visual pickup; held housing points repeatedly failed the near-jaw check. The plug was lost during an unconfirmed scan and a later carry tripped the width guard (1.7 mm, closed on air). No seating. Watchdog stopped at the campaign deadline (22.3 min, 28.10 Terra AIC). |

Run 19 and the HDMI back-off exposed a recovery issue: `execute_trajectory`
cleared the entire grasp record for every guard trip, even a jam with no observed
jaw-gap loss. The motion stop and force settings are unchanged. A jam with an
unchanged verified connector hold now returns `grasp_recheck_required` instead of
discarding the closure. Scan and seating remain blocked until a measured retreat
and fresh RGB-D establish a ready held tip. Actual slip or loss still clears the
record. The focused tests cover the separation; the live reruns did not reach
the specific unchanged-gap jam branch. No port was confirmed or plug seated in
these six runs. Campaign usage: 129.57 Terra AIC; Bedrock metered separately at
5,457,173 input and 203,864 output tokens.

[dec13-evening-a]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_rotated_aws_sonnet55_terra_203327
[dec13-evening-c]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_c_rotated_aws_sonnet55_terra_205128
[dec13-evening-hdmi]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_hdmi_rotated_aws_sonnet55_terra_211646
[dec13-evening-scan]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_scan_first_rotated_aws_sonnet55_terra_214151
[dec13-evening-recovery]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_hdmi_jam_recovery_rotated_aws_sonnet55_terra_215547
[dec13-evening-ref]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/plug_usb_a_reference_aws_sonnet55_terra_220551

[usb-optical-01]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_rotated_01
[usb-optical-03]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_rotated_whole_laptop_03
[usb-optical-06]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_rotated_local_face_06
[usb-optical-07]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_reference_wrist_deck_07
[usb-optical-08]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_optical_scan_08
[usb-optical-09]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_optical_scan_reference_distinct_slots_09
[usb-optical-10]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_depth_filter_10
[usb-optical-11]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_continuous_wrist_11
[usb-optical-12]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_clearance_margin_12
[usb-optical-13]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_reference_held_diagnostic_13
[usb-optical-14]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_reference_held_diagnostic_14
[usb-optical-15]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_held_diagnostic_15
[usb-optical-16]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_depth_section_16
[usb-optical-17]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_reference_depth_section_17
[usb-optical-18]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_head_profile_18
[usb-optical-19]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-13/usb_insert_rotated_receptacle_shape_19

## Dec 10 handoff

- Branch: `tactile_plug_insert`. No rollout is running. `3c5504d` split pickup review from
  insertion readiness; `8e72688` made oversized connector lifts advisory. The focused
  grasp/review/scan/insertion suite passed 64 tests. Use only pixels, calibrated RGB-D,
  and proprioception for policy; simulator object pose is offline evaluation only.
- Current blocker: the latest two trials both got initial pickup approval and passed the
  measured lift. Neither returned both a housing center and a distinct tip in the held
  view. Start with replay or offline inspection of the saved wrist frames before paying
  for more full rollouts. Check that the selected frame shows the connector and that
  `include_held=True` was used. Try one additional useful angle if the tip is occluded.
  Keep seating blocked on unresolved tip geometry; don't put down a stable pickup just
  because the tip is missing.
- Reproduction: Windows `vlm_traj` + `vlm_genesis`, Genesis 1.3.3 CPU / quadrants 1.3.0,
  Franka, planner on, Moondream, reference USB-A scene. Use local AWS SSO for Bedrock and
  existing Copilot login for Terra. The previous runner and spend ledgers were session-local,
  not part of the checkout. The command below reproduces the policy settings, **not** the
  external watchdog, spending caps, or HF packaging. Set those up before launching:
  five-minute progress checks and a 20-minute hard wall cap were used per trial; the
  last two-trial batch used 500 AIC max and a $4 Bedrock model ceiling inside a $5 AWS budget.

  ```powershell
  python main.py -r franka --sim genesis --task usb --touch --attempts 2 --max-planner-iter 2 -lm aws-eu.anthropic.claude-sonnet-5-5 --reasoning-effort medium --max-tokens 4096 --planner-perception-vlm copilot-gpt-6.1-terra --wrist-pointing-model copilot-gpt-6.1-terra --perception-reasoning-effort low --review-provider vlm:copilot-gpt-6.1-terra --no-llm-cache --images-root "outputs\usb_grasp_new" -c "Pick up the USB plug by its housing and leave it securely held with the tip exposed and localized for subsequent insertion. Do not locate the port or insert. Review whether the intended plug lifted and stayed held; report measured insertion readiness separately."
  ```

- [Dec 10 rollout artifacts on HF](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10)
  include videos and diagnostic summaries. Use the dataset link directly if Space sign-in
  still fails. Raw local logs and provider ledgers are not in Git.

## Long-lift warning (2026-12-10): both pickups approved initially, 0/2 insertion-ready

Repeated the grasp-only AWS Sonnet 5.5 medium / Terra setup twice. Connector verification
now warns on a lift beyond its preferred range instead of rejecting an otherwise valid
hold. The unit test covers an 80 mm lift with and without excessive jaw-gap drift.

Both runs passed the measured test motion and an initial pickup review. Neither resolved
both housing and tip in a fresh held view (`need_housing_and_tip`), including a retry in
run 1. Thus neither met both criteria, and no seating ran. Run 2 stopped when the next
request's worst-case reservation would exceed the $4 AWS model allowance. Five-minute
watchdog checks did not detect a hang. Total: 22.34 Terra AIC and $1.82 estimated AWS model
charges, excluding guardrails and taxes.

[Trial 1](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_long_lift_01) ·
[Trial 2](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_long_lift_02)

## Split pickup gate (2026-12-10): 2/3 saw pickup approval, 0/3 insertion-ready

Three grasp-only runs on the reference USB-A scene: Genesis 1.3.3 CPU, Franka, planner on,
AWS Bedrock Sonnet 5.5 medium, Terra low for scene/wrist perception and medium for review.
Passing required both a pickup review and a live in-hand tip estimate; these runs did
not attempt seating.

| Run | Pickup review | Insertion-ready | First commanded test lift | Bedrock model estimate | Terra |
|---|---|---|---:|---:|---:|
| [1][usb-split-1] | No; reviewer could not identify the held item | No | 12 cm | $0.94 | 17.95 AIC |
| [2][usb-split-2] | Yes on initial pickup | No | 8 cm | $0.83 | 13.68 AIC |
| [3][usb-split-3] | Yes on initial pickup; failed subsequent recovery reviews | No | 8 cm | $0.66 | 13.19 AIC |

All three logged `test_motion_too_large` before assessing the tip; the limit for this
small housing is 6 cm measured from closure. A later short move starting at the carry
pose does not reset that reference. Pickup review could now pass without a tip, unlike
the earlier gate. After the runs, the pickup instructions were clarified to verify
after a straight 2-3 cm lift **before** carrying farther. The reviewer now explicitly
scores pickup independently of tip localization; only run 3 included that reviewer
override. The clarified lift instruction was not rolled out in this batch.

Five-minute watchdog checks saw progress, and no trial needed a timeout. Total:
44.82 Terra AIC and $2.43 estimated AWS model charges (excludes guardrails and tax).
The earlier Dec 7 seated result used a different pickup policy, so this is not a
matched comparison of seating performance.

[usb-split-1]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_split_gate_01
[usb-split-2]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_split_gate_02
[usb-split-3]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-10/usb_grasp_aws_sonnet55_terra_split_gate_03

## Sonnet follow-up (2026-12-07 to 2026-12-08): 1/2 seated

Both runs used the planner, Genesis 1.3.3 on Windows CPU, `copilot-claude-sonnet-5.5` (medium),
Terra for scene/wrist pointing and review, Moondream segmentation, and the same reference scene.
The [historical Sonnet S3][usb-sonnet-s3] also used the planner and reached guarded insertion,
but hit its wall-time cap.

| Run | Logged time | Result |
|---|---:|---|
| [Sonnet 1][usb-sonnet-1] | 39 min | Pickup passed the first review in 78 s. Two port-finding subtasks failed while the plug stayed held. A later dispatch found a usable set of port candidates, called `insert_with_touch`, and returned `seated`. Reviewer and planner confirmed success; the rounded offline pose gives about 11 mm depth and near-zero lateral error. |
| [Sonnet 2][usb-sonnet-2] | 70 min | Pickup passed review, but the 36.2 mm jaw width was consistent with a lengthwise grasp. The plug was lost during put-down/regrasp and was never recovered. The slip guard repeatedly detected closure on air. Offline poses put the plug far beyond reach; the exact cause of that displacement was not isolated. Five planner iterations ended without an insertion call or seating. |

- **Comparison:** Sonnet achieved 2/2 pickups and 1/2 seats; the earlier Sol batch achieved 1/3
  pickups and 0/3 seats. Sonnet reached further on this scene, but neither Sol configuration
  matched: the Sol planner run used 1.4.5, and the Sol 1.3.3 run
  bypassed the planner. A planner-on Sol rerun on 1.3.3 is needed to isolate the model.
- **Next:** Check the grasp for insertion readiness before accepting pickup, using the observed plug
  dimensions, wrist view and jaw width rather than a scene-specific target. If a regrasp loses the
  part, require a fresh visual detection before trying another pick. Validate on perturbed scenes.
- Both HF bundles have H.264 video, key images, filtered previews and downloadable detailed diagnostics
  in the [Space Log tab](https://huggingface.co/spaces/RoboTrick/vlm_traj_rollouts_viewer). Full raw logs
  remain local in each dated `outputs/` bundle.

[usb-sonnet-s3]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-11-12/plug_usba_sonnet_s3_capped_during_insert
[usb-sonnet-1]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-07/usb_genesis_g133_sonnet55_terra_planner_20261207_234358
[usb-sonnet-2]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-08/usb_genesis_g133_sonnet55_terra_planner_2_20261208_002359

## Windows reproduction (2026-12-07): 0/3 seated

Franka on Genesis CPU, reference USB-A scene. Policy: `copilot-gpt-6.2-sol` (medium).
Scene and wrist pointing: `copilot-gpt-6.1-terra` (low); reviewer: the same Terra model (medium).
Moondream remained the segmentation provider. The no-planner runs were diagnostics, not equivalent
repeats of the planner run.

| Run | Genesis / planner | Logged time | Result |
|---|---|---:|---|
| [1: reference][usb-dec-1] | 1.4.5 / on | 16 min | Five planner dispatches, no pickup. The planner twice tried to move the fixed laptop to expose its cropped port. Segmentation merged plug and port, and wrist views did not reliably separate tip from housing. Only clearing/parking the arm passed review. |
| [2: direct][usb-dec-2] | 1.4.5 / off | 15 min | Three failed reviews, no pickup. The only attempt to probe the plug hit the same `RigidLink.inertial_mass` exception on all three probes, before any force/contact result. |
| [3: direct, 1.3.3][usb-dec-3] | 1.3.3 / off | 18 min | Guarded contact and pickup worked; all three reviews still failed. The plug was held at the end, but no insertion was attempted. |

- **Simulator blocker:** `sim_adapter/genesis_adapter.py` reads `RigidLink.inertial_mass` and
  `inertial_pos` for gravity compensation. The missing field in 1.4.5 breaks the torque probe,
  not the physical contact. The local workaround was `genesis-world==1.3.3` with `quadrants==1.3.0`.
  The same guarded approach then measured 3.3 N after 23.0 mm and returned a contact pose.
- **Remaining blocker:** Run 3 lifted the plug on its first attempt, then ran out of time before
  verifying the port. On retry, three opening candidates spanned 46.3 mm along the face and the
  apparent top edge was below the estimated opening, so that edge was rejected. The last review
  still had no evidence of tip-to-port alignment. This batch did not reproduce November's
  in-grasp slip or partial seating: it stopped earlier.
- **Offline evaluation only:** Runs 1 and 2 left the plug in its starting place. Run 3 ended at
  about -131 mm signed depth and 193 mm lateral error, derived from the rounded final pose log.
  The `Env state` lines in retry logs repeat the initial simulator handshake and are not end-state
  measurements. No simulator object poses or metrics were used to guide the policy.
- **Next:** Use a camera view change before asking to move a fixture; verify the face, opening and
  held tip with closer RGB-D views and reject inconsistent candidates before commanding insertion.
  Validate the same approach on perturbed scenes. H.264 head/wrist videos, per-attempt images and
  filtered logs are in the linked Hugging Face bundles; complete logs are under `outputs/2026-12-07/`.

[usb-dec-1]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-07/usb_genesis_gpt62sol_terra_reference_1
[usb-dec-2]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-07/usb_genesis_gpt62sol_terra_noplan_2
[usb-dec-3]: https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-07/usb_genesis_g133_gpt62sol_terra_noplan_3

## Status (2026-11-12): OPEN, about 1 seat per 3-4 LLM runs

- **Pickup works** in every run since 2026-11-10 (except a Sonnet wrong-rotation pick, s1).
- **Seated** (planner + reviewer success): u2, u6, p14 (Opus; p14 then crashed), s2 (Sonnet).
  s2's eval depth was 8.8 mm against a 10 mm seat threshold (lateral 0.4 mm), so the sim counts it as only partly seated.
- **The main failure is now the plug pivoting or sliding in the grasp** during repeated partial catches on the
  face, when the along-face aim error is large (p13, p15, o1). The second failure is the in-hand height offset
  being ~3-5 mm wrong (p16, s2).
- **Speed:** one rollout takes 17-30+ min, and the 20-min cap kills runs in the middle of the insert (s3). See "Where the time goes".
- **Default LLM for `--task usb`** is now `copilot-claude-sonnet-5.5` at `--reasoning-effort medium`
  (`main.py` `TASK_DEFAULT_LM`). An explicit `-lm` / `--reasoning-effort` wins. Perception VLM calls (scene analysis,
  wrist pointing) use `--perception-reasoning-effort` (default `low`; `inherit` = the main effort); the reviewer keeps
  `--reasoning-effort`. Wrist pointing for usb defaults to `or-google/gemini-3.8-flash` (benchmark below).

### Sonnet 5.5 vs Opus 5.5 (2026-11-12, medium effort, terra perception and reviewer)

The comparison looks at the LLM's parts only (pick choices, gate handling, code bugs). The insert physics is shared.

| run | LLM | pick | gate / regrasp | LLM mistakes | result |
|---|---|---|---|---|---|
| s1 | Sonnet | rot 0: closed along the plug length (34 mm wide); the reviewer accepted it | off_a 38.6 mm, so it regrasped; lift tripped the slip guard and lost the plug | wrong rotation; settle check compared command z with eef z (+0.06 offset), so it never corrected | FAIL (20-min cap) |
| s2 | Sonnet | rot 1.571, 5.7 mm deep | 16.8 mm, then 2 regrasps, then 23.8 mm (printed `gate ok: False`, inserted anyway) | ignored the gate (it was the gate's bug, see below) | **SEATED** 17 min (eval 8.8 mm) |
| s3 | Sonnet | rot 1.571, 4.7 mm | 15.0 mm, then 1 regrasp, then 22.9 mm ("gate miss by 1 mm, proceed") | none | capped (20 min) inside `insert_with_touch` |
| o1 | Opus | rot 1.571, 5.7 mm, fast (3 min) | 1 regrasp to 8.1 mm depth (off_z 4.1 mm) | forbidden z scan touching the face with the held tip (11 touches) | FAIL: plug pivoted 56 deg on far-edge catches, `slipped` |
| p14-p16 (11-11) | Opus (effort unset) | OK | p15 rejected 23.6 mm by 0.4 mm | gate bug | 1 seated then crashed (since fixed), 2 FAIL |

- **Verdict: no LLM-side regression.** Each model made about one skill violation per run. Sonnet's s1 rotation error is the
  most dangerous one: it is not caught by the reviewer. Sonnet is cheaper and faster, so it is now the usb default.
- **Bug found, fixed in this pass (skill):** the grasp gate's lower bound `tip_len + 12 mm` (24 mm for USB-A) is ABOVE
  `expected = tip_len + housing_len/2` (23 mm with the LLM's 22 mm housing prior). So a perfect grasp failed the gate
  (p15, s2, s3) and caused regrasp loops. The bound is now `min(tip_len + 12 mm, expected - 3 mm)`.

### Skill ablation (2026-11-12): simplifying SKILL.md did not help, so keep the full skill

Variants built by `research/touch/skill_ablation/make_variants.py`, loaded with `--skills-dir outputs/_ablation/skills_<v>`:
- `A_no_situational` (19.5k → 16.8k chars): no tip-direction, multi-face, multiple-openings or wrong-opening rules.
- `B_lean` (14.4k chars): A, minus the sanity-check, settle-correction, off-centre prose and force adaptation.

All runs used Sonnet medium and a 30-min cap. A1/B1 used terra wrist pointing; A2/B2 used Gemini, which became the default during the batch.

| run | variant | pointing | what happened | result |
|---|---|---|---|---|
| A1 | A | terra | off_a 8.6 mm, so it regrasped; dropped on lift (34 N); then re-picks closed on air | CAPPED, no insert |
| B1 | B | terra | reached insert: `slipped` after 117 s of partial catches (plug slid 18.5 mm in grasp); plug lost; 9 re-picks failed | CAPPED |
| A2 | A | Gemini | **wrong face**: parked at the laptop's right face (x 0.50, port is at 0.09). Gemini returned [] on the first view, then 2 false hits; `search_exhausted` x2, kept retrying that face | CAPPED |
| B2 | B | Gemini | right face found; then 15+ grasps: lifts resist 30-40 N and the fingers close on air | CAPPED, no insert |

- 0/4 seated, against 1/4 with the full skill (s1-s3, o1). Removing the wrong-face rule directly caused A2's loop.
  **Keep the full skill**; no removed part was shown to cause bugs.
- **New dominant failure: re-picking a put-down or dropped plug** (A1, B1, B2; also s1). The touched top is
  5.0-5.2 cm, against 5.78 cm on its stand, so the plug has left the stand. Every lift then resists 30-40 N and slips.
  Next: inspect the scene/contacts after a put-down (plug wedged against the stand?). Make put-down regrasps
  place the plug back ON the stand, or regrasp in place (open, shift, close) without lifting.
- Gemini pointing found the correct port in B2 but gave 2 false hits on the wrong face in A2. Pointing does not replace face selection.
- HF: `rollouts/2026-11-12/plug_usba_abl{A,B}_*`.

## Historical workflow: what ran before the new grasp and port scan APIs

The historical planner split the task into 2 subtasks: (1) pick up the plug, (2) insert it. Each subtask was LLM code in the agent
loop (`agent_runner.py`), up to 3 attempts, with a VLM reviewer verdict after each attempt.

### Step 1: pick (skill step 1)
- Head-camera perception boxes the plug. The LLM moves above it, `move_until_contact([0,0,-1])` touches the TOP
  (`touched_top_z`), then grasps at housing mid-height, `rotation` across the narrow width.
- `get_grasp_info()` records `grasp_eef_pos`, `touched_top_z` and `grasp_depth_below_top` (used later for off_z).
- Tip direction: two wrist hits (metal tip vs body) count only if both are on the part and >= 1 cm apart.

| failure | runs | fix |
|---|---|---|
| box merged plug + pedestal: grasped low, or assumed the plug was on the floor | g3, r1, p1 | grasp from the TOUCHED top; housing-height priors (USB-A 8 mm) |
| settle error added to the measured pose instead of the command | g8, s1 | prompt: correct settle errors on the previous COMMAND |
| `body_h = 2 * grasp_depth` (circular) gave off_z = 0 | p2 | skill bans it; use priors |
| plug carried back to front (tip hit on the stand) | p10 | tip-direction trust rule |
| wrong rotation: closed along the length (34 mm) | s1 (Sonnet) | open: no API check; the reviewer missed it. Idea: gate on gripper width vs the housing width prior |
| fast transit / wrist spin flung the plug | g4, u-root1 | API caps 0.3 m/s and 1 rad/s while the gripper is closed |

### Step 2: locate the opening (skill step 2, `api.locate_with_wrist_camera`, `touch/opening_estimate.py`)
- Head image gives the candidate face. The hand parks ~10 cm in front at carry rotation and takes 3-4 wrist views
  (port + top-edge pointing per view, terra VLM).
- `estimate_opening(port_cands, edge_cands, axis, opening_width)`: face-plane filter, densest z cluster, held-plug
  filter, returns `position`, `search_line`, `search_half` (reaches the farthest kept hit + one width), `search_cross`, `confident`.
- `estimate_face_normal` (head depth) or two face touches give the insertion axis.

| failure | runs | fix |
|---|---|---|
| wrong face (texture marks on both sides; side words) | g6, p4, r4 | sweep exhausted = no opening on that face; resolve side words by measured position |
| outlier z / bimodal z / held plug pointed at | g7, p6, p7 | `estimate_opening` densest cluster; drop hits at the projected fingertip |
| output > 2000 chars dropped, so the LLM never saw its estimate | u3 | head + tail truncation |
| along-face scatter 2-16 cm | g5, p5, p15 (45 mm), o1 (38 mm, spread 13 cm) | line search up to +-80 mm. Open: large errors lead to far-edge catches, which lead to pivots |

### Step 3: in-hand offset by touch, then the grasp gate (skill step 3)
- Two `move_until_contact(axis)` face touches 3 cm either side of the opening, 7 mm below it, give
  `off_a = (port - mean(hits)) . a` (eef to tip end along the axis). `off_z = touched_top_z - body_h/2 - grasp_eef_z`.
- Gate: `lo <= off_a <= expected + 5 mm`, else put the plug down, shift by `off_a - expected`, regrasp, re-touch.
  (`lo` was 24 mm until 2026-11-12; see the bug above.)
- Align: command `opening - offset - 4 mm * axis`, re-command until within 1 mm.

| failure | runs | fix |
|---|---|---|
| wrist-camera offset (tip hidden by the fingers) | tt2, tt3 | superseded: touch calibration |
| grasp too near the tip: the finger pads hit the face, stall, pivot | p9, p11, p12 | gate as code; regrasp required even if the task says "do not re-grasp" |
| gate lower bound > expected | p15, s2, s3 | fixed 2026-11-12 |
| off_z wrong by 3-5 mm (true eef to tip z vs measured) | p16 (+1.3 vs -3.6), s2 (-2.5 vs +0.9), o1 (8.1 mm deep regrasp, off_z 4.1) | **open**: the plug shifts or tilts in the fingers between the top touch and the insert; `search_cross` 2 mm (11 rows) sometimes covers it |
| LLM touch-scans the held tip against the face (forbidden) | g2, o1 | skill rule; LLMs still do it |
| lift after regrasp tripped the slip guard, plug lost | s1 | - |

### Step 4: `insert_with_touch` (api.py `insert_with_touch` -> env `_touch_insert` -> `touch/sim_runner.run_touch_insert`)
- `api.insert_with_touch(axis, tool_offset, search_line, search_half, search_cross, insert_force, opening_width)` builds
  an `InsertConfig` (`cfg`), sets rows from `search_cross` (0.4 mm pitch), and stretches `max_s` to fit the raster.
- It runs in the Genesis process: a 240 Hz torque impedance loop with external force from joint torques
  (real-robot feasible: proprioception only). Eval-only truth is logged as `[eval] insert start|phase|end`.
- It returns `outcome`, `tip_pos`, `events`, `finger_clearance_m`. The events are printed into `vlm_traj.log` as `[touch]   (t, phase, msg)`.

#### Controller state machine (`SpiralInsertController.step`)
```
APPROACH --F>3N--> PROBE --advance>2mm--> INSERT --depth>=7mm, slow--> VERIFY --moved<=1.8mm--> DONE seated
   |                 |  blocked                 |  stopped early              |  moved more
   no_contact        v                          v                             v
   (20 mm)        _catch() --> SEARCH <-- BACKOFF 1mm/0.3s              slipped
                     ^         |  drop>0.3mm x2
                     +--PROBE--+     exhausted -> search_exhausted;  |F|>35N -> over_force;  4 inserts -> jammed
```
| phase | what it does | key params (`InsertConfig`) |
|---|---|---|
| APPROACH | moves along the axis at 10 mm/s until axial F > 3 N | `f_contact` 3 N |
| PROBE | pushes `f_insert` (18 N) for 0.4 s. Advance > 2 mm: INSERT. Advance >= 0.4 mm: partial catch (`_catch`) | `probe_s`, `f_insert` |
| SEARCH | holds 3 N (settles 0.2 s), slides along the spiral (r <= 3 mm) or the line raster (+-`sweep_half` x rows), 5 mm/s. The axial reference creeps (tau 1 s) so in-grip creep is ignored. A drop > 0.3 mm on 2 ticks: PROBE | `spiral_speed` 5 mm/s, `creep_tau` |
| edge finder | two catches 9-16 mm apart (0.75-1.35 x opening width) give the centre; column raster +-0.9 mm along x +-cross, 0.3 mm pitch; max 2 cycles | `edge_*`, `col_*` |
| lone-catch guess | one catch after the sweep moved (`sweep_s > col_pitch`): guess the centre half a width BACK against `sweep_sign`, column +-2 mm; max 2 | `guess_*` |
| INSERT | pushes; advance > 18 mm: `slipped` (slid in the grasp). Stall at >= 7 mm: VERIFY; else "stopped early", catch + BACKOFF | `seat_depth` 7 mm, `seat_depth_max` 18 mm, `max_inserts` 4 |
| VERIFY | 2 mm sideways at 3 N axial; moved <= 1.8 mm: seated | `verify_shift`, `verify_tol` 1.8 mm (was 0.8: false `slipped` in u4) |

| failure | runs | fix / status |
|---|---|---|
| spiral (3 mm) far too small for vision error | g5 | line raster |
| z error > 1 mm defeats the 5-row raster | g9, g10, hz1-3 | `search_cross` rows; edge finder |
| partial catches (tip on a side edge) read as false drops | jam1 | edge finder (edge2/3, ver2 seated) |
| false "seated" (plug slid back in the grasp) | edge4 | VERIFY sideways check |
| false `slipped` (tolerance too tight) | u4 | `verify_tol` 1.8 mm |
| one-directional raster feels only the trailing edge | p13, harness | lone-catch guess (p14 and s2 seated through it) |
| guess on the first probe, before any sweep | p15 | guard `sweep_s > col_pitch` |
| `config` dict shadowed the module: crash after a seat | p14 | renamed `cfg` + regression test |
| **plug pivots / slides in the grasp on repeated catches at 18 N** | p13 (9 mm slide), p15 (81 deg), o1 (56 deg) | **open**: lower the force on catches, or stop after N catches without a seat |
| plug flung metres after a slip (contact blow-up) | u5, p13 | open (sim artefact) |

### Step 5: outcome handling (skill steps 4-5)
- `seated`: open the gripper and retreat along -axis. Others: the skill adapts force, width and search per retry; on
  `slipped`, check `gripper_holding()` and redo step 3.
- The reviewer (terra) judges from images. It accepted s1's bad pick (false positive).

## Where the time goes (why a rollout takes 17-30 min)

| phase | wall time | why |
|---|---|---|
| pick + review | 3-8 min | ~5-10 LLM turns (20-60 s each) + review |
| wrist locate | **5-13 min** | each terra `locate_with_wrist_camera` takes 15-30 s, x2 (port + edge) x 3-8 views, plus view moves; cache misses because the pose differs. **2026-11-12:** usb wrist pointing now defaults to gemini-3.8-flash (6.5 s/call, more accurate, see below) and perception calls default to `--perception-reasoning-effort low` |
| touch calibration + regrasp | 3-8 min | each regrasp re-runs put-down, grasp, lift, 2 touches + LLM turns |
| `insert_with_touch` | 4-15 min | sim time = search_half x (1 + 2 rows) / 5 mm/s, e.g. 52 mm x 11 rows: ~240 s sim. Pure sim time, no LLM inside (o1: 48 s sim took ~6 min wall). |

**Sim speed-up (2026-11-12, physics unchanged)**, measured with `research/touch/profile_touch_loop.py`
(5 s guarded move, Genesis CPU):

| ms per 4.17 ms sim step | before | after |
|---|---|---|
| `get_joint_state` (14-18 calls/step, 3 Genesis reads each) | 10.3 | 0.8 (batched `get_joint_positions_velocities`, cached dof indices) |
| `time.sleep(control_dt)` in `Env.update()` after every step | 4.5 | 0 (now sleeps only what is left of dt: real-time pacing, never slower) |
| `get_link_pose` (failed `link_ref_frame` import + log line on every call) | 2.2 | 1.5 (import resolved once, warning logged once) |
| physics `step` | 5.6 | 6.0 |
| total | 27.3 (0.15x real time) | **14.0 (0.30x)** |

The `Env.update()` sleep fix also speeds every Genesis trajectory (pick, view moves), not only the touch loop.
Physics (6 ms) is now ~45% of the step; the rest is Python (Jacobian, gravity, recording frames).

### Wrist pointing benchmark (2026-11-12, offline)
`research/touch/capture_wrist_views.py` (vlm_genesis) saves 16 wrist views around the port face (8 open hand, 8 closed
fingers; the plug pick in that harness missed, so no held-plug views), each with depth and camera pose. 
`research/touch/pointing_bench.py` (vlm_traj) sends the exact `locate_with_wrist_camera` prompt and scores the best
point against the projected port (eval only): pixel error, 3D error of the depth-lifted point, latency. 14 views have the port visible.

| model:effort | hit < 5 mm | hit < 10 mm | px err (median) | 3D err mm (median) | latency s (median) |
|---|---|---|---|---|---|
| copilot-gpt-6.1-terra:low | 0.07 | 0.29 | 13.0 | 23.9 | 13.5 |
| copilot-gpt-6.1-terra:medium | 0.21 | 0.36 | 13.0 | 24.0 | 16.5 |
| **or-google/gemini-3.8-flash:low** | 0.57 | 0.64 | 2.2 | 4.4 | **6.5** |
| or-google/gemini-3.8-flash:medium | **0.79** | **0.86** | **1.4** | **3.3** | 18.8 |

- Terra is ~5x less accurate than Gemini Flash; its 13 px median miss is the "along-face scatter" of runs p15/o1.
- `--task usb` now defaults `--wrist-pointing-model or-google/gemini-3.8-flash` (`main.py` `TASK_DEFAULT_WRIST_POINTING`),
  at the perception effort (low). Medium is more accurate but as slow as terra. Planner perception stays terra.
- 29 Gemini prompts used. MolmoPoint (`--wrist-pointing-model gpu-molmo`, `gpu_server` module `molmo_point`) is
  ready to benchmark with the same script once a GPU server runs it.
- Each live `locate_with_wrist_camera` now also saves `<image>_cam.npz` (depth + wrist pose), so real rollout views can be added to the bench.

Remaining ideas: one VLM call for port + edge; fewer rows when z is confident; a coarse first raster pass at
10-15 mm/s, centre-out rows. A real robot runs the search in real time (~4 min worst case for the same raster).

## Open issues (priority)
0. Re-picking a put-down / dropped plug fails: the lift resists 30-40 N, then the fingers close on air (ablation A1, B1, B2, s1). This blocks every regrasp path.
1. Plug pivots in the grasp under repeated 18 N partial catches (p13, p15, o1).
2. In-hand z offset 3-5 mm off (p16, s2, o1).
3. Wrist pointing along-face error up to 4.5 cm. That means long searches and more catches (feeds 1).
   2026-11-12: Gemini Flash pointing (default now) cuts the median 3D error from 24 to 4.4 mm offline; to confirm live.
4. Rollout time: runs may take up to 30 min during experiments. **Target: the touch search (after the
   LLM/VLM calls) must finish in 1-3 min wall.** Sim loop is 2x faster now (0.30x real time); still needed: coarse
   first pass / centre-out rows / fewer rows when z is confident.
5. Sonnet pick rotation is not verified (s1); add a width check against the housing-width prior.
6. Eval: s2 reported seated at 8.8 mm, under the 10 mm success threshold (VERIFY uses 7 mm advance).

## Runs index
- 2026-11-12: archived `plug_usba_{sonnet_s1,sonnet_s2,sonnet_s3,opus_o1}_*` runs in [HF `rollouts/2026-11-12/`](../../outputs/2026-11-12/HF_LINK.md).
- 2026-11-10/11: HF `rollouts/2026-11-10/`, `rollouts/2026-11-11/`.
- 2026-11-02 to 05: local `outputs/2026-11-0{2..5}/` (not on HF yet). Harness: `outputs/touch/e2e_*`.

<details><summary>History (compacted): 2026-11-02 to 2026-11-11</summary>

**2026-11-02 (tt1-3, gn1):** the in-hand offset came from the wrist camera (tip hidden), so impossible offsets and endless
attempts. Added `tool_offset`, `get_robot_state()`, an idle guard and a per-attempt turn cap. The wrist-camera offset was
replaced by touch on 11-03.

**2026-11-03 (g2-g10, harness):** touch calibration; carry speed cap; line search; edge finder; seat check (tol 0.8 mm,
later 1.8). Harness seated edge2/edge3/ver2. g-runs failed on grasp height, settle bug, wrong face, outlier z, z error.

**2026-11-04 (r1-r4):** every LLM insert used rotation 0 (prompt hard-coded): plug at 90 deg. Fixed: measured rotation
in the state and prompt. Wrist views at carry rotation.

**2026-11-05:** a 270 deg wrist spin flung the plug (rotation cap 1 rad/s); regrasps on air next to the slab (touch
sanity rule). **u2: first LLM SEAT** (8.2 mm, tilt 0).

**2026-11-08 (u3-u9):** dropped long output (fixed); `estimate_opening` added; false `slipped` (tol 1.8 mm); search window
too short (reach the farthest hit). **u6 SEATED** (Opus/terra, 12 min). Model variants: only Opus + terra worked then
(astra / sol as LLM wandered; sol as perception was 8 cm off).

**2026-11-09:** parametric scene (`PLUG_TYPE`, `PORT_FACE`, `PORT_DIR_DEG`, distractor, seed); `insert_force`,
`opening_width` args; face normal from depth or touches.

**2026-11-10 (p1-p13, v1):** removing the overfitted skill text exposed general gaps (see the step tables). Scripted A/B:
the insert controller is marginal (chaotic after contact) in both the old and the new scene.

**2026-11-11 (p14-p16):** lone-catch centre guess; p14 SEATED 11.9 mm then the `config` shadow crash; p15 45 mm error
and pivot; p16 z offset 5 mm off.
</details>
