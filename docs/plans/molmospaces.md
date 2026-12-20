# MolmoSpaces follow-up

## Current status

- Native Windows MuJoCo runs the fixed-base Panda in the iTHOR kitchen, with
  the existing TCP/JSON child process. Isaac Sim and ManiSkill are not required.
  See [initial validation](../status/molmospaces.md) for assets and setup.
- The original drawer rollout's early wrist swings were discontinuities in the
  MuJoCo adapter's joint commands, not resets. The adapter solves IK using
  MuJoCo forward kinematics and Jacobians because its position actuators take
  joint targets, not an end-effector pose. Genesis and PyBullet expose IK
  methods, but also send joint targets to their physics controllers.
- The adapter now borrows Genesis's continuity-first selection: start on the
  previous branch for nearby poses, try nearby seeds before considering distant
  ones, and do not send an inaccurate distant solution. Adjacent targets stay
  within 0.2 rad per joint of the previous target. Accurate global solutions
  remain available for deliberately distinct poses such as a side pregrasp.
  Significant residuals log on entry to the degraded state, not at every
  waypoint. Genesis, PyBullet, and the shared app and IPC are unchanged.
- This prevents branch jumps; it does not promise that a top-down target can
  be reached. `STALLED` is still an end-of-trajectory observation, distinct
  from a slip/tracking abort. The diagnostic replay's 17.5 cm residual was
  measured with forward kinematics before modeling contact.
- The older top-drawer rollout received a positive visual review but opened
  a different drawer from the child evaluator's target. Do not count it as
  benchmark success. Moondream's `upper drawer handle` result on that frame
  covered the drawer front; the affordance point and segmentation centroid
  are different observations.

## Regression evidence

- In the asset-free Panda replay of the drawer hover/descent, the old
  adapter commanded a 2.93 rad joint jump. The new adapter passed the
  same test with all adjacent jumps below 0.21 rad. The 12 MuJoCo
  adapter/launcher tests passed, including reachable-pose accuracy,
  scratch-state isolation and camera contracts.
- The FloorPlan1 contact-only fixture passed six of seven tasks: drawer
  open/close (50.3%/9.8% open), cabinet open/close (62.9%/9.9%),
  microwave (50.0%), and refrigerator (50.0%, previously 14.1%).
  Dishwasher opening fell from 50.1% to 26.5% on the same nominal
  approach; reversing the finger orientation improved it to 47.6%, still
  below threshold. The old trace showed large off-target wrist motion
  during the pull; reproducing that motion is not an acceptable fix.
- The provider-free legacy grasp fixture used the YCB cracker box and a
  contact-only lift. PyBullet held a 10.7 cm lift. Genesis closed on air
  and registered no lift, including a retest with a higher pinch point.
- The legacy door fixture used the existing `door_pull_e2e.py --approach
  top --vision --vision-grasp --guarded right --open-door` path. Both
  backends grasped and swung the door, but it fell back: 10.9 degrees in
  PyBullet and 6.4 degrees in Genesis, below the 20-degree threshold.
- The committed Genesis/PyBullet parity suite reported 11 passes and
  5 failing subtests: the door golden differs on the angle key and
  pole state, and the grasp golden differs on object position and
  dimensions. The paths under test do not instantiate the MuJoCo
  adapter. These results are not a clean legacy acceptance pass.

## Live rollout evidence

Five pixels-and-proprioception rollouts ran with Claude Sonnet 5.5 for
trajectory generation and GPT-6.1 Terra for planner perception and review.
The watchdog checked progress every five minutes and capped each run at
12 minutes. Provider spend was not reported. The opening column is the
last sampled child-side `MOLMO_EVAL`, not necessarily the final or peak
angle. None logged the 50% benchmark threshold.

| Task | Visual outcome | Last logged open fraction | Stop |
| --- | --- | ---: | --- |
| FloorPlan1 refrigerator | Failed: the door swung during the pull but did not stay open after release | 19.9% | 12-minute cap during retry preparation |
| `Fridge_1` | Passed: the door remained visibly open after release | 30.0% | Planner completed, 5.4 minutes |
| `Fridge_10` | No verdict | 9.9% | 12-minute cap |
| `Microwave_1` | Unblocking subtask passed; no opening verdict. The slip guard interrupted the pull. | 0.0% | 12-minute cap |
| `Microwave_10` | No verdict; repeated approaches did not secure the handle | 8.7% | 12-minute cap |

Local packages (including partial videos, evidence images, and logs) are
under `outputs/2026-12-20/molmo_*_ik_qa/`. The
[private Hugging Face archive](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-20)
contains the full packages: 22 H.264 clips, metadata, `summary.md`, logs and
per-attempt images (the logs and images were added on 2026-12-20, after the
first video-only upload). Visual success and benchmark success are independent; the
package label follows the visual/planner outcome, and its metric records
the child evaluation.

## First-grasp diagnosis

An evaluation-only script compared each logged handle estimate with the true
handle box (from `scripted_open.handle_point`) at the closed pose:

- The planner's pointing estimate fell on the handle bar in all five runs
  (0 cm from its box; about 1 cm laterally from the bar axis). The planner
  must not copy it into the subtask prompt, so the low-level agent detects
  again.
- The low-level agent's first `detect_object` (Moondream segmentation plus
  depth) was 32-55 cm off in the kitchen fridge, `Fridge_1` and
  `Microwave_1`. Each mask covered the robot arm, which the start pose
  places between the head camera and the appliance (for example,
  `cache/molmo_fridge1_ik_qa/seg_overlay_moondream_0.png`). Detection does
  not exclude robot pixels, and the head camera renders at 256x256.
- In `Fridge_10` the detection was on the bar, but the hand closed about
  16 cm short of it (`grasp_eef_pos`), so that first miss was reach or
  motion, not perception. In `Microwave_10` the first subtask moved the arm
  clear, and the next detection was within 5 cm of the handle box.

Candidate fixes, to evaluate before adopting:

- Remove robot pixels from detection masks. The robot model and forward
  kinematics are available on the real robot, but a self-mask is a new
  perception step.
- Start with the arm out of the head view, or detect after moving it clear.
- Reject a detection that disagrees with the planner's pointing estimate by
  more than a few centimetres, and point again.
- Raise the head-camera resolution.
- Check `reached` before closing the gripper.

Implemented on 2026-12-20 (not yet validated by a live rollout):

- **Arm out of the head view.** `SimEnvMolmo._home_out_of_view` picks the EE
  home among collision-free candidates beside the base: within 0.3-0.6 m
  horizontally and 0.35-0.65 m above the mount, with the arm path
  ray-checked against the scene. It keeps the candidate whose approximate
  arm polyline is angularly farthest, from the head camera, from a 3x3 grid
  over the target face. Rendered start views no longer show the arm over the
  fridge or microwave handles (smallest arm-to-face angle is 6-10 degrees).
  The home is reached within 2 cm, except about 7 cm for the dishwasher.
  Separately, the dishwasher head view is blocked by the countertop with both
  the old and the new code (a camera-framing problem).
- **Planner pointing first.** Scene perception keeps its 3D affordance
  points on the API (`planner_pointing`). For the first
  `config.detect_pointing_first_attempts` (2) attempts, `detect_object`
  projects the points whose label matches the query (same head noun) into
  the head image. It drops segmentation masks that do not contain a pointed
  pixel. If no mask agrees, it replaces them with the depth-consistent
  patch around the best point and prints a one-line note to the agent. From
  the third attempt on, segmentation is used alone. No skill or prompt text
  changed. No new perception model: this reuses the planner's pointing VLM
  output.
- **MuJoCo force sensing.** The MuJoCo adapter implements the torque
  interface:
  - `get_link_jacobian` comes from `mj_jac`.
  - `get_gravity_torques` returns the uncompensated remainder, about 0
    because the arm uses `gravcomp`, as with libfranka.
  - `set_joint_torques` switches the joint's actuator to a motor; a later
    position command restores the servo.

  The external wrench `-pinv(J^T)(tau - g)` recovers an applied force within
  1 N in `tests/test_mujoco_adapter.py`. Touch skills such as
  `touch-guided-pull` are now listed with `--sim mujoco --touch`
  (`config.TORQUE_CONTROL_SIMS`).

## Next work

1. Use the rollout evidence to improve hinge-task coverage. Verify a
   handle hold with a short pull, then estimate the swing from observed
   motion and verify the door stays open after release. Align the visual
   instruction and evaluation threshold without putting simulator values
   in prompts. Test another kitchen before claiming generalization.
2. Align the named drawer in the task text and evaluator at setup, without
   exposing target poses or joint state to the agent. For manipulation, ask
   for a handle affordance and verify that the segmented extent is consistent
   with a handle before using its centroid. Verify hold with a short pull.
3. Audit reachability for a specific failed pose by comparing backends with
   the same URDF, joint limits, base and tool frame. If motion still spends
   time on repeated infeasible waypoints, report a distinct, debounced IK
   shortfall and stop only when the error persists with no measured progress.
   Preserve legitimate contact moves such as the successful horizontal drawer
   advance. Cover an unreachable pose, a stationary open gripper, and a
   contact-limited grasp in regression tests.
4. Reproduce the dishwasher shortfall with a continuous side approach on
   another viable joint branch. If none works, test release and regrasp at a
   measured intermediate pose instead of switching branches while holding.
5. Keep native FR3, pick-and-place, the mobile base and remote transport as
   separate implementation and regression checkpoints.
