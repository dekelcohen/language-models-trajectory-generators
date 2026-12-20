# MolmoSpaces / MuJoCo — 2026-12-19

## Setup

- `--task molmospaces:<task>` selects `--sim mujoco`, a fixed-base Franka Panda, and
  the `FloorPlan1` iTHOR kitchen. `@FloorPlanN[:object]` selects a scene or pins a
  target; `@Fridge_1` selects a standalone THOR object. `--list-tasks` lists the
  implemented articulated profiles. The URDF Panda is a deliberate fallback to the
  planned native FR3 MJCF; the native FR3 gripper transmission is not validated.
- The native Windows child uses MuJoCo 3.17.0 in `venvs\vlm_mujoco`, via TCP JSON IPC
  on port `8771`. Run `setup_env\setup_everytime.bat` in the parent, then use
  `sim_envs\mujoco\requirements.mujoco.txt` and the commands in the README. For
  Windows TLS failures, clear a stale `SSL_CERT_FILE` and install from the main
  env's `pip --python <child>\Scripts\python.exe`; downloads use `truststore`.
  The main app also needs an up-to-date `llm_providers` checkout with `dispatch.py`.
- Assets come from HF `allenai/molmospaces`. The parquet indices
  `mujoco__scenes__ithor__20251217/pkgs-00000-of-00001.parquet` and
  `mujoco__objects__thor__20251117/pkgs-00000-of-00001.parquet` locate compressed
  packages by shard byte range. The downloader extracts only the requested
  ranges, plus the selected scene's referenced object packages, without symlinks.
  Only iTHOR/THOR data is used, not the mixed-license Objaverse packages.
- Keep the Windows cache short (`D:\molmo_assets` on this host) and use
  `MOLMOSPACES_ASSETS` to override it. Extracted assets live under
  `scenes\ithor\` and `objects\thor\`, with indices under `_meta\`. On Windows
  filenames containing `:` are extracted with `_` instead. The
  `FloorPlan1` cache includes `FloorPlan1_physics.xml` and the seven referenced
  THOR packages. A cached `--scene FloorPlan1 --objects "Kitchen Objects"` run
  resolved the dependencies and transferred no extra object data. Standalone
  THOR models are converted from Unity Y-up to Z-up and placed on the floor
  using their collision bounds; kitchen XML is already Z-up. When both variants
  exist, the object lookup uses the `_mesh.xml` collision model (the plain
  `Fridge_1.xml` has a visual-only handle); specify `@Fridge_1_prim` to choose
  coarse collision geometry explicitly.

## Physics and Sim2Real

The drawer issue had two causes: the horizontal pre-grasp had not settled
before contact, and 5 cm pull steps broke the grip. Scratch IK now preserves the
selected joint branch for repeated copies of a target. The physics fixture waits
at a same-height pre-grasp, inserts in stages, and moves continuously after
closing. The drawer moves by contact and friction only: there are no attachment
constraints or object state writes after task setup.

The fixture in `research/molmospaces/scripted_open.py` intentionally reads ground
truth and must **not** be used as agent code. The agent gets calibrated RGB-D,
proprioception and task text, not the selected joint, collision geometry, or
success metric. Its Molmo state is `{}`. The setup uses geometry only to mount the
robot/camera and pre-open close tasks. The child logs `MOLMO_EVAL` separately.
No new sensor or perception provider is required. MuJoCo robot segmentation is
not implemented. Since 2026-12-20, MuJoCo supports torque control and the
joint-torque external-force estimate used by touch skills. Setup also chooses
an EE home that keeps the arm out of the head camera's view of the target.

## Validation

| FloorPlan1 scripted task | Final open fraction | Result |
| --- | ---: | --- |
| `open_drawer` | 0.503 | Pass (threshold ≥ 0.50) |
| `close_drawer` | 0.098 | Pass (threshold ≤ 0.10) |
| `open_cabinet` | 0.501 | Pass after reacquiring the handle |
| `close_cabinet` | 0.098 | Pass after reacquiring the handle |
| `open_fridge` | 0.141 | Fail: the fingers reach the handle but lose grip during the swing |
| `open_microwave` | 0.501 | Pass; raised mount clears the countertop below the oven |
| `open_dishwasher` | 0.501 | Pass |

The standalone `Fridge_1`, `Fridge_10`, `Microwave_1`, and `Microwave_10`
all passed placement checks. Placement alone does not establish contact
success on another asset or scene. Both standalone fridge variants finished
at 0.000 open: a mount that reaches the door panel may not reach the handle.
`Microwave_1` stalled in the initial standalone contact test; `Microwave_10`
finished at 0.232 open, below the 0.50 threshold. No second kitchen scene was
tested.

Eight adapter tests passed in `vlm_mujoco`, including off-axis depth,
successive cameras, scratch IK and the scaled YCB mesh. `grasp --direct`
loaded that mesh and captured head RGB-D. Over the real TCP IPC connection,
`utils.get_world_point_world_frame` reconstructed 326 off-axis head-camera
samples within 1 cm of the floor; a subset reprojected within 1 pixel.
The handshake and `GET_STATE` both kept `sim_state` empty.

Main import isolation, `--help`,
`--list-tasks`, and ten registry/launcher tests passed with current
`llm_providers` at `c87f746` in an ignored QA checkout. The host's older
`74724a7` provider checkout lacks `dispatch.py`; the CLI test skips there.
The legacy PyBullet `door --direct` demo and one recorded `close_gripper()`
replay through `main.py` passed. The Genesis child environment was not
available on this host; no Genesis demo result is claimed.

Regression in the unchanged baseline environment: **54 failed, 828 passed,
43 skipped, 17 errors** versus **54 failed, 820 passed, 35 skipped, 17
errors** before the change. The failed/error node IDs were unchanged. The
additional collision-variant lookup test also passed in the focused run
after the full suite had started.

## LLM rollout

The FloorPlan1 run for `open the drawer` got through simulator startup,
RGB-D perception, planning, and generated motion. Claude Opus 5.5 chose
an upper drawer; the evaluator tracks a lower drawer. The arm missed
its hover, then spent about nine minutes executing the 496-pose descent.
It closed the gripper and began the pull before the external 15-minute
watchdog stopped it. The last child evaluation was **0.000 open**; no
reviewer verdict or provider spend was available.

The local package is `outputs/2026-12-19/molmo_drawer_copilot_opus/`
(113 frames per camera, H.264 clips, attempt images, and logs).
[Hugging Face media and metadata](https://huggingface.co/datasets/RoboTrick/vlm_traj_rollouts/tree/main/rollouts/2026-12-19/molmo_drawer_copilot_opus)
were uploaded and verified. `summary.md`, the logs, and the perception and attempt images
were added on 2026-12-20.

Remaining work includes hinge-task contact QA across perturbed assets,
finished LLM validation, `pick_and_place`, native FR3, mobile
base/navigation, and remote simulation.

The [IK continuity follow-up](../plans/molmospaces.md) records the drawer
replay, current simulator regressions, and later refrigerator and
microwave rollouts. The results above describe the initial integration,
not the continuity patch.
