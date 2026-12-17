# VLM Robotics Trajectory Generators — Living Design Document

> **Living document.** Update this file in the SAME change whenever you add or edit a
> feature (new CLI arg, prompt, tool, planner/subtask behavior, perception/trajectory
> change). Keep the high-level flow readable; put deep code-level detail and historical
> notes inside the foldable `<details>` sections. Add every notable change to the
> [Changelog](#changelog).

---

## 1. What this is

An LLM/VLM-driven robot-arm agent. A user gives a natural-language command (e.g.
"open the door"). A **planner** LLM observes a head-camera image, decomposes the command
into ordered **subtasks**, and dispatches them. Each subtask is executed by a **low-level
code-gen agent** that writes Python (`detect_object`, `generate_linear_trajectory`,
`execute_trajectory`, gripper ops…), runs it against a simulator (PyBullet or MetaWorld),
then a **VLM reviewer** judges success from trajectory frames and drives retries.

```
user command
   │
   ▼
run_plan ──(--no-plan)──► execute_task (single subtask)
   │
   ▼  (planner enabled)
PLANNER LLM  ── observes head image + command (+ SCENE ANALYSIS from perception VLM)
   │  emits ```python: execute_subtasks([{prompt, max_attempts}, ...])
   ▼
execute_subtasks  ── runs ONLY the NEXT subtask, then returns
   │        the subtask ▼
   │   execute_task ── low-level code-gen agent (attempts loop)
   │        │  (reuses the planner's SCENE ANALYSIS; no per-subtask perception re-run)
   │        │  detect_object → 2D seg → 3D perception
   │        │  generate_linear_trajectory → execute_trajectory → gripper
   │        │  task_completed() → VLM review → pass/fail
   │        ▼  TaskResult(success, attempts, reviewer_reason, improvement_steps, …)
   ▼   printed subtask summary flows back to PLANNER
run_scene_perception ── perception VLM RE-RUNS on the updated scene after every subtask
   ▼   UPDATED SCENE ANALYSIS prepended to next planner turn
PLANNER reevaluates (insert prep/recovery subtask, e.g. move arm clear), dispatches
   next subtask, then plan_completed() or plan_failed()
```

Design split: **`API`** holds long-lived handles (sim connection, models, camera
calibration, continuous `trajectory_step`); **`TaskState`** (`api.task`) holds everything
fresh-per-subtask (conversation, attempts, review outcome). See
[§8 State model](#8-state-model-api-vs-taskstate).

---

## 2. Command line usage

Entry point: `python main.py [options]`. Interactive loop prompts `Enter a command:` and
calls `run_plan(ctx, command)` per line until an empty line / Ctrl+C. Prompt supports
bash-like command history: arrow-up/down recalls previous commands (see `helpers/command_utils.py`).
History merges a repo-committed seed file `prompts/user_prompts/vlm_traj_user_commands.txt` with a
per-user file `~/vlm_traj_user_commands.txt` (duplicates removed); newly entered commands
are appended to the home file only. Uses stdlib `readline` on Unix; on Windows uses
`pyreadline3`'s line editor directly (built-in `input()` bypasses it there).

### Common
```bash
# Default agentic run (planner on, PyBullet, moondream seg, VLM review)
python main.py

# List every selectable PyBullet sim-env task id, then run one
python main.py --list-tasks
python main.py --task franka_kitchen:microwave

# Bypass planner: run the raw command as ONE subtask
python main.py --no-plan

# Pick model + limits
python main.py -lm azure-gpt-5 --max-tokens 60000 --reasoning-effort high
python main.py -lm or-google/gemini-2.5-flash --no-lm-images

# MetaWorld backend on a specific task
python main.py -s metaworld --task sawyer_door_v3 --transport ws

# PyBullet Franka Kitchen (forces -r franka); see §11
python main.py --task franka_kitchen:kettle --no-plan
```

### Argument reference
| Arg | Default | Purpose |
|-----|---------|---------|
| `-lm, --language_model` | `copilot-claude-opus-5.5` (`--task usb`: `copilot-claude-sonnet-5.5` + `--reasoning-effort medium`, see `main.py` `TASK_DEFAULT_LM`) | Main LLM (planner + subtask code). e.g. `azure-gpt-5`, `copilot-gpt-6-astra`, `or-google/gemini-2.5-flash`, `copilot-claude-opus-5.5`, `copilot-gpt-6-sol` (Copilot models go through the local `copilot` CLI). |
| `--lm-images / --no-lm-images` | `True` | Attach images to LLM prompts. |
| `--max-tokens` | `60000` | Max completion tokens. |
| `--reasoning-effort` | `None` | `xhigh…none` for reasoning models (LLM and reviewer). |
| `--perception-reasoning-effort` | `low` | Effort of the perception VLM calls (scene analysis, wrist pointing); `inherit` = `--reasoning-effort`. |
| `--llm-cache / --no-llm-cache` | `True` | Disk cache of LLM responses (`config.llm_cache_dir`). |
| `-r, --robot` | `sawyer` | `sawyer` \| `franka`. |
| `-m, --mode` | `default` | `default` \| `debug`. |
| `-s, --sim` | `pybullet` | `pybullet` \| `metaworld`. |
| `--transport` | `auto` | `auto`(pipe for pybullet, ws for metaworld) \| `pipe` \| `ws`. |
| `--task` | `sawyer_door_v3` | Env/task name. **MetaWorld**: the MetaWorld env id. **PyBullet**: a sim-env task id — `grasp`, `door` (aliases `sawyer_door_v3`, `franka_door`), or `franka_kitchen:<microwave\|kettle\|kettle_mug\|slide_cabinet\|hinge_cabinet\|light_switch\|top_burner\|bottom_burner>` (see §11). The help text is generated from the registry, so it never drifts. Unknown ids raise with the valid list. |
| `--list-tasks` | off | Print every selectable PyBullet sim-env task id (grouped by suite) and exit. |
| `--seg-provider` | `moondream` | 2D segmentation: `langsam` \| `sam3` \| `moondream`. |
| `--depth-format` | `norm_1m` | Depth reconstruction: `norm_1m` \| `norm_zfar` \| `raw`. |
| `--timeout` | `15.0` | Timeout secs; `<=0` disables. |
| `--delete-images` / `--no-delete-images` | on | Wipe image folders before recreating. |
| `--images-root DIR` | `./images` (or `$IMAGES_ROOT`) | Root folder for all image/video/trajectory output (`config.images_folder` and every path derived from it). Parsed from `sys.argv` *before* `config`/other modules import, via `_apply_early_images_root()` at the top of `main.py`, so it must reach every module regardless of import order. Set this per run to allow 2+ concurrent experiments on the same checkout without overwriting each other's outputs, e.g. `--images-root ./images_run1` / `./images_run2`. |
| `--review-provider` | `vlm:copilot-gpt-6.1-terra` | Success check: `vlm` (main model), `vlm:<model>` (e.g. `vlm:gemini-3.8-flash`, which gets video), or `xmem`. Terra is cheaper than gemini and gets key frames (images only). |
| `--planner-perception-vlm` | `copilot-gpt-6.1-terra` | VLM run on the head image before every planner call; its scene analysis is injected into the planner prompt. `gemini-3.8-flash` also works. |
| `--wrist-pointing-model` | `None` = `--planner-perception-vlm` (`--task usb`: `or-google/gemini-3.8-flash`, `main.py` `TASK_DEFAULT_WRIST_POINTING`) | Model for `locate_with_wrist_camera` pointing only. `gpu-molmo[:<url>]` = MolmoPoint on gpu_server (`gpu_server/README.md`). Benchmark: `research/touch/pointing_bench.py`. |
| `--affordance-points` / `--no-affordance-points` | on | Ask the perception VLM for ranked 2D grasp-affordance points on the target object, convert them to 3D world coords and inject them into the scene analysis. Disable to drop the pointing block from the perception prompt entirely. |
| `--attempts` | `2` | Global default per-task attempts (1 first + retries with review between). |
| `--no-plan` | off | Skip planner; run command as a single `execute_task`. |
| `--reset-eef` | off | Re-home the **arm only** (`RESET_EEF`) at the start of every subtask, before capturing the EE start pose. Does **not** reset object/world state and does **not** reset `trajectory_step` (prior subtask frames preserved). Default off = real-world behavior: the arm starts wherever the previous subtask left it. |
| `--prepend-prompt PATH` | None | Text prepended to the first `MAIN_PROMPT` only. |
| `-c, --command` | None | Run a command non-interactively and exit; repeatable (`-c "open the fridge" -c "close it"`). Skips the interactive prompt, which is what makes scripted/repeatable runs possible (see *Testing the pose formats*, §7). |

<details><summary>Rollout tracking args (§13)</summary>

| Arg | Default | Purpose |
|-----|---------|---------|
| `--tracking / --no-tracking` | off | Enable per-frame 3D tracking of the gripper + affordance objects during trajectory execution. Off by default: the capture path is untouched when inactive, so goldens cannot drift. |
| `--tracker-provider` | `template` | 2D point tracker: `template` (base-cv2 NCC, no extra deps; the default after the real-time comparison in `docs/plans/3d_tracking.md` §12) \| `klt` (base-cv2 pyramidal Lucas-Kanade with a forward-backward check) \| `csrt` (needs `opencv-contrib-python`) \| `cotracker` (CoTracker3 online; needs `torch` and a CUDA GPU to be real-time, downloads the model once into `TORCH_HOME`, defaults to `~/.cache/torch`) \| `remote` (stub). |
| `--tracker3d` | `depth_fusion` | 3D lift: `depth_fusion` (weighted per-camera average) \| `pose_tracker` (per-point lift + epipolar/depth-jump gates + Kabsch 6-DoF pose + Kalman filter; see `docs/plans/3d_tracking.md` §9) \| `triangulate` \| `weighted_triangulate` \| `rigid_refine`. |
| `--track-cameras` | `head wrist` | Cameras to track in. Two cameras is the default and is enough for the grasp tasks; add the optional robot-base-mounted third camera with `--track-cameras head wrist shoulder`. It joins through the pose once 25 % of its projected points are depth-verified (`config.track_pose_join_min_frac`). |
| `--track-camera-fps` | `30` | Simulated camera rate in **sim time**. The tracker samples the world on this clock on every physics step, whether or not the robot moves, and pays its compute as sim-time latency: a result is only visible to monitors (and can only abort) at `frame_time + latency` (`tracking/realtime.py`). Rendering costs ~43 ms per 256×256 camera frame in PyBullet, so 30 fps × 2 cameras ≈ 2.6 s wall per sim second. `0` = legacy cadence (motion-gated ≤5 fps keyframes). |
| `--track-latency` | `measured` | Sim-time latency per tracked frame: `measured` (this machine's tracking wall time, rendering excluded), `zero` (lock-step: the world waits), or a profile in `config.track_latency_profiles` (e.g. `a1000_fp16`: CPU work measured, each CoTracker window flush charged at the A1000's 0.223 s). |
| `--track-interval` | `1` | Legacy cadence only (`--track-camera-fps 0`): track every Nth keyframe (`Robot.step_env_and_record`). |
| `--track-save-depth` | off | Also dump the metric depth array behind every decision (`<log-dir>/depth/<cam>_<frame>.npy`). |
| `--track-log-dir` | `./outputs/tracking` | Where `track.jsonl` + `summary.json` are written. |

</details>

<details><summary>Diagnostics / visualization / override args</summary>

| Arg | Purpose |
|-----|---------|
| `--ovr-bbox "x1,y1,x2,y2"` | Force a segmentation bbox (pixels). |
| `--ovr-obj REGEX` | Apply `--ovr-bbox` only to predictions whose label matches regex (else all). |
| `--viz-point / --vis-point JSON` | Add permanent 3D world marker(s): `"[x,y,z]"` or `"[[..],[..]]"`. |
| `--vis-traj` | Draw trajectory preview points (sphere markers) in sim. |
| `--vis-grasp` | Draw grasp poses (gripper marker: RGB axes + fingers) in sim, and ask the sub-task agent to visualize its contact grasp pose (§ Grasp-pose visualization). |
| `--vis-box REGEX` | Draw 3D bbox (cylinders) for objects whose label matches regex. |
| `--save-grasp-inputs` | Save `masks[0]` `.npy` + projection/view matrices per `detect_object`. |

</details>

<details><summary>Replay & learning (LLM-less / offline) args</summary>

| Arg | Purpose |
|-----|---------|
| `--replay-log PATH` | Parse a conversation log, extract ```python blocks, execute them (no LLM). `execute_blocks_from_log`. |
| `--replay-vlm-review` | During replay, also run VLM-review blocks between attempts (default: skip). |
| `--learn-from-trajs PATH` | LLM generates an improved in-context example from past trajectories, then exits (`learn_from_past_trajs`). |

Replay/learn paths run **before** the interactive loop and return early. In replay mode
`task_completed()` ignores `max_attempts` so all blocks execute; review is skipped unless
`--replay-vlm-review`.

</details>

<details><summary>Skills args (§12)</summary>

| Arg | Purpose |
|-----|---------|
| `--skills` / `--no-skills` | Enable lazily-loaded `SKILL.md` know-how (default: on). |
| `--skills-dir PATH` | Root of the skill tree (default `./prompts/skills`). |
| `--list-skills` | Print every discovered skill (name, scope, description) per scope and exit. |

</details>

---

## 3. Modules map

| File | Responsibility |
|------|----------------|
| `main.py` | Arg parsing, logging, wiring: `init_agent → (replay/learn) → run_plan loop → teardown_agent`. |
| `agent_runner.py` | Core orchestration: `init_agent`/`teardown_agent`, `execute_task` (subtask agent), `run_plan` + planner loop, prompt builders, `TaskResult`, sim/handshake/context helpers. (Scene perception lives in `helpers/perception_scene_analysis.py`.) |
| `planner_api.py` | `PlannerAPI` — planner-level tools (`execute_subtasks`, `plan_completed`, `plan_failed`, `detect_object`) injected into the planner's exec env. |
| `prompts/planner_prompt.py` | Merged `PLANNER_PROMPT` + static `RECOVERY_FROM_FAILURE`. |
| `prompts/scene_perception_prompt.py` | `SCENE_PERCEPTION_PROMPT` run by the perception VLM before each planner call. |
| `prompts/main_prompt.py` | Subtask `MAIN_PROMPT` (now with a `SCENE ANALYSIS` section) + shared vars (`COLLISION_AVOIDANCE`, `INITIAL_PLANNING_1/2`, detect-object tool variants), `IN_CONTEXT_EXAMPLE`. |
| `skill_registry.py` | Lazily-loaded agent skills (§12): discovery + scope filtering of `SKILL.md` files, index rendering, sandboxed reads, `SkillSession` (`load_skill`/`read_file` tools). |
| `prompts/skills_prompt.py` | `SKILLS_SECTION` / `SKILL_TOOLS_SECTION` — the skill catalog + tool docs injected into both prompts. |
| `prompts/skills/` | The `SKILL.md` content tree (`open-door-cabinet-drawer`, `clear-occluders-before-manipulation`) + authoring guide. |
| `api.py` | `API`: `detect_object`, `get_grasp_poses`, trajectory gen/exec, gripper, `task_completed`/`task_failed`, `run_vlm_review`. |
| `task_state.py` | `TaskState`: per-subtask mutable state contract. |
| `env.py` | Simulator process: `Environment`, message loop (`CAPTURE_IMAGES`, `EXECUTE_TRAJECTORY`, grippers, `GET_STATE`…), camera capture, marker drawing, `run_sim_demo`. Scene-specific logic lives in `sim_envs/`. |
| `sim_envs/` | PyBullet sim-env profiles (§11): `registry.py` (`get_simenv`/`list_task_ids`), `pybullet/base.py` (`SimEnvBase` interface), `pybullet/{grasp,door}.py`, `pybullet/franka_kitchen/{simenv,tasks}.py`, `pybullet/pb_utils.py` (camera-pose maths). |
| `helpers/main_utils.py` | `get_exec_locals` (subtask tool injection), `execute_blocks_from_log`, `learn_from_past_trajs`. |
| `helpers/perception_scene_analysis.py` | `run_scene_perception` (fresh head capture + perception VLM call + prompt assembly) and affordance pointing: `_capture_fresh_head_image`, `_parse_affordance_points_block`, `_process_affordance_points` (2D→3D + text splice). |
| `helpers/video_utils.py` | Per-attempt review clip encoding + incremental `ffmpeg -c copy` growth of the per-camera full session video. |
| `llm_providers/dispatch.py` (llm_providers repo) | Shared model-prefix provider routing; `models.call_llm_provider` re-exports its client-first compatibility entry point, including Copilot conversation keys and OpenAI-compatible streaming fallback. |
| `llm_providers/message_media.py` (llm_providers repo) | Provider-agnostic multimodal message building: `encode_media`, `append_images`, `append_videos`, `append_to_messages` (canonical `image_url` / `video_url` parts each provider converts). |
| `segmentation_adapter.py` | Provider-agnostic 2D segmentation dispatch. |
| `utils.py` | Point-cloud → bounding cube, 3D↔2D projection, intrinsics/extrinsics. |
| `tracking/` | Rollout tracking (§13): `session.py` (orchestrator), `geometry.py` (project/deproject, occlusion test, fusion), `health.py` (per-camera health + re-seed policy), `monitor.py` (monitor contract), `monitors.py` (built-in invariants), `report.py` (JSONL + summary), `types.py`. |
| `providers/trackers/` | Pluggable 2D point trackers: `base.py` (`PointTracker` ABC), `template_tracker.py` (default), `klt_tracker.py` (Lucas-Kanade + forward-backward check), `csrt_tracker.py`, `cotracker_tracker.py` (CoTracker3 online, sliding-window, reports `meta["stale_frames"]`), `remote_tracker.py` (stub), `factory.py`. |

---

## 4. Planner

The planner is a **single continuous agentic conversation** (Arch 1). It does **not**
generate motion code — only decomposition + dispatch.

- **Scene perception (pre-step)**: before **every** planner LLM call, `run_scene_perception`
  **re-captures the head camera** and  runs the `--planner-perception-vlm` model on 
  head image with `SCENE_PERCEPTION_PROMPT` (`[INSERT USER COMMAND TASK]` ← command). Its
  free-text answer (objects, target-affordance visibility/occluders, collision risks) is
  injected into the planner prompt's `[INSERT SCENE ANALYSIS]` section on the first call,
  and prepended as "UPDATED SCENE ANALYSIS" on subsequent iterations (subtasks may have
  changed the scene). The same per-turn analysis is also **forwarded to the subtask agent**
  (`execute_subtasks` → `execute_task(scene_analysis=...)`), filling `MAIN_PROMPT`'s
  `[INSERT SCENE ANALYSIS]` section — perception is run once per planner turn, not re-run
  per subtask. `DECOMPOSITION RULES` reference this section instead of raw pixels.
  Best-effort: perception failure yields a fallback string and the planner continues.
- **Target-object affordance pointing**: `SCENE_PERCEPTION_PROMPT` also asks the perception
  VLM for a ranked (best-first) JSON block of **4 grasp-affordance points** on the target
  object, delimited by an `AFFORDANCE_POINTS:` marker + fenced ```json. `run_scene_perception`
  parses this block out, converts the 2D points to **3D world coordinates**
  (`API.convert_2d_point_to_3d_world`), and **replaces the raw 2D points with the 3D coords**
  in the scene-analysis text (so the planner never reasons over confusing 2D pixels). The
  coordinate format is VLM-dependent: if `--planner-perception-vlm` contains `gemini`, points
  are `[y, x]` normalized 0-1000 and denormalized via
  `features_markers.bbox_providers.gemini_bbox_provider.denormalize_yx_point_to_xy_pixels`;
  otherwise they are `[x, y]` pixels used directly. The 2D→3D mapping is stored on
  `ctx.affordance_points` for debugging, and a green→yellow (best→worst) overlay of the 2D
  points is saved to `images/affordance_points_{object}.png`.

<details><summary>Affordance-pointing code-level detail</summary>

- Prompt: `prompts/scene_perception_prompt.py` splits the pointing block into
  `AFFORDANCE_POINTING_SECTION`, appended into `SCENE_PERCEPTION_PROMPT`'s
  `[INSERT AFFORDANCE POINTING SECTION]` slot only when `--affordance-points` is on
  (with `--no-affordance-points` the section is empty, so the VLM never generates points
  and no 2D→3D conversion runs). The section carries a `COORDINATES_FORMAT_PLACEHOLDER`
  token that `run_scene_perception` replaces with `config.affordance_coords_format_gemini`
  ("The points are in [y, x] format normalized to 0-1000") or
  `config.affordance_coords_format_pixels` ("The points are in [x, y] pixel coordinates").
- `helpers.perception_scene_analysis._parse_affordance_points_block(text)` splits the response at `AFFORDANCE_POINTS:`
  and extracts the JSON array (fenced or first `[...]`).
- `helpers.perception_scene_analysis._process_affordance_points(ctx, command, analysis, points)` builds the
  `[[x,y],...]` list (denormalizing when gemini), calls
  `ctx.api.convert_2d_point_to_3d_world(points_xy, object_name)`, appends an
  "AFFORDANCE POINTS (…3D world coords, best-first)" section, and records
  `ctx.affordance_points`.
- `api.API.convert_2d_point_to_3d_world(points_xy, object_name, mask=None)`: reuses
  `_capture_head_image_and_depth()` (extracted shared helper also used by `detect_object`),
  samples the depth of each point over a small **patch** via `utils.sample_surface_depth`
  (bounds/NaN-guarded, see below), calls
  `utils.get_world_point_world_frame(head_pos, head_orient_q, "head", head_image_size,
  [x, y, z], cam_info)`, prints `Affordance-pointing of {object_name}: <xyz>`, and saves the
  overlay via `_overlay_affordance_points` (cv2 circles colored green→yellow by rank).
- `prompts/task_failure_prompt.py` now advises retrying the different candidate positions of
  the same object (ranked affordance points + the segmentation-bbox position) instead of
  repeating a failed grasp position.

</details>

<details><summary>Why affordance depth is sampled over a patch, not one pixel</summary>

The things worth grasping are *thin*. From the head camera 1.2 m away at 5.5 mm/px, the
adroit door's lever bar is about **7 px** thick. Reading `depth_array[yi, xi]` meant a 1-2 px
pointing error — well inside what any pointing VLM produces — silently returned the depth of
the **door face behind the bar** (+0.1 m) or of the **room behind the door** (+1 m). The 3D
point then landed nowhere near anything graspable and nothing downstream could tell.

`utils.sample_surface_depth(depth_array, x, y, radius, mask, percentile)` samples a square
window and keeps a **low percentile** of the finite depths in it:

- Depth increases monotonically with distance in **both** encodings this repo handles —
  PyBullet's nonlinear OpenGL buffer and Genesis's linear metres — so "low percentile" means
  "near surface" without having to linearise first.
- Not `min()`: one bad pixel (depth noise, an anti-aliased silhouette edge straddling
  foreground and background) would capture every point. The default 10th percentile
  (`config.affordance_depth_percentile`) tolerates ~2 such pixels in a 5×5 window while still
  selecting the foreground when only ~1/8 of the window covers it.
- The percentile is **snapped to the nearest value actually present**, so the result is always
  a measured depth and never an interpolation *between* the feature and its backdrop — such a
  depth would describe a surface that does not exist.
- Radius 2 → a 5×5 window (`config.affordance_depth_patch_radius`): wide enough to contain
  feature pixels after a 2 px miss, narrow enough (27 mm) not to reach past a graspable
  feature. A miss larger than the window is *not* rescued — no silent guessing.
- Returns `(z, info)`; `info["center"]` is the old single-pixel value, so the log line
  `patch depth X replaces center-pixel Y (n/N px sampled)` shows exactly when it mattered.

`utils.depth_matches_object(z, depth_array, mask)` is the optional second guard: given a
segmentation mask it checks the sampled depth against the 1st–99th percentile of the depths
*under that mask*, with a tolerance scaled to the object's own thickness. An object spans a
range of depths, so comparing against a single value would be meaningless, and working in
percentiles keeps it unit-free across both encodings. It **accepts when it cannot run** (no
mask, empty mask, mismatched shape) — it is a guard against a bad point, not a second source
of truth. Scene perception has no mask yet at pointing time (nothing has called
`detect_object`), so today it is inert plumbing that activates for any caller that passes
`mask=`.

Measured on the live door scene (`tests/test_affordance_depth_sampling.py`): 3 px below the
bar, single-pixel sampling is **0.22 m** off the lever axis while the patch stays within
**0.05 m**. Where the single pixel already hit the bar, the patch costs at most the bar's own
radius — it reports the *near* surface, so on a curved feature it can legitimately land up to
one radius closer than the exact pixel. A live rollout put the best affordance point at
`[-0.284, 0.018, 0.700]` against a true lever midpoint of `[-0.277, 0.009, 0.672]` — 1.1 cm in
XY, the rest being the bar's top surface vs its axis.

Tests: 19 pure-numpy cases plus the same four in-sim assertions run against **both** PyBullet
(`opengl`) and Genesis (`linear_metric`), which is what proves the sampler is
encoding-agnostic. The in-sim tests project the lever's URDF-derived world midpoint into the
head camera and skip loudly if the door is ever moved, rather than quietly testing the wrong
pixels.
</details>
- `run_plan(ctx, command, max_iterations=8)`:
  - `--no-plan` → `execute_task(ctx, command, max_attempts=args.attempts)` and return.
  - else: build `PLANNER_PROMPT` (with the initial `run_scene_perception` SCENE
    ANALYSIS), seed the LLM with the head image, then loop: execute the ```python
    blocks in the latest message → **re-run `run_scene_perception` on the updated
    scene** → prepend the UPDATED SCENE ANALYSIS + captured stdout/errors as the
    follow-up user prompt → call LLM again — until `plan_completed_flag` /
    `plan_failed_flag` or `max_iterations` (default 16).
  - Returns the `PlannerAPI` instance (`.plan_completed_flag`, `.plan_failed_flag`,
    `.subtask_results`).
- **Tools** (`planner_api.get_planner_exec_locals`): `execute_subtasks`, `plan_completed`,
  `plan_failed`, `detect_object`, plus `planner`, `math`, `np`, `logger`.
- **`execute_subtasks(subtasks)`**: runs **only the NEXT (first) subtask** in the list,
  then **stops and returns** so perception + the planner re-run on the updated world
  state. Returns:
  ```python
  {"executed": prompt | None,
   "success": bool,
   "result": <TaskResult.as_summary_dict()> | None,
   "remaining": [subtask, ...]}
  ```
  The concise printed form flows back as the planner's next user turn. A single dict is
  accepted and wrapped as a one-element list.
- **Per-subtask perceive→replan**: after every subtask the perception VLM re-runs and the
  planner is re-invoked with an UPDATED SCENE ANALYSIS. This lets it react to state
  changes between subtasks — e.g. after clearing an occluder, insert a "move the arm
  clear of the target" subtask before the next manipulation (fixes: arm self-occluding
  the door handle right after removing the gray cylinder). Cost: one perception + planner
  LLM call per subtask (intentional trade-off for correctness).
- **Subtask prompt contract**: each `prompt` must be self-contained and END with explicit
  REVIEW/VERIFICATION instructions (what the VLM reviewer must observe to accept success).

<details><summary>Prompt placeholders & recovery details</summary>

`_build_planner_prompt` fills: `[INSERT INITIAL PLANNING 1/2]`, `[INSERT COLLISION
AVOIDANCE]`, `[INSERT RECOVERY_FROM_FAILURE]`, `[INSERT SCENE ANALYSIS]`, `[INSERT 3D
COORDINATES PROMPT SECTION]` (from `ctx.coords_section`), `[INSERT EE POSITION]`,
`[INSERT TASK]`.

`RECOVERY_FROM_FAILURE` is **static guidance** (not a per-failure dump): after every
subtask (success or failure) it tells the planner to read the UPDATED SCENE ANALYSIS +
the last subtask's printed `result`, on failure read `result.reviewer_reason`/
`improvement_steps` and retry/insert-a-blocker-removal, on success watch for NEW
occlusions/blockers (incl. the arm itself) and insert a prep subtask, then dispatch the
next subtask or `plan_completed()`/`plan_failed()`.

`_run_planner_code_blocks` splits on ```` ```python ````, `exec`s each block in the
planner-run namespace (`_refresh_exec_env`: module globals + `planner_locals` re-applied
each turn, reusing the `carried` dict `run_plan` owns — so planner variables persist across
planner turns), captures stdout via `redirect_stdout`.
On exception → `ERROR_CORRECTION_PROMPT`; on stdout → `PRINT_OUTPUT_PROMPT`; on no tool
call → a nudge to emit a proper block.

</details>

<details><summary>Planner in-context example (per-subtask replanning)</summary>

Command "Open the door" with a gray cylinder occluding the handle → step 1: clear the
cylinder (only this runs); step 2: UPDATED SCENE ANALYSIS shows the arm now occludes the
handle → insert "move the arm clear" subtask; step 3: open the door; final: `plan_completed()`.
Each `execute_subtasks([...])` call runs exactly one subtask. Full text lives in
`prompts/planner_prompt.py`.

</details>

---

## 5. Subtask (low-level code-gen agent)

`execute_task(ctx, prompt, max_attempts=None, in_context_example=True, scene_analysis="") -> TaskResult`.
The subtask agent writes and runs Python; each attempt ends in a VLM review that decides
retry vs. done.

- Fresh `api.task = TaskState(command=prompt, max_attempts, start_trajectory_step=api.trajectory_step)`.
- **Optional arm re-home** (`--reset-eef`): before capturing the EE start pose, call
  `api.reset_eef()` → sends `RESET_EEF`, which re-homes the **arm only** to
  `ee_start_position` (gripper open) and does **not** touch object/world state or
  `trajectory_step`. Default off; when on it makes a later subtask start from the same
  canonical arm pose as subtask #1 (addresses "open-door as subtask #2 starts far from the
  door" — the carried-over EE pose otherwise seeds a bad first-attempt trajectory).
- **Carried-over robot state**: the start pose and gripper state come from `GET_ROBOT_STATE`
  (`{"eef_pos", "gripper_open", "gripper_width", "gripper_holding", "eef_pos_at_close", "max_tilt_since_close", "base_pos"}`) and fill `MAIN_PROMPT`'s
  `[INSERT EE POSITION]` / `[INSERT GRIPPER STATE]` via `gripper_state_text()`.
  `gripper_width` is the measured finger opening (sum of the finger joints - the same signal a
  real Franka reports); `gripper_holding` = commanded closed AND the fingers stalled wider than
  `config.gripper_holding_min_width_franka` (5 mm), i.e. something is between them. Closed +
  holding renders `GRIPPER_STATE_HOLDING` ("keep holding it, do NOT call open_gripper(), even
  if a review said that grasp failed"); closed on nothing renders `GRIPPER_STATE_CLOSED_EMPTY`;
  open/unknown renders the original "open" wording, so the prompt (and LLM-cache keys) are
  unchanged. Previously "gripper open" was hard-coded, so after a "pick up the kettle" subtask
  the next subtask re-grasped: it descended with the held kettle onto the stove. Later, a
  reviewer false negative ("empty gripper") made the retry's improvement steps call
  `open_gripper()` and drop a correctly held kettle - the measured HOLDING text (and the same
  evidence given to the reviewer, see `_gripper_review_evidence` in §VLM review) fixes that.
  `CLOSE_GRIPPER` also records `robot.eef_pos_at_close` (cleared by open/reset); the reviewer
  evidence adds how far the hand carried the held object since the grasp ("carried UP by ~15 cm
  ...", or "has NOT moved since the fingers closed"), because a 256 px clip review still claimed
  "kettle not lifted" with the HOLDING text alone. The env also keeps `max_tilt_since_close`
  (`{"deg", "dip_dir"}`: the largest measured hand tilt while holding, sampled after every
  executed trajectory, so a pour that tilts back upright still counts); the reviewer is told
  "tilted up to ~47 deg ..., lowering its world +y side". Run 5 needed it: a physically correct
  pour (spout tip over the microwave) was rejected as "spout points toward the sink", and the
  retry spun the held kettle 180 deg and dropped it. The planner gets the same measurement:
  `TaskResult.robot_state_after` (`robot_state_sentence()`, from the `subtask end` world state)
  is in `execute_subtasks`' result, and `RECOVERY_FROM_FAILURE` says it beats the reviewer's
  verdict - otherwise a false-negative "pick up" made the planner re-dispatch a grasp, and that
  subtask opened the gripper and dropped the held kettle.
  `[world-state] subtask start|end` log lines record eef/gripper width/holding and every
  sim-state `*_pos` object (e.g. `kettle_pos`) at each boundary.
- **Scene analysis (reused, not re-run)**: the planner passes its already-computed
  `scene_analysis` (from `run_scene_perception`) down through `execute_subtasks`; it fills
  `MAIN_PROMPT`'s `[INSERT SCENE ANALYSIS]` section and is reused across this task's
  attempts. `execute_task` does **not** run the perception VLM itself (one perception call
  per planner turn, not per subtask/attempt). Under `--no-plan`, `run_plan` runs perception
  once and passes it in.
- **First attempt** prompt = `MAIN_PROMPT` filled with the `detect_object` tool + optional
  in-context example + SCENE ANALYSIS + head image (`config.rgb_image_head_path`), sent as
  `role="system"`. Optional `--prepend-prompt` text is prepended to the first command only.
- **Loop** until `task.completed_task` — `run_task_agent_loop`, split into focused funcs
  (all in `agent_runner.py`):

  | function | intent | states / cases handled |
  |---|---|---|
  | `execute_python_blocks(ctx, task, assistant_content) -> feedback` | the **only** place LLM-generated code runs; must never let the LLM believe an action ran when it did not | 1) no ```` ```python ```` block → `NO_TOOL_CALL_PROMPT`; 2) block raises → `ERROR_CORRECTION_PROMPT` (block number + traceback), remaining blocks **aborted**; 3) block prints → collected into `PRINT_OUTPUT_PROMPT`, execution **continues**; output over `PRINT_OUTPUT_MAX_CHARS` (6000) is cut to head + tail with a marker (it used to be dropped silently at ≥ 2000 chars: usb u3 lost its 4-view port aggregation and aimed 1.4 cm low); 4) `task_completed()` / `task_failed()` fires mid-response → remaining blocks skipped on purpose, no notice; 4b) a block calls `sys.exit` / `raise SystemExit` → its printed output is kept, the LLM is told it only stopped that block (use `task_completed()` / `task_failed()`), remaining blocks skipped (door r2 2026-11-08: it killed the whole run; the planner exec catches it too); 5) blocks skipped by case 2 → `BLOCKS_NOT_EXECUTED_PROMPT` naming exactly which blocks never ran |
  | `handle_task_failure(ctx, task, prompt, scene_analysis, attempt_summaries, feedback) -> messages` | close a FAILED attempt and open the next one (state: `task.failed_task` set by reviewer / `task_failed()` / no-motion guard) | summarize attempt (`TASK_SUMMARY_PROMPT`, images stripped) → append to `attempt_summaries`; re-baseline `start_attempt_trajectory_step`; fresh conversation (`messages=[]`) with retry `MAIN_PROMPT` (no `detect_object`, no in-context example, latest EE pose) + combined `TASK_FAILURE_PROMPT`; clear `failed_task` |
  | `continue_task_turn(ctx, task, feedback) -> messages` | continue the CURRENT attempt (not completed, not failed): feed execution results back and get the next response | attaches latest head/wrist frames + `EEF_POS_SNIPPET` per `config.ENABLE_EEF_POS_IMAGE` / `--lm-images`; never sends an empty user turn (providers such as Bedrock reject an assistant-final conversation) → falls back to `CONTINUE_TASK_PROMPT` |
  | `run_task_agent_loop(ctx, task, prompt, scene_analysis, attempt_summaries) -> messages` | drive one (sub)task to termination: execute → feedback → next LLM turn | invariant: conversation always ends on an assistant response with pending blocks. Per iteration exactly one of: `completed_task` → exit; `failed_task` → `handle_task_failure`; else → `continue_task_turn`. Assumes the first assistant response was produced by `execute_task` |

  - All blocks of one response share a single namespace — and that namespace is the **same
    dict for every turn of the current attempt** (`task.exec_env`), so a pose computed in one
    response is still usable in the next. See *Exec namespace lifetime* below.
  - **A `print()` must not abort the response.** Earlier versions reused one `error` flag for
    "exception" and "has print output", so a first block that printed silently dropped every
    later block (typically all `execute_trajectory` calls) while the LLM was told only
    "Print statement output: …" and then claimed the task was done.
  - `task_completed()` triggers review (see §7); on review failure `failed_task=True`.
- **Retry path** (`failed_task`): generate a `TASK_SUMMARY_PROMPT` summary (appended to
  `attempt_summaries`), reset `start_attempt_trajectory_step`, rebuild the prompt with the
  **no-detect-object** variant + latest EE pose + the same reused SCENE ANALYSIS +
  combined `TASK_FAILURE_PROMPT` summary, reset `messages`, continue. (The retry turn is
  text-only — no head image — so the reused scene analysis is its main visual context.)
- Returns `TaskResult(success=review_succeeded, attempts, summaries, messages,
  reviewer_reason, improvement_steps, accepted_without_review)`.

### Available subtask tools (`get_exec_locals`)
`detect_object`, `track_objects`, `get_grasp_poses`, `visualize_grasp_pose`,
`execute_trajectory`, `open_gripper`, `close_gripper`, `task_completed`,
`generate_linear_trajectory`, plus the built-in tracking invariants
(`attached_to_gripper`, `object_not_lost`, `stays_within`, `moved_at_least`, `combine`;
§13) and `api`, `math`, `np`, `logger`.

### Exec namespace lifetime — persists across turns, never across rollouts

Names the LLM defines survive from one assistant response to the next, so it can compute a
pose once and reuse it. The namespace is wiped at every **attempt** boundary.

| scope | namespace | lives for | reset by |
|---|---|---|---|
| subtask agent | `task.exec_env` (+ `task.exec_env_attempt`) | one **attempt** | `execute_python_blocks` when `task.attempt_number` changes; a new subtask gets a fresh `TaskState` |
| planner | `planner_carried`, local to `run_plan()` | one **planner run** | a new `run_plan()` call |

- `_refresh_exec_env(env, injected_layers)` reuses the **same dict** each turn (seeding it
  with module globals when empty) and re-applies the injected layer — `ctx.exec_locals` /
  `planner_locals` plus `skills.exec_locals()` — **last**.
- Reusing one dict (rather than copying names into a fresh one) is what gives ordinary
  Python module semantics; a copy-forward design silently breaks all three:

  | | copy-forward | same dict (implemented) |
  |---|---|---|
  | function defined turn 1, its globals reassigned turn 2 | reads the **turn-1 snapshot** | reads the current value |
  | `del x` | x **reappears** next turn | gone for good |
  | `load_skill()` introduces a name the LLM already guessed | LLM's guess **shadows the real helper** | injected helper wins |

- Rebinding an injected name (`math = 5`, `api = ...`) therefore lasts **one response only**.
- Names bound before an exception survive, as in Python; the traceback still aborts the
  remaining blocks of that response.
- Prompt contract: `MAIN_PROMPT` rule 7 and the planner's "Additional planner rules" state
  this, so the LLM knows a retry starts from an empty namespace.
- Covered by `tests/test_exec_locals_persistence.py` (no sim / no LLM).

<details><summary>Why the retry drops detect_object + in-context example</summary>

On retry the arm usually occludes the target, so re-detecting gives worse coordinates than
reusing the first attempt's printed object coords. `_build_main_prompt` is called with
`NO_DETECT_OBJECT_TOOL` / `NO_DETECT_OBJECT_TOOL_INITIAL_PLANNING` and an empty in-context
example; the prompt instructs the model to infer positions from conversation history.
`ENABLE_EEF_POS_IMAGE` optionally appends the live EE pose snippet + trajectory frames.

</details>

<details><summary>MAIN_PROMPT placeholders</summary>

`_build_main_prompt` fills: `[INSERT DETECT_OBJECT_TOOL]`,
`[INSERT DETECT_OBJECT_TOOL_INITIAL_PLANNING]`, `[INSERT COLLISION AVOIDANCE]`,
`[INSERT INITIAL PLANNING 1]`, `[INSERT INITIAL PLANNING 2]`, `[INSERT EE POSITION]`,
`[INSERT TASK]`, `[INSERT 3D COORDINATES PROMPT SECTION]`, `[INSERT IN CONTEXT EXAMPLE]`,
`[INSERT TRACK_OBJECTS_TOOL]` (only with `--tracking`), `[INSERT VISUALIZE GRASP TOOL]`
(only with `--vis-grasp`; the placeholder **line** is removed otherwise, so a normal run's
prompt is byte-identical to the pre-feature text).
The shared planning vars live in `prompts/main_prompt.py` and are reused by the planner
prompt. `INITIAL_PLANNING_1` deliberately excludes the detect-object line (that line is
tool/attempt-specific and only belongs in the subtask prompt).

</details>

### Execution limits (no endless loops)

Every level of the loop has a hard cap. When a limit trips, the attempt ends and goes to review,
so the planner still decides what to do next.

| Level | Limit | Config |
|---|---|---|
| Planner | 4 iterations (`--max-planner-iter`) | CLI |
| Subtask | ≤ 4 attempts (the planner's `max_attempts` is capped) | `max_subtask_attempts` |
| Attempt | 25 LLM turns; 10 turns in a row without robot motion | `max_agent_turns_per_attempt`, `max_idle_agent_turns` |
| Attempt | wall clock = clamp(2 × p90 of past attempts of this task, 240–2700 s), default 1200 s | `attempt_budget_*` |
| Command | 5400 s for the whole planner run | `command_budget_s` |
| Code block (no LLM cost) | 300 robot actions; 40 actions that keep the hand inside a 1 cm box without rotating (churn) | `max_motion_calls_per_block`, `churn_*` |
| Move | 15 identical moves with no progress raise an error | `api._check_repeated_no_progress` |

<details><summary>Details</summary>

- `helpers/run_budget.py` (`RunBudget`) tracks the block, attempt and command clocks.
- The attempt budget is learned from `outputs/run_budget_history.json`. Only normally ended
  attempts are recorded, so killed outliers don't inflate it. Short tasks get short timeouts;
  long tasks (pour, USB) get long ones.
- `BudgetExceeded` derives from `BaseException`, so LLM code that catches `Exception` can't
  swallow it.
- Touch primitives (`insert_with_touch`, `move_until_contact`, `pull_with_touch`) count as one action with their own
  internal time limit, so the many small corrections they make don't count against the
  per-block action cap.
- The main prompt states the limits, so the LLM writes loops that exit on "no progress".

</details>

---

## 6. 2D segmentation + 3D perception — `detect_object` flow

`API.detect_object(segmentation_text)` — segment in 2D, transform to 3D world coords, add
bounding cubes to sim, and **print** each object's position/dimensions/orientation for the
LLM. Returns nothing (prints only).

High-level flow:
1. `CAPTURE_IMAGES` → env captures head + wrist RGB/depth; returns camera position +
   orientation (and, for MetaWorld WS, intrinsics `cam_info` = `{K_head, K_wrist}`).
2. Load head RGB + depth (prefer raw `.npy`; else 8-bit `/255`; `--depth-format` controls
   handling).
3. 2D segmentation via `get_segmentation_output` (`--seg-provider`), save an overlay image.
4. Masks (`config.segmentation_threshold`) → `utils.get_bounding_cube_from_point_cloud`
   → 3D world-frame bounding cubes + orientations.
5. `ADD_BOUNDING_CUBES` to sim; per object print `Position`, `Width/Length/Height`, and
   orientation (short vs long side); also project 3D pos back to 2D pixel for logging.
6. Record `task.segmentation_texts`, increment `task.segmentation_count`.

<details><summary>Code-level camera math (from detect_object docstring)</summary>

- `robot.get_camera_image("head")`: for the door head camera with spherical view,
  `_view_and_pos_from_spherical(target, distance, yaw, pitch)` →
  `p.computeViewMatrixFromYawPitchRoll(...)` and a camera position.
- `utils.get_bounding_cube_from_point_cloud(head_pos, head_orient_q, K_override=None)`:
  - contour pixel points of the segmented object;
  - `get_world_point_world_frame(...)` per pixel:
    - `K, Rt = get_intrinsics_extrinsics(image_height, cam_pos, cam_orient_q, K_override)`;
    - head camera pixel remap: `pixel_point = [-py, -px, pz]`;
    - `world_point_camera_frame = (inv(K) @ pixel_point) * depth`;
    - `world_point_world_frame = Rt @ [cam_frame; 1]`.
- `cube[4]` = object center; `Z` offset by `config.bounding_cube_depth_offset`.
- Payload parsing is robust to Pipe (PyBullet) vs WS (MetaWorld): handles list len 6/5/1.
- `--save-grasp-inputs` dumps `masks[0]` `.npy` + view/projection matrices.

</details>

### 6.1 How grasp coordinates are computed (image w/ a box → grasp pose)

Given a head image + a text label (e.g. `"box"`), the grasp point and orientation are
derived from the object's fitted 3D bounding cube. Chain:
`detect_object` → `utils.get_bounding_cube_from_point_cloud` → `get_world_point_world_frame`.

Steps:
1. **Segment** the box in 2D (LangSAM / SAM3), take the largest contour (`get_max_contour`).
2. **Deproject** every in-contour pixel `(col, row, depth)` to world XYZ
   (`get_world_point_world_frame`) → raw object point cloud.
3. **Clean the cloud**: DBSCAN (eps=2.5cm) clusters, keep the cluster *closest to the
   camera* (drops mask-bleed/background); then a top-surface Z filter drops table bleed.
4. **Fit footprint**: `minimum_rotated_rectangle` (shapely) over the XY points → rotated
   rectangle; if footprint <1.5cm (thin ridge) refit using all cluster points.
5. **Build cube**: 4 top corners @ `max_z`, 4 bottom @ `min_z`, and a centroid appended to
   each → 10-element `bounding_cube_world_coordinates`.
6. **Grasp point** = `cube[4]` (top-surface centroid), Z reduced by
   `config.bounding_cube_depth_offset` → printed as `Position` (`obj_position`).
7. **Grasp orientation** = `arctan2` of the rectangle edges (width & length axes); robot
   aligns the gripper to the **shorter** side. Dimensions (W/L/H) come from corner norms.

The printed `Position` + dimensions + orientation are what the code-gen LLM consumes to
generate the grasp trajectory. (Alternate source: `api.get_grasp_poses(object_name)` loads
precomputed GraspGen candidates from `outputs/graspgen/grasp_poses_{object}.npz`.)

<details><summary>Code-level detail — cube indices & deprojection paths</summary>

- **Cube layout** (`bounding_cubes.append(box_top + box_btm)`), indices:
  - `0..3` top corners (@ `max_z`), `4` = **top centroid** ← grasp point,
  - `5..8` bottom corners (@ `min_z`), `9` = bottom centroid.
  - Dims: `width=|cube[1]-cube[0]|`, `length=|cube[2]-cube[1]|`,
    `height=|cube[5]-cube[0]|`.
  - Orientation: `orient_width=arctan2(box[1]-box[0])`,
    `orient_length=arctan2(box[2]-box[1])`.
- **Two deprojection paths** in `get_world_point_world_frame`:
  - **New** (`cam_info['new_3d_proj']`): pixel+depth → NDC → `inv(Projection@View)` →
    perspective divide → world XYZ.
  - **Legacy PyBullet**: recenter pixel `[u-W/2, H/2-v, 1]`, head remap `[-py,-px,pz]`,
    `world_cam = inv(K)·pixel · depth`, `world = Rt @ [world_cam;1]`.
- **DBSCAN** `eps=0.025, min_samples=5`; target cluster = `min` mean-distance to camera.
- **Top-surface filter**: keep pts with `z > max_z - config.point_cloud_top_surface_filter`
  (falls back to all target points if <3 survive).
- **Footprint refit** when `min(width,length) < 0.015`.
- `project_3d_world_pos_to_2d_pixel` reprojects `obj_position` back to a pixel for logging.

</details>

---

## 7. Trajectory creation, execution, review & correction

### End-effector pose formats (`common_utils.py`)

Pose **length is the discriminator** — there is no mode flag anywhere in the pipeline:

| Length | Format | Orientation |
|---|---|---|
| 4 | `[x, y, z, rotation]` | top-down: `config.ee_start_orientation_e + [0,0,rotation]`. The historical format, and the default for essentially every task. |
| 6 | `[x, y, z, roll, pitch, yaw]` | absolute Euler (repo-wide PyBullet convention). Produced by `side_grasp_pose` and `pour_pose`. |

The len-4 path is deliberately byte-identical to what it always was, so the side approach
cannot perturb existing top-down tasks. Both lengths are accepted by
`generate_linear_trajectory`, `execute_trajectory`, the `ADD_TRAJECTORY_POINTS` preview
(which only reads `point[:3]`) and the JSON IPC codec (points are plain nested lists).

**Exactly one** builder is injected into the LLM's interpreter alongside the API functions
(`helpers/main_utils.get_exec_locals`) — only the genuinely new capability gets a name:

- `side_grasp_pose(x, y, z, rotation, approach_yaw)` → len-6 horizontal approach, for
  targets with no graspable top face (**vertical bar handles**). `approach_yaw` is the
  azimuth the gripper points *toward* the target (a door's inward face normal);
  `rotation` is roll about that axis, `0` = fingers close horizontally across a vertical bar.
- `pour_pose(x, y, z, rotation, tilt, pour_yaw)` → len-6 top-down grasp tilted by `tilt` so
  the held object's `pour_yaw` side dips. The tilt axis must be within 30 deg of the fingers'
  closing direction (`pour_yaw = rotation ± π/2`), else `ValueError`: measured on the kitchen
  kettle, tilting about any other axis rolls the pinched handle out of the fingers. Documented
  only by `prompts/skills/pour-from-held-container/SKILL.md` (same skill-only gating).

Top-down poses stay plain `[x, y, z, rotation]` lists, exactly as every prompt example
already teaches. `common_utils.grasp_pose()` exists as the documented counterpart and is
used by the tests, but it is **not injected**: `main_prompt.py`'s worked examples bind
`grasp_pose` to a *list* (`grasp_pose = [pos_x, pos_y, z_grasp, grip_orientation]`, then
`grasp_pose[2] - downward_press_distance`), so injecting a callable of that name put a
function and a list behind one identifier in the same persistent namespace. Guarded by
`InterpreterNamespace` in `tests/test_side_approach.py`.

**Prompt gating is skill-only: `main_prompt.py` is not modified at all.** Every word of
guidance — the hard top-down-first rule, the 3 triggers that justify switching, the
statement that these poses are deliberately longer than 4, and a worked example — lives in
`prompts/skills/open-close-door-cabinet-drawer/SKILL.md` §2b. A plain tabletop task
therefore sees a **byte-identical prompt** to before the feature, which keeps its LLM-cache
entries valid and its behaviour unchanged. (An earlier revision added one sentence to
`main_prompt.py`; it was reverted after a grasp-and-lift task started needing retries —
changing the shared prompt changes every task's cache key and sampled output.) The LLM
classifies "vertical bar" itself from the `Height` vs `Width`/`Length` that `detect_object`
already prints; **no perception code changed**.

<details>
<summary>Orientation maths (<code>sim_adapter/transforms.py</code>)</summary>

Both builders are one parametrisation:

```
R(tilt, azimuth, roll) = Rz(azimuth) @ Ry(pi - tilt) @ Rz(roll)
approach axis (EE +Z)  = [sin(tilt)cos(azimuth), sin(tilt)sin(azimuth), -cos(tilt)]
closing axis  (EE +Y)  = [-sin(azimuth), cos(azimuth), 0]        # at tilt=pi/2, roll=0
```

- `tilt=0` → approach `[0,0,-1]`, straight down. With `azimuth = -pi/2 + rotation` and
  `roll = 0` this reproduces `ee_start_orientation_e + [0,0,rotation]` **exactly** (verified
  against the legacy expression over a full sweep of `rotation`), which is why the top-down
  builder pins `roll = 0` — at `tilt = 0` the parametrisation is gimbal-degenerate.
- `tilt=pi/2` → horizontal approach at `azimuth`; `roll=0` closes the fingers horizontally.

New helpers: `matrix_from_euler`, `euler_from_matrix`, `matrix_from_approach`,
`ee_euler_from_approach`, `slerp`, `quat_angle_between`.

`euler_from_matrix` exists because `euler_from_quat` reproduces Bullet, which derives pitch
with `asin` and therefore can only ever return pitch ∈ [-pi/2, pi/2] — while the top-down
home pose has pitch = `pi`. `euler_from_matrix` keeps the same branch cut (so the two agree
wherever `euler_from_quat` is valid) and guarantees
`quat_from_euler(euler_from_matrix(m)) == m`.

**Interpolation.** `generate_linear_trajectory` keeps the exact legacy component-wise lerp
when *both* endpoints are len-4. As soon as either endpoint is len-6 it interpolates
position linearly and orientation by quaternion **slerp**, and promotes a len-4 endpoint to
the orientation it already stands for — so a top-down hover can be chained straight into a
side approach. Euler lerp is wrong here: triples differing on more than one axis swing the
gripper through orientations neither endpoint asked for.
</details>

<details>
<summary><code>Trajectory</code> is transport-safe by construction</summary>

`Trajectory.__init__` coerces `points` to lists of plain Python floats and `desc` to `str`,
so a Trajectory that cannot cross a process boundary cannot be built. The trajectory is sent
to the simulator over `multiprocessing.Pipe` (PyBullet) or JSON (Genesis).

A class the model defines inside its own code block is exactly what cannot cross: it is
pickled **by reference** as `<module>.<name>`, and since the exec namespace is seeded from
`agent_runner.globals()` such a class reports `__module__ == "agent_runner"` while not being
an attribute of it — the send dies with
`PicklingError: Can't pickle <class 'agent_runner._Arc'>`. Even registering a surrogate
module would not help: the *child* interpreter cannot reconstruct the class either. Numpy is
stripped for a related reason — the JSON transport rejects arrays outright, and pickle's
array format is version-sensitive across the two interpreters.

`Trajectory.normalize(obj)` is the entry point for input that may not be a Trajectory yet:
it accepts a real `Trajectory` (returned unchanged), any duck-typed object exposing `.points`
(the common case — the model imitating `Trajectory` to build an arc), or a bare sequence of
poses. Anything else raises `TypeError` carrying an actionable message, which the model reads
and retries within the same attempt. `api.execute_trajectory` calls it before the first
`send()`. Covered by `tests/test_trajectory_normalization.py`, which reproduces the original
`PicklingError` before asserting the fix.
</details>

<details>
<summary><code>Robot.move</code> orientation convergence — a dead check, fixed behind a flag</summary>

`Robot.move`'s loop tested roll/pitch/yaw component-wise against `config.margin_error`.
That test **can never succeed**: `euler_from_quat` clamps pitch to [-pi/2, pi/2] and the
top-down target's pitch is `pi`. The loop has therefore always exited via its iteration caps
only (1 step for trajectory points, 100 for standalone moves) — side poses behave the same,
so nothing was broken by this.

`Robot._orientation_reached` now isolates the test and can instead measure the true angle
between current and target quaternions (`transforms.quat_angle_between`), which does
converge. It is **off by default** (`config.use_quat_orientation_convergence = False`,
`quat_orientation_margin_error = 0.01`): enabling it lets standalone moves exit early,
changing sim step counts → recorded frames → every golden fixture. Flip it only together
with a regression re-baseline.
</details>

<details>
<summary>Gripper depth offset — the other top-down assumption</summary>

`Robot.move` sinks the target a little past the surface so the fingers actually enclose the
object (`config.gripper_depth_offset_franka = 0.06`, trajectory points only). It used to do
this as `ee_target_position[2] -= offset` — hard-coded world **−Z**, which is only the
approach direction for a top-down pose. On a side approach that pushed the target *below*
the handle instead of *into* it.

`Robot._apply_gripper_depth_offset` now shifts along the pose's real approach axis
(`transforms.approach_axis_from_euler`). A pose whose axis is exactly `[0,0,-1]` (within
1e-6) takes a verbatim copy of the old line, so no existing trajectory moves by even one
ulp.
</details>

### Testing the pose formats

Cost rises with tier; the free ones run in CI-style seconds.

| Tier | What | Command | LLM calls |
|---|---|---|---|
| 0 | maths, builders, dispatch, IPC codec | `pytest tests/test_side_approach.py` | none |
| 0 | grasp-marker frame/depth, payload shapes, prompt gating | `pytest tests/test_vis_grasp.py` | none |
| 1 | headless PyBullet IK reach + a printed reachability atlas | same file (`SimReach`) | none |
| 2 | full env subprocess opens `franka_kitchen:slide_cabinet` | `$env:LMTG_RUN_SLOW_SIM_TESTS=1; pytest tests/test_side_approach_e2e.py -s` | none |
| 3 | a real agent run, replayed | `python main.py --replay-log <log>` / `--llm-cache` | none on replay |
| 4 | **does the LLM choose correctly?** | `python tests/tools/prompt_decision_probe.py` | one short call per scenario |

The two no-regression guards are `TopDownEquivalence.test_matches_legacy_expression` and
`LinearTrajectory.test_len4_path_is_byte_identical_to_legacy_interpolation`.

**Tier 2** scripts the trajectory itself (no LLM) and asks the kitchen sim-env's own
`check_success()` oracle for the verdict. Note that trajectory points are consumed *one
simulation step each*, so a waypoint must be repeated (~15x) for the position controller to
converge — scripted trajectories that skip this simply do not move the arm. Its control test
records a genuine finding: a top-down gripper **also** opens this sliding cabinet, because a
low-resistance panel can be shoved sideways without a real pinch. Tier 2 therefore proves the
side path *works*, not that it is *required*; necessity is geometric and lives in tier 1.

**Tier 4** is the tier that targets the actual risk of this feature — not broken code but a
confused model. It feeds fabricated `detect_object` printouts (vertical bar, horizontal
D-handle, lever, knob, can, bottle) plus the door skill to the model, asks for the first code
block, and reports a confusion matrix of `side_grasp_pose` used vs expected. A **false
positive** (side approach on a can) is the regression this feature could introduce; a false
negative means the SKILL.md triggers are not landing. It is a script rather than a pytest
because it spends tokens; `--dry-run` prints a built prompt for free, and results go through
the normal on-disk LLM cache.

`main.py -c/--command` (repeatable) runs commands non-interactively, which is what makes
tiers 3–4 scriptable.

### Grasp-pose visualization (`--vis-grasp`)

Draws the gripper the robot is *about to be*, so a bad grasp is visible in the captured
images and the video instead of having to be inferred from a failed rollout.

`visualize_grasp_pose(pose, desc="")` takes **whatever pose the trajectory takes**: a len-4
`[x, y, z, rotation]`, a len-6 `[x, y, z, roll, pitch, yaw]`, a list of either, or the
legacy GraspGen `(4,4)` / `(N,4,4)` matrix stack — classified by
`common_utils.normalize_grasp_viz_poses` and sent as `{"kind", "poses", "desc"}` over
`VISUALIZE_GRASP_POSE`. `CLEAR_GRASP_MARKERS` removes every marker drawn so far; the runner
fires it when an attempt ends, so each attempt's frames show only its own grasp.

Two conventions meet here and they do **not** agree:

| Frame | Approach axis | Finger-closing axis |
|---|---|---|
| End-effector (`transforms.matrix_from_approach`, what `robot.move` executes) | `+Z` | `+Y` |
| Grasp / GraspNet (what `env.draw_grasp_pose` draws) | `+Z` | `+X` |

`common_utils.ee_pose_to_grasp_matrix` does the swap once (`X ← ee_Y`, `Y ← -ee_X`,
`Z ← ee_Z`, which stays right-handed). Drawing the end-effector matrix directly would put
the fingers 90° off and still look plausible.

The marker is also **depth-corrected**, per robot. Trajectory points name where the
*fingers* go and `Robot._apply_gripper_depth_offset` drives the end-effector **link** a
further `profile.gripper_depth_offset` (0.06 m franka, -0.12 m sawyer) along the approach
axis — but where the fingers then actually close depends on the hand, so the marker's
`tcp_depth` is `env.ee_grasp_marker_depth(profile)` =
`gripper_depth_offset + profile.ee_to_finger_contact`:

| Robot | EE link | link → pad centre (`ee_to_finger_contact`) | marker `tcp_depth` |
|---|---|---|---|
| franka | `panda_grasptarget` (already the pad centre) | 0.0 | **+0.060** |
| sawyer | `right_hand` (bare wrist; robotiq 2f-85 fixed 0.168 m ahead) | 0.168 | **+0.048** |

`finger_length` / `finger_half_spread` come from the same profile, so the marker is the
size of the hand actually loaded. Verified in PyBullet by driving the arm to the pose and
measuring the pads: franka agrees with `panda_grasptarget` to IK residual (~1-10 mm);
sawyer's error drops from **166 mm** (using the IK offset alone, which put the marker on the
*wrong side* of the commanded point) to **3 mm**.

With the flag on, `[INSERT VISUALIZE GRASP TOOL]` adds `main_prompt.VISUALIZE_GRASP_TOOL`,
which tells the sub-task agent to call it **once per real grasp**, for the single pose where
the gripper engages the object (closes on it, or pushes/pulls/drags it) — not for hover,
alignment, descent, lift or retreat waypoints. With the flag off the placeholder line is
removed whole, so the prompt is byte-identical to the pre-feature text and the API is a pure
no-op (no IPC traffic). Tests: `tests/test_vis_grasp.py`.

### Creation & execution (`api.py` ↔ `env.py`)
- `generate_linear_trajectory(desc, start_pose, end_pose, num_points=20)` → `Trajectory`
  (linear interp of position; see *pose formats* above for orientation); validates lengths,
  logs the 2D projection of the end pose; **no** side effects.
- `execute_trajectory(trajectory, max_speed=None, max_rot_speed=None)`:
  - optional speed caps (m/s, rad/s): `common_utils.limit_speed` interpolates extra poses so
    no step is faster (each pose is reached in ~8 ms, so few poses = a lunge). Generic for any
    motion; skills choose the values (the pour skill uses 0.10 m/s and 0.5 rad/s, so the tilt
    makes a thin stream instead of a gush);
  - optional `--vis-traj` preview (downsampled to ≤5 points) via `ADD_TRAJECTORY_POINTS`;
  - `EXECUTE_TRAJECTORY` → env moves the EE through each point (`robot.move`), records
    frames, returns `[msg, trajectory_step]`; `api.trajectory_step` updated (continuous
    across subtasks); `task.trajectory_length += len(points)`. The handler dispatches on
    pose length and raises on anything other than 4 or 6.
- `open_gripper()` / `close_gripper()` → `OPEN_GRIPPER` / `CLOSE_GRIPPER`.

#### Grasp-slip guard (`touch/slip_guard.py`, `config.slip_guard_*`)
- Armed by the first trajectory sample after `close_gripper()` holds something; lasts across
  trajectories until the gripper opens. Checks every waypoint inside the env loop and **stops the
  trajectory mid-motion**. Measured signals only: finger width, the external force from joint
  torques (`O_F_ext_hat_K` analogue), and the camera track of the held part (when `track_objects` runs).
- Checks (any one trips; `confirm` = 2 samples):
  - **width**: fingers on air (< 5 mm), closed ≥ 8 mm further than at the grasp, or forced
    ≥ 20 mm open (the part pries them = jammed);
  - **tracking**: the tracked part moved ≥ 6 cm further from the fingers than at the grasp;
  - **touch**: the load collapsed (< 30 % of its peak) while the hand kept moving, *and* the
    fingers closed in or the track drifted. A load drop alone (a latch releasing) is only noted;
  - **jam**: median-of-3 load > 250 N for 3 samples while the hand stalls (< 1.5 cm travel over the
    streak). Without the stall rule, coarse steps (one sample per 3 cm step) turned a decaying load
    into a false jam. The hand must also lag the command by ≥ 1 cm (`jam_lag`), so a wrist turn
    in place (no commanded advance) never counts as a jam.
  - **wrist cap**: while holding, `execute_trajectory` caps rotation at 1 rad/s and takes the
    short way round (`CLOSED_GRIPPER_MAX_ROT_SPEED`). An uncapped 270° spin flung a USB plug at 405 N.
- `api._handle_grasp_slip` turns the verdict into retry feedback (check, travel + direction, grasp
  vs slip point, widths, peak load and where, track distance, hint: wrong path vs shallow grasp),
  sets `failed_task` and skips the remaining code. A jam after ≥ 15 cm travel is treated as the
  end stop: code stops, the reviewer judges.
- Force is used only where the sim supports torque control (Genesis); PyBullet motor torques
  don't match a gravity model, so PyBullet uses width (+ tracking). `SLIP_GUARD_TRACE=1` prints
  per-sample width / |F|.
- Validation (`research/touch/door_pull_e2e.py --no-touch --press 0.03 --arc 50 --arc-yaw [--arc-wrong]`):
  correct arc → door opens, no trip (PyBullet), end-stop jam only (Genesis); wrong arc → trip after
  0.6 cm (PyBullet, width) / 1.1 cm (Genesis, jam).

#### Opt-in guard modes + guarded pull (real-time correction, no LLM round trip)
- `guard_motion(mode, part=None, on_trip="stop", max_force=None)` (main prompt tool 6a, IPC `SET_MOTION_GUARD`):
  - `hold` (default, auto after a holding close), `push` (arms without a grasp: contact lost / jam), `off`;
  - `on_trip="return"`: the trajectory stops but the code continues; `execute_trajectory` returns
    `motion["guard"]` = verdict + `last_held_pos` + `reacquired` (tracked `part` position after a
    ~0.5 s settle, `config.slip_guard_settle_s`, so CoTracker latency has caught up);
  - spec resets to hold/stop at the next subtask (`RESET_EEF`).
- `guarded_pull(direction, hinge=None, travel=0.55, max_deg=80, part=None)` (tool 6c, `helpers/guarded_pull.py`):
  - top-down only; 3 cm steps from the measured pose, fixed arc radius, wrist turns with the door (≤ 6°/step);
  - early trip (< 15 cm) = wrong path → next hypothesis (mirrored hinge; for a straight pull, an arc
    either side), continue from where the hand is (going back re-closes the door);
  - late slip → re-grasp at the tracked / last-held point projected on the arc; late jam → `end_stop`;
  - every re-grasp (early or late) is checked with `gripper_holding`; one that closed on nothing returns
    `slipped`, and "opened" also needs the hand to still hold (r1 2026-11-08: an empty early re-grasp
    swept air for 75 cm and reported "opened", so the LLM stopped trusting the helper);
  - `push_after_deg=15` (ON by default; `None` = off) + `push_open(route="around")`: a late slip / jam /
    stall on a hinge arc (the panel meets the forearm at ~20-35°) switches to pushing the back face.
    Geometry (PyBullet door, harness `door_around5`-`33`, 2026-11-08):
    - out past the free edge to `r_out = r_grip + 0.30` and down there (a descent near the edge slammed a
      narrow wedge shut), hand yaw following the arc;
    - in at `below = 0.15` under the grasp height in 3 cm radial steps (one long move swung the arm through
      the wedge); it stops where the arm column meets the latch spindle (10 cm out of the back face) and
      pushes from that radius (5° steps; stall = < 2° gain twice);
    - retreat: 2 cm back along the arc (unload, along the contact normal), drop 10 cm, slide radially out
      past the free edge, rise. Sliding / rising under the ~2 kN push load dragged a 66-78° door back 10-38°;
    - result: 60-74° in 4/5 runs whose pull passed ~29°; a short pull (16-21°) leaves no wedge ->
      `push_blocked` (the panel is left as it was). `swept_deg` is the hand angle, a LOWER bound;
  - result `{outcome, travel_m, swept_deg, hinge, flips, regrasps}` also goes to the reviewer's force-feedback evidence.
- Door skill recommends it over a hand-written arc.
- Harness: `door_pull_e2e.py --approach top --press 0.02 --guarded right|wrong|line`.
  PyBullet: open-loop top-down arc trips at 6 cm (door 8.6°); guarded_pull reaches door 27–29° (right hinge),
  26.6° (wrong hinge: mirrored after 7 cm, then continued). Without wrist follow it trips at 3 cm.
  The PyBullet round lever rolls in a top-down grip (fingers pried open at ~30°); side approach is steadier.
  Genesis (no press): right and wrong hinge both open ~25° (the stiff hand drags the door along the
  shared start tangent; no trip), then the hand stalls at 17–18 cm. With `--press 0.02` the press
  itself jams (~4000 N, the lever barely moves) and its decaying preload causes a false early trip;
  don't press a Genesis lever with a stiff hand.
- Plan for fast-VLM re-acquire / occlusion search / visual checks: `docs/plans/fast_vlm_feedback.md`.

### Reviewer & correction (`task_completed` → `run_vlm_review`)
- `task_completed()`:
  - build this attempt's trajectory videos (`create_trajectory_videos(logger, start_attempt_trajectory_step)`
    → `task.review_clips`, see *Trajectory videos* below); `attempt_number += 1`;
  - **no-motion guard** (non-replay): if `trajectory_step <= start_attempt_trajectory_step`
    the robot never moved in this attempt (generated blocks did not reach the env), so the
    claim is rejected — `failed_task=True` (retry), or on the last attempt
    `completed_task=True` with `review_succeeded=False` (never `accepted_without_review`);
  - **final attempt** (`attempt_number >= max_attempts`, non-replay) is reviewed like the
    others; the result is reported to the planner (an unreviewed accept had let a failed
    attempt pass as success);
  - **agent-loop guards** (`run_task_agent_loop`): an LLM that never calls `task_completed()`
    is ended for review after `config.max_idle_agent_turns` (10) turns with no robot motion, or
    `config.max_agent_turns_per_attempt` (25) turns in total. LLMs tend to skip
    `task_completed()` when they believe they failed; the prompts say it ends the attempt for
    review and is not a success claim;
  - else `TASK_COMPLETED` then dispatch review by `--review-provider`.

#### Measured pull proprioception (`helpers/pull_proprio.py`, `config.review_pull_proprio`)
Catches "held the handle, pulled, nothing moved" without camera or sim state, using only
what a real arm reports. For every `EXECUTE_TRAJECTORY`, `env.py` replies with `reply[2] =
{"proprio": {...}}`: hand pose at start/end (after the settle steps), the commanded end
(`robot.last_ee_target`), finger width, the `holding` flag, and the last hand pose while still
holding. `api.motion_log` collects these records; each record also gets the first waypoint in
trajectory coordinates (`traj_start`). Only records of the current attempt are summarized.
- Each closed-gripper motion of 4 cm or more that starts while holding is classified:
  `carried` (still holding and reached its target), `blocked` (still holding, reached less
  than half), or `slipped` (the grip was lost). This gives one attempt outcome:
  `closed_on_nothing`, `part_did_not_move` (the hand carried the part less than 3 cm), or
  `part_moved_with_hand`. The reviewer prompt gets this as a `PULL PROPRIOCEPTION` block.
- **Veto:** on articulated tasks (open/close/door/drawer/...), when the outcome is
  `part_did_not_move` and the only later open-hand motion is a retreat (nothing that could
  have pushed the part), a VLM `success=True` becomes False. This also applies to the
  unreviewed final attempt, so the planner learns that the part never opened.
- **Retry direction** (`task.retry_direction_hint`, added verbatim to the retry prompt by
  `handle_task_failure`):
  - After `part_did_not_move`, the failed pull directions go into `task.failed_pull_dirs`, and
    the hint recommends untried directions: sideways along the face (both senses), then lift,
    then push in. There is no hinge or axis prior.
  - After `part_moved_with_hand` that the reviewer rejected, the hint says to keep the
    direction. It also gives the handle's current position (the grasp point plus the measured
    hand travel), because the detected coordinates are now stale. Without this, a retry
    re-grasped at the old spot and dragged a slid panel shut.
- With tracking evidence, `tracking.review_evidence` makes the same switch: after a pull
  aligned with the face that moved nothing, it recommends a sideways motion
  (`face_lateral_after_no_motion`).
- Limitation: if the fingers slide along a long bar while still reading "holding" (for
  example a lift along a vertical bar), the motion counts as `carried`.

#### Trajectory videos (`helpers/video_utils.py`)
Per review, only the **new** attempt's frames are encoded; the full session video is grown
by appending that clip — no O(n²) re-encode from frame 0 (the old code re-encoded every
frame twice on every attempt).

- `build_attempt_clip(base, start_idx)` → `config.video_folder/<base>_attempt_<start>_<end>.mp4`
  (cv2, `config.trajectory_video_fps`), where `<end>` is the index of the last frame actually
  written — `create_video_from_images` encodes to a temp file and resolves the `{end}` token
  in `output_filename` on rename. This is the reviewer's input.
- `update_full_video(base, clip)` → appends the clip to `config.video_folder/<base>_full.mp4` with
  `ffmpeg -f concat -c copy` (stream copy, no re-encode). First call copies the clip.
  Fallback when ffmpeg is missing / concat fails: re-encode the whole sequence from 0.
- `build_review_clips(logger, start_idx)` does both for head + wrist and returns the clip
  paths (`[]` when the attempt produced no frames → drives the zero-frame guard).

#### Review media: video (preferred) vs key frames (fallback)
- `models.model_supports_video(model)`: `gemini-*` ✅, `or-*gemini*` ✅ (OpenRouter
  `video_url`), `aws-*` ❌ (Claude on Bedrock has no video modality; video blocks are
  Converse-API/Nova-only), `azure-*` ❌ (images only), other OpenAI-compatible ❌.
- **Video mode**: scene image first, then the 2 attempt clips (head, wrist); key frames are
  dropped entirely. Prompt uses `REVIEW_MEDIA_VIDEO_SECTION` (lists the clips + fps and
  asks for `cam @ MM:SS` references).
- **Frames mode** (auto-fallback, e.g. all `copilot-*` models): change-aware key frames from
  `helpers/review_frames.py`. It always keeps the first frame, the final frame and one just
  before the end, and spends the rest where the image changes most (budgets
  `config.review_key_frames_head` = 24, `_wrist` = 14, within `config.max_allowed_vlm_images`).
  Frames are labelled "head cam step N" and the last is marked "FINAL STATE". The old fixed
  stride cut the final frames first. Prompt: `REVIEW_MEDIA_FRAMES_SECTION`.
- Review rules (`REVIEW_OVERALL_COMMAND_SECTION`): a reached goal state implies the process
  steps the planner wrote (e.g. "lever actuated"), and planner-chosen amounts are approximate.
- The `REVIEW_SCENE_ANALYSIS_SECTION` sentence about "the remaining attachments" switches
  between `REMAINING_MEDIA_SENTENCE_VIDEO` / `..._FRAMES` accordingly.
- `run_vlm_review()` (default `vlm`): attaches the attempt clips (video mode) or the
  subsampled head/wrist key frames (fallback, capped at `config.max_allowed_vlm_images`);
  asks the review model (`vlm` = main model, `vlm:<model>` = override) for strict JSON
  `{success, reasoning, improvement_steps}`.
  - **Zero-frame guard**: if neither clips nor frames exist from `start_attempt_trajectory_step`,
    the VLM is **not** called — `success=False` with reason "no trajectory frames captured /
    robot did not move". Without it the reviewer judged from conversation text alone and
    hallucinated key frames ("the door is clearly swung open") that were never rendered.
  - **Start-of-attempt scene**: the head image the perception VLM analyzed (saved by
    `run_scene_perception` to `config.scene_analysis_image_path`) is attached **first**,
    before the clips/key frames, and `REVIEW_SCENE_ANALYSIS_SECTION` (from `task.scene_analysis` /
    `task.scene_analysis_image_path`) tells the reviewer that image is *not* execution
    evidence and what the remaining attachments are — an unambiguous "before" reference.
    One image slot is reserved for it in the `max_allowed_vlm_images` budget (frames mode).
  - success → `completed_task=True`, `review_succeeded=True`;
  - failure → `failed_task=True` (drives the retry path in `execute_task`).
  - captures `review_reason` / `review_improvement_steps` on `task`.
- `task_failed()`: sets `failed_task=True` without resetting env/counters (mimics
  real-world retries from current state).

### attempt_summaries
On each failed attempt, `execute_task` asks the LLM for a `TASK_SUMMARY_PROMPT` summary and
appends it to `attempt_summaries`; a combined summary is injected into the next attempt via
`TASK_FAILURE_PROMPT`. Summaries are returned on `TaskResult.summaries` and surfaced to the
planner in `execute_subtasks`' printed `result` report.

### XMem review path (legacy, `--review-provider xmem`)

Geometric alternative to the VLM reviewer: instead of *looking* at frames, it **tracks the
segmented objects through the whole trajectory** and lets the LLM judge success from the
resulting numeric pose sequences.

- **Seeding (during `detect_object`)** — every LangSAM mask is baked into a single label
  image `./images/xmem_input.png` (`utils.save_xmem_image`); object *k* = pixel value *k*.
  The file is reset to zeros at the start of `detect_object`.
- **Tracking (at `task_completed`)** — `models.get_xmem_output` runs XMem
  (`InferenceCore`) over head-camera frames `trajectory/rgb_image_{step}.png` for
  `step = 0 .. task.trajectory_length`, propagating the seed masks frame-by-frame. Returns
  one integer label mask per sampled frame; overlays saved to `images/xmem_output_{step}.png`.
- **Pose reconstruction** — for each tracked object and each frame, the mask + depth image
  go through `utils.get_bounding_cube_from_point_cloud` → world-frame **position**
  (cube centre) and **z-rotation**; orientations are unwrapped to the closest of the 4
  symmetric candidates relative to the previous frame (avoids ±90° flips).
- **Judgement** — positions/orientations (every `xmem_lm_input_every`-th sample) are
  appended to `SUCCESS_DETECTION_PROMPT` with the task command; the LLM replies with a
  python code block calling `task_completed()` or `task_failed()`, which is `exec`'d.
- **Requirements** — `XMem` submodule + weights `XMem/saves/XMem.pth`; model loaded eagerly
  in `agent_runner` only when `--review-provider xmem` (hard error if missing). CUDA
  strongly recommended (`torch.cuda.amp.autocast`).
- **Limits** — head-camera only, depth-based, needs LangSAM masks to exist; no textual
  reasoning/`improvement_steps`, so `review_reason` stays empty and retries get less
  guidance than the `vlm` path. Default remains `vlm`.

<details><summary>Code-level details</summary>

**Config** (`config.py`)
- `xmem_config`: `top_k=30`, `mem_every=5`, `deep_update_every=-1`, long-term memory on
  (`num_prototypes=128`, `min/max_mid_term_frames=5/10`, `max_long_term_elements=10000`).
- `xmem_output_every=1` (track stride), `xmem_visualise_every=1` (overlay save stride),
  `xmem_lm_input_every=20` (pose subsampling fed to the LLM).
- Paths: `xmem_input_path = ./images/xmem_input.png`,
  `xmem_output_path = ./images/xmem_output_{step}.png`.

**Seeding** (`utils.save_xmem_image`, called at end of `API.detect_object`)
```python
xmem_array = np.array(Image.open(config.xmem_input_path).convert("L"))
xmem_array = np.unique(xmem_array, return_inverse=True)[1].reshape(xmem_array.shape)  # → 0..N labels
for mask in masks:
    xmem_array[mask.astype(bool)] = np.max(xmem_array) + 1   # each mask gets a new label id
Image.fromarray((xmem_array / max_val * 255).astype(np.uint8)).save(config.xmem_input_path)
```
Note the file is stored **normalised to 0..255** and re-quantised via `np.unique(...)` on
load, so label ids round-trip. `api.detect_object` first writes an all-zeros image the size
of the depth map, so labels accumulate only within one detection pass.

**Model load** (`agent_runner.py`)
```python
sys.path.append("./XMem/")
from XMem.model.network import XMem
xmem_model = XMem(config.xmem_config, "./XMem/saves/XMem.pth", device).eval().to(device)
```
Passed into `API(..., xmem_model, device)`; `None` for other providers.

**Tracking loop** (`models.get_xmem_output`) — XMem imports are lazy so the dependency is
optional:
```python
processor = InferenceCore(model, config.xmem_config)
processor.set_all_labels(range(1, num_objects + 1))
for i in range(0, trajectory_length + 1, config.xmem_output_every):
    frame_torch, _ = image_to_torch(np.array(Image.open(rgb_path(i))), device)
    prediction = processor.step(frame_torch, mask_torch[1:]) if i == 0 else processor.step(frame_torch)
    masks.append(torch_prob_to_numpy_mask(prediction))
    if i % config.xmem_visualise_every == 0:
        Image.fromarray(overlay_davis(frame, prediction)).save(xmem_output_path(i))
```
`num_objects = len(np.unique(seed_mask)) - 1` (minus background).

**Pose extraction** (`api.task_completed`, per object `1..num_objects`, per frame `i`)
- binarise: `object_mask = (mask == object)`;
- depth from `trajectory/depth_image_{i}.png` scaled `/255.`;
- `utils.get_bounding_cube_from_point_cloud(rgb, [object_mask], depth, head_camera_position,
  head_camera_orientation_q, object-1, cam_info)` → `bounding_cubes`, `orientations`;
- `position = bounding_cube[4]` (centre); orientation wrapped to `[-pi, pi]`;
- empty result → frame dropped and `idx_offset += 1` so the previous-orientation lookup
  stays aligned;
- symmetry disambiguation:
```python
possible = [wrap(orientation + k*pi/2) for k in range(4)]
orientation = possible[argmin(circular_distance(possible, previous_orientation))]
```

**Prompt** (`prompts/success_detection_prompt.py`) states the axis convention (x right,
y depth, z up, metres; z-rotation −pi..pi), injects the command, then appends per object:
```
<segmentation_text> trajectory positions and orientations:
Positions:
[[...]]
Orientations:
[...]
```
Reply is parsed by splitting on the python fence marker and `exec`-ing blocks with local
`task_completed` / `task_failed` bound to the API methods — i.e. the LLM's chosen call
directly sets `completed_task` / `failed_task`. `task_completed()` re-entry is guarded by
the attempt counter (final attempt accepts without review).

</details>

---

## 8. State model: `API` vs `TaskState`

- **`API` (long-lived, per process)**: `main_connection`, models (`langsam`/`xmem`),
  `device`, camera calibration (`head_camera_position/orientation`, `cam_info`, image
  sizes), `llm_cache`, `coords_section`, `ee_pos_for_prompt`, and the **continuous**
  `trajectory_step` (image/video numbering + review frame sampling must not reset between
  subtasks).
- **`TaskState` (`api.task`, fresh per subtask)**: `command`, `max_attempts`,
  `conversation_messages`, `attempt_number`, `start_attempt_trajectory_step`,
  `completed_task`, `failed_task`, `review_succeeded`, `review_reason`,
  `review_improvement_steps`, `accepted_without_review`, `segmentation_texts`,
  `segmentation_count`, `trajectory_length`, plus `exec_env` / `exec_env_attempt` (the
  LLM's Python namespace — **per attempt**, see §5 *Exec namespace lifetime*).
- `execute_task` assigns a fresh `api.task`; a local `task` alias makes
  `api.task_completed()` mutations visible. `teardown_agent` resets `api.task`.

---

## 9. Init / teardown

- `init_agent(args, logger) -> AgentContext`: OpenAI client (optional), seg/review models,
  device, simulator connection (PyBullet `Pipe` + `EnvProcess`, or MetaWorld WS), env
  handshake (`coords_section`, `ee_pos_for_prompt`, `sim_state`), `API`, `LLMCache`,
  `get_exec_locals`.
- `teardown_agent(ctx)`: close connection, terminate spawned processes (best-effort), reset
  `api.task`.
- `AgentContext` fields: `args, logger, client, api, main_connection, env_process,
  server_proc, llm_cache, exec_locals, coords_section, sim_state, ee_pos_for_prompt`.

---

## 10. End-to-end example

```
$ python main.py -lm azure-gpt-5
Enter a command: open the door

[planner] observes head image; gray cylinder occludes the door handle
[planner] execute_subtasks([
    {prompt: "Pick up the gray cylinder in front of the door and place it ~30cm aside... Success = handle unobstructed", max_attempts: 2},
])
  subtask → execute_task: detect_object("gray cylinder") → grasp → lift/place → task_completed() → VLM review PASS
execute_subtasks: executed=... success=True remaining_subtasks=0
[perception] re-runs → UPDATED SCENE ANALYSIS: robot arm now hovers over / occludes the door handle
[planner] inserts a prep subtask:
[planner] execute_subtasks([
    {prompt: "Move the arm up and clear of the door handle... Success = handle fully visible, unobstructed by the arm", max_attempts: 2},
])
  subtask → execute_task → task_completed() → VLM review PASS
[perception] re-runs → handle now visible and clear
[planner] execute_subtasks([
    {prompt: "Grasp the door lever and open it... Success = hinge angle clearly increased", max_attempts: 3},
])
  subtask → execute_task: detect_object("door lever") → rotate about hinge → task_completed() → VLM review PASS
[planner] plan_completed()
```

If a subtask fails, the printed `result.reviewer_reason` /`improvement_steps` flow back;
the planner retries it with a refined prompt or inserts a recovery subtask, then
re-dispatches — or calls `plan_failed()` if unreachable.

---

## 11. Simulation environments (`sim_envs/`)

PyBullet scene profiles live in `sim_envs/`, **not** in `env.py`. `env.py` owns only the
generic pieces (process, IPC loop, robot control, camera capture, marker drawing); every
scene-specific decision — assets, robot pose, camera framing, physics, success criteria,
coordinate-system prompt — belongs to a sim-env profile.

- **Selection**: `--task` → `sim_envs.registry.get_simenv(name)`, called from
  `Environment.__init__` (inside the env subprocess). `list_task_ids()` enumerates
  everything selectable and backs both `python main.py --list-tasks` and the generated
  `--task` / `python env.py --help` text, so no hand-written task list can go stale.
- **Naming**: new suites are namespaced `<suite>:<task>` (e.g. `franka_kitchen:microwave`).
  Legacy flat names still work: `door` / `sawyer_door_v3` / `franka_door` → `SimEnvDoor`,
  anything else → `SimEnvGrasp`. An unknown **suite** or an unknown **task inside a known
  suite** raises `ValueError` listing the valid ids (a silent grasp fallback would hide typos).
- **Robot forcing**: `required_robot()` lets a scene demand a robot model. `franka_kitchen:*`
  returns `"franka"`, applied in `Environment.__init__` with a warning if `-r sawyer` was
  passed. `main.py` never special-cases a task.

### Lifecycle (`SimEnvBase`)

| Hook | When | Purpose |
|------|------|---------|
| `configure_robot_pose()` | **before** any URDF loads | Set `config.base_start_position_*`, `joint_start_positions_*`, `ee_start_position/orientation_e`. |
| `required_robot()` | env ctor | Force `franka`/`sawyer`, or `None` to honour `--robot`. |
| `apply(env)` | after ctor | Runtime config overrides (usually calls `configure_cameras()`). |
| `load_assets(env)` | load | Scene URDFs + textures. |
| `tune_physics()` | right after load | Friction / mass / joint-motor setup. |
| `step_hook()` | every `p.stepSimulation()` | Coupled mechanisms PyBullet can't simulate. Must be cheap and never raise. |
| `get_state()` / `get_success_criteria()` / `check_success()` | handshake, `GET_STATE`, review | Ground truth. |
| `configure_cameras()` / `get_wrist_camera_params()` | load | Per-scene head framing; wrist "drone" offsets (defaults to the `config.wrist_camera_*` globals). |
| `move_to_start_pos()` / `get_ee_start_pose()` | after robot load | Whether to home at startup, and to where. |
| `get_3d_coordinates_prompt_section()` | handshake | The coordinate-system paragraph handed to the LLM. |

All defaults are no-ops, so grasp/door behaviour is unchanged.

### Manual / debug visualisation

`env.py` is runnable standalone to inspect any sim-env in a GUI without the LLM stack
(`run_sim_demo`): it loads the scene + robot, homes the arm, saves a head-camera render,
then real-time-steps so joints can be dragged with the mouse. `step_hook()` is driven every
iteration, and scenes with machine-checkable success print live task state once a second.

```bash
python env.py                                       # door (default)
python env.py --task franka_kitchen:microwave       # any registry task id
python env.py --task franka_kitchen:kettle --disable-forces   # free joints for mouse dragging
python env.py --task grasp --direct                 # headless load smoke test
python env.py --help                                # lists every available task id
```

| Arg | Purpose |
|-----|---------|
| `--task` | Any id from `sim_envs.registry.list_task_ids()`. |
| `--direct` | `p.DIRECT` instead of GUI — loads, renders once, exits (CI-friendly smoke test). |
| `--disable-forces` | Zero the joint motor forces so joints can be dragged freely. |
| `--no-strengthen-door` | Door task only: don't hold the door shut at startup. |
| `--vis-grasp=POSE` | Draw a gripper marker at an end-effector pose: `"x,y,z,rotation"` or `"x,y,z,roll,pitch,yaw"`. Repeatable. Use `=` (not a space) — the values start with `-`. |

```bash
python env.py --task door "--vis-grasp=-0.285,0.017,0.692,0.851"
```

### Franka Kitchen (`franka_kitchen:*`)

Seven D4RL tasks: `microwave`, `kettle`, `slide_cabinet`, `hinge_cabinet`, `light_switch`,
`top_burner`, `bottom_burner`, plus `kettle_mug` (pour into a mug, below). Assets copied to `my_assets/franka_kitchen/` (URDF + item
URDFs + meshes + textures); implementation in `sim_envs/pybullet/franka_kitchen/`
(`simenv.py` = behaviour, `tasks.py` = the 7-task table + all tuning tables).

- Kitchen loaded fixed-base at `[0.6, 0.1, 0]`, yaw `-pi/2`, `globalScaling=0.75`; the
  kettle is the only free body. Panda is bolted to the counter at `z=1.25`.
- Textures are applied by **name-resolved** link indices (upstream hardcodes indices valid
  only for its exact URDF).
- `step_hook()` ports upstream's `updateFrankaKitchen()`: knob angle → burner-plate
  prismatic target, light-switch angle → light block position + link colour. Purely
  cosmetic, but must run every step or it desyncs.
- **Kettle grasp: physics only** (no weld / attach constraint). The kettle's grip (`item_assets/kettle.urdf`,
  the wooden bar on top) is a flat-sided box `0.2 x 0.04 x 0.05` (x0.75 at load), replacing
  the original round capsule `r=0.032`. Parallel-jaw fingers then close on two flat faces and
  get multi-point contact patches whose lateral friction resists the kettle rotating about the
  pinch axis; the round bar gave a line contact resisted only by torsional friction. Measured
  in the probe: 45 deg tilt about the bar axis lost the round-grip kettle but holds the flat
  one (1.1 cm slip); 70 deg spout-down holds with 0.5 cm slip.
  The friction pinch holds:
  measured with the real control loop, a lifted kettle drifts ~1 mm over 300 s of idle (the
  env keeps stepping during LLM/VLM calls) and drops on `OPEN_GRIPPER`. An earlier "ejected
  ~13 s after the lift" report did not reproduce - the kettle that "jumped onto a burner" was
  released by a retry's `open_gripper()` after a reviewer false negative (see carried-over
  robot state / gripper proprioception). An earlier opt-in weld assist was removed as
  unnecessary.
- **Kettle pour geometry** (for "pour onto the microwave"): tilts about the fingers' closing
  axis are the robust ones (`pour_pose`). The microwave top (z 1.484) sits under
  the wall cabinets (z ~1.83) and the light switch (x 0.47-0.55, y 0.28-0.33, z ~1.7), so the
  pour works only at its near corner: commanded hand ≈ (0.38-0.42, 0.43-0.44, 1.77-1.78), 45 deg
  spout-down → spout tip over the microwave, kettle slip ~1 cm, no contacts. Aiming at the
  microwave's centre is out of reach, and carrying the kettle past the switch knocks it out.
  Height is reach-limited: at that xy the hand holds the tilt up to ~1.75 (base z 1.25 + 0.50;
  slip <1 cm), slips 6 cm at 1.80 and drops the kettle at 1.84 with no contacts. Perception put
  the microwave top at 1.57 (true 1.484), so the skill's `top + 0.29` gave 1.84 and dropped it
  (run 4); the skill now caps the hand at `base z + 0.50`, using the base position that
  `GET_ROBOT_STATE["base_pos"]` (the URDF mount, `robot.base_start_position`) adds to the
  subtask prompt's EE line ("(the robot arm's base is mounted at [...])").
- **`kettle_mug` (pour water into a mug)**: the `kettle` scene plus a red hollow mug (compound
  body: bottom disc + 16 wall boxes, outer r 0.05, h 0.09, 0.3 kg) on the free counter left of
  the hob at (0.22, 0.48, 1.20), on the spout side. PyBullet has no fluids, so the water is
  40 rigid spheres (r 8 mm, 2 g; the usual PyBullet pouring approach). The kettle's collision
  body is solid, so `step_hook` releases the water from a reservoir: while the spout tip is
  ≥1 cm below the body centre, one sphere every 8 steps spawns at the tip with the kettle's
  velocity + 0.15 m/s along the spout (particle-kettle collisions off). `get_state()["water"]`
  = `{total, in_kettle, in_mug, outside_mug}`; success (`goal_pour.min_fraction`) = ≥50 % of the
  particles inside the mug's inner cylinder.
  **Genesis native-water variant** (`--sim genesis --task kettle_mug`, `sim_envs/genesis/kettle_mug.py`):
  hollow box-compound kettle (top handle, open spout duct) + mug on a board, 624 real SPH
  particles (DFSPH, 8 mm, mu 0.002, 4 substeps) that flow out of the spout when tilted. Grip
  needs `enable_torsional_friction` + `noslip_iterations` + finger kp 6000 (point contacts
  otherwise let the kettle spin about the finger axis). Same `get_state()["water"]` / ≥50 %
  success. Kettle spout faces +y with the mug on that side, so the top-down grasp is rotation 0
  (subtask prompts always report rotation 0). Head camera: spherical from -x, framed to z ~0.85.
  CPU only: ~0.1-0.17 s/step (~25-40x slower than real time). Scripted pour 66-92 % in the mug;
  LLM run (opus-5.5) 56 %, `plan_completed`. Details: status log, "Genesis native water".
  Measured pour (PyBullet): hand ~3 cm past the mug centre along the spout direction, z ≈ rim + 0.33,
  tilt 0.8 → 38/40 in the mug; 6 cm past → 9/40. The kettle hangs ~0.15-0.18 m below the hand,
  so a lower carry knocks the mug over. Status log: `docs/status/kettle_mug_pour.md`.
- Success uses MuJoCo's `OBS_ELEMENT_GOALS` + `BONUS_THRESH = 0.3` (kettle: a `0.12 m`
  position threshold — see below).

#### Cameras

**Neither source repo has a head or a wrist camera.** The MuJoCo env exposes only a free
debug camera; the PyBullet port only calls `resetDebugVisualizerCamera`. Both of our
cameras are synthesized by this repo: the head via the spherical mechanism
(`head_camera_use_spherical_view`), the wrist from the Panda EE link (`ee_index_franka = 11`).
Wrist framing is now per-scene through `get_wrist_camera_params()` (with `config.*` fallback).

The wrist camera itself is unchanged and scene-independent: it is rigidly attached to the EE
link (`p.getLinkState(ee_index)`) and looks down the gripper's local `+z`. What *is* per-scene
are the three "drone" framing offsets applied on top of that attachment — `pullback` along the
line of sight, `up_shift`, and `lateral_shift` to peek around the forearm. These were already
tunable, but only *globally* via `config.wrist_camera_*`; `get_wrist_camera_params()` just makes
the same triple overridable per sim-env, defaulting to those config values so grasp/door are
unaffected. The kitchen overrides them (`0.30 / -0.10 / 0.20` vs the `0.4 / -0.2 / 0.3` default)
because it is a tight scene: the arm works inside cabinet recesses and under the upper cabinets
at `z=1.95`, so a 0.4 m pullback puts the virtual camera *inside* geometry and the render
becomes a wall of cabinet interior.

Head yaw is **pinned** to `HEAD_CAMERA_YAW = 270` (camera on `-x` looking towards `+x`);
only distance / pitch / target offset are tuned per task. That axis-aligned pose is what
makes the coordinates prompt literally true:

> x increases away from you, y increases to the left, z increases upwards.

Verified empirically with probe spheres: `+y` → pixel_x 158 (left), `-y` → 354 (right),
`+x` → towards the horizon, `+z` → up.

**What is safe to re-tune.** Because yaw is pinned, `fwd = (cos p, 0, sin p)` has no `y`
component, so camera-right works out to exactly `(0, −1, 0)` at *any* pitch. Therefore:

| Knob | Effect on the coordinates prompt |
|------|----------------------------------|
| `camera_target_offset` y / z | **none** — at a pinned yaw these translate the camera without rotating it |
| `camera_distance` | **none** — pure translation |
| `camera_pitch` | the only one that costs anything |

"+y is left" stays exact at any pitch; "+z is up" and "+x is away" stay true for
\|pitch\| < 90°. What pitch costs is *separability*: image-up is `(−sin p, 0, cos p)`, so a
+x move shifts the image up by `−sin p` — negligible at −5°, noticeable at −20°, where +x
and +z start to look alike to the VLM. Hence pitch is kept shallow and only steepened when
it is the only way to clear an occlusion (`top_burner`).

##### Framing is measured, not eyeballed

`tests/tools/tune_kitchen_head_camera.py` renders each task twice — once normally, once
with the Panda teleported out of the world — and compares the target link's pixel counts.
That ratio is the exact fraction of the target the arm hides.

```bash
python -m tests.tools.tune_kitchen_head_camera --audit                 # all 7 tasks
python -m tests.tools.tune_kitchen_head_camera --task slide_cabinet    # sweep + renders
```

`tests/test_franka_kitchen_head_camera.py` locks the result in: every task must have
≤ 15 % of its target occluded, sit within 0.35 of frame centre, and cover ≥ 60 px.

This replaced a first pass of hand-eyeballed values, which were wrong in ways that were
invisible in a screenshot: `top_burner` had **43 % of the knob hidden behind the forearm**,
and every task carried a negative `camera_target_offset.z` that pushed its target up to
0.39 of the way to the frame edge while centring the view on the arm instead. Zeroing the
offsets and tilting `top_burner` to −20° gives **0 % occlusion and < 0.01 off-centre on all
seven tasks**, with 2–6× more target pixels. The kettle keeps a non-zero offset on purpose:
it is a *transport* task, so the frame is deliberately widened to hold both the start and
goal burners.

#### Known limitations

- **`EXECUTE_TRAJECTORY` is yaw-only** (every orientation is `ee_start_orientation_e + [0,0,yaw]`).
  Fine for the microwave / slide / hinge pulls; **insufficient for the knobs and the light
  switch**, which need roll about an axis pointing along `±x`.
- The Panda's elbow always reaches `z≈1.9` and the upper cabinets sit at `z=1.95`, so any
  target at `y≈0` is occluded from a `-x` camera. Task targets are chosen accordingly.
- The burner↔knob naming map (front burners = MuJoCo "bottom burner", back = "top") matches
  upstream's coupling but is not independently confirmed against MuJoCo.

<details><summary>Implementation details, gotchas and the bugs this integration surfaced</summary>

**Camera-pose convention (repo-wide bug, fixed).** `robot._view_and_pos_from_spherical`,
`robot._debug_view_matrices_and_pos` and `SimEnvDoor._head_from_debug` all computed
`cam = target − d·(cos p·cos y, cos p·sin y, sin p)`, which is rotated 90° from PyBullet's
actual convention. Correct: `fwd = (−cos p·sin y, cos p·cos y, sin p); cam = target − d·fwd`,
now the single source of truth in `sim_envs/pybullet/pb_utils.spherical_camera_pose()`.
Rendering was never affected (the view matrix comes from `computeViewMatrixFromYawPitchRoll`),
but the **reported** `camera_position` was wrong, which corrupted
`get_bounding_cube_from_point_cloud`'s "DBSCAN cluster closest to the camera" selection.
Decomposition: yaw 0 → cam at `-y`; 90 → `+x`; 180 → `+y`; 270 → `-x` looking `+x`.

**`globalScaling` scales prismatic joints but not revolute.** PyBullet multiplies prismatic
joint limits/positions by `globalScaling` (0.75), leaving revolute untouched. Pre-scaling the
MuJoCo goals silently shrank tasks: `slide_cabinet` 0.37 → 0.2775, *below* `BONUS_THRESH=0.3`,
so it reported `success=True` at `t=0`. **Fix**: `tasks.py` stores goals in **unscaled MuJoCo
units**; measured prismatic positions are converted back via `unscaled()` before comparison.
Start errors now match MuJoCo exactly (microwave 0.75, slide 0.37, hinge 1.45, light 0.6918,
top burner 0.92, bottom burner 0.88).

**Link frame origins are not where the geometry is.** Many kitchen links have origins metres
from their meshes (`slidelink_1` origin `[0.585, −0.031, 1.95]` vs AABB centre
`[0.528, 0.106, 1.95]`; all slide links share one origin). `_target_link_position()` therefore
returns the **AABB centre**, and every task targets a real handle link:
`microdoorroot_1`, `slidelink_1`, `hingerightdoor_1`, `lightswitchroot`, `knob 1_1`, `knob 3_1`,
`Burner 2_link`.

**Upstream has zero physics setup** — no `changeDynamics`; all 14 movable joints carry only
`damping="1.0"`, `effort="0"` (⇒ zero-force default motors ⇒ free-swinging joints), and URDF
masses come from mesh volume at absurd density (cabinet doors 20–45 kg, microwave door 10 kg,
counters 4442 kg). Before tuning, knobs moved 18 % of their travel per second and the slide
cabinet 26 %. `tune_physics()` adds `JOINT_DAMPING` (0.1 doors / 0.02 knobs), re-masses only
the *movable* links (fixed links' mass never enters the dynamics), and sets handle friction.
Result: 100 % of travel under 4× resting force, zero drift over 600 steps on all 9 joints.

**Kettle.** Was invisible — the Panda's start pose parked the gripper directly on top of it at
Burner 3 (back-right). Moved to `Burner 2_link` (front-left, in *front* of the arm ⇒ no
occlusion) with a Burner 4 goal; start error 0.333 m. MuJoCo's 0.3 threshold would be
near-trivial for a 0.33 m move, so the kettle uses `POSITION_SUCCESS_THRESHOLD = 0.12`. Its
URDF mass was 10.2 kg (the Panda's payload is 3 kg) → retuned to 1.0 kg.

**`RESET_EEF` bug (found by the IPC audit).** Re-home targets `robot.ee_start_position`, which
was the repo default `[0.0, 0.6, 0.55]` — **below the kitchen counter** — so re-homing drove the
arm through the cabinetry. `configure_robot_pose()` now also sets `config.ee_start_position`
(`[0.35, 0, 1.55]`: IK error 0.002 m, 0 contacts, task state undisturbed). This also matters for
`EXECUTE_TRAJECTORY`, which expresses every orientation relative to `ee_start_orientation_e`.
`SimEnvBase.get_ee_start_pose()` exposes the same pose so `run_sim_demo` agrees with production.

**`run_sim_demo` ordering.** It used to call `configure_robot_pose()` *after* `load()` while
production calls it *before* — which silently changed the door's camera framing and would have
loaded the Panda on the floor for the kitchen. Now fixed to the production order; its
door-specific debug blocks are gated on the active sim-env.

**Test-process gotcha.** The env runs in a child process, so `config` mutations made by
`configure_robot_pose()` are invisible to the parent. Tests must assert against the sim-env
constants, not `config.*`.

</details>

#### Tests

| Test | Covers |
|------|--------|
| `tests/test_2d_pixel_coords_to_3d_world_coords.py` | Parametrized over `door` + all 7 kitchen tasks. Runs the **production** path (`env.Environment` → `Robot.get_camera_image` → `utils.project_3d_world_pos_to_2d_pixel` → `utils.get_world_point_world_frame`) against ground-truth link positions. Two-tier assertion: reprojection round-trip ≤ 1 px always; distance-to-target ≤ 0.12 m **unless** the depth sample is ≥ 0.05 m nearer the camera than the target (occlusion), in which case the task must be listed in `KNOWN_OCCLUDED_TASKS`. Kitchen: 7/7 at 2–5 cm, 0 px. |
| `tests/test_franka_kitchen_ipc.py` | Walks every IPC message for kitchen semantics: handshake (coords + task state + EEF above the counter), `CAPTURE_IMAGES` (head cam on `-x`), `RESET_EEF` (re-home above the counter — this is the assertion that caught the bug above), gripper commands, `EXECUTE_TRAJECTORY`, `ADD_BOUNDING_CUBES` / `ADD_TRAJECTORY_POINTS` / `GET_ROBOT_STATE`. Passes `robot = "sawyer"` deliberately, to prove the sim-env forces franka. `TestKettleHeldAcrossSubtaskBoundary` grasps + lifts the kettle (no LLM), then runs the subtask-boundary path (`log_world_state` + `_build_main_prompt`) and asserts the next prompt says the gripper is CLOSED and the kettle stays in hand through a 20 s idle (the review window, plain contact physics), that a `pour_pose` tilt is recorded as `max_tilt_since_close`, then that `open_gripper` drops it. |
| `tests/test_kettle_mug_water.py` | `kettle_mug` particle water (headless, no robot): an upright kettle releases nothing; a kettle fixed tilted with its spout over the mug releases all 40 particles, ≥80 % land inside, and `check_success()` passes. |
| `tests/test_kettle_mug_genesis.py` | Genesis `kettle_mug`: `count_water` mug/kettle/outside classification (numpy, runs anywhere) + a scene test (skipped unless `genesis` imports; run in vlm_genesis with `python -m unittest tests.test_kettle_mug_genesis`, ~90 s) that builds the SPH scene and asserts all water rests in the kettle and no success. |
| `tests/test_franka_kitchen_head_camera.py` | 21 tests (3 × 7 tasks). Scores head-camera framing with `tests/tools/tune_kitchen_head_camera.py`: target must be in frame, ≤ 15 % occluded by the arm, ≤ 0.35 off frame centre and ≥ 60 px. Guards against the arm creeping back in front of a target when camera params are touched. |

`KNOWN_OCCLUDED_TASKS = ["door"]`: in the door scene's head view a free-standing pole sits
between the camera and the handle, so the depth sample lands on the pole (0.49 m error). This
is **pre-existing** and unrelated to the camera fix (the rendering path never changed); it is
asserted so it cannot silently spread to other tasks.

---

## 12. Skills (lazily-loaded `SKILL.md` know-how)

Deep, task-specific procedures live in `prompts/skills/` instead of the always-on prompt.
Each agent sees only the **names + descriptions** of skills matching its scope (~50-100 tokens
each) and pulls the full text in with `load_skill(...)` only when it decides the skill applies.
The loaded text then sits in the conversation exactly as if it had been part of the prompt.

Format: the `SKILL.md` open standard (agentskills.io — Claude Code / Copilot / Gemini CLI),
with one repo-specific addition: a **mandatory `scope`** key.

**Three disclosure levels**

| Level | Content | Loaded when | Cost |
|---|---|---|---|
| 1 — index | `name` + `description` of scope-matching skills | every turn, in the system prompt | ~50-100 tok/skill |
| 2 — body | the full `SKILL.md` markdown | `load_skill("<name>")` | on demand |
| 3 — resources | `references/`, `scripts/`, `assets/` files | `read_file("<name>/references/x.md")` | on demand |

**Scope: two independent catalogs.** `scope: planner | subtask | both` decides which agent the
skill is listed to. Discovery greps the frontmatter head for `scope` **before** parsing YAML,
so a subtask skill's description never reaches the planner's context, and vice versa. The grep
is lenient (indentation, quotes, case, CRLF, key order), but the key itself is required.

**Flow**

1. `init_agent` → `resolve_skills_root` discovers both catalogs once and stores `ctx.skills_root`.
2. `execute_task` creates a per-subtask `SkillSession("subtask")` on `task.skills`;
   `run_plan` creates a per-command `SkillSession("planner")`.
3. The session's `index_text()` fills `[INSERT SKILLS]` (catalog) and `[INSERT SKILL TOOLS]`
   (tool docs) in `MAIN_PROMPT` / `PLANNER_PROMPT`. Both render to `""` when no skill matches.
4. The LLM emits ```` ```python load_skill("open-door-cabinet-drawer") ```` and ends its turn.
5. The body is buffered on the session (**not** printed) and appended verbatim to the next user
   turn by `execute_python_blocks` / `_run_planner_code_blocks`.
6. On a failed attempt, `handle_task_failure` rebuilds the conversation from scratch — so
   `loaded_block()` re-injects everything the task had loaded (**sticky**), under a
   "SKILLS LOADED EARLIER" header.

Shipped skills: `open-door-cabinet-drawer` (subtask — handle location, gripper pose, lever
unlatch, hinge arc vs lateral slide vs drawer pull, retry triage) and
`clear-occluders-before-manipulation` (planner — occlusion decomposition, dependency-first
ordering, arm self-occlusion). Authoring guide: `prompts/skills/README.md`.

<details><summary>Code-level details</summary>

**`skill_registry.py`**

| Function | Behaviour |
|---|---|
| `discover(root, scope, logger)` | Globs `root/*/SKILL.md` and `root/*/*/SKILL.md`. For each: `_read_head` reads at most 8 KB (up to the closing `---`), `_SCOPE_RE` prefilters on scope, then `_parse_head` + `_validate`. Dedups by name, caches per `(root, scope)`. |
| `_SCOPE_RE` | `^[ \t]*['"]?scope['"]?[ \t]*:[ \t]*['"]?(planner\|subtask\|both)['"]?[ \t]*\r?$` with `re.I\|re.M`. Non-matching files are dropped **without** parsing YAML or touching the description. |
| `_parse_head` | `yaml.safe_load` → retry with unquoted values quoted → `_regex_fallback` (regex extraction of `name`/`description`/`scope`, reassembling `>` block scalars). Frontmatter cosmetics never lose a skill. |
| `_validate` | `scope` ∈ {planner, subtask, both} (else skip); `name` `[a-z0-9-]`, ≤ 64 chars, falls back to the directory name on mismatch; `description` required, truncated at 1024 chars. |
| `render_index` | `<available_skills><skill><name/><description/></skill>…` — or `""` when the list is empty. |
| `read_body` | Strips frontmatter, wraps in `<skill_content name="…">`, appends a `<skill_resources>` listing of `scripts/references/assets/prompts` files, truncates at 60 k chars. |
| `resolve_in_root` / `read_resource` | `realpath` sandbox: rejects `..`, absolute paths outside the root, symlink escapes, directories and missing files. |

**`SkillSession`** — per-agent state: `index` (scope-filtered), `loaded` (name → body),
`pending` (buffer). `load_skill` validates the name against the index (unknown → prints the
valid names, no exception, so the block does not abort), dedups (already-loaded prints a
notice and injects nothing), and buffers the body. `read_file` does the same for level-3 files.
`drain_pending()` is consumed by the exec loops; `loaded_block()` feeds retry prompts;
`exec_locals()` returns `{load_skill, read_file}`.

**Why buffering instead of printing.** `execute_python_blocks` drops captured stdout of
2000+ chars (`if s != "" and len(s) < 2000`). A printed skill body would be silently swallowed
and the LLM would carry on *believing* it had the instructions. Skill text therefore never goes
through stdout: the tool prints one confirmation line, and the text is appended to the feedback
after the print/error sections, behind `SKILLS_FEEDBACK_HEADER`.

**Planner loop interaction.** `run_plan` only re-runs scene perception when the turn actually
executed a subtask (`len(planner.subtask_results)` grew). A `load_skill`-only turn changes
nothing in the world, so perception is skipped and the previous analysis still stands.

**Tests** — `tests/test_skill_registry.py` (21 tests): scope isolation in both directions
(including "the subtask description string is absent from the rendered planner index"), the
lenient prefilter variants (indented / quoted / upper-case / CRLF / no opening fence / key
order), invalid-skill skipping, name-vs-directory mismatch, malformed YAML recovery, category
subdirectories, body/resource wrapping, `load_skill` dedup + unknown-name output, sandbox
escapes, prompt wiring (index, tool docs, sticky block, and clean prompts when disabled),
`IN_CONTEXT_EXAMPLE` still always-on, the moved command-history seed file, and the >2000-char
body surviving the feedback path.

</details>

---

## 13. Rollout tracking (gripper + affordance objects in 3D)

**Problem.** During trajectory execution nothing checked that the manipulated object stays
attached to the gripper. A dropped pickup or a lost door handle was only discovered
post-hoc by the VLM reviewer, after the whole subtask had run.

**What it does.** With `--tracking`, a simulated camera clock (`--track-camera-fps`, 30 by
default, in sim time) drives per-camera 2D tracks, a fused 3D world point per object, the
gripper's FK pose, and a monitor verdict - on every camera frame, whether or not the robot is
moving. The tracker's compute is charged as sim-time latency, so a result (and an abort) only
takes effect when a real robot would have it (`tracking/realtime.py`). A monitor that returns
`abort` stops the trajectory mid-flight and fails the subtask with a reason, feeding the
existing retry path.

### Flow

```
subtask LLM:  detect_object(...)  →  track_objects(targets=[...], monitor=...)
                                          │  IPC START_TRACKING (opcode 23)
                                          ▼
                          env.py  →  tracking.session.TrackingSession
                                          ▲
Robot.step_env_and_record ──every physics step: session.tick(sim_time)──┘
      │                      (camera clock -> capture_camera_view -> compute -> publish at t+latency)
      ├─ providers/trackers/*      2D points per camera
      ├─ tracking/geometry.py      deproject + weighted fuse → world point
      ├─ tracking/health.py        health score → cross-camera re-seed decision
      ├─ tracking/report.py        TrackFrameReport → track.jsonl + in-memory
      └─ tracking/monitor.py       monitor(state) → ok | warn | record | abort
                                          │
                     abort → EXECUTE_TRAJECTORY returns early → api._handle_tracking_abort
```

Tracking runs **inside the simulator process** where the cameras, depth buffers and robot
state already live, so there is no per-frame IPC. Only start/stop/report cross the pipe.

### Key points

- **Two cameras, cross-camera bootstrap.** The head camera sees the object from the start
  (that is where `detect_object`'s world points come from); the wrist camera usually cannot.
  Each frame the fused world point is projected into every camera, and a camera that passes
  the depth/occlusion test gets its tracker seeded — so the wrist camera joins the track by
  itself, partway through the reach.
- **Continuous repair, not just first-sight.** Four re-seed triggers, in priority order:
  `unseeded` → `jumped` → `lost` → `low_confidence` (N consecutive frames while another
  camera is healthy) → `disagreement` (per-camera world points >`track_disagree_m` apart, and
  only when the winner is clearly healthier, to avoid ping-pong). Each camera has a re-seed
  cooldown.
- **Never re-seed onto the occluder.** A re-seed is applied only when the donor's world point
  is actually imaged by the receiving camera. Depth *closer* than expected by more than one
  object thickness means something (the arm) is in between, and the attempt is refused and
  logged instead.
- **Fusion.** Weighted average of per-camera world points; weight =
  confidence × depth validity × 1/z × point support × health. Healthy cameras are preferred,
  and a camera that clearly disagrees with the healthiest one is left out of the average
  (but the disagreement is still reported).
- **Gripper.** FK (`sim.get_link_pose`) is the truth used by invariants. The cameras are used
  only as a cross-check: the FK position is projected and the depth there deprojected, and
  the `discrepancy` is logged — a large value means depth/extrinsics disagree with FK, which
  invalidates every object measurement from that camera.
- **Determinism.** Tracking is off by default and the capture path is untouched when
  inactive, so `tests/golden/**` stay valid.

### The `track_objects` tool

Called by the subtask LLM in the *same* turn as `detect_object` (it reuses those world
points, so it costs no extra turn):

```python
track_objects(
    targets=[{"name": "mug", "world_points": [[x, y, z], ...]}],   # 3-8 stable points
    monitor=attached_to_gripper("mug", max_dist=0.06),             # optional
    track_gripper=True,
)
```

`monitor(state) -> dict` is evaluated **per tracked frame**. `state` is a
`TrackFrameReport`: `frame_idx`, `trajectory_step`, `objects[name].world_point` /
`.points_2d[cam]` / `.visible_cams` / `.confidence`, `gripper.world_pos` (FK),
`gripper.visual_world_pos`, and helpers `state.distance(name, "gripper")` /
`state.is_lost(name)`.

Return `None` / `{"status": "ok"}` | `{"status": "warn"}` |
`{"status": "record", "reason": ...}` | `{"status": "abort", "reason": ...}`.
`abort` stops the trajectory and fails the subtask; `record` flags the frame for the
reviewer; a monitor exception is caught and downgraded to `warn` — a monitor can never
break a rollout. `monitor=None` uses `tracking.monitors.default_monitor()`.

Built-in invariants (injected into the exec namespace, usable directly or as examples):
`attached_to_gripper`, `object_not_lost`, `stays_within`, `moved_at_least`, `combine`
(worst status wins).

<details><summary>Code-level detail</summary>

**`tracking/geometry.py`** — all pixel/world maths, on **metric depth only**
(`sim_adapter.camera_math.depth_to_metric` hides PyBullet's non-linear GL z-buffer vs
Genesis' linear metric depth). `mat4` accepts either a flat 16-element column-major
PyBullet matrix or a 4×4 array (a naive `reshape(4,4,order='F')` of an existing 4×4 would
silently transpose it). Points are `(x=col, y=row)`, origin top-left, NDC y flipped;
`z_eye = -cam_pt[2]` because GL view space looks down −z.
`is_visible` is the strict occlusion test (`|z_rendered − z_eye| ≤ track_occlusion_tol`).
`surface_point` is the lenient variant used for **re-seeding only**: the donor hands over a
point on the surface facing *its* camera, which the receiving camera sees through the
object's own body, so depth up to `track_reseed_self_occlusion_m` closer is treated as
self-occlusion and the tracker is seeded on the *rendered* surface instead.
This module deliberately does not reuse `utils.py`, whose process-global `utils.args` /
`utils.logger` only exist in the agent process.

**`tracking/health.py`** — `score_camera` = confidence × temporal continuity ×
`clip(0.3/z)` × point support, and `0.0` for a camera latched as `jumped`/`rejected`.
`decide_reseeds` returns `[(cam, reason, donor, world_point)]`; the donor is the healthiest
*other* camera above `track_health_min`, else the previous fused estimate (`donor=None`).
`track_health_min` is deliberately far below `track_reseed_conf`: health folds in a 1/z
precision term, so a perfect head-camera track a metre away scores ~0.2.

**`tracking/session.py`** — `on_frame` (interval gating, exception containment, abort latch)
→ `_process_target`: update each seeded tracker → score → provisional fuse → `decide_reseeds`
→ `_reseed` → final fuse. `_reseed` rebuilds a *point set* around the donor point using the
`local_offsets` captured at registration, so multi-point outlier rejection survives.
A camera whose re-seed was decided but could not be applied is marked `rejected`; a camera
whose world point hops more than `track_max_jump_m` between frames is marked `jumped` and
its history is *not* rewritten — otherwise a tracker sitting on an occluder would look
perfectly continuous from the next frame on, with a rising template score.

**Trackers** (`providers/trackers/`) — `PointTracker` ABC: `init(frame, points, obj_id)`,
`update(frame) -> TrackResult(points, visible, confidence)`, `reset()`. `template` (base-cv2
NCC per point patch) is the default because `cv2.TrackerCSRT` lives in
`opencv-contrib-python`, which conflicts with the pinned `opencv_python==4.8.1.78`; `csrt`
is opt-in and prints an install hint. `remote` documents the streaming JSON protocol for a
future server (e.g. CoTracker) and raises `NotImplementedError`.

**`cotracker`** (`providers/trackers/cotracker_tracker.py`) — CoTracker3 via
`torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")`, one predictor per
camera, `cuda:0` when available else CPU (`--tracker-provider cotracker`, `device` kwarg).
The **online** entry point is used on purpose: the offline model needs the whole clip up
front. It consumes a sliding window of `window = 2 * step` frames (16/8 for CoTracker3) and
only emits a prediction every `step` frames, so `update()` returns **the most recent
available prediction** — never an extrapolation — and reports its age in
`TrackResult.meta["stale_frames"]` (`0` = computed from this frame) alongside `fresh`,
`window`, `step`, `flushes` and `device`. Per-point scores are decayed by
`tracker_cotracker_stale_decay` per stale frame so `TrackResult.confidence` degrades while a
camera coasts, which is what lets `tracking/health.py` down-weight or re-seed it. A flush is
not only the newest frame: the window also holds fresh tracks for every frame that arrived
since the previous flush, so a fresh result carries `meta["window_rows"]`
(`points/visible/scores` stacked oldest first, `frames_back` per row; last row = this frame).
`TrackingSession` keeps the last `BACKFILL_VIEWS` (32) views per camera and lifts each row with
**that frame's** depth into `CamTrack.backfill` (`[{"frame_idx", "points_world"}]`,
seed-indexed `(n_seed, 3)`, `nan` = unseen) - a per-frame record for the frames that were
reported stale; the live pose and monitors are not rewritten. `init`
pre-fills the window with copies of the seed frame (`warm_start=True`), so a fresh seed or a
cross-camera re-seed produces a real prediction on the very next frame instead of waiting a
full window; re-seeding drops the frame buffer and the model's online state (re-running the
`is_first_step` pass with the new queries) but **keeps the loaded weights**. Points whose
visibility falls below threshold, or that leave the image, come back `visible=False` with
score `0`. The first run downloads the checkpoint (~97 MB) into `TORCH_HOME` (default
`~/.cache/torch`, outside the repo); afterwards keep `TORCH_HOME` pointing at that directory and the
provider runs offline. Without network *and* without a cache the factory raises an
actionable error naming `TORCH_HOME` instead of a hub traceback. The forward pass runs under
fp16 autocast on CUDA (`config.tracker_cotracker_fp16`). Measured on an RTX A1000 (4 GB,
torch 2.0.1+cu117, 320×240 input): 0.223 s per window flush in fp16 (0.376 s fp32; ~6 s for
the first, cuDNN warm-up - not charged as latency), ~0 ms on the frames in between, sub-pixel
accuracy on a fresh flush. In the real-time model it is a *queueing* tracker (it must see
every frame): with 2 cameras at 30 fps the A1000 cannot keep up (results age to 1.5-2 s);
at 10 fps it keeps up (age ≤ 0.6 s). See `docs/plans/3d_tracking.md` §12.

**`klt`** (`providers/trackers/klt_tracker.py`) — pyramidal Lucas-Kanade
(`cv2.calcOpticalFlowPyrLK`, `track_klt_win` 21, `track_klt_levels` 3) with a forward-backward
check (`track_klt_fb_max_px` 1.0): a point is visible only if tracking it back returns within
1 px. CPU, ~10 ms for 2 cameras × 20 points. Optional; `template` stays the default (§12).

**IPC** — opcodes `START_TRACKING=23`, `STOP_TRACKING=24`, `GET_TRACKING_REPORT=25`.
Because the agent and the simulator are separate processes, a monitor cannot cross the pipe
as a closure: `api._monitor_spec` sends it as **source text** (`inspect.getsource`) or as a
built-in name + kwargs, and `tracking/monitor.py` compiles it on the far side.
`EXECUTE_TRAJECTORY` checks `session.aborted` between waypoints and returns a
`{"tracking_abort": True, ...}` payload.

**Output** — `outputs/tracking/<run_id>/track.jsonl` (one `TrackFrameReport` per line),
`summary.json` on stop, and a one-paragraph `describe()` printed back to the agent.

**Config** (`config.py`, `--- Rollout tracking ---`) — `track_interval`, `track_patch_half`,
`track_search_scale`, `track_occlusion_tol`, `track_reseed_self_occlusion_m`,
`track_depth_min/max`, `track_point_conf_min`, `track_reseed_conf`, `track_health_min`,
`track_reseed_patience`, `track_reseed_cooldown`, `track_disagree_m`, `track_max_jump_m`,
`track_lost_patience`, `track_attach_max_dist`, `track_attach_grace_frames`,
`tracker_cotracker_variant/_device/_torch_home/_vis_threshold/_stale_decay/_fp16`,
`track_camera_fps`, `track_latency_mode`, `track_latency_profiles`, `track_period_s`,
`track_buffering_providers`, `track_klt_win/_levels/_fb_max_px`, `track_kf_ref_hz`.

</details>

<details><summary>Tests</summary>

- `tests/test_tracking_unit.py` (39, free) — geometry/fusion maths, the re-seed policy on
  synthetic low-confidence and disagreement cases, the monitor contract, the built-in
  invariants, and the tracker providers on synthetic images. No simulator.
- `tests/test_cotracker_tracker.py` (26 free + 1 gated) — the CoTracker provider driven by a
  *fake* predictor (`model=` kwarg): ABC conformance, the window/staleness contract, the
  per-flush `window_rows`, score
  decay, visibility → lost, points leaving the frame, re-seed (online state restarts, weights
  are kept) and the `TORCH_HOME` error message. Skipped wholesale without torch. The real
  checkpoint test runs only with `COTRACKER_REAL_TEST=1` (~50 s on CPU, ~10 s on `cuda:0`).
- `tests/test_realtime.py` (24, free) — the real-time model: latency modes/profiles, the
  camera clock, drop vs queue policy, deferred publish and abort in the session, Kalman time
  units, windowed-tracker backfill lifted with each row's own frame depth, and the harness's
  real-time loop (lock-step equivalence at camera fps = motion rate).
- `tests/test_klt_tracker.py` (5, free) — the KLT provider: translation accuracy, one row per
  seed with dead slots, forward-backward rejection.
- `tests/test_tracking_pybullet.py` (5) and `tests/test_tracking_genesis.py` (5) — **no LLM,
  no agent, no IPC**: a real `TrackingSession` against real head/wrist renders, with the
  object moved directly through `SimAdapter.set_base_pose` so every frame has an exact
  ground truth. Both suites share every assertion via
  `tests/tracking_scenario.TrackingScenarioMixin`, so they cannot drift apart; only the boot
  differs. They assert: metric depth round-trips to the object; fused world coordinates
  follow a scripted motion (median error < 4 cm); the wrist camera is seeded *late* and from
  the head camera; blinding the head camera re-seeds from the wrist one, never onto the
  occluder, and the object survives the blackout; and a detach trips `attached_to_gripper`
  into `abort`.

```powershell
python -m pytest tests\test_tracking_unit.py tests\test_tracking_pybullet.py -q
& $env:USERPROFILE\.conda\envs\vlm_genesis\python.exe -m unittest tests.test_tracking_genesis
```

The Genesis run is the evidence that the geometry is simulator-agnostic: it renders linear
metric depth where PyBullet renders a non-linear GL z-buffer, and every assertion still
holds. `tests/test_tracking_genesis.py` imports `utils` best-effort because `vlm_genesis`
has no `shapely` and nothing on the tracking path needs it.

</details>

---

## Changelog

- **Wrist-turn cap while holding + guard jam rules** (§7): with the gripper closed, `execute_trajectory`
  also caps wrist rotation (`CLOSED_GRIPPER_MAX_ROT_SPEED` = 1 rad/s, shortest way round). An
  uncapped 270° wrist spin had flung a held USB plug. A jam now needs the hand to stall (it moved
  < 1.5 cm over the streak) and to lag behind the command (≥ 1 cm). A decaying press preload or
  an in-place wrist turn no longer reads as a jam.
  Touch skill: a contact > 5 mm above the located part means the fingers hit its support, so
  re-locate from above before grasping.

- **Opt-in contact guard + guarded pull** (§7): `guard_motion("hold"|"push"|"off", on_trip="return")`
  lets LLM code react to a slip/jam (verdict with last-held point and tracking re-acquire after a
  0.5 s settle); `guarded_pull` opens a grasped door/drawer in guarded steps and corrects a wrong
  hinge side or a slip without an LLM call. Plan for fast-VLM pointing: `docs/plans/fast_vlm_feedback.md`.

- **Grasp-slip guard** (§7, `touch/slip_guard.py`): trajectories stop the moment a held part
  slips out (width), is lost by the tracker, loses its load with the fingers closing in, or jams
  against the motion (sustained force). The attempt fails with detailed feedback (where, which way,
  how hard it resisted) instead of the arm arcing on through the air. Door harness: `--arc-wrong`.

- **Measured hand rotation in robot state and prompt** (`env.py`, `api.get_robot_state()["rotation"]`,
  `agent_runner.ee_rotation_text`): the main prompt used to hard-code "rotation 0", so a part
  picked at rotation ±1.571 was turned 90° before insertion (root cause of every failed LLM USB
  run). The prompt now states the measured top-down yaw and, when holding, "keep this rotation".
- **Door:hidden perception/planner fixes** (`docs/status/open_door.md`): hinge = the edge farthest
  from the handle (no left/right guesses); occluders are separate objects, never merged into the
  target; clearing subtasks end by returning the hand to their start pose (not "up / toward the
  base", which folded the arm).
- **Rollout packages** now include `perception/` (head scene images + per-step affordance-point overlays).

## Active vision: occlusion, close-up evidence, and moving targets

The [active-vision skill](prompts/skills/active-vision/SKILL.md) selects viewpoints from
measured geometry and the missing evidence, not from a fixed scene script. `inspect_views`
uses the measured camera pose and target projection to gate each snapshot, then sends the
image to the configured VLM reviewer only for eligible, unmet goals. Reuse the scan ID
for the same stationary target to keep accepted photos, skip previous views, and preserve
the original deadline and view limit. This handles top plus side inspection without
calling the reviewer again after both pass.

Use `watch_target` to reacquire a distinct object that may move into an observed region.
It samples the same stationary camera without commanding arm motion and returns fresh,
timestamped RGB-D candidates. An ambiguous frame breaks continuity; a measured displacement
between successive detections is evidence, not continuous tracking. For the latter, use
the existing `--tracking` path during trajectories. All scans stop between calls when their
budget expires; use an external watchdog for an in-flight call that stops returning.

## Plug insertion: pickup, in-hand tip, and seating

See [Plug insertion flow](docs/plug_insertion_flow.md) for states, examples, and recovery.

1. **Scan the fixed device before pickup.** Use `scan_opening(..., inspection_only=True)`
   with an empty open hand. Confirmation requires two distinct views, not all sides.
   Keep the same descriptions and width to reuse the confirmation after pickup.
2. **Find and pick up the plug.** Head-camera pointing is a coarse search center, not a
   grasp target. Use one close wrist RGB-D view to locate the housing and its two opposing
   short-axis surfaces. Reuse that frame for all queries. For example, if the housing is
   visible but the stand hides the tip, plan the pinch from the housing; take a second
   pre-grasp angle only if it can resolve a missing observation needed for that pinch.
   When the housing top is measurable by guarded touch, use top minus half the estimated
   housing height for the fingertip target. Convert that target with
   `fingertip_to_command_pose` before generating a trajectory, then check the measured
   fingertip position before closing. Do not use the top of a bounding box that may
   include the stand.
3. **Check the pickup, then resolve the held tip.** After closing, a short lift and a stable
   jaw gap are measured evidence. The reviewer determines whether the intended plug left
   its support and stayed held. A good pickup can return `insertion_ready=False` if the
   camera cannot distinguish its tip. Keep the plug held. In the next subtask take one
   useful fresh RGB-D view of the held plug, not another blind pickup.
4. **Seat.** If the task starts with a verified plug already held and has no cached
   confirmation, a held scan remains available. An interrupted scan retains its inspected
   views and candidate-specific refinement budgets. For a low chassis, fit the low horizontal band while keeping
   taller returns as obstacles, then check direct, perimeter, and raised routes against
   the measured cloud and flange reach. A cropped laptop side is unknown, not evidence
   that no port exists. `grasp_recheck_required` means a jam stopped motion but the
   jaw gap still indicated a hold. Keep the jaws closed, retreat on a checked path
   with the guard enabled, and reacquire both held landmarks before restoring
   insertion readiness. Seat only a confirmed opening: guarded
   contacts beside it check alignment and actual pad clearance, then reactive tactile
   search corrects residual error. `grasp_unavailable`, `tool_offset_mismatch`, and
   `search_exhausted` are distinct failures, not permission to move the device.

<details>
<summary>Exact connector-grasp checks, tolerances, and examples</summary>

Examples illustrate relative geometry in millimetres, not scene-specific targets.
The observation uncertainty `u` defaults to 3 mm. The independent
`GRASP_JAW_DRIFT_M` threshold defaults to 3 mm.

| Check | Rule, example, and interpretation |
|---|---|
| Plan input | Opposing points must be finite XYZ, and their separation must exceed `2u`. At default uncertainty a 5 mm span is unresolved, but a 15 mm span can be used. This does not prove both points are on the plug; one might be on the stand. |
| Measured closure | A finite jaw width, measured pose and closing-axis data, and a closed gripper reporting a hold are required by `check_grasp`. For example, a stalled 15.8 mm gap means the jaws encountered something, not that it was the plug. Pickup completion also requires a stable measured hold and actual motion before VLM review. |
| Width and axis | Warn if gap differs from the observed span by more than `2u`, or if the measured closing axis differs by over 20° (either axis sign is valid). A 15.8 mm gap vs a 9.7 mm estimate is a warning; recheck the points before regrasping. A reliably measured 15 mm housing vs a 34 mm gap is strong evidence of the wrong grasp. A 5 mm transverse pointing error across a 15 mm span can already create about 18° of axis error. |
| Height and XY | Warn on vertical error over `u` or horizontal error over `2u`. A touch at 58 mm and 10 mm housing height imply a 53 mm target, but a 3 mm tolerance should not veto pickup based on uncertain RGB-D alone. Errors of 4 mm in X and 5 mm in Y combine to 6.4 mm, not 5 mm. |
| Optional pre-lift clearance | If requested, tip projection perpendicular to the jaws in XY should exceed clearance plus `u`. For 8 mm clearance and 3 mm uncertainty, 12 mm passes and 11 mm does not. This is a closure warning, not a device-face clearance test. The closure check returns the first applicable warning. |
| Short motion and slip | Connector verification requires net travel of at least 9 mm and no more than 10° orientation change. Above `max(60 mm, 2 × observed span)`, it warns but still evaluates the current plug and tip. For a small plug a straight 20 mm lift is preferred; 5 mm fails and 70 mm warns. Gap change from closure must be no more than `GRASP_JAW_DRIFT_M`: 15.6 → 15.8 mm passes, 15.6 → 12 mm fails. Stable gap doesn't rule out pivoting, which is why pickup still receives visual review. |
| Supported part followed | Connector pickup does **not** hard-match two housing clicks across the lift. A 20 mm lift followed by a 13 mm shift in reported center could mean the second click landed on a different part of the same housing. The reviewer looks for the plug visibly leaving its support and remaining held. |
| In-hand tip | One fresh held view must supply distinct housing and tip points separated by **more than `2u`**, with the housing within the larger of measured gap and observed span plus `u` from the fingertips, a known top-down orientation, and a housing-to-tip axis within 15° of horizontal (the seating helper's limit). A duplicate or implausibly steep pair is unresolved for seating, not slip. The housing-to-tip vector specifies direction; fingertip-to-tip offset is computed separately. No exact pre/post tip match is required. |
| Live handoff and seating | Opening/reclosing or losing the hold invalidates the record. A grip with both live tip direction and offset is eligible for guarded seating, not guaranteed clearance. For example, if the planned depth plus pad reach requires 19 mm, a guarded-contact estimate of 17 mm blocks seating even if the image initially suggested 22 mm. |

Use `check_grasp(g, for_insertion=True)` and
`verify_grasp(g, held_center, held_tip, for_insertion=True)` for connectors. `ok` on the
latter means the measured test motion and hold passed; `tip_status == "ready"` means both
in-hand tip fields were recorded. If only the tip was missing, after a fresh held view use
`verify_grasp(None, held_center, held_tip, for_insertion=True)` to update the same live
grasp. For held-object queries use `include_held=True` and reuse the same capture. If the
gripper occludes the wrist view, use `camera="head", zoom=4, capture=False` to query the
missing landmark from the existing calibrated fixed RGB-D view. You can combine one
landmark from each camera when they share the same capture. Generic handle verification
keeps its stricter before/after feature check.

</details>

**Example command** (Genesis, planner on; launch with an external wall/spend watchdog):

```powershell
python main.py -r franka --sim genesis --task usb --touch -lm copilot-claude-sonnet-5.5 --reasoning-effort medium --planner-perception-vlm copilot-gpt-6.1-terra --wrist-pointing-model copilot-gpt-6.1-terra --review-provider vlm:copilot-gpt-6.1-terra -c "Pick up the USB plug and insert it into the laptop's USB port."
```

### Tactile search: edge finder

- **USB insertion by touch: edge finder** (`touch/insertion.py`, `docs/status/usb_insert.md`):
  the wrist camera locates the port only to a few mm, but a USB-A tip needs ±0.25 mm. During the
  line sweep, a push that is blocked yet still sinks ≥ 0.4 mm is a *partial catch*: the tip
  centre is on a side edge of the opening. Two catches about one opening width apart (9–16 mm)
  bracket the port, and their midpoint is the port centre to within ~0.3 mm. Next, a small
  column raster (±0.9 mm along × ±4.5 mm across) finds the height. So the port is located
  by touch, not the camera. Fewer sweep rows are needed. A sideways **seat check** (2 mm push;
  a seated plug can't move) turns a false "seated" from an in-grasp slip into `slipped`.

- **Execution limits** (§5): hard caps on planner iterations, subtask attempts, turns, code-block
  actions and churn, identical moves, and a learned per-task attempt timeout.

- **Rollout packaging for killed runs** (`helpers/rollout_report.py`): clips are written only
  when an attempt ends. Killed or timed-out runs now get `videos/*_attempt_<s>_<e>_unfinished.mp4`
  built from the trajectory frames, e.g. the USB insertion attempts.

- **Door-hidden analysis** (`docs/status/open_door.md`): after the occluding pole is removed,
  the arm parks in front of the lever. Segmentation then sees only the hub, the VLM ranks the
  hub point first, and the hinge prior names the wrong edge. Grasps at the hub always slip. See
  the status doc for the comparison with the plain door and the recommended fixes. Fixed: the
  trajectory caption no longer leaks into perception or wrist-locate images (`robot.py`).

- **gpt-6.1-terra as default perception + reviewer; review and agent-loop fixes** (§2, §7):
  terra matched gemini on door, door:hidden, grasp, slide_cabinet and kettle at lower cost.
  Change-aware key frames for image-only reviewers; the final attempt is reviewed; turn
  guards end attempts the LLM never closes; `execute_trajectory` speed caps (gentle pour:
  598/624 particles in the mug, 10 spilled). Status: `docs/status/open_door.md`,
  `kettle_mug_pour.md`, `usb_insert.md`. Slides: `.github/skills/slidedeck-update`.

- **Measured pull proprioception in review and retry** (§7): a reviewer false positive on
  `franka_kitchen:slide_cabinet` (the hand pulled a sliding panel straight out and nothing
  moved) is now vetoed using arm and gripper measurements. Retries switch to an untried
  direction (sideways first), or keep a direction that did move the part and re-grasp the
  handle where it now is.

- **`--images-root DIR`**: overrides `config.images_folder` (default `./images`) so 2+
  concurrent runs on the same checkout write images/videos/trajectory frames to isolated
  folders instead of clobbering each other. Also honors `$IMAGES_ROOT` env var; the CLI
  flag is read from `sys.argv` before `config` is imported so every module — including
  ones that do `from config import <path>` at import time — sees the override.

- **Rollout tracking of the gripper + affordance objects** (§13): 2D tracks on a 30 fps
  sim-time camera clock with sim-time latency (`tracking/realtime.py`) in
  both cameras, fused into 3D world coordinates, with an LLM-authored (or built-in)
  invariant that can abort a sub-task mid-trajectory instead of waiting for the post-hoc
  reviewer. Runs sim-side to avoid per-frame IPC; monitors therefore cross the pipe as
  source text or a built-in name, not as closures. Off by default, so no golden moves.
  The two no-LLM integration suites (PyBullet + Genesis, sharing one scenario mixin) found
  four real defects that unit tests could not: cross-camera re-seeding refused its own donor
  point as "occluded" because that point sits on the face turned away from the receiving
  camera (hence `geometry.surface_point`); the donor filter reused a *confidence* threshold
  on a *health* score that folds in a 1/z term, so a perfect head-camera track was never
  allowed to donate (hence `track_health_min`); a tracker that latched onto an occluder kept
  a rising template score and was still fused in, tens of centimetres off (hence the
  `jumped`/`rejected` latches and disagreement-aware fusion). `SimAdapter.set_base_pose` was
  added so scripted scenarios can move objects directly in either simulator.

- **Side (horizontal) gripper approach for vertical handles** (§7): poses may now be len-6
  `[x,y,z,roll,pitch,yaw]` as well as the historical len-4 `[x,y,z,rotation]` — **length is
  the only discriminator**, and the len-4 path is byte-identical to before, so no existing
  task can drift. The LLM never writes Euler angles: it either writes the plain
  `[x, y, z, rotation]` list it always wrote, or calls the one injected `side_grasp_pose`
  builder — and the rule for *when* to switch
  is confined to the door/cabinet `SKILL.md` (§2b), with **`main_prompt.py` left untouched**,
  so plain tabletop tasks see a byte-identical prompt and never see the
  extra DOF. Both sims are covered by one branch in `env.py` (Genesis reuses
  `run_simulation_environment`). Fixed on the way: `Robot.move` applied its gripper depth
  offset along world −Z, a top-down-only assumption that pushed side-approach targets below
  the handle; and the orientation-convergence check was found to be **dead code** (it
  compares a pitch of `pi` against an `asin` result clamped to ±pi/2) — now isolated in
  `_orientation_reached` behind `config.use_quat_orientation_convergence`, default off
  because enabling it would shift every golden fixture. Tests: `tests/test_side_approach.py`
  (25, free), opt-in `tests/test_side_approach_e2e.py` (drives the real env subprocess and
  opens `franka_kitchen:slide_cabinet`), and `tests/tools/prompt_decision_probe.py`, which
  scores the risk that actually matters — whether the model picks the right approach.

- **Lazily-loaded agent skills** (§12): `SKILL.md` tree under `prompts/skills/` with a mandatory
  `scope` key (planner vs subtask catalogs, enforced by a lenient frontmatter grep before any
  YAML parsing); `load_skill(...)` / sandboxed `read_file(...)` tools injected into both exec
  environments; bodies buffered and appended to the next turn (bypassing the 2000-char stdout
  cap) and re-injected into retry prompts. Added `--skills/--no-skills`, `--skills-dir`,
  `--list-skills`. Nothing was removed from `main_prompt.py` — skills are purely additive.
  Also moved `config/` → `prompts/user_prompts/`.

- **Franka Kitchen sim-env + `sim_envs/` refactor** (§11): PyBullet scene profiles moved out
  of `env.py` into a `sim_envs/` package with a registry (`--task <suite>:<task>`); added all
  7 D4RL `franka_kitchen:*` tasks with per-task cameras, physics tuning, ground-truth success
  and an axis-aligned coordinates prompt. Fixed along the way: a repo-wide camera-pose
  convention bug (wrong reported `camera_position` → corrupted point-cloud cluster selection),
  a `globalScaling` goal-rescale that made `slide_cabinet` succeed at `t=0`, and a `RESET_EEF`
  home pose below the kitchen counter. New/rewritten tests: parametrized pinhole suite over
  door + 7 kitchen tasks, and a full kitchen IPC audit.
- **Measured head-camera framing for all 7 kitchen tasks** (§11): added
  `tests/tools/tune_kitchen_head_camera.py`, which measures arm occlusion exactly by
  rendering each scene with and without the robot and diffing the target link's segmentation
  pixels. The audit found `top_burner` **43 % occluded** and every task pushed off frame
  centre (up to 0.39) by a stray `camera_target_offset`. Zeroing the offsets and re-pitching
  `top_burner` to −20° gives 0 % occlusion and < 0.01 off-centre on all seven, locked in by
  the new `tests/test_franka_kitchen_head_camera.py` (21 tests). The coordinates prompt is
  unaffected: at the pinned yaw, camera-right is `(0, −1, 0)` at any pitch.
: `<base>_attempt_<start>_inf.mp4` →
  `<base>_attempt_<start>_<last_frame_idx>.mp4` (e.g. `rgb_image_attempt_261_410.mp4`).
  `debug/dbg_utils.create_video_from_images` now supports an `{end}` token in
  `output_filename` (and uses it in the default name when `end_idx` is infinite): frames are
  encoded to a temp file and renamed once the last written index is known. Also fixed a
  crash in the no-frames path (`find_available_frame` returns `(None, None)` → the error
  message did `None + 1`), which had been silently swallowed by `build_review_clips`.

- **Fix: stale scene-analysis image (perception saw the world BEFORE the last subtask)**:
  `run_scene_perception` analysed `./images/rgb_image_head.png` as left by the previous
  subtask's `detect_object` — the only capture happened *after* the VLM call, inside
  `convert_2d_point_to_3d_world`. Symptom (log 06/08 18:12): `scene_analysis_head_410.png`
  still showed the grey cylinder in front of the door although `trajectory/rgb_image_410.png`
  showed it already cleared, so the analysis (and the affordance points + the planner's
  attached image) kept describing a removed occluder.
  Fix: `helpers/perception_scene_analysis._capture_fresh_head_image(ctx)` re-captures the
  head camera at the start of every perception run (best-effort; falls back to the last
  image on failure). `API._capture_head_image_and_depth(capture=True)` /
  `API.convert_2d_point_to_3d_world(..., capture=True)` gained the flag, and perception
  passes `capture=False` so the 2D→3D conversion reuses that exact frame instead of
  re-rendering (also guarantees the points match the analysed pixels). The load half was
  split out into `API._load_head_image_and_depth()`.

- **All videos now written to `./images/videos`**: new `config.video_folder` const; every
  clip / full video (`helpers/video_utils.py`) and the generic
  `debug/dbg_utils.create_video_from_images` default output dir point there (previously the
  parent of the frames folder, i.e. `./images`). `common_utils.ensure_image_dirs_exist`
  creates (and, unless `--no-delete-images`, clears) it alongside `images/trajectory` and
  `images/overlay`; the IPC/metaworld tests assert the new location.

- **VLM reviewer takes VIDEO instead of dozens of key frames**:
  - New `providers/llms/message_media.py` — one canonical multimodal message builder shared by
    every provider (`encode_media`, `append_images`, `append_videos`, `append_to_messages`),
    moved out of `azure_openai.py` (which now re-exports it). Video parts use the OpenRouter
    `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,…"}}` shape; Gemini converts
    to `inline_data`, Bedrock raises a clear error (Claude has no video modality — video blocks
    are Converse-API/Nova-only), Azure OpenAI is images-only.
  - `models.model_supports_video(model)` gates it; `run_vlm_review` sends scene image + the 2
    attempt clips when supported, else auto-falls back to the old key-frame path.
    `models.call_llm_cached/_call_llm_provider_wrapper` gained `video_paths`; the
    strip/has-media helpers and prompt logging now cover video parts too.
  - `prompts/review_prompt.py`: `[INSERT MEDIA SECTION]` with `REVIEW_MEDIA_VIDEO_SECTION` /
    `REVIEW_MEDIA_FRAMES_SECTION` variants (+ matching "remaining attachments" sentence).
  - **Perf**: `helpers/video_utils.py` encodes ONLY the current attempt's frames
    (`<base>_attempt_<start>_inf.mp4`) and appends them to `<base>_full.mp4` via
    `ffmpeg -f concat -c copy`. Previously every `task_completed` re-encoded all frames from
    step 0 for both cameras (589 frames × 2, per attempt). The full video is still updated
    before each review so long runs stay inspectable mid-execution.
  

- **Phantom-success fix (multi-block execution + review guards)** — a `door` run removed the
  occluding cylinder, never touched the handle, yet reported success. Three chained defects,
  all fixed:
  - `agent_runner.py` reused one `error` flag for "exception" and "block printed something", so
    a first block that called `print()` **silently skipped the remaining 6 blocks** (all
    `execute_trajectory` calls). The LLM saw only the print output and asserted every step had
    run. Now prints never abort the response, and any genuinely skipped blocks are reported via
    the new `BLOCKS_NOT_EXECUTED_PROMPT`.
  - `run_vlm_review` was called with **0 key frames** (nothing moved → no frames from
    `start_attempt_trajectory_step`), and the reviewer hallucinated a final frame showing the
    door open. It now short-circuits to `success=False` without calling the VLM.
  - `task_completed()` gained a **no-motion guard** (`trajectory_step <= start_attempt_trajectory_step`)
    so a completion claim without any executed trajectory can never be accepted (the planner
    then sees failure instead of a phantom success).
  - New prompt constants in `prompts/print_output_prompt.py`: `NO_TOOL_CALL_PROMPT`,
    `BLOCKS_NOT_EXECUTED_PROMPT`.
  - `execute_task`'s inline `while` loop refactored into `run_task_agent_loop` +
    `execute_python_blocks` / `handle_task_failure` / `continue_task_turn` (see §5 table).

- **Scene analysis + its image given to the reviewer VLM**: `run_scene_perception` now snapshots
  the exact head image it analyzed to `config.scene_analysis_image_path`
  (`./images/scene_analysis_head_{step}.png`, kept out of the trajectory frames) and records it on
  `ctx.scene_analysis_image_path`. `execute_task` threads both the analysis text and that path into
  `TaskState.scene_analysis` / `.scene_analysis_image_path`, and `run_vlm_review` prepends a
  `REVIEW_SCENE_ANALYSIS_SECTION` ("START-OF-ATTEMPT SCENE") to `REVIEW_PROMPT` and attaches the
  scene image **first**, ahead of the key frames. The section states explicitly that the first
  image is *not* a trajectory frame and that all remaining images are the listed key frames, so the
  reviewer has an unambiguous "before" reference. The image budget reserves a slot for it
  (`max_allowed_vlm_images - 1 - 1`).

- **Bedrock opus-5 `'text'` KeyError fix**: `providers/llms/aws_bedrock.py` no longer indexes
  `model_response["content"][0]["text"]`. Newer models (e.g. `aws-eu.anthropic.claude-opus-5`)
  can emit `thinking`/`redacted_thinking` blocks first, so `content[0]` isn't a text block and
  every attempt failed with `unexpected error: 'text'`. New `_extract_text_from_bedrock_content`
  joins **all** `type == "text"` blocks (falling back to any block with a `text` field) and
  raises a descriptive error (with `stop_reason` + block types) when there is genuinely no text.

- **Scene perception extracted to `helpers/perception_scene_analysis.py`**: `run_scene_perception`,
  `_parse_affordance_points_block` and `_process_affordance_points` moved out of `agent_runner.py`
  (which now imports `run_scene_perception` from the new module).

- **Target-object affordance pointing in scene analysis**: perception VLM now also returns a
  ranked JSON block of 4 grasp-affordance points (`AFFORDANCE_POINTS:` marker in
  `SCENE_PERCEPTION_PROMPT`). `run_scene_perception` parses them, converts 2D→3D via new
  `API.convert_2d_point_to_3d_world` (reusing `_capture_head_image_and_depth` extracted from
  `detect_object`), and **replaces the 2D points with 3D world coords** in the scene text.
  Coordinate format branches on `gemini` in `--planner-perception-vlm` ([y,x] 0-1000 +
  denormalize vs [x,y] pixels). Denormalization extracted to importable
  `denormalize_yx_point_to_xy_pixels` in robotic_perception `GeminiBBoxProvider`. 2D→3D map
  stored on `ctx.affordance_points`; green→yellow overlay saved to
  `images/affordance_points_{object}.png`. `task_failure_prompt` advises trying the different
  candidate positions (affordance points + segmentation-bbox) on retry. Toggle with
  `--affordance-points` / `--no-affordance-points` (default on); when off the
  `AFFORDANCE_POINTING_SECTION` is omitted from the perception prompt and no conversion runs.

- **Scene analysis shared with subtask agent**: `MAIN_PROMPT` gains a `SCENE ANALYSIS`
  section (`[INSERT SCENE ANALYSIS]`). The planner's already-computed `run_scene_perception`
  output is forwarded to the subtask agent via `PlannerAPI.scene_analysis` →
  `execute_subtasks` → `execute_task(scene_analysis=...)` and reused across the task's
  attempts (including the otherwise image-less retry turn). Perception is **not** re-run
  inside `execute_task` (one call per planner turn); `--no-plan` runs it once and passes it
  in. Also replaced `getattr(args, ...)` with direct `args.` access in `agent_runner.py`
  (parser guarantees the fields).
- **§6.1 grasp-coord doc**: documented how a box's grasp point/orientation is derived from
  the fitted 3D bounding cube (`cube[4]` top centroid − `bounding_cube_depth_offset`;
  `arctan2` edge orientation; DBSCAN + top-surface cleaning; shapely rotated rect).
- **`--max-planner-iter` (default 4)**: CLI cap on planner LLM turns per command; `run_plan` defaults to `ctx.args.max_planner_iter` (was hardcoded 16).
- **Shared `CODE_BLOCK_CONVENTIONS`**: dedup ```python-block/logger/print/import rules into one `main_prompt` constant reused by `MAIN_PROMPT` + `PLANNER_PROMPT` via `[INSERT CODE BLOCK CONVENTIONS]`; clarifies `logger` is an injected object (not a module) to stop `import logger` errors.
- **Shared exec env per response**: ```python blocks in one assistant/planner response now share a namespace (rebuilt each turn), so later blocks see earlier vars/imports; reset between responses.
- **Empty user-turn fix (Bedrock)**: in `execute_task`'s continuation branch, a code
  block that ran successfully but printed nothing (or printed ≥2000 chars) left both
  `new_prompt` and `_imgs_paths` empty when `ENABLE_EEF_POS_IMAGE`/images are off, so no
  user message was appended and the conversation ended on the assistant turn. AWS Bedrock
  (e.g. Claude Opus 4.8) rejects this with *"does not support assistant message prefill;
  conversation must end with a user message."* Now falls back to `CONTINUE_TASK_PROMPT`
  so the turn always carries user content.
- **Per-subtask perceive→replan**: `execute_subtasks` now runs **only the next subtask**
  then returns; `run_plan` re-runs `run_scene_perception` and re-invokes the planner after
  **every** subtask (not just at batch end / on failure). The planner reevaluates the
  UPDATED SCENE ANALYSIS and can insert prep subtasks (e.g. "move the arm clear of the
  target") between subtasks. Return shape changed to
  `{executed, success, result, remaining}`; `max_iterations` default 8 → 16. Fixes: after
  removing an occluding gray cylinder, the open-door subtask started while the robot arm
  itself occluded the door handle. Prompt/example in `prompts/planner_prompt.py` updated.
- **Scene perception pre-step**: new `--planner-perception-vlm`  `prompts/scene_perception_prompt.py`. Runs on the head
  image before every planner LLM call; its text is injected into the planner prompt's
  `[INSERT SCENE ANALYSIS]` section; `DECOMPOSITION RULES` now reference that section
  instead of the raw image.
- **Merged planner + TaskState split**: single `PLANNER_PROMPT` (+ static
  `RECOVERY_FROM_FAILURE`); `execute_subtasks` (now one-subtask-per-call) replaces
  single `execute_subtask`; unified single agentic `run_plan` loop (removed the two-phase
  JSON parse/recovery-agent path); per-subtask state extracted from `API` into
  `TaskState`; `prompts/initial_plan.py` → `prompts/planner_prompt.py`.
- **Prompt var extraction**: `COLLISION_AVOIDANCE`, `INITIAL_PLANNING_1/2` shared between
  the subtask `MAIN_PROMPT` and the planner prompt.
- **Refactor of `main.py`**: monolithic `__main__` split into
  `init_agent`/`teardown_agent`/`execute_task`/`run_plan` in `agent_runner.py`; slim
  `main.py` entrypoint.
- **Enriched `TaskResult`**: `success`, `attempts`, `summaries`, `messages`,
  `reviewer_reason`, `improvement_steps`, `accepted_without_review` + `as_summary_dict()`.

> When you change behavior, add a dated/summary bullet here and update the relevant section.
