import os
import sys
import argparse
import functools


def _apply_early_images_root():
    """Read --images-root from argv and export it as IMAGES_ROOT before `config` (and
    everything that imports values out of it) loads, so every module sees the override.
    Lets 2 concurrent runs (e.g. 2 copilot sessions on the same checkout) write to
    isolated image/video/trajectory folders instead of overwriting each other's ./images.
    """
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--images-root" and i + 1 < len(argv):
            os.environ["IMAGES_ROOT"] = argv[i + 1]
            return
        if arg.startswith("--images-root="):
            os.environ["IMAGES_ROOT"] = arg.split("=", 1)[1]
            return


_apply_early_images_root()

import config
import segmentation_adapter
from dotenv import load_dotenv
from debug.dbg_utils import init_loguru_logger
from config import OK, PROGRESS, WARNING, FAIL, ENDC
from agent_runner import init_agent, teardown_agent, run_plan, execute_blocks_from_log, query_sim_objects_state
from tracking import session as tracking_session

print = functools.partial(print, flush=True)

load_dotenv()


def _pybullet_task_help():
    """Build the --task help from the sim-env registry so it can't drift.

    Imported lazily and defensively: --help must still work if the sim_envs
    import chain (pybullet, assets) is unavailable.
    """
    try:
        from sim_envs.registry import list_task_ids
        return ", ".join(f"'{t}'" for t in list_task_ids())
    except Exception:
        return "'grasp', 'door', 'franka_kitchen:<task>'"


DEFAULT_LM = "copilot-claude-opus-5.5"
# Per-task (model, reasoning effort) used when -lm / --reasoning-effort are not given.
TASK_DEFAULT_LM = {"usb": ("copilot-claude-sonnet-5.5", "medium")}
# Per-task --wrist-pointing-model default (research/touch/pointing_bench.py: gemini-3.8-flash hit the usb
# port within 5 mm in 57% of wrist views at low effort, 6.5 s/call, vs terra 7-21%, 14-17 s).
TASK_DEFAULT_WRIST_POINTING = {"usb": "or-google/gemini-3.8-flash"}
DEFAULT_SIM = "pybullet"


def _resolve_sim_and_robot(args):
    """``--sim`` defaults to None so an explicit choice is detectable: ``molmospaces:*``
    tasks pick ``mujoco`` (and force ``-r franka``, which api.py branches on in this
    process); every other task keeps the legacy default ``pybullet``."""
    from sim_envs.molmospaces.tasks import is_molmo_task, validate_mujoco_task

    task = getattr(args, "task", None)
    explicit = getattr(args, "sim", None)
    if is_molmo_task(task):
        try:
            validate_mujoco_task(task)
        except ValueError as exc:
            raise SystemExit(f"error: --task {task}: {exc}")
        if explicit not in (None, "mujoco"):
            raise SystemExit(f"error: molmospaces:* tasks require --sim mujoco (got --sim {explicit})")
        args.sim = "mujoco"
        if getattr(args, "robot", None) != "franka":
            print(f"[main] {task}: forcing -r franka (was {getattr(args, 'robot', None)})")
            args.robot = "franka"
    elif explicit is None:
        args.sim = DEFAULT_SIM
    elif explicit == "mujoco":
        try:
            validate_mujoco_task(task)
        except ValueError as exc:
            raise SystemExit(f"error: --task {task}: {exc}")
        if getattr(args, "robot", None) != "franka":
            raise SystemExit("error: --sim mujoco --task grasp requires --robot franka")
    return args


def resolve_task_defaults(args):
    _resolve_sim_and_robot(args)
    if getattr(args, "wrist_pointing_model", None) is None:
        args.wrist_pointing_model = TASK_DEFAULT_WRIST_POINTING.get(args.task)
    if args.language_model is None:
        model, effort = TASK_DEFAULT_LM.get(args.task, (DEFAULT_LM, None))
        args.language_model = model
        if args.reasoning_effort is None:
            args.reasoning_effort = effort
    return args


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Main Program.")

    lm = parser.add_argument_group("language model")
    lm.add_argument("-lm", "--language_model", default=None, help=f"select language model (e.g. copilot-claude-opus-5.5 / copilot-gpt-6-astra via the local `copilot` CLI, azure-gpt-5, or-google/gemini-2.5-flash, qwen4:<host>:<port>). Default: {DEFAULT_LM}, or the per-task default {TASK_DEFAULT_LM}")
    lm.add_argument("--lm-images", action=argparse.BooleanOptionalAction, default=True, help="pass images to LLM prompts (default: True, use --no-lm-images to disable)")
    lm.add_argument("--max-tokens", type=int, default=60000, help="max completion tokens for LLM responses")
    lm.add_argument("--reasoning-effort", type=str, default=None, choices=["xhigh", "high", "medium", "low", "minimal", "none"], help="reasoning effort for reasoning models (OpenRouter, Gemini)")
    lm.add_argument("--perception-reasoning-effort", dest="perception_reasoning_effort", type=str, default="low", choices=["xhigh", "high", "medium", "low", "minimal", "none", "inherit"], help="reasoning effort of the perception VLM calls (scene analysis before planner calls, wrist-camera pointing). Default: low (latency); 'inherit' = --reasoning-effort. The reviewer keeps --reasoning-effort")
    lm.add_argument("--llm-cache", dest="llm_cache_enabled", action=argparse.BooleanOptionalAction, default=True, help="cache LLM responses on disk (default: True, use --no-llm-cache to disable)")
    lm.add_argument("--planner-perception-vlm", dest="planner_perception_vlm", default="copilot-gpt-6.1-terra", help="VLM used for scene perception before each planner call (e.g. qwen4:<host>:<port>); its answer is injected into the planner prompt.")
    lm.add_argument("--wrist-pointing-model", dest="wrist_pointing_model", default=None, help="model for locate_with_wrist_camera pointing only (default: --planner-perception-vlm). 'gpu-molmo' = MolmoPoint on gpu_server ($GPU_SERVER_MOLMO_URL, default tcp://127.0.0.1:8786), or 'gpu-molmo:<url>'")
    lm.add_argument("--review-provider", default="vlm:copilot-gpt-6.1-terra", help="review provider for success verification: 'vlm' (uses main model), 'vlm:<model>' (e.g. vlm:or-openai/gpt-5.5), or 'xmem'")

    simg = parser.add_argument_group("simulator, robot & task")
    simg.add_argument("-r", "--robot", choices=["sawyer", "franka"], default="sawyer", help="select robot")
    simg.add_argument("--touch", action=argparse.BooleanOptionalAction, default=True, help="touch-guided skills (force-feedback insertion via insert_with_touch); active only on simulators with torque control (genesis, mujoco). --no-touch hides the skill and disables the API (default: True)")
    simg.add_argument("-s", "--sim", choices=["pybullet", "genesis", "mujoco", "metaworld"], default=None, help="select simulator backend (default: pybullet; mujoco for molmospaces:* tasks). genesis/mujoco run in their own env; see GENESIS_PYTHON / MUJOCO_PYTHON")
    simg.add_argument("--transport", choices=["auto", "pipe", "ws"], default="auto", help="connection transport override; auto: pipe for pybullet, ws for metaworld")
    simg.add_argument("--task", type=str, default="sawyer_door_v3",
                        help="task/environment name. Metaworld (-s metaworld): the Metaworld env id. "
                             f"PyBullet: a sim-env task id, one of: {_pybullet_task_help()} "
                             "('sawyer_door_v3'/'franka_door' are aliases of 'door'). "
                             "franka_kitchen:* tasks force -r franka. "
                             "MuJoCo/MolmoSpaces: molmospaces:<task>[@asset|@FloorPlanN] "
                             "(selects -s mujoco, forces -r franka). See --list-tasks.")
    simg.add_argument("--list-tasks", action="store_true",
                        help="print every available PyBullet sim-env task id (--task values) and exit")
    simg.add_argument("-m", "--mode", choices=["default", "debug"], default="default", help="select mode to run")
    simg.add_argument("--timeout", type=float, default=15.0, help="Timeout seconds; <=0 disables timeouts")

    perc = parser.add_argument_group("perception (segmentation, depth, affordances)")
    perc.add_argument("--seg-provider", choices=["langsam", "sam3", "moondream"], default="moondream", help="select segmentation provider (LangSAM, RoboFlow SAM3, or Moondream)")
    perc.add_argument("--depth-format", choices=["norm_1m", "norm_zfar", "raw"], default="norm_1m", help="depth handling for reconstruction")
    perc.add_argument("--affordance-points", dest="affordance_points", action=argparse.BooleanOptionalAction, default=True, help="ask the perception VLM for ranked 2D grasp-affordance points on the target object, convert them to 3D world coords and inject them into the scene analysis (default: True, use --no-affordance-points to disable)")
    perc.add_argument("--ovr-bbox", type=str, default=None, help="override segmentation bbox as \"x1,y1,x2,y2\" in pixels")
    perc.add_argument("--ovr-obj",  type=str, default=None, help=(
            "Apply --ovr-bbox only to predictions whose text label (provider 'class') matches this regex. "
            "If omitted, the override applies to all predictions (legacy behavior). "
            "Examples: door.*?(handle|knob|lever) ; (?i)^door\\s+lever$ . "
        ),
    )

    plan = parser.add_argument_group("planner & execution")
    plan.add_argument("--attempts", type=int, default=2, help="total number of task attempts (default: 2 = first attempt + 1 retry after VLM review). Values > 2 allow additional retries with VLM review between each.")
    plan.add_argument("--max-planner-iter", type=int, default=4, help="max planner LLM iterations (subtask dispatch/replan turns) per user command before the loop stops without a terminal decision (default: 4).")
    plan.add_argument("--no-plan", dest="no_plan", action="store_true", default=False, help="bypass the LLM planner and run the raw command as a single task.")
    plan.add_argument("--reset-eef", dest="reset_eef", action="store_true", default=False, help="re-home the arm (RESET_EEF) at the start of every subtask; re-homes the arm only and does NOT reset object/world state. Default off (real-world behavior: arm starts wherever the previous subtask left it).")
    plan.add_argument("--prepend-prompt", type=str, default=None, help="Path to a text file whose contents are prepended to the initial command (first MAIN_PROMPT only).",
    )
    plan.add_argument("-c", "--command", action="append", default=None, metavar="TEXT", help="run this command non-interactively instead of prompting (repeatable; commands run in order, then the agent exits)")

    tracking_session.add_tracking_args(parser)

    skills = parser.add_argument_group("agent skills")
    skills.add_argument("--skills", dest="skills", action=argparse.BooleanOptionalAction, default=True, help="enable lazily-loaded agent skills (SKILL.md files); the planner/subtask prompts list matching skill names+descriptions and the LLM pulls a full skill in with load_skill(...) (default: True, use --no-skills to disable)")
    skills.add_argument("--skills-dir", dest="skills_dir", type=str, default=None, help="root directory of the SKILL.md tree (default: ./prompts/skills)")
    skills.add_argument("--list-skills", action="store_true", help="print every discovered skill (name, scope, description) and exit")

    vis = parser.add_argument_group("visualization & debugging")
    # Accept both --viz-point (original) and --vis-point (alias)
    vis.add_argument("--viz-point", "--vis-point", dest="viz_point", type=str, default=None,
                        help="Add permanent 3D world visualization point(s) as JSON: \"[x,y,z]\" or \"[[x1,y1,z1],[x2,y2,z2],…]\"")
    vis.add_argument("--vis-traj", action="store_true", help="visualize trajectory points in the sim environment (3d sphere markers)")
    vis.add_argument("--vis-grasp", action="store_true", help="visualize grasp poses in the 3D sim environment (gripper marker: RGB axes + fingers, visible in images/video). Also tells the sub-task agent to call visualize_grasp_pose(pose) for the pose where it actually grasps/pushes/pulls the object. Markers are cleared between attempts.")
    vis.add_argument("--vis-box", type=str, default=None, help="Visualize 3D bounding box in sim for objects whose label matches this regex (e.g. 'handle|knob'). Uses cylinder markers visible in camera captures.")
    vis.add_argument("--save-grasp-inputs", action="store_true", help="save binary segmentation mask (masks[0]) as .npy and projection/view matrices as .npy under images_folder after each detect_object call")

    replay = parser.add_argument_group("replay & offline learning")
    replay.add_argument("--replay-log", type=str, default=None, help="Path to a log file of conversation with ```python blocks to execute. LLM-less execution")
    replay.add_argument("--replay-vlm-review", action="store_true", default=False, help="When replaying a log, also execute VLM-review code blocks between attempts (default: False, skip VLM review)")
    replay.add_argument("--learn-from-trajs", type=str, default=None, help="Path to a text file of past trajectories to learn from. Generates an improved in-context example via LLM and exits.")

    io = parser.add_argument_group("output folders")
    io.add_argument("--images-root", type=str, default=None, metavar="DIR",
                        help="root folder for images/videos/trajectory output (default: ./images, or $IMAGES_ROOT). "
                             "Set this to run 2+ concurrent experiments on the same checkout without overwriting ")
    io.add_argument("--delete-images", action=argparse.BooleanOptionalAction, default=True, help="delete image folders before recreating them (default: True, use --no-delete-images to keep them)")
    return parser


def print_task_ids():
    """Print every selectable PyBullet sim-env task id, grouped by suite."""
    from sim_envs.registry import list_task_ids

    ids = list_task_ids()
    flat = [t for t in ids if ":" not in t]
    print("PyBullet sim-env tasks (--task <id>):\n")
    print("  legacy / un-namespaced:")
    for t in flat:
        print(f"    {t}")
    print("    door aliases: sawyer_door_v3, franka_door")
    suites = {}
    for t in ids:
        if ":" in t:
            suite, _, task = t.partition(":")
            suites.setdefault(suite, []).append(task)
    for suite, tasks in suites.items():
        print(f"\n  {suite}:  (forces -r franka)")
        for task in tasks:
            print(f"    {suite}:{task}")
    from sim_envs.registry import GENESIS_TASKS
    print(f"\nGenesis only (-s genesis -r franka): {', '.join(GENESIS_TASKS)}")
    from sim_envs.molmospaces.tasks import list_task_ids as molmo_task_ids
    print("\nMuJoCo / MolmoSpaces (selects -s mujoco, forces -r franka; "
          "suffix @<asset_id> | @FloorPlanN[:<object>]):")
    for t in molmo_task_ids():
        print(f"    {t}")
    print("\nMetaWorld (-s metaworld) uses MetaWorld env ids instead, e.g. sawyer_door_v3.")
    print("Inspect a PyBullet scene in a GUI with:  python env.py --task <id>")
    print("For MuJoCo, use the MuJoCo env:  python sim_envs\\mujoco\\mujoco_env.py --task <id>")


def print_skills(args):
    """Print every discovered skill, grouped by scope (--list-skills)."""
    import skill_registry

    root = os.path.abspath(args.skills_dir or skill_registry.DEFAULT_SKILLS_DIR)
    print(f"Skills root: {root}\n")
    if not os.path.isdir(root):
        print("  (directory does not exist)")
        return
    for scope in ("planner", "subtask"):
        metas = skill_registry.discover(root, scope)
        print(f"  {scope} skills ({len(metas)}):")
        for meta in metas:
            print(f"    {meta.name}  [scope: {meta.scope}]")
            print(f"      {meta.description}")
        if not metas:
            print("    (none)")
        print()


def main():
    args = resolve_task_defaults(build_arg_parser().parse_args())

    if args.list_tasks:
        print_task_ids()
        return

    if args.list_skills:
        print_skills(args)
        return

    try:
        os.makedirs(config.images_folder, exist_ok=True)
    except Exception as e:
        # Fail fast to avoid silent non-file logging
        raise RuntimeError(f"Failed to ensure images folder exists at '{config.images_folder}': {e}") from e

    # Logging (Loguru): emit to console and to a file under images folder
    logger = init_loguru_logger("vlm_traj.log")
    logger.info(PROGRESS + f"Args: {vars(args)}" + ENDC)
    segmentation_adapter.logger = logger

    # Enable bash-like arrow-up command history for the interactive prompt
    from helpers.command_utils import init_command_history, record_command, read_command
    readline = init_command_history(logger)

    # One-time setup: models, simulator connection, API, exec env
    ctx = init_agent(args, logger)

    # --learn-from-trajs: LLM-based in-context example learning; exits before agent flow
    if args.learn_from_trajs:
        from helpers.main_utils import learn_from_past_trajs
        try:
            learn_from_past_trajs(ctx.client, args, ctx.coords_section, logger)
        finally:
            teardown_agent(ctx)
        return

    try:
        # NO-LLM Debug: parse a conversation log, extract python blocks and execute them
        if args.replay_log:
            logger.info(PROGRESS + f"Replay mode activated. Parsing: {args.replay_log}" + ENDC)
            execute_blocks_from_log(args.replay_log, ctx.api, logger)
            logger.info(PROGRESS + "Replay mode finished executing code blocks" + ENDC)
            return

        # Query ground-truth state (all objects/geoms) for cross-check
        if args.sim == "metaworld" and hasattr(ctx.main_connection, "send"):
            query_sim_objects_state(ctx.main_connection, logger)

        # Non-interactive: run the commands given on the command line, then exit.
        if args.command:
            for command in args.command:
                logger.info(PROGRESS + f"Enter a command: {command}" + ENDC)
                run_plan(ctx, command)
            return

        # Interactive command loop: plan + execute each user command
        while True:
            command = read_command("Enter a command: ", readline).strip()
            if not command:
                logger.info(PROGRESS + "No command entered. Exiting." + ENDC)
                break
            record_command(readline, command)
            run_plan(ctx, command)
    except KeyboardInterrupt:
        logger.info(PROGRESS + "Interrupted by user (Ctrl+C). Shutting down..." + ENDC)
    finally:
        teardown_agent(ctx)


if __name__ == "__main__":
    main()
