"""Agent runner: one-time init/teardown and per-(sub)task execution.

This module extracts the previously-monolithic `__main__` flow of main.py into:
- init_agent(args, logger)  -> AgentContext   (one-time setup)
- teardown_agent(ctx)                         (one-time teardown)
- execute_task(ctx, prompt, max_attempts,...) (a self-contained (sub)task run)
- run_plan(ctx, command)                      (LLM planner + subtask orchestration)

Each (sub)task behaves like a function call: it owns its own messages,
completed/failed flags, attempt counter, per-attempt summaries and VLM reviewer.
The physical robot/sim state and continuous trajectory image numbering carry over
between subtasks.
"""
import os
import sys
import json
import math
import traceback
from io import StringIO
from contextlib import redirect_stdout

import numpy as np
from numpy import pi  # noqa: F401 (kept available for exec'd code parity)

import config
import models
import segmentation_adapter
from config import OK, PROGRESS, WARNING, FAIL, ENDC
from helpers.main_utils import get_exec_locals, execute_blocks_from_log
from helpers.run_budget import BudgetExceeded, from_config as budget_from_config
from helpers.perception_scene_analysis import run_scene_perception
from prompts.main_prompt import (
    MAIN_PROMPT,
    IN_CONTEXT_EXAMPLE,
    DETECT_OBJECT_TOOL,
    NO_DETECT_OBJECT_TOOL,
    DETECT_OBJECT_TOOL_INITIAL_PLANNING,
    NO_DETECT_OBJECT_TOOL_INITIAL_PLANNING,
    TRACK_OBJECTS_TOOL,
    NO_TRACK_OBJECTS_TOOL,
    VISUALIZE_GRASP_TOOL,
    NO_VISUALIZE_GRASP_TOOL,
    COLLISION_AVOIDANCE,
    CODE_BLOCK_CONVENTIONS,
    INITIAL_PLANNING_1,
    INITIAL_PLANNING_2,
    gripper_state_text,
)
from prompts.error_correction_prompt import ERROR_CORRECTION_PROMPT
from prompts.print_output_prompt import PRINT_OUTPUT_PROMPT, NO_TOOL_CALL_PROMPT, BLOCKS_NOT_EXECUTED_PROMPT
from prompts.task_failure_prompt import TASK_FAILURE_PROMPT
from prompts.task_summary_prompt import TASK_SUMMARY_PROMPT
from prompts.skills_prompt import build_skills_section, build_skill_tools_section, build_detect_batching_line

# Header for skill/resource text pulled in by load_skill()/read_file(). The text is appended
# to the next user turn instead of being printed, because printed output above 2000 chars is
# dropped by execute_python_blocks (see there) - a skill body would be silently swallowed.
SKILLS_FEEDBACK_HEADER = (
    "The instructions you requested with load_skill()/read_file() are below (they follow any "
    "printed output above). Treat them as part of your instructions for the rest of this task, "
    "then continue.\n"
)
# Prefix used when previously-loaded skills are re-injected into a rebuilt prompt (retries).
LOADED_SKILLS_HEADER = (
    "\nSKILLS LOADED EARLIER IN THIS TASK (still in force - do not load them again):\n"
)

EEF_POS_SNIPPET = 'Current end-effector pos (x,y,z): {eef_pos}'

# Fallback user turn when a code block executed successfully but produced no
# captured stdout and no context images are attached (keeps the conversation from
# ending on an assistant message, which some providers reject).
CONTINUE_TASK_PROMPT = (
    "The previous code block executed successfully with no output. "
    "Continue with the next step of the task, or call task_completed() if the task is now complete "
    "or the attempt cannot continue (the reviewer judges the result; a failed review starts a new attempt)."
)

# Printed output of one code block fed back to the LLM: longer output keeps its head and tail.
PRINT_OUTPUT_MAX_CHARS = 6000
_PRINT_HEAD_CHARS = 1500


def _truncate_print_output(s, max_chars=PRINT_OUTPUT_MAX_CHARS, head=_PRINT_HEAD_CHARS):
    """Keep the first ``head`` and the last (max_chars - head) chars of a long block output
    (the tail usually holds the block's results), with a marker for what was cut."""
    if len(s) <= max_chars:
        return s
    tail = max_chars - head
    return (s[:head] + f"\n[... {len(s) - max_chars} chars of printed output omitted ...]\n" + s[-tail:])


# --- Prompt helper ------------------------------------------------------
def prepend_to_initial_command(command, args, logger):
    """Return command optionally prepended with file contents for first MAIN_PROMPT.
    On read error, logs a warning and returns the original command.
    """
    first_command = command
    if args.prepend_prompt:
        try:
            with open(args.prepend_prompt, "r", encoding="utf-8") as _pf:
                _pre = _pf.read().strip()
            if _pre:
                first_command = _pre + "\n" + command
                try:
                    logger.info(PROGRESS + "Prepended prompt from --prepend-prompt file." + ENDC)
                except Exception:
                    pass
        except Exception:
            try:
                logger.info(PROGRESS + "Warning: failed reading --prepend-prompt file." + ENDC)
            except Exception:
                pass
    return first_command


# --- LLM context helper -------------------------------------------------
def query_robot_state(main_connection, logger):
    """GET_ROBOT_STATE round-trip -> {"eef_pos": [x,y,z] | None, "gripper_open": bool | None}.

    `gripper_open` is None when the backend does not report it.
    """
    state = {"eef_pos": None, "gripper_open": None, "gripper_width": None, "gripper_holding": None,
             "base_pos": None, "rotation": None}
    if main_connection is None:
        return state
    try:
        main_connection.send([config.GET_ROBOT_STATE, {}])
        resp = main_connection.recv()
        state["eef_pos"] = list(map(float, resp["eef_pos"]))
        if resp.get("gripper_open") is not None:
            state["gripper_open"] = bool(resp["gripper_open"])
        if resp.get("gripper_width") is not None:
            state["gripper_width"] = float(resp["gripper_width"])
        if resp.get("gripper_holding") is not None:
            state["gripper_holding"] = bool(resp["gripper_holding"])
        if resp.get("base_pos") is not None:
            state["base_pos"] = [round(float(v), 3) for v in resp["base_pos"]]
        if resp.get("rotation") is not None:
            state["rotation"] = float(resp["rotation"])
    except Exception as e:
        logger.info(PROGRESS + f"Warning: GET_ROBOT_STATE for LLM context failed: {e}" + ENDC)
    return state


def ee_rotation_text(rotation, holding=None):
    """Measured hand yaw for the subtask prompt. Was hard-coded "0": after a pick at rotation
    1.571 the next subtask then commanded 0 and turned the held USB plug 90 deg (tip sideways)."""
    if rotation is None or abs(rotation) < 0.05:
        return "0"
    text = f"{rotation:.3f} (measured)"
    if holding:
        text += (" - the held object turns with the hand: keep this rotation in every pose (start poses "
                 "included) unless you mean to turn the object")
    return text


def robot_state_sentence(state):
    """Measured end-of-subtask gripper state, phrased for the planner, or None if unknown.

    The planner otherwise only sees the reviewer's verdict; when that verdict is a false
    negative ("the kettle was never lifted") it re-dispatched a grasp, and the subtask agent
    opened the gripper and dropped the kettle it was holding.
    """
    if not state or state.get("gripper_open") is None:
        return None
    if state["gripper_open"]:
        return "gripper OPEN (measured): nothing is held."
    if state.get("gripper_holding"):
        width = state.get("gripper_width")
        width_text = f" (fingers stalled at {width * 100:.1f} cm)" if width is not None else ""
        return (f"gripper CLOSED and HOLDING an object (measured{width_text}): whatever was grasped is still "
                "in the hand, even if the review judged the subtask failed. Do not dispatch a new grasp of "
                "that object - continue from holding it, and tell the subtask agent it is already held.")
    if state.get("gripper_holding") is False:
        return "gripper CLOSED on nothing (measured fingers fully closed): no object is held."
    return None


def log_world_state(main_connection, logger, tag):
    """Log EE pose, gripper state and every tracked object position (sim_state '*_pos'
    entries, e.g. the Franka Kitchen kettle) - used at subtask boundaries, where a held
    object must not move. Returns the query_robot_state() dict."""
    if main_connection is None:
        return {"eef_pos": None, "gripper_open": None, "gripper_width": None, "gripper_holding": None,
                "base_pos": None}
    robot_state = query_robot_state(main_connection, logger)
    env_state = models.fetch_env_state(main_connection)
    sim_state = env_state.get("sim_state") if isinstance(env_state, dict) else None
    poses = {}
    if isinstance(sim_state, dict):
        for key, value in sim_state.items():
            if key.endswith("_pos") and isinstance(value, (list, tuple)) and len(value) == 3:
                try:
                    poses[key] = [round(float(v), 3) for v in value]
                except (TypeError, ValueError):
                    pass
        if isinstance(sim_state.get("water"), dict):
            poses["water"] = sim_state["water"]
        if sim_state.get("door_angle_deg") is not None:
            poses["door_angle_deg"] = sim_state["door_angle_deg"]
    eef = [round(v, 3) for v in robot_state["eef_pos"]] if robot_state["eef_pos"] else None
    logger.info(PROGRESS + f"[world-state] {tag}: eef_pos={eef} gripper_open={robot_state['gripper_open']} "
                f"gripper_width={robot_state['gripper_width']} holding={robot_state['gripper_holding']} "
                f"rotation={robot_state.get('rotation')} "
                f"objects={poses}" + ENDC)
    return robot_state


def build_llm_context_images_and_pose(main_connection, trajectory_step, logger):
    """Collect current trajectory frames and EE pose.

    - Returns tuple (image_paths, eef_pos).
    - Silently skips missing files; logs only lightweight warnings.
    - Queries the current gripper EE pose via main_connection when available.
    """
    image_paths = []

    def _maybe_add(path):
        if path and os.path.exists(path):
            image_paths.append(path)

    _maybe_add(config.rgb_image_trajectory_path.format(step=trajectory_step))
    _maybe_add(config.wrist_rgb_image_trajectory_path.format(step=trajectory_step))

    eef_pos = query_robot_state(main_connection, logger)["eef_pos"]
    return image_paths, eef_pos


# --- Diagnostics helper -------------------------------------------------
def query_sim_objects_state(conn, logger):
    """Query and log all objects/geoms states from the simulator (WS only)."""
    try:
        conn.send([config.GET_STATE, {"objects": []}])
        gt = conn.recv()
        if not isinstance(gt, dict):
            return
        eef = gt.get("eef_pos")
        door_ang = gt.get("doorjoint_angle")
        objs = gt.get("objects", {}) or {}
        logger.info(PROGRESS + f"GT eef_pos={eef} doorjoint_angle={door_ang}" + ENDC)
        logger.info(PROGRESS + f"GT objects: count={len(objs)}" + ENDC)
        for name in sorted(objs.keys()):
            o = objs[name]
            pos = o.get("pos")
            dims = o.get("dims")
            kind = o.get("kind")
            logger.info(PROGRESS + f" - {name} ({kind}): pos={pos} dims={dims}" + ENDC)
    except Exception:
        pass


def _probe_metaworld_ws(server_url, logger, connect_timeout=2.0, ready_timeout=2.0, probe_timeout=3.0):
    """Try connecting to an already-running Metaworld WS server.
    Returns a connected WsJSONConnection if responsive; otherwise None.
    """
    try:
        from providers.ws_connection import WsJSONConnection
        conn = WsJSONConnection(server_url, timeout=connect_timeout)
        ready = conn.recv(timeout=ready_timeout)
        if isinstance(ready, dict) and ready.get("status") == "ready":
            conn.send([config.GET_STATE])
            resp = conn.recv(timeout=probe_timeout)
            if isinstance(resp, dict) and "eef_pos" in resp:
                logger.info("Using existing Metaworld WS server: %s" % json.dumps(ready))
                return conn
        conn.close()
    except Exception:
        pass
    return None


def _setup_metaworld_ws(args, logger):
    """Connect to Metaworld WS server if already running; otherwise spawn and connect.
    Returns a tuple: (connection, server_proc_or_None).
    """
    host = os.environ.get("METAWORLD_WS_HOST", "127.0.0.1")
    port = int(os.environ.get("METAWORLD_WS_PORT", "8765"))
    default_url = f"ws://{host}:{port}"
    server_url = os.environ.get("METAWORLD_SERVER_URL", default_url)

    conn = _probe_metaworld_ws(server_url, logger)
    if conn:
        return conn, None

    server_path = os.path.join(os.path.dirname(__file__), "providers", "metaworld_server.py")
    py_exe = os.environ.get("METAWORLD_PYTHON", sys.executable)
    import subprocess
    cmd = [py_exe, server_path, "--env", args.task, "--ws-host", host, "--ws-port", str(port)]
    _p = subprocess.Popen(cmd, stdin=None, stdout=None, stderr=None, cwd=os.getcwd())

    from providers.ws_connection import WsJSONConnection
    conn = WsJSONConnection(default_url, timeout=args.timeout)
    try:
        _ready = conn.recv(timeout=15)
        if isinstance(_ready, dict) and _ready.get("status") == "ready":
            logger.info("Connected Metaworld WS server: %s" % json.dumps(_ready))
    except Exception:
        pass
    return conn, _p


def _setup_genesis_subproc(args, logger):
    """Launch the Genesis child process and return ``(connection, process)``.

    Genesis runs under its own interpreter (``vlm_genesis`` by default, overridable with
    ``GENESIS_PYTHON`` / ``GENESIS_CONDA_ENV``) because its dependency set collides with
    this repo's pinned ``requirements.txt``. All of that resolution lives in
    ``providers.genesis_launcher`` so there is a single place to change it.
    """
    from providers.genesis_launcher import launch_genesis_child

    proc, host, port, _python_exe = launch_genesis_child(args, logger)

    from providers.json_ipc import JsonIpcConnection
    conn = JsonIpcConnection(host, port, timeout=args.timeout)
    conn.wait_until_ready(process=proc, timeout=120)
    return conn, proc


def _setup_mujoco_subproc(args, logger):
    """Launch the MuJoCo child (``vlm_mujoco`` env) - same transport as Genesis."""
    from providers.mujoco_launcher import launch_mujoco_child

    proc, host, port, _python_exe = launch_mujoco_child(args, logger)

    from providers.json_ipc import JsonIpcConnection
    conn = JsonIpcConnection(host, port, timeout=args.timeout)
    conn.wait_until_ready(process=proc, timeout=120)
    return conn, proc


def _safe_terminate(proc, logger, name="simulator child process"):
    try:
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        if proc.poll() is None:
            logger.info(PROGRESS + f"Warning: {name} pid {proc.pid} still running; please close it manually." + ENDC)
    except Exception:
        logger.info(PROGRESS + f"Warning: failed to terminate {name}." + ENDC)


# --- Handshake helper ---------------------------------------------------
def read_env_handshake(main_connection, logger, default_pos):
    """Read the environment handshake and return (ee_pos_for_prompt, msg, coords_section, sim_state)."""
    try:
        payload = main_connection.recv()
    except Exception as e:
        logger.error(FAIL + f"Failed to receive env handshake: {e}" + ENDC)
        raise

    ee_pos = list(map(float, default_pos))
    msg = None
    coords_section = None
    sim_state = {}
    try:
        if isinstance(payload, (list, tuple)):
            if len(payload) == 4:
                eef_pos, coords_section, sim_state, msg = payload
                try:
                    ee_pos = list(map(float, eef_pos))
                except Exception as e:
                    logger.error(FAIL + f"Invalid ee_pos in handshake: {eef_pos} err={e}" + ENDC)
            elif len(payload) == 3:
                eef_pos, coords_section, msg = payload
                try:
                    ee_pos = list(map(float, eef_pos))
                except Exception as e:
                    logger.error(FAIL + f"Invalid ee_pos in handshake: {eef_pos} err={e}" + ENDC)
            elif len(payload) == 2:
                eef_pos, msg = payload
                try:
                    ee_pos = list(map(float, eef_pos))
                except Exception as e:
                    logger.error(FAIL + f"Invalid ee_pos in handshake: {eef_pos} err={e}" + ENDC)
            elif len(payload) == 1:
                msg = payload[0]
            else:
                logger.error(FAIL + f"Unexpected handshake length={len(payload)} type={type(payload)}" + ENDC)
        elif isinstance(payload, str):
            msg = payload
        else:
            logger.error(FAIL + f"Unexpected handshake type: {type(payload)}" + ENDC)
    except Exception as e:
        logger.error(FAIL + f"Handshake parsing error: {e}" + ENDC)

    if msg is not None:
        try:
            logger.info(msg)
        except Exception as e:
            logger.error(FAIL + f"Failed to log env message: {e}" + ENDC)
    try:
        _sim_state_str = json.dumps(sim_state)
        logger.info(PROGRESS + f"Env state: {_sim_state_str}" + ENDC)
    except Exception as e:
        logger.error(FAIL + f"Failed to log env state: {e}" + ENDC)
    return ee_pos, msg, coords_section, sim_state


def process_cli_viz_point_arg(args, conn, logger):
    """Parse --viz-point/--vis-point and send one or more points as permanent markers."""
    if not args.viz_point:
        return
    try:
        raw = json.loads(args.viz_point)
        points = []
        if isinstance(raw, (list, tuple)) and len(raw) > 0 and isinstance(raw[0], (list, tuple)):
            for item in raw:
                if isinstance(item, (list, tuple)) and len(item) == 3:
                    points.append([float(item[0]), float(item[1]), float(item[2])])
        elif isinstance(raw, (list, tuple)) and len(raw) == 3:
            points.append([float(raw[0]), float(raw[1]), float(raw[2])])

        if points:
            conn.send([config.ADD_TRAJECTORY_POINTS, points, "blue", True, "line"])
            logger.info(PROGRESS + f"Added visualization debug points in sim: {points} permanent viz points" + ENDC)
        else:
            logger.info(WARNING + "--viz-point provided but contained no valid coordinates" + ENDC)
    except Exception as e:
        logger.info(FAIL + f"Failed to add viz point(s): {e}" + ENDC)


def resolve_skills_root(args, logger):
    """Absolute path of the SKILL.md tree, or None when skills are disabled/missing."""
    import skill_registry

    if not args.skills:
        logger.info(PROGRESS + "Skills disabled (--no-skills)." + ENDC)
        return None
    root = os.path.abspath(args.skills_dir or skill_registry.DEFAULT_SKILLS_DIR)
    if not os.path.isdir(root):
        logger.info(WARNING + f"Skills directory not found: {root} (continuing without skills)" + ENDC)
        return None
    planner = skill_registry.discover(root, "planner", logger)
    subtask = skill_registry.discover(root, "subtask", logger)
    logger.info(PROGRESS + f"Skills: {len(planner)} planner, {len(subtask)} subtask (root={root})" + ENDC)
    return root


def make_skill_session(ctx, scope):
    """Create the per-agent skill loading state for `scope` ('planner' or 'subtask')."""
    from skill_registry import SkillSession

    session = SkillSession(ctx.skills_root, scope, ctx.logger, enabled=ctx.skills_root is not None)
    args = ctx.args
    # Skills that need touch (torque control) are listed only where it exists: --touch on a
    # simulator whose adapter implements supports_torque_control().
    if not (getattr(args, "touch", True) and getattr(args, "sim", None) in config.TORQUE_CONTROL_SIMS):
        session.index = [m for m in session.index if "touch" not in (m.metadata.get("requires") or [])]
    return session


# --- Agent context ------------------------------------------------------
class AgentContext:
    """Bundle of long-lived handles produced by init_agent and consumed by
    execute_task / run_plan / teardown_agent."""

    def __init__(self):
        self.args = None
        self.logger = None
        self.client = None
        self.api = None
        self.main_connection = None
        self.env_process = None
        self.server_proc = None
        self.llm_cache = None
        self.exec_locals = None
        self.coords_section = None
        self.sim_state = {}
        self.ee_pos_for_prompt = None
        # Root directory of the SKILL.md tree, or None when --no-skills. Per-agent skill
        # loading state lives on a SkillSession (per subtask / per planner run), not here.
        self.skills_root = None
        # 2D->3D affordance-point mappings from perception, kept for debugging.
        # Each entry: {"object": str, "points_2d": [[x,y],...], "points_3d": [...]}.
        self.affordance_points = []
        # Snapshot of the head image the last scene analysis was computed from.
        self.scene_analysis_image_path = None


# --- One-time init ------------------------------------------------------
def init_agent(args, logger):
    """One-time setup. Returns a populated AgentContext."""
    import openai
    import torch
    from multiprocessing import Process, Pipe
    from api import API
    from env import run_simulation_environment
    import utils

    ctx = AgentContext()
    ctx.args = args
    ctx.logger = logger

    if args.tracking:
        logger.info(OK + f"Rollout tracking enabled (provider={args.tracker_provider}, "
                    f"interval={args.track_interval}, roma={getattr(args, 'track_roma', False)})." + ENDC)
        from providers.trackers.factory import uses_gpu_server
        if uses_gpu_server(args.tracker_provider) or getattr(args, "track_roma", False):
            # Start (or find) the GPU server(s) now so the models load while the planner
            # runs; the env process's RemoteTracker / RoMa client waits at first use.
            from gpu_server import launcher
            launcher.configure(getattr(args, "tracking_server", None))
            if uses_gpu_server(args.tracker_provider):
                launcher.prewarm()
            if getattr(args, "track_roma", False):
                from tracking.roma_redetect import roma_url
                launcher.prewarm(roma_url(), "romav2")

    if args.vis_grasp:
        logger.info(OK + "Grasp visualization enabled (--vis-grasp): the sub-task agent is asked "
                    "to draw its contact grasp pose into the images/video." + ENDC)

    # OpenAI client (optional)
    openai.api_key = os.getenv("OPENAI_API_KEY")
    client = None
    if openai.api_key is not None and len(openai.api_key) > 0:
        client = openai.OpenAI()
    ctx.client = client

    
    # Injects logger into utils global scope in modules
    models.logger = logger    
    utils.logger = logger 
    segmentation_adapter.logger = logger
    # object-filter regex
    segmentation_adapter.set_override_object_regex(args.ovr_obj)

    from common_utils import ensure_image_dirs_exist
    ensure_image_dirs_exist(delete=args.delete_images)

    # Device
    if torch.cuda.is_available():
        logger.info("Using GPU.")
        device = torch.device("cuda")
    else:
        logger.info("CUDA not available. using CPU for local models - if any")
        device = torch.device("cpu")
    torch.set_grad_enabled(False)

    # Load segmentation/review models
    if args.seg_provider == "langsam":
        from lang_sam import LangSAM
        langsam_model = LangSAM()
    else:
        langsam_model = None
    xmem_model = None
    if args.review_provider == "xmem":
        try:
            sys.path.append("./XMem/")
            from XMem.model.network import XMem  # type: ignore
            xmem_model = XMem(config.xmem_config, "./XMem/saves/XMem.pth", device).eval().to(device)
        except Exception as e:
            raise RuntimeError("Failed to initialize XMem model. Ensure the 'XMem' submodule and weights exist.") from e

    # Simulator connection
    server_proc = None
    env_process = None
    ee_pos_for_prompt = list(map(float, config.ee_start_position))
    coords_section = None
    sim_state = {}
    if args.sim == "pybullet":
        main_connection, env_connection = Pipe()
        env_process = Process(target=run_simulation_environment, name="EnvProcess", args=[args, env_connection, None])
        env_process.start()
        ee_pos_for_prompt, _msg, coords_section, sim_state = read_env_handshake(main_connection, logger, ee_pos_for_prompt)
        process_cli_viz_point_arg(args, main_connection, logger)
    elif args.sim == "genesis":
        main_connection, server_proc = _setup_genesis_subproc(args, logger)
        ee_pos_for_prompt, _msg, coords_section, sim_state = read_env_handshake(main_connection, logger, ee_pos_for_prompt)
        process_cli_viz_point_arg(args, main_connection, logger)
    elif args.sim == "mujoco":
        main_connection, server_proc = _setup_mujoco_subproc(args, logger)
        ee_pos_for_prompt, _msg, coords_section, sim_state = read_env_handshake(main_connection, logger, ee_pos_for_prompt)
        process_cli_viz_point_arg(args, main_connection, logger)
    elif args.sim == "metaworld":
        main_connection, server_proc = _setup_metaworld_ws(args, logger)
    else:
        raise ValueError(
            f"Unknown --sim {args.sim!r}. Supported: 'pybullet', 'genesis', 'mujoco', 'metaworld'."
        )

    if coords_section is None:
        coords_section = config.three_d_coordinates_prompt_section

    # API + cache
    api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)
    llm_cache = None
    if args.llm_cache_enabled:
        from llm_providers.llm_cache import LLMCache
        llm_cache = LLMCache(cache_dir=config.llm_cache_dir, float_tolerance=config.llm_cache_float_tolerance, logger=logger)
    api.llm_cache = llm_cache
    api.sim_state = sim_state
    api.ee_pos_for_prompt = ee_pos_for_prompt
    api.coords_section = coords_section
    if not getattr(args, "replay_log", None):
        api.budget = budget_from_config(config, f"{getattr(args, 'sim', '')}:{getattr(args, 'task', '')}")

    exec_locals = get_exec_locals(api, logger)

    ctx.api = api
    ctx.main_connection = main_connection
    ctx.env_process = env_process
    ctx.server_proc = server_proc
    ctx.llm_cache = llm_cache
    ctx.exec_locals = exec_locals
    ctx.coords_section = coords_section
    ctx.sim_state = sim_state
    ctx.ee_pos_for_prompt = ee_pos_for_prompt
    ctx.skills_root = resolve_skills_root(args, logger)
    return ctx


# --- One-time teardown --------------------------------------------------
def teardown_agent(ctx):
    """Close the sim connection and terminate spawned processes. Best-effort."""
    logger = ctx.logger
    try:
        if ctx.main_connection is not None and hasattr(ctx.main_connection, "close"):
            ctx.main_connection.close()
    except Exception:
        pass
    _safe_terminate(ctx.server_proc, logger, name=f"{getattr(ctx.args, 'sim', 'simulator')} child process")
    try:
        if ctx.env_process is not None and ctx.env_process.is_alive():
            ctx.env_process.terminate()
            ctx.env_process.join(timeout=3)
    except Exception:
        pass
    if ctx.api is not None:
        from task_state import TaskState
        ctx.api.task = TaskState(start_trajectory_step=ctx.api.trajectory_step)


# --- Prompt builders ----------------------------------------------------


def _build_main_prompt(detect_tool, detect_initial, ee_pos, task, coords_section, in_context_example,
                       scene_analysis="", skills_index="", loaded_skills="", detect_object_available=True,
                       tracking=False, vis_grasp=False, gripper_open=None, gripper_holding=None,
                       gripper_width=None, base_pos=None, ee_rotation=None):
    """Fill all placeholders of the subtask MAIN_PROMPT.

    `ee_rotation` is the MEASURED top-down hand yaw (pose rotation convention); see
    ee_rotation_text - near 0 / unknown keeps the historical "0" wording.

    `gripper_open` is the live gripper state (GET_ROBOT_STATE). Only an explicit False
    renders the CLOSED text; None (unknown) or True keeps the historical "open" wording,
    so the prompt - and its LLM-cache key - is unchanged whenever the gripper is open.
    `gripper_holding` / `gripper_width` (measured finger opening, m) refine a closed
    gripper into HOLDING an object vs EMPTY (see prompts.main_prompt.gripper_state_text).
    `base_pos` (the arm's mount point, when the backend reports it) follows the EE position
    so skills can bound reach relative to it.
    `skills_index` is the level-1 catalog of subtask-scoped skills (empty when skills are
    disabled). `loaded_skills` re-injects skill bodies already loaded for this task, so a
    retry attempt - which starts a brand-new conversation - keeps the know-how it earned.
    `detect_object_available` is False on retries (no detect_object tool), where there is no
    read-only call left to batch load_skill into.
    `tracking` (args.tracking) describes the track_objects tool only when the tracker is
    actually running, so a disabled feature costs no prompt tokens.
    `vis_grasp` (args.vis_grasp) adds the visualize_grasp_pose tool description; without it
    the placeholder **line** is removed whole, so the prompt stays byte-identical to what it
    was before the feature existed (LLM-cache entries and goldens unaffected).
    """
    if detect_object_available:
        detect_initial += build_detect_batching_line(skills_index)
    prompt = (
        MAIN_PROMPT
        .replace("[INSERT DETECT_OBJECT_TOOL]", detect_tool)
        .replace("[INSERT DETECT_OBJECT_TOOL_INITIAL_PLANNING]", detect_initial)
        .replace("[INSERT COLLISION AVOIDANCE]", COLLISION_AVOIDANCE)
        .replace("[INSERT CODE BLOCK CONVENTIONS]", CODE_BLOCK_CONVENTIONS)
        .replace("[INSERT INITIAL PLANNING 1]", INITIAL_PLANNING_1)
        .replace("[INSERT INITIAL PLANNING 2]", INITIAL_PLANNING_2)
        .replace("[INSERT SCENE ANALYSIS]", scene_analysis)
        .replace("[INSERT EE POSITION]", str(ee_pos) + (
            f" (the robot arm's base is mounted at {base_pos})" if base_pos else ""))
        .replace("[INSERT EE ROTATION]", ee_rotation_text(ee_rotation, gripper_holding))
        .replace("[INSERT GRIPPER STATE]", gripper_state_text(gripper_open, gripper_holding, gripper_width))
        .replace("[INSERT TASK]", task)
        .replace("[INSERT 3D COORDINATES PROMPT SECTION]", coords_section)
        .replace("[INSERT IN CONTEXT EXAMPLE]", in_context_example)
        .replace("[INSERT TRACK_OBJECTS_TOOL]", TRACK_OBJECTS_TOOL if tracking else NO_TRACK_OBJECTS_TOOL)
        .replace("[INSERT VISUALIZE GRASP TOOL]\n", (VISUALIZE_GRASP_TOOL + "\n") if vis_grasp else NO_VISUALIZE_GRASP_TOOL)
        .replace("[INSERT SKILL TOOLS]", build_skill_tools_section(skills_index, start_number=7))
        .replace("[INSERT SKILLS]", build_skills_section(skills_index))
    )
    if loaded_skills:
        prompt += LOADED_SKILLS_HEADER + loaded_skills
    return prompt


class TaskResult:
    """Outcome of a single execute_task run."""

    def __init__(self, success, attempts, summaries, messages=None,
                 reviewer_reason="", improvement_steps="", accepted_without_review=False,
                 robot_state_after=None, insertion_ready=None):
        self.success = success
        self.attempts = attempts
        self.summaries = summaries
        self.messages = messages or []
        self.reviewer_reason = reviewer_reason
        self.improvement_steps = improvement_steps
        # True when the loop ended by accepting the final attempt without a passing VLM review.
        self.accepted_without_review = accepted_without_review
        # Measured gripper/EE state when the subtask ended (sentence for the planner), or None.
        self.robot_state_after = robot_state_after
        self.insertion_ready = insertion_ready

    def as_summary_dict(self):
        """Compact, LLM-friendly view (excludes the full message transcript)."""
        summary = {
            "success": self.success,
            "attempts": self.attempts,
            "accepted_without_review": self.accepted_without_review,
            "reviewer_reason": self.reviewer_reason,
            "improvement_steps": self.improvement_steps,
            "summaries": self.summaries,
        }
        if self.robot_state_after:
            summary["robot_state_after"] = self.robot_state_after
        if self.insertion_ready is not None:
            summary["insertion_ready"] = self.insertion_ready
        return summary

    def __repr__(self):
        return f"TaskResult(success={self.success}, attempts={self.attempts}, accepted_without_review={self.accepted_without_review})"


# --- Per-(sub)task execution -------------------------------------------
def _refresh_exec_env(env, injected_layers):
    """Prepare the namespace for ONE assistant response, reusing `env` in place.

    The SAME dict object is reused for every turn of a scope (one subtask attempt, or one
    planner run), because that dict is what `exec` hands to the code as its globals. Reusing
    it - rather than copying names into a fresh dict - is what gives ordinary Python module
    semantics across turns:
      * a function defined in an earlier turn reads the CURRENT value of the names it
        closes over (its __globals__ is this very dict), instead of a frozen snapshot;
      * `del x` actually removes x for good;
      * re-applying the injected layer LAST means tool handles always win, so a name the
        LLM guessed earlier can never shadow a helper (e.g. side_grasp_pose) that a
        later load_skill() brings in, and rebinding `math`/`api` lasts one response only.

    `env` is empty on the first call of a scope, pre-seeded here with this module's globals.
    """
    if not env:
        env.update(globals())
    for layer in injected_layers:
        if layer:
            env.update(layer)
    return env


def execute_python_blocks(ctx, task, assistant_content):
    """Execute every ```python block of ONE assistant response and build the user
    feedback prompt describing what actually happened.

    Intent: this is the only place that runs LLM-generated code. It must never let
    the LLM believe an action ran when it did not.

    Namespace: all blocks of this response share one namespace, and it is the SAME dict
    across the turns of an attempt (task.exec_env), so a pose computed one turn can be
    reused the next with normal Python semantics - see _refresh_exec_env(). That namespace
    lives for exactly ONE ATTEMPT: it is cleared here as soon as task.attempt_number moves
    on (api.task_completed() bumps it before any further block runs), so no state leaks into
    a retry - which rebuilds the conversation from scratch - nor into the next subtask,
    which gets a fresh TaskState.

    Cases handled:
      1. No ```python block in the response  -> NO_TOOL_CALL_PROMPT (nudge to emit a tool call).
      2. Block raises                        -> ERROR_CORRECTION_PROMPT with the traceback;
                                                remaining blocks are ABORTED. Names bound
                                                before the exception survive, as in Python.
      3. Block prints                        -> output collected and prepended via
                                                PRINT_OUTPUT_PROMPT; execution CONTINUES
                                                (a print must not silently drop later
                                                execute_trajectory blocks).
      4. task_completed()/task_failed() fires -> remaining blocks are skipped on purpose
                                                (attempt is over); no "not executed" notice.
      5. Blocks skipped because of case 2     -> BLOCKS_NOT_EXECUTED_PROMPT telling the LLM
                                                exactly which blocks never ran.
      6. load_skill()/read_file() called      -> the requested text is appended VERBATIM to the
                                                feedback, bypassing the print cap below (a skill
                                                body would otherwise be truncated and the LLM
                                                would act without it).
      7. Block prints more than PRINT_OUTPUT_MAX_CHARS -> the head and the tail are kept with an
                                                "[... N chars omitted ...]" marker (dropping it all
                                                made the LLM think the block printed nothing).

    Returns: str feedback prompt for the next user turn (may be "").
    Side effects: runs robot actions; may set task.completed_task / task.failed_task.
    """
    logger = ctx.logger
    skills = task.skills
    if len(assistant_content.split("```python")) <= 1:
        return "" if task.completed_task else NO_TOOL_CALL_PROMPT

    if task.attempt_number != task.exec_env_attempt:
        task.exec_env.clear()
        task.exec_env_attempt = task.attempt_number

    code_block = assistant_content.split("```python")
    exec_env = _refresh_exec_env(
        task.exec_env,
        [ctx.exec_locals, skills.exec_locals() if skills is not None else None],
    )

    feedback = ""
    error = False
    block_number = 0
    executed_blocks = 0
    printed_outputs = []
    total_blocks = sum(1 for b in code_block if len(b.split("```")) > 1)

    for block in code_block:
        if len(block.split("```")) <= 1:
            continue
        code = block.split("```")[0]
        block_number += 1
        if error or task.completed_task or task.failed_task:
            continue
        try:
            _blk_budget = getattr(getattr(ctx, "api", None), "budget", None)
            if _blk_budget is not None:
                _blk_budget.start_block()
            f = StringIO()
            with redirect_stdout(f):
                exec(code, exec_env)
        except (Exception, BudgetExceeded):
            error_message = traceback.format_exc()
            feedback += ERROR_CORRECTION_PROMPT.replace("[INSERT BLOCK NUMBER]", str(block_number)).replace("[INSERT ERROR MESSAGE]", error_message)
            feedback += "\n"
            error = True
        except SystemExit:
            # LLM code used `raise SystemExit` / exit() to "abort": it used to kill the whole run
            # (door:hidden r2, 2026-11-08). Stop only this block; keep what it printed.
            logger.info(WARNING + f"[exec] block {block_number} raised SystemExit; stopping this response's "
                        "blocks (the run continues)" + ENDC)
            s = f.getvalue()
            if s:
                printed_outputs.append(_truncate_print_output(s) if len(s) > PRINT_OUTPUT_MAX_CHARS else s)
            feedback += (f"Code block {block_number} raised SystemExit: that only stops the code block (later "
                         "blocks were skipped). To end the attempt call task_completed() or task_failed().\n")
            error = True
        else:
            executed_blocks += 1
            s = f.getvalue()
            if s != "":
                if len(s) > PRINT_OUTPUT_MAX_CHARS:     # truncate, never drop: a silent block misleads the LLM
                    logger.info(WARNING + f"[exec] block {block_number} printed {len(s)} chars; truncated to "
                                f"{PRINT_OUTPUT_MAX_CHARS} (head + tail) for the LLM" + ENDC)
                    s = _truncate_print_output(s)
                printed_outputs.append(s)

    if printed_outputs:
        feedback = PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", "".join(printed_outputs)) + "\n" + feedback

    skipped_blocks = total_blocks - executed_blocks
    if skipped_blocks > 0 and not task.completed_task and not task.failed_task:
        logger.info(WARNING + f"{skipped_blocks}/{total_blocks} code block(s) of this response were NOT executed (aborted at block {executed_blocks + 1})." + ENDC)
        feedback += (
            BLOCKS_NOT_EXECUTED_PROMPT
            .replace("[INSERT EXECUTED BLOCKS]", str(executed_blocks))
            .replace("[INSERT TOTAL BLOCKS]", str(total_blocks))
            .replace("[INSERT FIRST SKIPPED BLOCK]", str(executed_blocks + 1))
        )

    # Skill/resource text never travels through stdout (it would hit the 2000 char cap above).
    skill_text = skills.drain_pending() if skills is not None else ""
    if skill_text:
        feedback = (feedback + "\n" if feedback else "") + SKILLS_FEEDBACK_HEADER + skill_text
    return feedback


_INSERTION_PICKUP_REQUIREMENT = (
    "\nLoad touch-guided-insertion before pickup. Review whether the intended plug lifted and "
    "remains held; do not make exact tip localization a pickup criterion. Call "
    "verify_grasp(..., for_insertion=True) after a straight 2-3 cm lift from the measured "
    "closure pose, before carrying farther. If the tip is still unresolved after "
    "one useful fresh observation, hand the held pickup to review instead of regrasping."
)


def handle_task_failure(ctx, task, prompt, scene_analysis, attempt_summaries, feedback):
    """Close a FAILED attempt and open the next one (state: task.failed_task is True,
    set by the VLM reviewer / task_failed() / the no-motion guard).

    Steps:
      1. Ask the LLM for a text summary of the failed attempt (images stripped to stay
         under provider image caps) and append it to attempt_summaries.
      2. Re-baseline the attempt: start_attempt_trajectory_step = current trajectory_step
         (so the next review only looks at the new attempt's frames).
      3. Build a FRESH conversation (messages = []) with the retry MAIN_PROMPT:
         latest EE pose, no in-context example, no detect_object tool (the arm usually
         occludes the target - reuse the first attempt's object coords) + TASK_FAILURE_PROMPT
         carrying all attempt summaries so far.
      4. Clear task.failed_task so the normal turn flow resumes on the retry.

    Returns: new messages list (conversation for the retry attempt).
    """
    args, logger, api = ctx.args, ctx.logger, ctx.api
    logger.info(FAIL + "FAILED TASK! Generating summary of the task execution attempt..." + ENDC)
    log_world_state(ctx.main_connection, logger, f"attempt {task.attempt_number} end (failed)")

    summary_prompt = feedback + TASK_SUMMARY_PROMPT + "\n"
    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
    # Summary is text-only: drop accumulated images (perception, detect_object,
    # review frames) so the request stays under provider image caps (Bedrock max 20).
    messages = task.conversation_messages
    models.strip_images_from_messages(messages)
    messages = models.call_llm_cached(ctx.main_connection, ctx.client, args.language_model, summary_prompt, messages, "user", options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": ctx.llm_cache, "conversation_key": task.conversation_key})
    task.conversation_messages = messages
    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

    attempt_summaries.append(messages[-1]["content"])

    logger.info(PROGRESS + f"RETRYING TASK (attempt {task.attempt_number + 1}/{task.max_attempts})..." + ENDC)
    task.start_attempt_trajectory_step = api.trajectory_step
    # Each attempt gets its own grasp visualization, so the retry's frames are not
    # cluttered with the markers of the attempt that just failed.
    api.clear_grasp_markers()

    robot_state = query_robot_state(ctx.main_connection, logger)
    eef_pos = robot_state["eef_pos"]
    skills = task.skills
    retry_command = prompt + _INSERTION_PICKUP_REQUIREMENT if task.require_insertion_grasp else prompt
    retry_prompt = _build_main_prompt(
        NO_DETECT_OBJECT_TOOL, NO_DETECT_OBJECT_TOOL_INITIAL_PLANNING,
        eef_pos, retry_command, ctx.coords_section, '',
        scene_analysis=scene_analysis,
        skills_index=skills.index_text() if skills is not None else "",
        loaded_skills=skills.loaded_block() if skills is not None else "",
        detect_object_available=False,
        tracking=args.tracking,
        vis_grasp=args.vis_grasp,
        gripper_open=robot_state["gripper_open"],
        gripper_holding=robot_state["gripper_holding"],
        gripper_width=robot_state["gripper_width"],
        base_pos=robot_state["base_pos"],
        ee_rotation=robot_state.get("rotation"),
    )
    try:
        logger.info(PROGRESS + f"Env state: {json.dumps(ctx.sim_state)}" + ENDC)
    except Exception:
        pass

    combined_summary = "\n".join(
        f"--- Attempt {i+1} Summary ---\n{s}"
        for i, s in enumerate(attempt_summaries)
    )
    retry_prompt += "\n" + TASK_FAILURE_PROMPT.replace("[INSERT TASK SUMMARY]", combined_summary)
    # Measured (not VLM) direction advice: survives the LLM summary verbatim, so a pull that
    # never moved the part is not simply repeated (helpers.pull_proprio.retry_direction_hint).
    if task.retry_direction_hint:
        retry_prompt += "\nMEASURED PULL RESULT OF THE LAST ATTEMPT:\n" + task.retry_direction_hint + "\n"
        logger.info(PROGRESS + f"Retry prompt: added measured direction hint -> {task.retry_direction_hint}" + ENDC)
        task.retry_direction_hint = None

    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
    messages = models.call_llm_cached(ctx.main_connection, ctx.client, args.language_model, retry_prompt, [], "system", options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": ctx.llm_cache, "conversation_key": task.conversation_key})
    task.conversation_messages = messages
    task.failed_task = False  # reset to resume normal flow on the retry
    return messages


def continue_task_turn(ctx, task, feedback):
    """Continue the CURRENT attempt (state: not completed, not failed): send the
    execution feedback back to the LLM and get its next response.

    Cases handled:
      - Attaches the latest head/wrist frames + EE pose snippet when
        config.ENABLE_EEF_POS_IMAGE and args.lm_images allow it.
      - Never sends an empty user turn: a block may print nothing (logger output is not
        captured) and, with images off, leave both feedback and image paths empty; some
        providers (e.g. AWS Bedrock) reject a conversation ending on the assistant
        message -> falls back to CONTINUE_TASK_PROMPT.

    Returns: updated messages list.
    """
    args, logger = ctx.args, ctx.logger
    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
    img_paths, eef_pos = build_llm_context_images_and_pose(ctx.main_connection, ctx.api.trajectory_step, logger)
    if config.ENABLE_EEF_POS_IMAGE and eef_pos:
        feedback += f'\n{EEF_POS_SNIPPET}\n'.format(eef_pos=eef_pos)
    else:
        img_paths = None
    if not args.lm_images:
        img_paths = None
    if not (feedback and feedback.strip()) and not img_paths:
        feedback = CONTINUE_TASK_PROMPT

    messages = models.call_llm_cached(ctx.main_connection, ctx.client, args.language_model, feedback, task.conversation_messages, "user", image_paths=img_paths, options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": ctx.llm_cache, "conversation_key": task.conversation_key})
    task.conversation_messages = messages
    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)
    return messages


def run_task_agent_loop(ctx, task, prompt, scene_analysis, attempt_summaries):
    """Drive one (sub)task to termination: execute -> feedback -> next LLM turn.

    Loop invariant: task.conversation_messages always ends on an assistant response
    whose code blocks still need executing.

    Per iteration, exactly one of three outcomes:
      - task.completed_task -> leave the loop (review passed, or final attempt accepted).
      - task.failed_task    -> handle_task_failure(): summarize + start the next attempt.
      - otherwise           -> continue_task_turn(): feed results back into this attempt.

    Assumes the first assistant response was already generated by execute_task().
    Returns: final messages list.
    """
    messages = task.conversation_messages
    idle_turns, attempt_turns, last_step = 0, 0, ctx.api.trajectory_step
    max_idle = getattr(config, "max_idle_agent_turns", 10)
    max_turns = getattr(config, "max_agent_turns_per_attempt", 25)
    budget = getattr(getattr(ctx, "api", None), "budget", None)
    forced = False
    while not task.completed_task:
        feedback = execute_python_blocks(ctx, task, messages[-1]["content"])
        if not (task.completed_task or task.failed_task):
            # An LLM that refuses to end the attempt (keeps answering without moving the robot, or
            # keeps retrying the same motion forever) would never be reviewed: end the attempt.
            # Same when the attempt / command time budget (helpers.run_budget) is spent.
            step = ctx.api.trajectory_step
            idle_turns = idle_turns + 1 if step == last_step else 0
            attempt_turns += 1
            last_step = step
            reason = (f"{idle_turns} agent turns without robot motion" if idle_turns >= max_idle else
                      f"{attempt_turns} agent turns in this attempt" if attempt_turns >= max_turns else
                      (budget.expired() if budget is not None else None))
            if reason:
                ctx.logger.info(WARNING + f"{reason} and no task_completed(): ending the attempt for review." + ENDC)
                idle_turns = attempt_turns = 0
                forced = True
                ctx.api.task_completed(_forced=True)
        if (task.completed_task or task.failed_task) and budget is not None:
            dur = budget.end_attempt(ended_normally=not forced)
            if dur is not None:
                ctx.logger.info(PROGRESS + f"[budget] attempt took {dur:.0f} s"
                                + (" (forced end: not added to the time history)" if forced else "") + ENDC)
            forced = False
        if task.completed_task:
            break
        if task.failed_task:
            messages = handle_task_failure(ctx, task, prompt, scene_analysis, attempt_summaries, feedback)
            idle_turns, attempt_turns, last_step = 0, 0, ctx.api.trajectory_step
            if budget is not None:
                _start_attempt_budget(ctx, budget)
        else:
            messages = continue_task_turn(ctx, task, feedback)
    return task.conversation_messages


def _start_attempt_budget(ctx, budget):
    s = budget.start_attempt()
    ctx.logger.info(PROGRESS + f"[budget] attempt time budget {s / 60:.1f} min "
                    f"(task key {budget.task_key!r}); <= {budget.max_motion_calls_per_block} robot actions "
                    "per code block" + ENDC)


def execute_task(ctx, prompt, max_attempts=None, in_context_example=True, scene_analysis="",
                 *, require_insertion_grasp=False):
    """Run a single (sub)task to completion.

    Inputs:
      ctx : AgentContext - long-lived handles from init_agent.
      prompt : str - task prompt (e.g. "pick up the box", "open the door").
        May include review/verification instructions for the VLM reviewer.
      max_attempts : int - max attempts for THIS task (first attempt + retries with
        VLM review between each). Defaults to ctx.args.attempts when None. This is a
        small per-task cap and is distinct from the global args.attempts default.
      in_context_example : bool - include the in-context example on the first attempt.
      require_insertion_grasp : bool - check stable hold and report tip readiness separately.
      scene_analysis : str - perception-VLM scene description already produced by the
        planner for the current world state. Injected into the subtask MAIN_PROMPT's
        SCENE ANALYSIS section and reused across this task's attempts (perception is
        NOT re-run here).

    Returns TaskResult.
    """
    args = ctx.args
    logger = ctx.logger
    api = ctx.api
    client = ctx.client
    main_connection = ctx.main_connection
    llm_cache = ctx.llm_cache
    coords_section = ctx.coords_section
    sim_state = ctx.sim_state
    ee_pos_for_prompt = ctx.ee_pos_for_prompt

    if max_attempts is None:
        max_attempts = args.attempts

    # --- Fresh per-task state (function-call analogy) ---
    from task_state import TaskState
    task = TaskState(command=prompt, max_attempts=max_attempts, start_trajectory_step=api.trajectory_step)
    task.scene_analysis = scene_analysis
    task.scene_analysis_image_path = ctx.scene_analysis_image_path
    task.overall_command = getattr(ctx, "overall_command", None)
    task.skills = make_skill_session(ctx, "subtask")
    task.require_insertion_grasp = require_insertion_grasp and any(
        skill.name == "touch-guided-insertion" for skill in task.skills.index
    )
    api.task = task
    messages = []
    task.conversation_messages = messages
    attempt_summaries = []

    logger.info(PROGRESS + f"STARTING TASK... (max_attempts={max_attempts}) prompt={prompt!r}" + ENDC)
    if getattr(api, "budget", None) is not None:
        _start_attempt_budget(ctx, api.budget)

    # First-attempt prompt: detect_object tool + optional in-context example
    image_paths = [config.rgb_image_head_path]
    first_command = prepend_to_initial_command(prompt, args, logger)
    if task.require_insertion_grasp:
        first_command += _INSERTION_PICKUP_REQUIREMENT
    ic = IN_CONTEXT_EXAMPLE if in_context_example else ''
    if args.reset_eef:
        logger.info(PROGRESS + "--reset-eef: re-homing arm (RESET_EEF) before subtask..." + ENDC)
        api.reset_eef()

    robot_state = log_world_state(main_connection, logger, "subtask start")
    _eef = robot_state["eef_pos"]
    if _eef is not None:
        ee_pos_for_prompt = _eef
        logger.info(PROGRESS + f"Updated EE start pose for task: {ee_pos_for_prompt} "
                    f"(gripper_open={robot_state['gripper_open']})" + ENDC)
    new_prompt = _build_main_prompt(
        DETECT_OBJECT_TOOL, DETECT_OBJECT_TOOL_INITIAL_PLANNING,
        ee_pos_for_prompt, first_command, coords_section, ic,
        scene_analysis=scene_analysis,
        skills_index=task.skills.index_text(),
        tracking=args.tracking,
        vis_grasp=args.vis_grasp,
        gripper_open=robot_state["gripper_open"],
        gripper_holding=robot_state["gripper_holding"],
        gripper_width=robot_state["gripper_width"],
        base_pos=robot_state["base_pos"],
        ee_rotation=robot_state.get("rotation"),
    )

    try:
        _sim_state_str = json.dumps(sim_state)
        logger.info(PROGRESS + f"Env state: {_sim_state_str}" + ENDC)
    except Exception:
        pass

    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
    messages = models.call_llm_cached(
        main_connection, client, args.language_model, new_prompt, messages, role="system",
        image_paths=image_paths if args.lm_images else None,
        options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": llm_cache,
                 "conversation_key": task.conversation_key},
    )
    task.conversation_messages = messages
    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

    messages = run_task_agent_loop(ctx, task, prompt, scene_analysis, attempt_summaries)

    logger.info(OK + "FINISHED TASK!" + ENDC)
    end_state = log_world_state(main_connection, logger, "subtask end")
    insertion_ready = None
    if task.require_insertion_grasp:
        verified = (api.get_grasp_info() or {}).get("verified", {})
        insertion_ready = bool(verified.get("feature_direction_hand") and
                               verified.get("feature_offset_hand"))
        logger.info(f"[pickup] review={task.review_succeeded} insertion_ready={insertion_ready}")
    api.clear_grasp_markers()
    return TaskResult(
        success=bool(task.review_succeeded),
        attempts=task.attempt_number,
        summaries=attempt_summaries,
        messages=messages,
        reviewer_reason=task.review_reason,
        improvement_steps=task.review_improvement_steps,
        accepted_without_review=bool(task.accepted_without_review),
        robot_state_after=robot_state_sentence(end_state),
        insertion_ready=insertion_ready,
    )


# --- Planner + orchestration (single agentic loop) ----------------------
def _build_planner_prompt(ctx, command, scene_analysis="", skills_index=""):
    """Fill the merged PLANNER_PROMPT placeholders."""
    from prompts.planner_prompt import PLANNER_PROMPT, RECOVERY_FROM_FAILURE
    return (
        PLANNER_PROMPT
        .replace("[INSERT CODE BLOCK CONVENTIONS]", CODE_BLOCK_CONVENTIONS)
        .replace("[INSERT INITIAL PLANNING 1]", INITIAL_PLANNING_1)
        .replace("[INSERT INITIAL PLANNING 2]", INITIAL_PLANNING_2)
        .replace("[INSERT COLLISION AVOIDANCE]", COLLISION_AVOIDANCE)
        .replace("[INSERT RECOVERY_FROM_FAILURE]", RECOVERY_FROM_FAILURE)
        .replace("[INSERT SCENE ANALYSIS]", scene_analysis)
        .replace("[INSERT 3D COORDINATES PROMPT SECTION]", ctx.coords_section)
        .replace("[INSERT EE POSITION]", str(ctx.ee_pos_for_prompt))
        .replace("[INSERT TASK]", command)
        .replace("[INSERT SKILL TOOLS]", build_skill_tools_section(skills_index, start_number=4, scope="planner"))
        .replace("[INSERT SKILLS]", build_skills_section(skills_index, scope="planner"))
    )


def run_plan(ctx, command, max_iterations=None):
    """Drive one continuous agentic planner conversation for the user command.

    With args.no_plan, runs the raw command as a single execute_task.
    Otherwise the planner LLM observes the scene + command, then dispatches subtasks
    ONE AT A TIME via the execute_subtasks tool. After every subtask, perception is
    re-run on the (possibly changed) world state and the planner is re-invoked, so it
    can reevaluate before the next subtask - e.g. insert a "move the arm out of the
    way" subtask once an occluder is cleared, or replan on failure. The planner always
    terminates by calling plan_completed() or plan_failed().

    max_iterations caps planner LLM turns per command (defaults to
    ctx.args.max_planner_iter); after the cap the loop stops without a terminal decision.
    """
    args = ctx.args
    logger = ctx.logger

    if max_iterations is None:
        max_iterations = args.max_planner_iter
    ctx.overall_command = command    # shown to subtask reviewers (goal context)
    budget = getattr(getattr(ctx, "api", None), "budget", None)
    if budget is not None:
        budget.start_command()

    if args.no_plan:
        logger.info(PROGRESS + "Planner disabled (--no-plan): running command as a single task." + ENDC)
        return execute_task(ctx, command, max_attempts=args.attempts,
                            scene_analysis=run_scene_perception(ctx, command))

    from planner_api import PlannerAPI, get_planner_exec_locals

    planner = PlannerAPI(ctx, execute_task, logger)
    planner_locals = get_planner_exec_locals(planner, logger)
    planner_skills = make_skill_session(ctx, "planner")
    planner_locals.update(planner_skills.exec_locals())

    scene_analysis = run_scene_perception(ctx, command)
    planner.scene_analysis = scene_analysis
    prompt = _build_planner_prompt(ctx, command, scene_analysis=scene_analysis,
                                   skills_index=planner_skills.index_text())
    image_paths = [config.rgb_image_head_path] if args.lm_images else None
    logger.info(PROGRESS + "Planner: generating plan / dispatch..." + ENDC)
    messages = models.call_llm_cached(
        ctx.main_connection, ctx.client, args.language_model, prompt, [], role="system",
        image_paths=image_paths,
        options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": ctx.llm_cache,
                 "conversation_key": "planner"},
    )

    iteration = 0
    # LLM-defined names carried between planner turns; lives for THIS planner run only.
    planner_carried = {}
    while not (planner.plan_completed_flag or planner.plan_failed_flag) and iteration < max_iterations:
        iteration += 1
        subtasks_before = len(planner.subtask_results)
        new_prompt = _run_planner_code_blocks(messages, planner_locals, planner_skills, planner_carried)

        if planner.plan_completed_flag or planner.plan_failed_flag:
            break
        if budget is not None and budget.command_expired():
            logger.info(WARNING + f"Planner: command time budget ({budget.command_s / 60:.0f} min) spent - "
                        "no more subtasks." + ENDC)
            break

        # Re-run perception after every subtask: the executed subtask may have
        # changed the scene (cleared occluders, opened a door, or left the arm
        # occluding the next target). The planner reevaluates this fresh analysis
        # and may insert a new subtask (e.g. move the arm away) before continuing.
        # Turns that ran no subtask (e.g. a load_skill call) leave the world untouched,
        # so perception is skipped and the previous analysis still stands.
        if len(planner.subtask_results) > subtasks_before:
            scene_analysis = run_scene_perception(ctx, command)
            planner.scene_analysis = scene_analysis
            new_prompt = (
                "UPDATED SCENE ANALYSIS (perception VLM, current head-camera image):\n"
                f"{scene_analysis}\n\n" + new_prompt
            )

        logger.info(PROGRESS + f"Planner: iteration {iteration}/{max_iterations}..." + ENDC)
        messages = models.call_llm_cached(
            ctx.main_connection, ctx.client, args.language_model, new_prompt, messages, "user",
            options={"max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort, "cache": ctx.llm_cache,
                     "conversation_key": "planner"},
        )

    if not (planner.plan_completed_flag or planner.plan_failed_flag) and iteration >= max_iterations:
        # The last LLM reply above was never executed; honour a terminal decision in it
        # (plan_completed / plan_failed) without dispatching further subtasks.
        planner.dispatch_closed = True
        _run_planner_code_blocks(messages, planner_locals, planner_skills, planner_carried)

    if planner.plan_completed_flag:
        logger.info(OK + "Planner: overall command completed." + ENDC)
    elif planner.plan_failed_flag:
        logger.info(FAIL + "Planner: overall command marked unreachable." + ENDC)
    elif budget is not None and budget.command_expired():
        logger.info(WARNING + "Planner: stopped - command time budget spent." + ENDC)
    else:
        logger.info(WARNING + f"Planner: stopped after {max_iterations} iterations without a terminal decision." + ENDC)
    return planner


def _run_planner_code_blocks(messages, planner_locals, skills=None, carried=None):
    """Execute the ```python blocks in the planner's latest message; return the
    follow-up user prompt built from captured stdout / errors (plus any skill text
    requested via load_skill/read_file, which is appended verbatim rather than printed).

    `carried` is the planner's cross-turn namespace (owned by run_plan, one dict per
    planner run) and is reused in place, so names the planner defined in earlier turns keep
    ordinary Python semantics here - see _refresh_exec_env(). Pass None for a throwaway
    namespace that lives only for this response.
    """
    new_prompt = ""
    content = messages[-1]["content"] if messages and isinstance(messages[-1], dict) else ""
    code_block = content.split("```python")
    if len(code_block) > 1:
        block_number = 0
        exec_env = _refresh_exec_env({} if carried is None else carried, [planner_locals])
        for block in code_block:
            if len(block.split("```")) > 1:
                code = block.split("```")[0]
                block_number += 1
                try:
                    f = StringIO()
                    with redirect_stdout(f):
                        exec(code, exec_env)
                except (Exception, SystemExit):   # SystemExit from LLM code must not end the run
                    error_message = traceback.format_exc()
                    new_prompt += ERROR_CORRECTION_PROMPT.replace("[INSERT BLOCK NUMBER]", str(block_number)).replace("[INSERT ERROR MESSAGE]", error_message)
                    new_prompt += "\n"
                else:
                    s = f.getvalue()
                    if s:
                        new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                        new_prompt += "\n"
    else:
        new_prompt += ("No planner tool call detected. Emit a ```python block calling "
                       "execute_subtasks([...]), or plan_completed()/plan_failed().")

    skill_text = skills.drain_pending() if skills is not None else ""
    if skill_text:
        new_prompt += "\n" + SKILLS_FEEDBACK_HEADER + skill_text
    return new_prompt

