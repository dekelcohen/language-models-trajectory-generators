import os
import numpy as np
from debug.dbg_utils import init_loguru_logger
from PIL import Image
import traceback
import time
import config
import math
from robot import Robot
from robot_profiles import get_robot_profile
from common_utils import Trajectory, ee_pose_to_grasp_matrix, normalize_grasp_viz_poses
from debug import trace_utils
from providers.env_sim_util import _rotmat_to_quat_xyzw
from sim_adapter import get_adapter
from sim_envs.registry import get_simenv
from config import OK, PROGRESS, FAIL, ENDC
from config import CAPTURE_IMAGES, ADD_BOUNDING_CUBES, ADD_TRAJECTORY_POINTS, EXECUTE_TRAJECTORY, OPEN_GRIPPER, CLOSE_GRIPPER, TASK_COMPLETED, RESET_EEF, GET_ROBOT_STATE, GET_STATE, VISUALIZE_GRASP_POSE, VISUALIZE_BOUNDING_BOX, CLEAR_GRASP_MARKERS, TOUCH_INSERT
from config import START_TRACKING, STOP_TRACKING, GET_TRACKING_REPORT
# --- Debug helpers ------------------------------------------------------
# These build app-level overlays (bounding boxes, grasp poses, trajectory previews) out of
# two adapter primitives - ``draw_marker_sphere`` and ``draw_marker_cylinder`` - so the
# composition is written once and every simulator renders the same picture. Each takes the
# adapter as its first argument rather than reaching for a module-level client.
def add_debug_sphere(sim, pos_xyz, radius=0.015, color=(1, 0, 0, 1)):
    """
    Create a visual-only sphere at the specified 3D world coordinate.
    No collision shape and 0 mass so it doesn't affect physics.
    Returns a marker id or None on failure.
    """
    return sim.draw_marker_sphere(pos_xyz, radius, color)


def remove_debug_sphere(sim, marker_id):
    """Remove a previously created debug sphere by its marker id."""
    sim.remove_marker(marker_id)


def add_debug_cylinder_between(sim, p1, p2, radius=0.004, color=(1, 0, 0, 1)):
    """Draw a thin visual cylinder between two 3D points; returns a marker id or None.
    Rendered as a camera-visible marker (not a viewer overlay) so it shows up in captures.
    """
    return sim.draw_marker_cylinder(p1, p2, radius, color)

def draw_bounding_box(sim, cube_coords, line_radius=0.002, sphere_radius=0.004, color=(0, 1, 0, 1)):
    """Draw a 3D bounding box using visual cylinders/spheres so it renders in camera captures.

    Args:
        sim: the active SimAdapter.
        cube_coords: List of 9 coordinates.
                     Indices 0-3 are the bottom face corners.
                     Indices 5-8 are the top face corners.
                     Index 4 is typically the center point.
        line_radius: Radius of the cylinders drawing the edges.
        sphere_radius: Radius of the spheres at the corners and center.
        color: RGBA color of the bounding box (default green).

    Returns:
        list of marker IDs (for optional removal later via sim.remove_marker).
    """
    body_ids = []
    
    # Box edges defined by pairs of indices
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom face
        (5, 6), (6, 7), (7, 8), (8, 5),  # Top face
        (0, 5), (1, 6), (2, 7), (3, 8)   # Vertical edges connecting the faces
    ]
    
    # Draw cylindrical edges
    for i, j in edges:
        if i < len(cube_coords) and j < len(cube_coords):
            bid = add_debug_cylinder_between(sim, cube_coords[i], cube_coords[j], radius=line_radius, color=color)
            if bid is not None:
                body_ids.append(bid)

    # Draw spheres at the corners and the center point (index 4)
    for i in range(min(9, len(cube_coords))):
        # Optional: Make the center sphere slightly larger or a different color if needed
        # current_color = (1, 0, 0, 1) if i == 4 else color 
        bid = add_debug_sphere(sim, cube_coords[i], radius=sphere_radius, color=color)
        if bid is not None:
            body_ids.append(bid)

    return body_ids
    
def draw_grasp_pose(sim, pose_4x4, axis_length=0.06, finger_length=0.04, finger_spread=0.04, cylinder_radius=0.003, tcp_depth=0.08, color=(1, 0.6, 0, 1)):
    """Draw a gripper pose in 3D using visual cylinders/spheres.

    Works headless as well as in a GUI (unlike viewer-overlay debug lines).

    Grasp pose convention (e.g. GraspNet / AnyGrasp):
      - Origin: gripper base frame (between finger pivot points).
      - X-axis: finger closing/opening direction.
      - Z-axis: approach direction (from base toward fingertips/object).
      - TCP (contact point) is at origin + Z * tcp_depth.

    Draws:
      - RGB coordinate axes (X=red, Y=green, Z=blue) at the TCP.
      - A simplified gripper: two fingers spread along X, extending
        backward (-Z) from the TCP toward the wrist.

    Args:
        sim: the active SimAdapter.
        pose_4x4: 4x4 homogeneous transformation matrix (numpy array).
        axis_length: length of each drawn axis (metres).
        finger_length: length of each finger line.
        finger_spread: half-distance between the two fingers (gripper opening).
        cylinder_radius: radius of the drawn cylinders.
        tcp_depth: distance from pose origin to fingertip contact point along Z.
        color: RGBA of the drawn gripper body (the RGB axes keep their fixed colours).

    Returns:
        list of marker IDs (for optional removal later via sim.remove_marker).
    """
    pose = np.array(pose_4x4, dtype=float)
    origin = pose[:3, 3]
    x_axis = pose[:3, 0]
    y_axis = pose[:3, 1]
    z_axis = pose[:3, 2]  # approach direction

    # TCP (contact point) is ahead of the frame origin along approach
    tcp = origin + z_axis * tcp_depth

    body_ids = []

    # Draw coordinate frame axes at TCP
    body_ids.append(add_debug_cylinder_between(sim, tcp, tcp + x_axis * axis_length, radius=cylinder_radius, color=(1, 0, 0, 1)))
    body_ids.append(add_debug_cylinder_between(sim, tcp, tcp + y_axis * axis_length, radius=cylinder_radius, color=(0, 1, 0, 1)))
    body_ids.append(add_debug_cylinder_between(sim, tcp, tcp + z_axis * axis_length, radius=cylinder_radius, color=(0, 0, 1, 1)))

    # Draw simplified gripper fingers
    # X-axis = finger closing/opening direction; Z-axis = approach direction
    # Fingertips at TCP; fingers extend backward (-Z, toward wrist)
    finger_left_tip = tcp + x_axis * finger_spread
    finger_right_tip = tcp - x_axis * finger_spread
    finger_left_base = finger_left_tip - z_axis * finger_length
    finger_right_base = finger_right_tip - z_axis * finger_length

    gripper_color = color  # orange by default
    # Finger lines
    body_ids.append(add_debug_cylinder_between(sim, finger_left_base, finger_left_tip, radius=cylinder_radius, color=gripper_color))
    body_ids.append(add_debug_cylinder_between(sim, finger_right_base, finger_right_tip, radius=cylinder_radius, color=gripper_color))
    # Crossbar connecting finger bases
    body_ids.append(add_debug_cylinder_between(sim, finger_left_base, finger_right_base, radius=cylinder_radius, color=gripper_color))
    # Palm line (connecting crossbar center further back toward wrist)
    crossbar_center = (finger_left_base + finger_right_base) / 2
    palm_end = crossbar_center - z_axis * 0.01
    body_ids.append(add_debug_cylinder_between(sim, crossbar_center, palm_end, radius=cylinder_radius * 0.7, color=gripper_color))

    # TCP sphere (grasp contact point)
    body_ids.append(add_debug_sphere(sim, tcp.tolist(), radius=cylinder_radius * 2, color=gripper_color))

    return [bid for bid in body_ids if bid is not None]


def ee_grasp_marker_depth(profile):
    """Distance from a commanded trajectory point to the finger contact point.

    A trajectory point names where the *fingers* go, and ``Robot._apply_gripper_depth_offset``
    drives the end-effector **link** ``gripper_depth_offset`` further along the approach
    axis. Where the fingers then really close depends on the hand: franka's
    ``panda_grasptarget`` is the pad centre (so 0.06 m), while sawyer's ``right_hand`` is a
    bare wrist frame with the robotiq 2f-85 attached 0.168 m ahead of it (so -0.12 + 0.168 =
    0.048 m). Using ``gripper_depth_offset`` alone would put the sawyer marker 16.8 cm off,
    on the wrong side of the commanded point.
    """
    return float(profile.gripper_depth_offset) + float(profile.ee_to_finger_contact)


def draw_ee_grasp_pose(sim, pose, profile, color=(1, 0.6, 0, 1), **kwargs):
    """Draw the gripper as it will really sit when the arm reaches ``pose``.

    Args:
        sim: the active SimAdapter.
        pose: an end-effector pose the LLM/trajectory pipeline produced - length-4
            ``[x, y, z, rotation]`` (top-down) or length-6 ``[x, y, z, roll, pitch, yaw]``.
        profile: the active ``RobotProfile``; supplies the contact depth and the real
            finger dimensions, so the marker matches the hand in the capture instead of
            the GraspGen defaults.

    Returns the marker ids, so the caller can clear them later.
    """
    matrix = ee_pose_to_grasp_matrix(pose)
    return draw_grasp_pose(sim, matrix,
                           finger_length=kwargs.pop("finger_length", float(profile.finger_length)),
                           finger_spread=kwargs.pop("finger_spread", float(profile.finger_half_spread)),
                           tcp_depth=kwargs.pop("tcp_depth", ee_grasp_marker_depth(profile)),
                           color=color,
                           **kwargs)




def _parse_grasp_viz_payload(payload):
    """Unpack a VISUALIZE_GRASP_POSE payload into ``(kind, poses, desc)``.

    ``api.visualize_grasp_pose`` sends the tagged dict; a bare array is still accepted so
    the legacy GraspGen path (raw ``(4,4)`` / ``(N,4,4)`` matrices) keeps working.
    """
    if isinstance(payload, dict):
        kind = payload.get("kind", "matrix")
        poses = payload.get("poses", [])
        desc = payload.get("desc") or ""
        if kind not in ("ee", "matrix"):
            raise ValueError(f"Unknown grasp visualization kind '{kind}'.")
        return kind, list(poses), desc
    kind, poses = normalize_grasp_viz_poses(payload)
    return kind, poses, ""


def _fmt_grasp_poses(kind, poses, max_shown=3):
    """Short, log-friendly rendering of the poses being drawn."""
    if kind == "ee":
        shown = [[round(float(v), 3) for v in pose] for pose in poses[:max_shown]]
    else:
        shown = [[round(float(np.asarray(pose)[r, 3]), 3) for r in range(3)] for pose in poses[:max_shown]]
    suffix = "" if len(poses) <= max_shown else f" (+{len(poses) - max_shown} more)"
    return f"{shown}{suffix}"


# --- Trajectory visualization helpers ----------------------------------
COLOR_TABLE = [
    (1,0,0,0.8),(0,0.6,0,0.8),(0,0.5,1,0.8),(1,0.5,0,0.8),
    (0.7,0,1,0.8),(1,0,0.7,0.8),(0,0.8,0.8,0.8),(0.8,0.8,0,0.8),
    (0.5,0.5,0.5,0.8),(0.2,0.2,1,0.8)
]

def _resolve_color(spec, color_cycle_idx):
    if isinstance(spec, str):
        name = spec.strip().lower()
        named = {
            'red': (1,0,0,0.8), 'green': (0,0.6,0,0.8), 'blue': (0,0.5,1,0.8),
            'orange': (1,0.5,0,0.8), 'purple': (0.7,0,1,0.8), 'magenta': (1,0,0.7,0.8),
            'cyan': (0,0.8,0.8,0.8), 'yellow': (0.8,0.8,0,0.8), 'gray': (0.5,0.5,0.5,0.8)
        }
        if name == 'random':
            c = COLOR_TABLE[color_cycle_idx % len(COLOR_TABLE)]
            return c, (color_cycle_idx + 1) % len(COLOR_TABLE)
        if name in named:
            return named[name], color_cycle_idx
    return (0,1,1,0.8), color_cycle_idx  # default cyan



def handle_add_trajectory_points(sim, trajectory, color_spec, permanent, marker_spec, logger,
                                 marker_steps, permanent_ids, color_cycle_idx):
    """Add trajectory preview visualization with spheres (+ optional polyline).
    - marker_steps: list of lists of ids (rolling history for non-permanent)
    - permanent_ids: list of ids that persist
    - Returns updated (marker_steps, permanent_ids, color_cycle_idx)
    """
    rgba, color_cycle_idx = _resolve_color(color_spec, color_cycle_idx)
    trajectory_points = [point[:3] for point in trajectory]
    
    # Add spheres and optional segments
    step_ids = []
    try:
        # Optional connecting polyline
        if isinstance(marker_spec, str) and marker_spec.lower() == 'line' and len(trajectory_points) > 1:
            rgb = [rgba[0], rgba[1], rgba[2], rgba[3] if len(rgba) > 3 else 0.8]
            for i in range(len(trajectory_points) - 1):
                _lid = add_debug_cylinder_between(sim, trajectory_points[i], trajectory_points[i+1], radius=0.004, color=rgb)
                if _lid is not None:
                    if permanent:
                        permanent_ids.append(_lid)
                    else:
                        step_ids.append(_lid)
        # Spheres at points
        for _pt in trajectory_points:
            _mid = add_debug_sphere(sim, _pt, radius=0.015, color=rgba)
            if _mid is not None:
                if permanent:
                    permanent_ids.append(_mid)
                else:
                    step_ids.append(_mid)
    except Exception as e:
        print("[Env] Warning: handle_add_trajectory_points draw failed:", e)
        try:
            traceback.print_exc()
        except Exception:
            pass

    # Rolling window pruning for non-permanent batches
    if not permanent and len(step_ids) > 0:
        marker_steps.append(step_ids)
        try:
            while len(marker_steps) > getattr(config, "visualize_traj_history_steps", 6):
                old_ids = marker_steps.pop(0)
                for _id in old_ids:
                    try:
                        remove_debug_sphere(sim, _id)
                    except Exception:
                        pass
        except Exception:
            pass

    # Debug points (RGB only)
    try:
        sim.draw_debug_points(trajectory_points, [[rgba[0], rgba[1], rgba[2]]] * len(trajectory_points), point_size=5, life_time=0)
    except Exception:
        pass

    if logger is not None:
        try:
            logger.info(OK + "Finished adding trajectory points to the environment!" + ENDC)
        except Exception:
            pass
    return marker_steps, permanent_ids, color_cycle_idx

# --- Simulation Environment Profiles -----------------------------------
# Sim-env profiles (grasp / door / franka_kitchen / ...) live in the
# sim_envs package. Resolve a --task name via sim_envs.registry.get_simenv.

def trajectory_point_orientation(ee_start_orientation_e, point):
    """Orientation a trajectory point asks for, as ``robot.move`` consumes it.

    Pose length is the format discriminator (see ``common_utils``):
      * len 4 -> ``[x, y, z, rotation]``, top-down. The historical expression, kept
        literally so no existing top-down task can drift.
      * len 6 -> ``[x, y, z, roll, pitch, yaw]``, absolute orientation, produced by
        ``side_grasp_pose()`` for targets with no graspable top face.
    """
    if len(point) == 6:
        return np.array(point[3:6], dtype=float)
    if len(point) == 4:
        return np.array(ee_start_orientation_e) + np.array([0, 0, point[3]])
    raise ValueError(
        f"Trajectory point must have length 4 or 6, got {len(point)}: {point}"
    )


class Environment:

    def __init__(self, args, sim):
        self.mode = args.mode
        # Make the sim honor --task similarly to Metaworld
        self.task = args.task
        #: The active SimAdapter. Everything below - and every sim-env profile - issues
        #: primitives through it, so this class has no simulator import at all.
        self.sim = sim
        self._strict_setup = getattr(args, "sim", None) == "mujoco"
        self.simenv = get_simenv(self.task, sim)
        self._apply_required_robot(args)

    def _apply_required_robot(self, args):
        """Force the robot model when the scene only works with one.

        Runs in the environment subprocess, so mutating args is local to it and
        never rewrites the user's CLI choice for the rest of the pipeline.
        """
        try:
            required = self.simenv.required_robot()
        except Exception as e:
            print("[Env] Warning: required_robot() failed:", e)
            return
        if not required:
            return
        current = args.robot
        if current != required:
            print(
                f"[Env] Task '{self.task}' requires robot '{required}'; "
                f"overriding --robot {current}."
            )
            try:
                args.robot = required
            except Exception as e:
                print("[Env] Warning: could not override robot selection:", e)

    def load(self):
        # Apply per-task overrides and load assets via the selected SimEnv
        try:
            self.simenv.apply(self)
        except Exception as e:
            if self._strict_setup:
                raise
            print("[Env] Warning: failed to apply SimEnv overrides:", e)
            traceback.print_exc()

        # Debug visualizer camera
        self.sim.reset_viewer_camera(
            config.camera_distance,
            config.camera_yaw,
            config.camera_pitch,
            config.camera_target_position,
        )

        # Load task-specific assets
        try:            
            self.simenv.load_assets(self)
        except Exception as e:
            if self._strict_setup:
                raise
            print("[Env] Warning: failed to load SimEnv assets:", e)
            traceback.print_exc()

        # Scene-specific friction / joint motor setup
        try:
            self.simenv.tune_physics()
        except Exception as e:
            if self._strict_setup:
                raise
            print("[Env] Warning: failed to tune SimEnv physics:", e)
            traceback.print_exc()

        if self.mode == "default":
            self.sim.set_viewer_options(show_gui=False, shadows=False)



    def update(self):

        # Scenes with coupled mechanisms the physics engine cannot simulate on its own
        # (e.g. Franka Kitchen knob -> burner plate) drive them here, every step.
        try:
            self.simenv.step_hook()
        except Exception as e:
            print("[Env] Warning: SimEnv step_hook failed:", e)
            traceback.print_exc()

        self.sim.step()
        # Pace at most to real time: sleep only what is left of control_dt (a slow sim such as Genesis
        # already takes longer than dt per step, so a full sleep here only doubled the wall time).
        now = time.perf_counter()
        last = getattr(self, "_last_update_t", None)
        wait = config.control_dt - (now - last) if last is not None else config.control_dt
        time.sleep(max(0.0, wait))
        self._last_update_t = time.perf_counter()
    

#: Franka Hand finger stroke (fully open width).
FRANKA_MAX_WIDTH_M = 0.08


def _ext_force(sim, robot):
    """External force on the hand from the joint torques (libfranka ``O_F_ext_hat_K`` analogue):
    applied minus gravity torques through J^T. None where the simulator has no robot model."""
    try:
        if not sim.supports_torque_control():   # e.g. PyBullet: motor torques do not match a gravity model
            return None
        from touch.state import wrench_from_joint_torques
        arm = robot.joint_indices[:robot.profile.arm_joint_count]
        tau = [sim.get_joint_state(robot.id, j).applied_torque for j in arm]
        J = sim.get_link_jacobian(robot.id, robot.ee_index, arm)
        g = sim.get_gravity_torques(robot.id, arm)
        return wrench_from_joint_torques(J, tau, g)[:3]
    except Exception:
        return None


def _held_track(robot, pick=False):
    """(name, distance m) of the tracked part nearest the fingers, measured (not predicted /
    tentative) only. ``pick`` chooses the part (within 8 cm); later calls follow that name."""
    session = getattr(robot, "tracking_session", None)
    rep = getattr(session, "last_report", None) if session is not None else None
    if rep is None:
        return None, None
    names = list(rep.objects) if pick else [getattr(robot, "slip_track_name", None)]
    best = (None, None)
    for name in names:
        obj = rep.get(name) if name else None
        pose = getattr(obj, "pose", None)
        if obj is None or obj.lost or obj.predicted or getattr(pose, "tentative", False):
            continue
        d = rep.distance(name)
        if d is not None and (best[1] is None or d < best[1]) and (not pick or d < 0.08):
            best = (name, d)
    return best


GUARD_DEFAULT = {"mode": "hold", "on_trip": "stop", "part": None, "max_force": None, "settle_s": 0.0}


def _guard_spec(robot):
    spec = getattr(robot, "guard_spec", None)
    return spec if spec else dict(GUARD_DEFAULT)


def _set_motion_guard(sim, robot, spec):
    """SET_MOTION_GUARD: store the guard spec and re-arm on the next waypoint (push: always;
    hold: when the gripper is closed on something)."""
    new = dict(GUARD_DEFAULT)
    new.update({k: v for k, v in (spec or {}).items() if k in GUARD_DEFAULT})
    if new["mode"] not in ("hold", "push", "off"):
        raise ValueError(f"guard mode must be hold | push | off, got {new['mode']!r}")
    if new["on_trip"] not in ("stop", "return"):
        raise ValueError(f"on_trip must be stop | return, got {new['on_trip']!r}")
    robot.guard_spec = new
    if getattr(robot, "slip_guard", None) is not None:
        robot.slip_guard.disarm()
    robot.slip_guard_pending = new["mode"] == "push" or (new["mode"] == "hold" and not robot.gripper_open)
    return new


def _reacquire(robot, name):
    """Where the tracker sees ``name`` now (after the post-trip settle). None without a track."""
    session = getattr(robot, "tracking_session", None)
    rep = getattr(session, "last_report", None) if session is not None else None
    if rep is None or not name:
        return None
    obj = rep.get(name)
    if obj is None or obj.lost:
        return {"part": name, "part_pos": None, "trusted": False, "lost": True}
    p = rep.world_point(name)
    pose = getattr(obj, "pose", None)
    return {"part": name, "part_pos": None if p is None else [round(float(v), 4) for v in p],
            "trusted": bool(not obj.predicted and not getattr(pose, "tentative", False)),
            "lost": False, "latency_s": None if getattr(rep, "latency_s", None) is None
            else round(float(rep.latency_s), 3)}


def _slip_guard_sample(sim, robot, i, cmd=None):
    """Feed one waypoint to the grasp-slip / contact guard (touch/slip_guard.py). Arms it on the
    first sample after a close that holds something (hold mode) or after ``guard_motion("push")``.
    Returns the verdict or None."""
    spec = _guard_spec(robot)
    push = spec["mode"] == "push"
    if not getattr(config, "slip_guard_enabled", True) or spec["mode"] == "off":
        return None
    if robot.gripper_open and not push:
        return None
    guard = getattr(robot, "slip_guard", None)
    pos, width, holding = _motion_sample(sim, robot)
    if getattr(robot, "slip_guard_pending", False):
        robot.slip_guard_pending = False
        if not push and (not holding or width is None):
            return None
        from touch.slip_guard import GraspSlipGuard, SlipGuardConfig
        cfg = SlipGuardConfig(mode=spec["mode"])
        if spec.get("max_force"):
            cfg.jam_load = float(spec["max_force"])
        guard = robot.slip_guard = GraspSlipGuard(cfg)
        guard.arm(width if (holding and not robot.gripper_open) else None, pos)
        if os.environ.get("SLIP_GUARD_TRACE"):
            print(f"[slip_guard] ARMED i={i} mode={spec['mode']} w0={width} pos={np.round(pos, 3).tolist()}", flush=True)
        if spec.get("part"):
            robot.slip_track_name = spec["part"]
            robot.slip_track_d0 = _held_track(robot)[1]
        else:
            robot.slip_track_name, robot.slip_track_d0 = _held_track(robot, pick=True)
        return None
    if guard is None or not guard.armed:
        return None
    force = _ext_force(sim, robot) if i % max(1, int(getattr(config, "slip_guard_force_every", 2))) == 0 else None
    name = getattr(robot, "slip_track_name", None)
    d = _held_track(robot)[1] if name else None
    rise = None if d is None else max(0.0, d - (robot.slip_track_d0 or 0.0))
    if os.environ.get("SLIP_GUARD_TRACE"):
        print(f"[slip_guard] i={i} pos={np.round(pos, 3).tolist()} w={width} "
              f"|F|={None if force is None else round(float(np.linalg.norm(force)), 1)} rise={rise}", flush=True)
    return guard.update(pos, width=width, force=force, track_dist=rise, track_name=name, cmd=cmd)


def _gripper_proprio(sim, robot):
    """Measured finger opening, as a real gripper's width sensor reports it.

    ``gripper_holding`` is True when the gripper was commanded closed but the fingers
    stalled clearly short of fully closed - i.e. something is between them. Franka only;
    other grippers report None (unknown). ``eef_pos_at_close`` is where the hand was when
    the gripper last closed (None while open): with ``gripper_holding`` it tells how far the
    held object has been carried since it was grasped.
    """
    at_close = getattr(robot, "eef_pos_at_close", None)
    tilt = getattr(robot, "max_tilt_since_close", None)
    if robot.robot != "franka":
        return {"gripper_width": None, "gripper_holding": None, "eef_pos_at_close": at_close,
                "max_tilt_since_close": tilt}
    width = float(sum(sim.get_joint_state(robot.id, j).position for j in robot.gripper_joint_indices))
    if width > FRANKA_MAX_WIDTH_M + 0.005:
        # Physics artifact: a huge arm force dragged the fingers past their joint limits. A real
        # width sensor cannot read beyond its stroke - report the physical maximum, log for eval.
        print(f"[Env] Warning: finger joints past their limits (width {width:.3f} m) - sim artifact")
        width = FRANKA_MAX_WIDTH_M
    holding = (not robot.gripper_open) and width > config.gripper_holding_min_width_franka
    return {"gripper_width": round(width, 4), "gripper_holding": bool(holding), "eef_pos_at_close": at_close,
            "max_tilt_since_close": tilt}


def _measured_topdown_rotation(sim, robot, max_tilt_deg=25.0):
    """Hand yaw in the [x, y, z, rotation] pose convention, from forward kinematics (proprioception):
    the world-z rotation taking the home (rotation 0) orientation to the current one. None when the
    hand is not roughly top-down (the 4-number convention does not describe it) or unavailable."""
    try:
        _, quat = sim.get_link_pose(robot.id, robot.ee_index)
        cur = np.asarray(sim.matrix_from_quat(quat), float).reshape(3, 3)
        ref = np.asarray(sim.matrix_from_quat(sim.quat_from_euler(robot.ee_start_orientation_e)), float).reshape(3, 3)
        if np.degrees(np.arccos(np.clip(cur[:, 2] @ ref[:, 2], -1.0, 1.0))) > max_tilt_deg:
            return None
        rel = cur @ ref.T
        return round(float(np.arctan2(rel[1, 0], rel[0, 0])), 3)
    except Exception:
        return None


def _log_insert_truth(sim, env, robot, spec, logger, when):
    """EVALUATION ONLY (log file, never sent to the agent): true plug tip / axis vs the port, and the
    true eef->tip offset vs the agent's ``tool_offset``, to compare LLM runs with the GT harness."""
    try:
        st = env.simenv.get_state()
        if "plug_tip_pos" not in st or "port_pos" not in st:
            return
        tip, port = np.asarray(st["plug_tip_pos"], float), np.asarray(st["port_pos"], float)
        eef = np.asarray(sim.get_link_pose(robot.id, robot.ee_index)[0], float)
        axis = np.asarray(st.get("plug_axis", [np.nan] * 3), float)
        tilt = np.degrees(np.arccos(np.clip(axis @ np.asarray(spec["axis"], float), -1, 1)))
        logger.info(PROGRESS + f"[eval] insert {when}: tip-port {np.round(1000 * (tip - port), 1).tolist()}mm "
                    f"plug_axis {np.round(axis, 3).tolist()} (tilt {tilt:.1f}deg vs axis) "
                    f"true eef->tip {np.round(1000 * (tip - eef), 1).tolist()}mm vs tool_offset "
                    f"{np.round(1000 * np.asarray(spec.get('tool_offset', (0, 0, 0)), float), 1).tolist()}mm "
                    f"depth {1000 * st.get('insertion_depth', np.nan):.1f}mm" + ENDC)
    except Exception as e:
        logger.info(PROGRESS + f"[eval] insert truth log failed: {e}" + ENDC)


def _touch_insert(sim, env, robot, spec, logger):
    """TOUCH_INSERT: touch-guided insertion of the held part (touch/sim_runner.py).

    Reply ``[message, result]``; result is proprioceptive only (outcome, events, advance_mm...).
    """
    if not sim.supports_torque_control() or robot.robot != "franka":
        return [FAIL + "Touch insertion is not available on this simulator/robot." + ENDC,
                {"outcome": "unsupported"}]
    try:
        from touch.insertion import InsertConfig
        from touch.sim_runner import run_touch_insert

        arm_n = robot.profile.arm_joint_count
        controller = None
        if spec.get("mode") == "contact":
            from touch.guarded import GuardedMoveController
            g = spec.get("guarded") or {}
            controller = GuardedMoveController(spec["axis"], log=lambda m: logger.info(PROGRESS + m + ENDC),
                                               **{k: float(v) for k, v in g.items()})
            cfg = None
        else:
            cfg = InsertConfig(**{k: (tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v))
                                  for k, v in (spec.get("config") or {}).items()})
            _log_insert_truth(sim, env, robot, spec, logger, "start")

        def _on_phase(ph):
            # eval-only: the truth when the seat check starts / ends (the end-of-call truth comes
            # after the back-off, when a plug that was in may already have fallen out)
            if ph in ("verify", "done"):
                _log_insert_truth(sim, env, robot, spec, logger, f"phase {ph}")
        res = run_touch_insert(
            sim, robot.id, robot.ee_index, robot.joint_indices[:arm_n], list(robot.gripper_joint_indices),
            step=lambda: robot.step_env_and_record(env), dt=config.control_dt,
            axis=spec["axis"], tool_offset=spec.get("tool_offset", (0.0, 0.0, 0.0)),
            grip_force=float(spec.get("grip_force", 20.0)), max_s=float(spec.get("max_s", 20.0)),
            cfg=cfg, log=lambda m: logger.info(PROGRESS + m + ENDC), controller=controller,
            on_phase=None if controller is not None else _on_phase,
            wall_deadline=spec.get("wall_deadline"))
        robot.step_env_and_record(env, force_record=True)
        if controller is not None:
            ok = res.get("outcome") == "contact"
            return [(OK if ok else FAIL) + f"Guarded move finished: {res.get('outcome')}" + ENDC, res]
        ok = res.get("outcome") == "seated"
        _log_insert_truth(sim, env, robot, spec, logger, "end")
        return [(OK if ok else FAIL) + f"Touch insertion finished: {res.get('outcome')}" + ENDC, res]
    except Exception as e:
        logger.info(FAIL + f"TOUCH_INSERT failed: {e}\n{traceback.format_exc()}" + ENDC)
        return [FAIL + f"Touch insertion failed: {e}" + ENDC, {"outcome": "error", "error": str(e)}]


def _touch_pull(sim, env, robot, spec, logger):
    """TOUCH_PULL: touch-guided pull of the grasped handle (touch/pull.py). Reply ``[message, result]``."""
    if not sim.supports_torque_control() or robot.robot != "franka":
        return [FAIL + "Touch pull is not available on this simulator/robot." + ENDC, {"outcome": "unsupported"}]
    try:
        from touch.pull import PullConfig
        from touch.sim_runner import run_touch_pull

        arm_n = robot.profile.arm_joint_count
        cfg = PullConfig(**{k: (v if isinstance(v, (bool, dict)) or v is None else float(v))
                            for k, v in (spec.get("config") or {}).items()})
        res = run_touch_pull(
            sim, robot.id, robot.ee_index, robot.joint_indices[:arm_n], list(robot.gripper_joint_indices),
            step=lambda: robot.step_env_and_record(env), dt=config.control_dt, direction=spec["direction"],
            grip_force=float(spec.get("grip_force", 30.0)), max_s=float(spec.get("max_s", 20.0)),
            cfg=cfg, log=lambda m: logger.info(PROGRESS + m + ENDC))
        robot.step_env_and_record(env, force_record=True)
        ok = res.get("outcome") in ("opened", "end_stop")
        return [(OK if ok else FAIL) + f"Touch pull finished: {res.get('outcome')}" + ENDC, res]
    except Exception as e:
        logger.info(FAIL + f"TOUCH_PULL failed: {e}\n{traceback.format_exc()}" + ENDC)
        return [FAIL + f"Touch pull failed: {e}" + ENDC, {"outcome": "error", "error": str(e)}]


def _hand_tilt(sim, robot):
    """Measured hand tilt from upright: (degrees, unit [dx, dy] of the side that went DOWN).

    The hand's local z is its approach axis (straight down when upright). Tilting the hand
    lowers one horizontal side d and swings the approach axis toward -d, so the lowered side
    is minus the approach axis' horizontal part (None when the hand is ~upright).
    """
    _, q = sim.get_link_pose(robot.id, robot.ee_index)
    x, y, z, w = map(float, q)
    approach = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    tilt = float(np.degrees(np.arccos(np.clip(-approach[2], -1.0, 1.0))))
    horizontal = -approach[:2]
    norm = float(np.linalg.norm(horizontal))
    dip = [round(float(v), 3) for v in horizontal / norm] if norm > 1e-6 else None
    return tilt, dip


def _record_tilt_while_holding(sim, robot):
    """Keep the largest measured hand tilt since the gripper closed (pour evidence for the review).

    Sampled at the end of every executed trajectory, so a pour that is held and then tilted back
    upright (the end-of-attempt pose) is still reported.
    """
    if robot.gripper_open or getattr(robot, "eef_pos_at_close", None) is None:
        return
    try:
        tilt, dip = _hand_tilt(sim, robot)
    except Exception:
        return
    best = getattr(robot, "max_tilt_since_close", None)
    if best is None or tilt > best["deg"]:
        robot.max_tilt_since_close = {"deg": round(tilt, 1), "dip_dir": dip}


def _motion_sample(sim, robot):
    """Measured hand position + finger state right now (joint encoders + gripper width)."""
    pos, _ = sim.get_link_pose(robot.id, robot.ee_index)
    grip = _gripper_proprio(sim, robot)
    return [round(float(v), 4) for v in pos], grip["gripper_width"], grip["gripper_holding"]


def _trajectory_proprio(sim, robot, desc, step_start, start, held_samples, n_points, aborted):
    """One executed trajectory as a real arm would log it: where the hand was told to go
    (the controller's last target) vs where the encoders say it went, and whether the
    fingers still held something along the way. Lets the reviewer tell "the held handle
    moved with the hand" from "the handle slipped out / the arm was blocked" without any
    privileged scene state (see ``helpers.pull_proprio``)."""
    ee_end, width_end, holding_end = _motion_sample(sim, robot)
    ee_start, width_start, holding_start = start
    last_held = None
    for pos, holding in held_samples:
        if holding:
            last_held = pos
    if holding_end:
        last_held = ee_end
    target = getattr(robot, "last_ee_target", None)
    cmd_pose = getattr(robot, "last_cmd_pose", None)
    return {
        "desc": desc, "step_start": int(step_start), "step_end": int(robot.trajectory_step),
        "n_points": int(n_points), "aborted": bool(aborted),
        "gripper_closed": not bool(robot.gripper_open),
        "ee_start": ee_start, "ee_end": ee_end,
        "cmd_end": None if target is None else [round(float(v), 4) for v in target],
        "cmd_pose_end": None if cmd_pose is None else [round(float(v), 4) for v in cmd_pose[:3]],
        "width_start": width_start, "width_end": width_end,
        "holding_start": holding_start, "holding_end": holding_end,
        "ee_last_holding": last_held,
    }


def step_env_and_record_loop(env, robot):
    for _ in range(100):
        robot.step_env_and_record(env, force_record=False)
    # Force one final frame after the 100-step settling period
    robot.step_env_and_record(env, force_record=True)    
                
class _TracingConnection:
    """Delegates to the real connection while recording every message.

    Wrapping the connection instead of editing each handler keeps the IPC contract
    captured in one place, which is what the before/after refactor diff compares.
    Inert unless ``LMTG_TRACE`` is set.
    """

    def __init__(self, connection):
        self._connection = connection

    def send(self, payload):
        trace_utils.trace_value("ipc.send", payload)
        return self._connection.send(payload)

    def recv(self, *a, **kw):
        payload = self._connection.recv(*a, **kw)
        trace_utils.trace_value("ipc.recv", payload)
        return payload

    def poll(self, *a, **kw):
        return self._connection.poll(*a, **kw)

    def __getattr__(self, item):
        return getattr(self._connection, item)


def run_simulation_environment(args, env_connection, logger, sim=None):
    """The single, sim-agnostic app layer.

    Every IPC command is handled here for **all** simulators; only the
    :class:`~sim_adapter.base.SimAdapter` and the sim-env profile differ. An app-level
    change to ``EXECUTE_TRAJECTORY`` or ``CAPTURE_IMAGES`` is therefore made in exactly
    one place.

    ``sim`` lets a bootstrap (``sim_envs/genesis/genesis_env.py``) hand in an adapter it
    has already configured - Genesis has to reserve its render resolutions before the
    scene is built, which is impossible if the adapter is created here.
    """

    # Environment set-up
    # Initialize env process logger (console + ANSI-stripped file)
    sim_name = args.sim or "pybullet"
    logger = init_loguru_logger(f"env_{sim_name}.log")
                    
    logger.info(PROGRESS + "Setting up environment..." + ENDC)

    env_connection = _TracingConnection(env_connection)
    trace_utils.set_context(sim=sim_name, task=args.task, robot=args.robot)

    sim = get_adapter(sim_name) if sim is None else sim
    sim.connect(gui=False)  # headless offscreen rendering
    sim.set_asset_search_path()
    sim.set_gravity(0, 0, -9.81)
    plane = sim.load_urdf("plane.urdf")

    env = Environment(args, sim)
    # Let the task configure the robot/base pose before any URDFs are loaded
    # so the default (grasp) posture is preserved for the door task.    
    env.simenv.configure_robot_pose()
    env.load()

    robot = Robot(args, logger, sim)
    # Optional per-task robot tweak (e.g. gripper squeeze); most tasks do not define it.
    if hasattr(env.simenv, "configure_robot"):
        env.simenv.configure_robot(robot)
    # Some simulators (Genesis) forbid adding entities after this point; PyBullet no-ops.
    sim.build()
    # Hold ids for visual debug spheres of trajectory points between requests
    trajectory_debug_marker_steps = []
    permanent_marker_ids = []
    grasp_marker_ids = []
    color_cycle_idx = 0
    if env.simenv.move_to_start_pos():
        robot.move(env, robot.ee_start_position, robot.ee_start_orientation_e, gripper_open=True, is_trajectory=False)

    # Diagnostics: compare GUI debug camera vs config spherical params and head image stats
    dbg_info = {
        "available": False,
        "yaw": None,
        "pitch": None,
        "dist": None,
        "target": None,
        "tuple_len": None,
    }
    try:
        dbg = sim.get_viewer_camera()
        dbg_info["tuple_len"] = dbg.get("tuple_len") if dbg else None
        if dbg and dbg.get("available"):
            dbg_info["available"] = True
            dbg_info["yaw"] = float(dbg["yaw"])
            dbg_info["pitch"] = float(dbg["pitch"])
            dbg_info["dist"] = float(dbg["distance"])
            dbg_info["target"] = list(map(float, dbg["target"]))
    except Exception:
        pass

    # Capture a quick head image to compute simple stats (mean/var) so we can detect blank frames
    head_stats = {
        "mean": None,
        "var": None,
        "size": None,
    }
    try:
        # Save head image to the standard path
        _ = robot.get_camera_image("head", env, save_camera_image=True,
                                   rgb_image_path=config.rgb_image_head_path,
                                   depth_image_path=config.depth_image_head_path)
        img = Image.open(config.rgb_image_head_path)
        arr = np.array(img, dtype=np.uint8)
        head_stats["size"] = list(arr.shape)
        head_stats["mean"] = float(arr.mean())
        head_stats["var"] = float(arr.var())
    except Exception:
        pass

    # Compute the current end-effector position to report back to the caller
    try:
        _eef_pos, _ = sim.get_link_pose(robot.id, robot.ee_index)
        eef_pos = list(map(float, _eef_pos))  # world position (x,y,z)
    except Exception:
        # Fallback to configured start position if link state is unavailable
        eef_pos = list(map(float, config.ee_start_position))

    # Add per-task 3D coordinate prompt section to the first status message
    try:
        _coords_section = env.simenv.get_3d_coordinates_prompt_section()
    except Exception:
        _coords_section = config.three_d_coordinates_prompt_section
    # Query environment-specific state via polymorphic get_state    
    sim_state = {} if sim_name == "mujoco" else env.simenv.get_state()
    
    
    
    env_connection_message = (
        OK
        + (
            f"Finished setting up environment! sim={sim_name} conn={'headless'} "
            f"head_debug_view={getattr(config, 'head_camera_use_debug_view', False)} "
            f"dbg_cam_available={dbg_info['available']} dbg_tuple_len={dbg_info['tuple_len']} "
            f"dbg(yaw={dbg_info['yaw']}, pitch={dbg_info['pitch']}, dist={dbg_info['dist']}, target={dbg_info['target']}) "
            f"cfg(yaw={config.camera_yaw}, pitch={config.camera_pitch}, dist={config.camera_distance}, target={config.camera_target_position}) "
            f"head_img(size={head_stats['size']}, mean={head_stats['mean']}, var={head_stats['var']}) "
        )
        + ENDC
    )
    # Send EE position, coords prompt section, env-specific state, and the status message
    env_connection.send([eef_pos, _coords_section, sim_state, env_connection_message])

    while True:

        if env_connection.poll():

            env_connection_received = env_connection.recv()

            if env_connection_received[0] == CAPTURE_IMAGES:

                robot.get_camera_image("head", env, save_camera_image=True, rgb_image_path=config.rgb_image_trajectory_path.format(step=0), depth_image_path=None)
                robot.get_camera_image("wrist", env, save_camera_image=True, rgb_image_path=config.wrist_rgb_image_trajectory_path.format(step=0), depth_image_path=None)
                head_camera_position, head_camera_orientation_q, view_head, proj_head = robot.get_camera_image("head", env, save_camera_image=True, rgb_image_path=config.rgb_image_head_path, depth_image_path=config.depth_image_head_path)
                wrist_camera_position, wrist_camera_orientation_q, view_wrist, proj_wrist = robot.get_camera_image("wrist", env, save_camera_image=True, rgb_image_path=config.rgb_image_wrist_path, depth_image_path=config.depth_image_wrist_path)

                env_connection_message = OK + "Finished capturing head camera image!" + ENDC
                # Build cam_info with head intrinsics and view matrix                
                cam_info = {
                    "head": {"viewMatrix": view_head if "view_head" in locals() else None, "projectionMatrix": proj_head if "proj_head" in locals() else None, "znear": float(config.near_plane), "zfar": float(config.far_plane)},
                    "wrist": {"viewMatrix": view_wrist, "projectionMatrix": proj_wrist,
                              "znear": float(config.near_plane), "zfar": float(config.far_plane),
                              "virtual_mount": robot.wrist_camera_calibration},
                    "depth_encoding": sim.depth_encoding, "new_3d_proj" : True
                }
                env_connection.send([head_camera_position, head_camera_orientation_q, wrist_camera_position, wrist_camera_orientation_q, env_connection_message, cam_info])

            elif env_connection_received[0] == ADD_BOUNDING_CUBES:

                bounding_cubes_world_coordinates = env_connection_received[1]
                if getattr(sim, "debug_draw_in_captures", False):
                    bounding_cubes_world_coordinates = []

                for bounding_cube_world_coordinates in bounding_cubes_world_coordinates:
                    sim.draw_debug_line(bounding_cube_world_coordinates[0], bounding_cube_world_coordinates[1], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[1], bounding_cube_world_coordinates[2], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[2], bounding_cube_world_coordinates[3], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[3], bounding_cube_world_coordinates[0], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[5], bounding_cube_world_coordinates[6], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[6], bounding_cube_world_coordinates[7], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[7], bounding_cube_world_coordinates[8], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[8], bounding_cube_world_coordinates[5], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[0], bounding_cube_world_coordinates[5], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[1], bounding_cube_world_coordinates[6], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[2], bounding_cube_world_coordinates[7], [0, 1, 0], life_time=0)
                    sim.draw_debug_line(bounding_cube_world_coordinates[3], bounding_cube_world_coordinates[8], [0, 1, 0], life_time=0)
                    sim.draw_debug_points(bounding_cube_world_coordinates, [[0, 1, 0]] * len(bounding_cube_world_coordinates), point_size=5, life_time=0)

                env_connection_message = OK + "Finished adding bounding cubes to the environment!" + ENDC
                env_connection.send([env_connection_message])

            elif env_connection_received[0] == ADD_TRAJECTORY_POINTS:

                trajectory = env_connection_received[1]
                color_spec = env_connection_received[2] if len(env_connection_received) > 2 else None
                permanent = bool(env_connection_received[3]) if len(env_connection_received) > 3 else False
                marker_spec = env_connection_received[4] if len(env_connection_received) > 4 else "points"

                trajectory_debug_marker_steps, permanent_marker_ids, color_cycle_idx = handle_add_trajectory_points(
                    sim, trajectory, color_spec, permanent, marker_spec, logger,
                    trajectory_debug_marker_steps, permanent_marker_ids, color_cycle_idx
                )

            elif env_connection_received[0] == EXECUTE_TRAJECTORY:

                trajectory_obj = env_connection_received[1]
                if isinstance(trajectory_obj, Trajectory):
                    trajectory = trajectory_obj.points
                    desc = trajectory_obj.desc
                else:
                    trajectory = trajectory_obj
                    desc = None

                aborted_by_tracking = False
                slip = None
                step_start = robot.trajectory_step
                proprio_start = _motion_sample(sim, robot)
                held_samples = []
                for i, point in enumerate(trajectory):
                    try:
                        ee_target_orientation_e = trajectory_point_orientation(robot.ee_start_orientation_e, point)
                    except ValueError as e:
                        raise ValueError(f"Trajectory point {i}: {e}") from e
                    robot.move(env, point[:3], ee_target_orientation_e, gripper_open=robot.gripper_open, is_trajectory=True, desc=desc if i == 0 else None)
                    if not robot.gripper_open:
                        pos, _w, holding = _motion_sample(sim, robot)
                        held_samples.append((pos, holding))
                    slip = _slip_guard_sample(sim, robot, i, cmd=point[:3])
                    if slip is not None:
                        logger.info(FAIL + f"Grasp-slip guard stopped the trajectory at point {i} "
                                    f"({slip['check']}): {slip['reason']}" + ENDC)
                        break
                    # A tracking monitor that returned "abort" (e.g. the object left the
                    # gripper) stops the rollout here rather than after the last waypoint,
                    # so the agent can retry from a state close to the failure.
                    session = getattr(robot, "tracking_session", None)
                    if session is not None and session.aborted:
                        aborted_by_tracking = True
                        logger.info(FAIL + f"Tracking aborted the trajectory at point {i}: "
                                    f"{session.abort_reason}" + ENDC)
                        break

                pre_settle, _w, _h = _motion_sample(sim, robot)
                step_env_and_record_loop(env, robot)
                if slip is not None:
                    # Hold still until the tracker's latency has caught up, then report where
                    # the part is now (a re-grasp target without a new VLM pointing pass).
                    spec = _guard_spec(robot)
                    settle_s = float(spec.get("settle_s") or 0.0)
                    if spec["on_trip"] == "return":
                        settle_s = max(settle_s, float(getattr(config, "slip_guard_settle_s", 0.5)))
                    extra = int(max(0.0, settle_s - 100 * config.control_dt) / config.control_dt)
                    for _ in range(extra):
                        robot.step_env_and_record(env)
                    slip["settle_s"] = round(settle_s, 2)
                    slip["reacquired"] = _reacquire(robot, spec.get("part") or slip.get("track_name"))
                    slip["on_trip"] = spec["on_trip"]
                    if spec["mode"] == "push":   # a push guard re-arms on the next trajectory
                        robot.slip_guard_pending = True
                _record_tilt_while_holding(sim, robot)
                try:
                    proprio = _trajectory_proprio(sim, robot, desc, step_start, proprio_start,
                                                  held_samples, len(trajectory), aborted_by_tracking or slip is not None)
                    proprio["ee_pre_settle"] = pre_settle
                except Exception as e:
                    logger.info(FAIL + f"Trajectory proprioception record failed: {e}" + ENDC)
                    proprio = None

                if aborted_by_tracking:
                    session = robot.tracking_session
                    env_connection.send([FAIL + "Trajectory aborted by the tracking monitor: "
                                         + str(session.abort_reason) + ENDC,
                                         robot.trajectory_step,
                                         {"tracking_abort": True,
                                          "reason": session.abort_reason,
                                          "summary": session.summary(),
                                          "proprio": proprio}])
                elif slip is not None:
                    env_connection.send([FAIL + "Trajectory stopped by the grasp-slip guard: " + slip["reason"] + ENDC,
                                         robot.trajectory_step, {"grasp_slip": slip, "proprio": proprio}])
                else:
                    env_connection.send([OK + "Finished executing generated trajectory!" + ENDC, robot.trajectory_step,
                                         {"proprio": proprio}])

            elif env_connection_received[0] == START_TRACKING:

                # payload: {"targets": [{"name":..., "world_points": [[x,y,z], ...]}],
                #           "monitor": <source text | {"builtin":...} | None>,
                #           "track_gripper": bool, "provider": str|None, "interval": int|None,
                #           "tracker3d": str|None, "cameras": [str]|None,
                #           "camera_fps": float|None (0 = legacy keyframes), "latency": str|None}
                spec = env_connection_received[1] or {}
                try:
                    from tracking.session import TrackingSession

                    old = getattr(robot, "tracking_session", None)
                    if old is not None:
                        old.stop()
                    session = TrackingSession(
                        robot=robot, env=env,
                        cameras=spec.get("cameras") or getattr(args, "track_cameras", None),
                        provider=spec.get("provider") or args.tracker_provider,
                        tracker3d=spec.get("tracker3d") or getattr(args, "tracker3d", None),
                        monitor=spec.get("monitor"),
                        track_gripper=bool(spec.get("track_gripper", True)),
                        interval=spec.get("interval", args.track_interval),
                        logger=logger,
                        write_jsonl=bool(spec.get("write_jsonl", True)),
                        output_dir=spec.get("output_dir") or args.track_log_dir,
                        save_depth=bool(spec.get("save_depth", args.track_save_depth)),
                        camera_fps=(spec["camera_fps"] if spec.get("camera_fps") is not None
                                    else getattr(args, "track_camera_fps", config.track_camera_fps)),
                        latency=spec.get("latency") or getattr(args, "track_latency", None),
                        roma=bool(spec["roma"] if spec.get("roma") is not None
                                  else getattr(args, "track_roma", False)),
                    )
                    session.add_targets(spec.get("targets"))
                    robot.tracking_session = session
                    message = OK + (f"Tracking started for "
                                    f"{', '.join(session.targets) or 'no target'} "
                                    f"in {', '.join(session.cameras)} "
                                    f"(provider={session.provider}).") + ENDC
                    env_connection.send([message, {"ok": True, "targets": list(session.targets)}])
                except Exception as e:
                    logger.info(FAIL + f"START_TRACKING failed: {e}\n{traceback.format_exc()}" + ENDC)
                    robot.tracking_session = None
                    env_connection.send([FAIL + f"Could not start tracking: {e}" + ENDC,
                                         {"ok": False, "error": str(e)}])

            elif env_connection_received[0] == STOP_TRACKING:

                session = getattr(robot, "tracking_session", None)
                summary = None
                if session is not None:
                    summary = session.summary()
                    session.stop()
                    robot.tracking_session = None
                env_connection.send([OK + "Tracking stopped." + ENDC, summary])

            elif env_connection_received[0] == GET_TRACKING_REPORT:

                session = getattr(robot, "tracking_session", None)
                if session is None:
                    env_connection.send([PROGRESS + "No tracking session is active." + ENDC, None])
                else:
                    include_frames = bool(env_connection_received[1]) if len(env_connection_received) > 1 else False
                    payload = session.summary()
                    payload["description"] = session.describe()
                    if include_frames:
                        payload["frames"] = session.reporter.frames
                    env_connection.send([OK + "Tracking report." + ENDC, payload])

            elif env_connection_received[0] == OPEN_GRIPPER:

                ee_current_position, ee_current_orientation_q = sim.get_link_pose(robot.id, robot.ee_index)
                ee_current_orientation_e = sim.euler_from_quat(ee_current_orientation_q)

                robot.move(env, ee_current_position, ee_current_orientation_e, gripper_open=True, is_trajectory=False)

                robot.gripper_open = True
                robot.eef_pos_at_close = None
                robot.max_tilt_since_close = None
                if _guard_spec(robot)["mode"] != "push":
                    robot.slip_guard_pending = False
                    if getattr(robot, "slip_guard", None) is not None:
                        robot.slip_guard.disarm()

                logger.info(OK + "Finished opening gripper!" + ENDC)

            elif env_connection_received[0] == CLOSE_GRIPPER:

                ee_current_position, ee_current_orientation_q = sim.get_link_pose(robot.id, robot.ee_index)
                ee_current_orientation_e = sim.euler_from_quat(ee_current_orientation_q)

                robot.move(env, ee_current_position, ee_current_orientation_e, gripper_open=False, is_trajectory=False)

                robot.gripper_open = False
                robot.eef_pos_at_close = [round(float(v), 4) for v in ee_current_position]
                robot.max_tilt_since_close = None
                robot.slip_guard_pending = True

                logger.info(OK + "Finished closing gripper!" + ENDC)

            elif env_connection_received[0] == TASK_COMPLETED:

                env_connection_message = OK + "Finished executing all generated trajectories!" + ENDC
                env_connection.send([env_connection_message])

            elif env_connection_received[0] == RESET_EEF:
                # Re-home the ARM ONLY to its start pose. Does NOT reset object/world
                # state, and deliberately does NOT reset robot.trajectory_step so that
                # trajectory image frames from previous subtasks are preserved.
                robot.move(env, robot.ee_start_position, robot.ee_start_orientation_e, gripper_open=True, is_trajectory=False)
                robot.gripper_open = True
                robot.eef_pos_at_close = None
                robot.max_tilt_since_close = None
                robot.slip_guard_pending = False
                robot.guard_spec = None
                if getattr(robot, "slip_guard", None) is not None:
                    robot.slip_guard.disarm()

                step_env_and_record_loop(env, robot)

                env_connection_message = OK + "Finished re-homing end-effector!" + ENDC
                env_connection.send([env_connection_message])
            elif env_connection_received[0] == GET_ROBOT_STATE:
                eef_euler = None
                try:
                    _eef_pos, orientation = sim.get_link_pose(robot.id, robot.ee_index)
                    eef_pos = list(map(float, _eef_pos))
                    eef_euler = list(map(float, sim.euler_from_quat(orientation)))
                except Exception:
                    eef_pos = list(map(float, config.ee_start_position))
                try:
                    # gripper_open lets the next (sub)task prompt state the real gripper
                    # state instead of assuming "open" while an object is still held.
                    reply = {"eef_pos": eef_pos, "eef_euler": eef_euler, "gripper_open": bool(robot.gripper_open),
                             **_gripper_proprio(sim, robot)}
                    try:
                        # The arm's mount point (URDF placement, not the base link's inertial
                        # frame): lets prompts/skills bound reach (e.g. the pour height).
                        reply["base_pos"] = [round(float(v), 3) for v in robot.base_start_position]
                    except Exception:
                        reply["base_pos"] = None
                    reply["rotation"] = _measured_topdown_rotation(sim, robot)
                    env_connection.send(reply)
                except Exception:
                    env_connection.send({})

            elif env_connection_received[0] == GET_STATE:
                try:
                    _eef_pos, _ = sim.get_link_pose(robot.id, robot.ee_index)
                    eef_pos = list(map(float, _eef_pos))
                except Exception:
                    eef_pos = list(map(float, config.ee_start_position))
                try:
                    sim_state = {} if sim_name == "mujoco" else env.simenv.get_state()
                except Exception:
                    sim_state = {}
                try:
                    env_connection.send({"eef_pos": eef_pos, "sim_state": sim_state})
                except Exception:
                    env_connection.send({})

            elif env_connection_received[0] == VISUALIZE_GRASP_POSE:
                payload = env_connection_received[1]
                try:
                    kind, poses, desc = _parse_grasp_viz_payload(payload)
                    depth_offset = ee_grasp_marker_depth(robot.profile)
                    ids = []
                    for pose in poses:
                        if kind == "ee":
                            ids += draw_ee_grasp_pose(sim, pose, robot.profile)
                        else:
                            ids += draw_grasp_pose(sim, pose)
                    grasp_marker_ids += ids
                    logger.info(PROGRESS + f"[vis-grasp] drew {len(poses)} {kind} grasp pose(s) "
                                           f"({len(ids)} markers, contact_depth={depth_offset:.3f}): "
                                           f"{_fmt_grasp_poses(kind, poses)} {desc}" + ENDC)
                    env_connection.send([OK + f"Visualized {len(poses)} grasp pose(s)." + ENDC])
                except Exception as e:
                    logger.info(FAIL + f"[vis-grasp] failed: {e}" + ENDC)
                    env_connection.send([FAIL + f"Failed to visualize grasp pose: {e}" + ENDC])

            elif env_connection_received[0] == CLEAR_GRASP_MARKERS:
                removed = 0
                for marker_id in grasp_marker_ids:
                    try:
                        sim.remove_marker(marker_id)
                        removed += 1
                    except Exception:
                        pass
                grasp_marker_ids = []
                logger.info(PROGRESS + f"[vis-grasp] cleared {removed} grasp marker(s)." + ENDC)
                env_connection.send([OK + f"Cleared {removed} grasp marker(s)." + ENDC])

            elif env_connection_received[0] == TOUCH_INSERT:
                env_connection.send(_touch_insert(sim, env, robot, env_connection_received[1] or {}, logger))

            elif env_connection_received[0] == config.TOUCH_PULL:
                env_connection.send(_touch_pull(sim, env, robot, env_connection_received[1] or {}, logger))

            elif env_connection_received[0] == config.SET_MOTION_GUARD:
                try:
                    spec = _set_motion_guard(sim, robot, env_connection_received[1] or {})
                    env_connection.send([OK + f"Motion guard set: {spec}" + ENDC, spec])
                except Exception as e:
                    env_connection.send([FAIL + f"SET_MOTION_GUARD failed: {e}" + ENDC, None])

            elif env_connection_received[0] == VISUALIZE_BOUNDING_BOX:
                box_cubes = env_connection_received[1]
                try:
                    count = 0
                    for cube_coords in box_cubes:
                        draw_bounding_box(sim, cube_coords)
                        count += 1
                    env_connection.send([OK + f"Visualized {count} bounding box(es) (--vis-box)." + ENDC])
                except Exception as e:
                    env_connection.send([FAIL + f"Failed to visualize bounding box: {e}" + ENDC])

        env.update()

def get_grasp_pose_candidates(object_name):
    """Load pre-computed grasp pose candidates from an .npz file.

    Args:
        object_name: Name used to locate the file at ./outputs/graspgen/grasp_poses_{object_name}.npz

    Returns:
        poses: np.ndarray of shape (N, 4, 4) – 4x4 homogeneous transformation matrices.
        scores: np.ndarray of shape (N,) – grasp quality scores (higher is better).
    """
    npz_path = './outputs/graspgen/grasp_poses_open_door.npz'
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Grasp poses file not found: {npz_path}")

    data = np.load(npz_path)
    poses = data["poses"]   # (N, 4, 4)
    scores = data["scores"] # (N,)
    return poses, scores


# --- Minimal GUI demo to interactively test scene kinematics ---
def run_sim_demo(task_p='door', disable_forces: bool = False,
                 gui: bool = True,
                 sim_name: str = "pybullet",
                 ee_offset_from_base=(0.0, 0.08, 0.45),
                 ee_orientation_e_override=None,
                 strengthen_door=True,
                 vis_grasp=None):
    """
    Launch a minimal interactive session that loads the environment with the scene.
    - ``gui=True`` opens the simulator's interactive viewer; ``gui=False`` runs headless.
    - Disables door joint motor forces for easy mouse-pick/drag of the hinge/latch (GUI).
    - In GUI, idles so the scene can be inspected; headless, exits after setup.
    - ``sim_name`` selects the provider, so the same demo drives PyBullet or Genesis.
    - ``vis_grasp`` draws a gripper marker per given end-effector pose (4 or 6 numbers),
      the same picture the agent's ``visualize_grasp_pose`` produces - handy for checking a
      pose from a log without running the LLM.
    """
    logger = init_loguru_logger(f"env_{sim_name}.log")
    try:
        tag = "[Env GUI]" if gui else "[Env Direct]"
        if sim_name == "mujoco":
            from sim_envs.molmospaces.tasks import validate_mujoco_task
            validate_mujoco_task(task_p)
        sim = get_adapter(sim_name)
        if sim_name == "mujoco":
            sim.reserve_camera(config.image_width, config.image_height, fov=config.fov,
                               near=config.near_plane, far=config.far_plane)
        sim.connect(gui=gui)
        sim.set_asset_search_path()
        sim.set_gravity(0, 0, -9.81)
        _ = sim.load_urdf("plane.urdf")

        class _Args:
            mode = "default"
            robot = "franka"
            task = task_p

        if sim_name == "mujoco":
            _Args.sim = sim_name
            os.makedirs(config.trajectory_folder, exist_ok=True)

        env = Environment(_Args, sim)
        # Same ordering as the production path (run_simulation_environment): the sim-env
        # may override the robot base pose, which must be set before the robot is loaded.
        env.simenv.configure_robot_pose()
        env.load()

        # The blocks below are door-task debug scratch space; skip them for other sim-envs.
        is_door_task = getattr(env.simenv, "door_id", None) is not None

        for pose in (vis_grasp or []):
            profile = get_robot_profile(_Args.robot)
            ids = draw_ee_grasp_pose(sim, pose, profile)
            print(f"{tag} --vis-grasp: drew pose {[round(float(v), 3) for v in pose]} "
                  f"({len(ids)} markers, contact_depth={ee_grasp_marker_depth(profile):.3f})")

        GRASP_POSE = False 
        if GRASP_POSE:
            trajectory = [[-0.279, -0.126, 0.600],[-0.279, -0.126, 0.700],[-0.300, 0.100, 0.700],[-0.300, 0.100, 0.600]]
            trajectory_debug_marker_steps, permanent_marker_ids, color_cycle_idx = handle_add_trajectory_points(
                    sim, trajectory = trajectory, color_spec='blue', permanent=True, marker_spec='line', logger=logger,
                    marker_steps = [], permanent_ids = [], color_cycle_idx = 0)
                
        OVERLAY_COORD_TEST = is_door_task
        if OVERLAY_COORD_TEST:
            # Temp coordinates check 
            # door_handle_pos = [-0.07745519744833454, -0.00880230021590278, 0.672376] # from pybullet 
            door_handle_pos = [-0.319, -0.127, 0.638] # From perception 
            # hinge_pos = [-0.21654298331956742, -0.14765775679373436, 0.697376] # from pybullet
            hinge_pos = [-0.09 + door_handle_pos[0], -0.2 + door_handle_pos[1], door_handle_pos[2] + 0.05] # moved manually in sim
            print('hinge_pos', hinge_pos)
            object_pos = hinge_pos # door_handle_pos
            # object_pos = [0,0,0] 
            object_start_orientation_q = sim.quat_from_euler(config.object_start_orientation_e)
                        
            add_debug_sphere(sim, object_pos)
            
            
            if False:
                sim.load_urdf(
                    "ycb_assets/002_master_chef_can.urdf",
                    object_pos,
                    object_start_orientation_q,
                    fixed_base=False,
                    scaling=config.global_scaling)
    
        # Print camera poses for debugging
        try:
            
            print(tag + " Debug camera params:")
            print(f"  distance={config.camera_distance} yaw={config.camera_yaw} pitch={config.camera_pitch}")
            print(f"  target={config.camera_target_position}")
            if gui:
                dbg = sim.get_viewer_camera()
                print(f"  viewer camera: {dbg}")
        except Exception as e:
            print(tag + " Warning: reading the viewer camera failed:", e)

        print(tag + " Head camera params:")
        print(f"  position={config.head_camera_position}")
        print(f"  orientation_e={config.head_camera_orientation_e}")
        
        # Hold the door closed at startup with stronger motor forces (optional)
        if strengthen_door:
            try:
                if getattr(env.simenv, "door_id", None) is not None:
                    if getattr(env.simenv, "door_hinge_index", None) is not None:
                        sim.reset_joint_state(env.simenv.door_id, env.simenv.door_hinge_index, 0.0)
                        sim.set_joint_position(env.simenv.door_id, env.simenv.door_hinge_index,
                                               target=0.0, force=200)
                    if getattr(env.simenv, "latch_index", None) is not None:
                        sim.reset_joint_state(env.simenv.door_id, env.simenv.latch_index, 0.0)
                        sim.set_joint_position(env.simenv.door_id, env.simenv.latch_index,
                                               target=0.0, force=200)
            except Exception as e:
                # Default forces from load() remain if this fails
                print(tag + " Warning: could not strengthen door motors:", e)

        robot = Robot(_Args, logger, sim)
        sim.build()
        if env.simenv.move_to_start_pos():
            # Prefer the sim-env's declared home pose (set by configure_robot_pose); fall back
            # to a safe EE pose near and above the robot base to avoid falling into the door.
            simenv_home = env.simenv.get_ee_start_pose()
            if simenv_home is not None:
                safe_ee_pos, home_ee_ori = list(simenv_home[0]), list(simenv_home[1])
            else:
                base_x, base_y, base_z = config.base_start_position_franka
                safe_ee_pos = [
                    base_x + ee_offset_from_base[0],
                    base_y + ee_offset_from_base[1],
                    base_z + ee_offset_from_base[2],
                ]
                home_ee_ori = config.ee_start_orientation_e
            safe_ee_ori = ee_orientation_e_override if ee_orientation_e_override is not None else home_ee_ori
            print(f'safe_ee_pos={safe_ee_pos}')
            # Place the gripper above base immediately; do not let gravity + IK swing it into the door
            try:
                robot.move(env, safe_ee_pos, safe_ee_ori, gripper_open=True, is_trajectory=False)
            except Exception as e:
                print(tag + " Warning: initial EE placement failed:", e)

        print(f'config.base_start_position_franka={config.base_start_position_franka}')
        print(f'config.base_start_orientation_e_franka={config.base_start_orientation_e_franka}')
        print(f'config.joint_start_positions_franka={config.joint_start_positions_franka}')
        

        # Capture and save the head camera image using the debug view
        head_stats = {"size": None, "mean": None, "var": None}
        try:
            head_pos, head_q, view_head, proj_head = robot.get_camera_image(
                "head",
                env,
                save_camera_image=True,
                rgb_image_path=config.rgb_image_head_path,
                depth_image_path=config.depth_image_head_path,
            )
            print(tag + " Saved head camera image:", config.rgb_image_head_path)
            print(tag + " Head camera actual pose:")
            print("  position=", head_pos)
            print("  orientation_q=", head_q)
            try:
                img = Image.open(config.rgb_image_head_path)
                arr = np.array(img, dtype=np.uint8)
                head_stats["size"] = list(arr.shape)
                head_stats["mean"] = float(arr.mean())
                head_stats["var"] = float(arr.var())
            except Exception:
                pass
        except Exception as e:
            print(tag + " Warning: failed to capture head camera image:", e)

        if disable_forces:
            # Disable motors so user drag isn't resisted
            try:
                if getattr(env.simenv, "door_id", None) is not None:
                    if getattr(env.simenv, "door_hinge_index", None) is not None:
                        sim.set_joint_position(env.simenv.door_id, env.simenv.door_hinge_index, target=None, force=0)
                    if getattr(env.simenv, "latch_index", None) is not None:
                        sim.set_joint_position(env.simenv.door_id, env.simenv.latch_index, target=None, force=0)
            except Exception as e:
                print(tag + " Failed to disable door motors:", e)
                traceback.print_exc()

        # Diagnostic line mirroring the headless setup
        dbg_available = False
        dbg_tuple_len = None
        dbg_yaw = dbg_pitch = dbg_dist = None
        dbg_target = None
        try:
            if gui:
                dbg = sim.get_viewer_camera()
                dbg_tuple_len = dbg.get("tuple_len") if dbg else None
                if dbg and dbg.get("available"):
                    dbg_available = True
                    dbg_yaw = float(dbg["yaw"])
                    dbg_pitch = float(dbg["pitch"])
                    dbg_dist = float(dbg["distance"])
                    dbg_target = list(map(float, dbg["target"]))
        except Exception:
            pass

        print(
            f"{tag} Setup: sim={sim_name} conn={'gui' if gui else 'headless'} "
            f"head_debug_view={getattr(config, 'head_camera_use_debug_view', False)} "
            f"dbg_cam_available={dbg_available} dbg_tuple_len={dbg_tuple_len} "
            f"dbg(yaw={dbg_yaw}, pitch={dbg_pitch}, dist={dbg_dist}, target={dbg_target}) "
            f"cfg(yaw={config.camera_yaw}, pitch={config.camera_pitch}, dist={config.camera_distance}, target={config.camera_target_position}) "
            f"head_img(size={head_stats['size']}, mean={head_stats['mean']}, var={head_stats['var']})"
        )

        # Real-time simulation for natural interaction (GUI only)
        if gui:
            sim.set_real_time(True)
            print(tag + " Running. Click-and-drag the door; press ESC to quit.")
            print(tag + " Click in the viewport to print the board's current pose "
                        "(paste it into SimEnvDoor._load_board).")
            board_id = getattr(env.simenv, "board_id", None)
            # Scenes with machine-checkable success (e.g. franka_kitchen:*) print their
            # live task state so a manual drag can be checked against the goal.
            has_criteria = bool(env.simenv.get_success_criteria())
            if has_criteria:
                print(tag + " Task criteria:", env.simenv.get_success_criteria())
                print(tag + " Drag the target joint/object; task state prints once a second.")
            last_state_print = 0.0
            while sim.viewer_is_open():
                # Real-time stepping is handled by the simulator, but coupled
                # mechanisms still need their per-step hook driven manually.
                try:
                    env.simenv.step_hook()
                except Exception:
                    pass
                if has_criteria and (time.time() - last_state_print) >= 1.0:
                    last_state_print = time.time()
                    try:
                        st = env.simenv.get_state()
                        tgt = st.get('target_link_pos')
                        tgt_s = None if tgt is None else [round(v, 3) for v in tgt]
                        print(f"{tag} task={st.get('task')} error={st.get('task_error')} "
                              f"success={st.get('success')} target_link={st.get('target_link')} "
                              f"target_link_pos={tgt_s}")
                    except Exception as e:
                        print(tag + " get_state() failed:", e)
                # On any mouse button press, print the board pose so it can be
                # copied back into _load_board() as the initial position/orientation.
                if board_id is not None:
                    for _ev in sim.get_click_events():
                        b_pos, b_orn_q = sim.get_base_pose(board_id)
                        b_orn_e = sim.euler_from_quat(b_orn_q)
                        print(f"{tag} board_position = [{b_pos[0]:.4f}, {b_pos[1]:.4f}, {b_pos[2]:.4f}]")
                        print(f"{tag} board_orientation_e = [{b_orn_e[0]:.4f}, {b_orn_e[1]:.4f}, {b_orn_e[2]:.4f}]  "
                              f"# quaternion = [{b_orn_q[0]:.4f}, {b_orn_q[1]:.4f}, {b_orn_q[2]:.4f}, {b_orn_q[3]:.4f}]")
                time.sleep(0.01)
    except Exception as e:
        if sim_name == "mujoco":
            raise
        print(tag + " Exception:", e)
        traceback.print_exc()
    finally:
        pass


if __name__ == "__main__":
    # Entry point for quick, no-code sim-env inspection in GUI mode.
    #   python env.py                                   # door (default) on pybullet
    #   python env.py --task franka_kitchen:microwave
    #   python env.py --task grasp --direct
    #   python env.py "--vis-grasp=-0.285,0.017,0.692,0.851"   # draw a grasp pose
    import argparse as _argparse
    from sim_adapter import SUPPORTED_SIMS as _SUPPORTED_SIMS
    from sim_envs.registry import list_task_ids as _list_task_ids

    _parser = _argparse.ArgumentParser(
        description="Manual/debug visualisation of a sim-env. "
                    "Drag joints with the mouse; task state is printed live.")
    _parser.add_argument("--task", default="door",
                         help=f"sim-env task id. Available: {', '.join(_list_task_ids())}")
    _parser.add_argument("--sim", default="pybullet", choices=list(_SUPPORTED_SIMS),
                         help="simulator provider to run the scene in")
    _parser.add_argument("--direct", action="store_true",
                         help="headless instead of the GUI (load smoke test)")
    _parser.add_argument("--disable-forces", action="store_true",
                         help="zero the joint motor forces so joints can be freely dragged")
    _parser.add_argument("--no-strengthen-door", dest="strengthen_door",
                         action="store_false", default=True,
                         help="door task only: do not hold the door shut at startup")
    _parser.add_argument("--vis-grasp", dest="vis_grasp", action="append", metavar="POSE",
                         help='draw a gripper marker at an end-effector pose, given as '
                              '"x,y,z,rotation" (top-down) or "x,y,z,roll,pitch,yaw". '
                              'Repeatable. Use = (values start with -): '
                              '--vis-grasp=-0.285,0.017,0.692,0.851')
    _cli = _parser.parse_args()

    def _parse_pose(text):
        values = [float(v) for v in text.replace(";", ",").split(",") if v.strip() != ""]
        if len(values) not in (4, 6):
            raise SystemExit(f"--vis-grasp expects 4 or 6 comma-separated numbers, got {len(values)}: {text!r}")
        return values

    _vis_grasp_poses = [_parse_pose(t) for t in (_cli.vis_grasp or [])]

    run_sim_demo(task_p=_cli.task,
                 disable_forces=_cli.disable_forces,
                 gui=not _cli.direct,
                 sim_name=_cli.sim,
                 strengthen_door=_cli.strengthen_door,
                 vis_grasp=_vis_grasp_poses)



