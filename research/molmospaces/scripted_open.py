"""PRIVILEGED scripted physics check for molmospaces articulated tasks (test-only, never agent path).

Reads the target handle pose from the simulator model, grasps it with contact + friction only,
pulls/pushes along the opening direction and reports the MolmoSpaces eval (percent_open/success).

    venvs\\vlm_mujoco\\Scripts\\python.exe research\\molmospaces\\scripted_open.py molmospaces:open_drawer
"""

import math
import os
import sys
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import config  # noqa: E402
from env import Environment  # noqa: E402
from robot import Robot  # noqa: E402
from sim_adapter import get_adapter  # noqa: E402
from debug.dbg_utils import init_loguru_logger  # noqa: E402


class PhysicsOnlyRobot(Robot):
    def step_env_and_record(self, env, force_record=False):
        env.update()


def handle_point(sim, simenv):
    """Centre of the moving part's geom furthest along the opening normal (privileged)."""
    import mujoco
    m, d = sim.model, sim.data
    t = simenv.target
    n = np.asarray(t["normal"])
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, sim._b(simenv.handle).prefix + t["joint"])
    root = m.jnt_bodyid[jid]
    axis = d.xaxis[jid].copy()
    hinge = m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
    q0 = d.qpos[m.jnt_qposadr[jid]]
    if hinge:
        n = Rotation.from_rotvec(axis * q0).apply(n)
    best, best_score = None, (False, -np.inf)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        if a != root or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        mesh_name = m.mesh(m.geom_dataid[g]).name if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else ""
        labelled = hinge and "handle" in f"{m.body(b).name} {m.geom(g).name} {mesh_name}".lower()
        score = (labelled, float(d.geom_xpos[g] @ n))
        if score > best_score:
            best, best_score = b, score
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == best
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not hinge:
        # Drawer pulls protrude along the slide; pinch the centre of the bar and keep
        # the TCP slightly outboard so the open fingertips clear the drawer face.
        centre = np.mean(d.geom_xpos[geoms], axis=0) + n * 0.005
        return centre, n, None, d.xanchor[jid].copy(), axis, q0, hinge
    # Use a solid's centre, not its outward face, so the pads straddle the selected solid.
    # The outward component is usually the bar; deeper components can be mounting brackets.
    if best == root:
        # Integrated door handles need not have a separate body. Ignore the vicinity
        # of the pivot when choosing an outward part to pinch.
        levers = [np.linalg.norm(np.cross(d.geom_xpos[g] - d.xanchor[jid], axis)) for g in geoms]
        geoms = [g for g, lever in zip(geoms, levers) if lever >= 0.75 * max(levers)]
    geoms = [max(geoms, key=lambda g: d.geom_xpos[g] @ n)]
    points = []
    for g in geoms:
        mesh = m.geom_dataid[g]
        R = d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            start = m.mesh_vertadr[mesh]
            verts = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
        else:
            centre, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            verts = centre + np.asarray(list(product((-1, 1), repeat=3))) * half
        points.extend(verts @ R.T + d.geom_xpos[g])
    points = np.asarray(points)
    centred = points - points.mean(axis=0)
    tangent = centred - (centred @ n)[:, None] * n
    _, spread, axes = np.linalg.svd(tangent, full_matrices=False)
    bar = axes[0] if spread[0] > 1e-6 else None
    print(f"  handle body {m.body(best).name} ({len(geoms)} collision geoms), "
          f"extent={np.round(np.ptp(points, axis=0), 3)}")
    centre = (points.max(axis=0) + points.min(axis=0)) / 2
    return centre, n, bar, d.xanchor[jid].copy(), axis, q0, hinge


def main(task, finger_yaw_offset):
    logger = init_loguru_logger("scripted_open.log")
    sim = get_adapter("mujoco")
    sim.connect(gui=False)
    sim.set_asset_search_path()
    sim.set_gravity(0, 0, -9.81)
    sim.load_urdf("plane.urdf")

    class _Args:
        mode = "default"
        robot = "franka"
        sim = "mujoco"
    _Args.task = task
    env = Environment(_Args, sim)
    env.simenv.configure_robot_pose()
    env.load()
    robot = PhysicsOnlyRobot(_Args, logger, sim)
    sim.build()
    home, home_e = env.simenv.get_ee_start_pose()
    robot.move(env, home, home_e, gripper_open=True, is_trajectory=False)

    attempts = 4 if env.simenv.params["joint_type"] == "hinge" else 1
    try:
        for attempt in range(attempts):
            roll = finger_yaw_offset + (attempt % 2) * 180
            print(f"attempt {attempt + 1}/{attempts}, wrist roll={roll:.0f} deg")
            if drive_once(env, robot, sim, roll):
                break
        st = env.simenv.eval_state()
        print(f"RESULT task={task} finger_yaw_offset={finger_yaw_offset:.2f} {st}")
        return st["success"]
    finally:
        sim.disconnect()


def drive_once(env, robot, sim, finger_yaw_offset):
    h, n, bar, anchor, axis, q0, hinge = handle_point(sim, env.simenv)
    # Approach along the face normal and pinch across the handle's measured long axis.
    z_axis = -np.asarray(n, float)
    vertical = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, bar) if bar is not None else vertical - z_axis * (vertical @ z_axis)
    y_axis /= np.linalg.norm(y_axis)
    # The two finger-symmetric orientations are equivalent; resolve the PCA sign stably.
    dominant = np.argmax(np.abs(y_axis))
    if y_axis[dominant] < 0:
        y_axis *= -1
    y_axis = Rotation.from_rotvec(z_axis * math.radians(finger_yaw_offset)).apply(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    rotation = Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))
    q = rotation.as_quat()
    ori = list(sim.euler_from_quat(q))
    opening = env.simenv.params["direction"] == "open"
    print(f"handle={np.round(h, 3).tolist()} n={np.round(n, 3).tolist()} eval0={env.simenv.eval_state()}")
    grasp = h
    pregrasp = grasp + n * 0.12
    for _ in range(8):
        robot.move(env, pregrasp.tolist(), ori, gripper_open=True, is_trajectory=False)
        p, q_live = sim.get_link_pose(robot.id, robot.ee_index)
        if np.linalg.norm(np.asarray(p) - pregrasp) < 0.005 and abs(np.dot(q_live, q)) > 0.9999:
            break
    if os.getenv("MOLMO_SCRIPT_DEBUG"):
        diagnose(sim, robot, pregrasp, ori)
    for waypoint in np.linspace(pregrasp, grasp, 7)[1:]:
        robot.move(env, waypoint.tolist(), ori, gripper_open=True, is_trajectory=False)
    if os.getenv("MOLMO_SCRIPT_DEBUG"):
        diagnose(sim, robot, grasp, ori)
    print(f"at grasp: ee={np.round(sim.get_link_pose(robot.id, robot.ee_index)[0], 4).tolist()} target={np.round(grasp, 4).tolist()}")
    robot.move(env, grasp.tolist(), ori, gripper_open=False, is_trajectory=False)
    g1, g2 = robot.gripper_joint_indices
    print(f"closed: fingers={sim.get_joint_state(robot.id, g1).position:.4f},{sim.get_joint_state(robot.id, g2).position:.4f} "
          f"ee={np.round(sim.get_link_pose(robot.id, robot.ee_index)[0], 4).tolist()}")
    target = env.simenv.target
    goal_frac = min(1.0, env.simenv.params["success_threshold"] + 0.05) if opening else 0.0
    q_goal = target["open_sign"] * (target["hi"] - target["lo"]) * goal_frac
    travel = q_goal - q0
    if hinge:
        r = grasp - anchor
        radius = np.linalg.norm(np.cross(r, axis))
    else:
        radius = 1.0
    # Use a continuous, low-speed motion instead of 5 cm jumps that can break static friction.
    # Robot.move's trajectory points are before the standard EE depth correction.
    last_frac = env.simenv.eval_state()["percent_open"]
    last_progress = 0
    for k, distance in enumerate(np.linspace(0.0, travel, math.ceil(abs(travel) * radius / 0.001) + 1)[1:], 1):
        if hinge:
            arc = Rotation.from_rotvec(axis * distance)
            p, tool = anchor + arc.apply(r), arc * rotation
        else:
            p, tool = grasp + axis * distance, rotation
        depth_offset = config.gripper_depth_offset_franka * tool.apply([0.0, 0.0, 1.0])
        robot.move(env, (p - depth_offset).tolist(), sim.euler_from_quat(tool.as_quat()),
                   gripper_open=False, is_trajectory=True)
        if env.simenv.check_success():
            return True
        if k % 25 == 0:
            st = env.simenv.eval_state()
            print(f"step {k}: ee={np.round(sim.get_link_pose(robot.id, robot.ee_index)[0], 3).tolist()} "
                  f"eval={st}")
            frac = st["percent_open"]
            if (frac - last_frac) * (1 if opening else -1) >= 0.005:
                last_frac, last_progress = frac, k
            if hinge and k - last_progress >= 75:
                print("  hinge stalled; reacquire the handle at its current pose")
                break
    return env.simenv.check_success()


def diagnose(sim, robot, target, orientation):
    import mujoco

    m, d = sim.model, sim.data
    joints = sim.get_movable_joints(robot.id)
    q = sim.inverse_kinematics(robot.id, robot.ee_index, target, sim.quat_from_euler(orientation),
                               rest_poses=[(j.lower_limit + j.upper_limit) / 2 for j in joints])
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = d.qpos
    for j, v in zip(joints, q):
        scratch.qpos[m.jnt_qposadr[sim._joint_id(j.index)]] = v
    mujoco.mj_forward(m, scratch)
    body = sim._link_ref(robot.id, robot.ee_index)[1]
    print("diagnose", np.round(target, 3), "IK", np.round(scratch.xpos[body], 3),
          "live", np.round(d.xpos[body], 3), "angles", np.round(q[:7], 2))
    for name, data in (("ik", scratch), ("live", d)):
        prefix = sim._b(robot.id).prefix
        contacts = set()
        for c in data.contact:
            a, b = [m.body(m.geom_bodyid[g]).name for g in c.geom]
            if a.startswith(prefix) or b.startswith(prefix):
                contacts.add(tuple(sorted((a, b))))
        print(f"{name} contacts: {sorted(contacts)}")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "molmospaces:open_drawer"
    off = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    sys.exit(0 if main(task, off) else 1)
