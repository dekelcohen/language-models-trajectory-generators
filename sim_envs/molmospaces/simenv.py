"""SimEnvMolmo: MolmoSpaces (iTHOR / THOR MJCF) articulated tasks on ``--sim mujoco``.

Setup (target choice, robot mounting, head-camera framing) reads the scene MJCF geometry,
like a human mounting the robot and a camera in front of the furniture. Nothing measured
here reaches the agent: ``get_state()`` is empty (agent-facing handshake / GET_STATE), the
coordinate prompt section only describes frames and the robot base mount (proprio).
Ground truth goes to the env log as ``MOLMO_EVAL`` lines (evaluation only).
"""

import math

import numpy as np
from loguru import logger

import config
from sim_envs.pybullet.base import SimEnvBase
from sim_envs.molmospaces import assets
from sim_envs.molmospaces.tasks import MolmoTaskSpec, parse_task_name

# Geometry priors for robot mounting (data, not scene constants).
REACH_Z_BAND = (0.12, 0.9)       # target heights a floor-mounted Panda handles on a side approach (m)
MAX_PEDESTAL = 1.25              # permit a raised mount for wall-mounted appliances (m)
PEDESTAL_WORK_HEIGHT = 0.7       # nominal target above a raised Panda mount (m)
BASE_HALF_WIDTH = 0.15           # clearance behind base; also the pedestal half-width (m)
# EE home search (sim_envs.molmospaces.simenv._home_out_of_view): Panda top-down workspace priors.
PANDA_SHOULDER_Z = 0.333          # shoulder height above the mount (Panda kinematics)
HOME_RADIUS = (0.3, 0.6)          # horizontal EE distance from the base (m)
HOME_FORWARD = (0.0, 0.15, 0.3)   # toward the target face (m)
HOME_SIDE = (-0.5, -0.4, -0.3, -0.15, 0.0, 0.15, 0.3, 0.4, 0.5)   # across the face (m)
HOME_HEIGHTS = (0.35, 0.5, 0.65)  # above the mount (m)
HOME_CLEARANCE = 0.1              # free space around the home arm path (m)
CAM_DISTANCE, CAM_PITCH, CAM_SIDE_DEG = 1.7, -32.0, 30.0
PROBE_STEP = 0.08                # joint probe (rad or m) used to find the opening direction
_ANALYSIS_PREFIX = "placement/"


def _mj():
    import mujoco
    return mujoco


class SimEnvMolmo(SimEnvBase):
    def __init__(self, task):
        super().__init__()
        self.spec = task if isinstance(task, MolmoTaskSpec) else parse_task_name(task)
        self.params = self.spec.params
        if self.params["kind"] != "articulate":
            raise NotImplementedError(
                f"molmospaces:{self.spec.task} is not implemented yet on --sim mujoco "
                "(supported: open/close drawer & cabinet, open fridge/microwave/dishwasher)")
        if self.spec.mobile:
            raise NotImplementedError("'+mobile' (Stage 3 mobile base) is not implemented yet")
        self.xml = self._resolve_xml()
        self.asset_pose = ([0, 0, 0], [0, 0, 0, 1])
        self.handle = None
        self.target = None          # dict: joint, body, range, closed, open_sign, normal, centre
        self._last_eval_bin = None
        self._success_logged = None

    # ------------------------------------------------------------------ setup
    def _resolve_xml(self):
        if self.spec.scene:
            xml = assets.find_scene_xml(self.spec.scene)
            if xml is None:
                xml = assets.ensure_scene(self.spec.scene)
            return xml
        xml = assets.find_object_xml(self.spec.asset)
        if xml is None:
            raise FileNotFoundError(
                f"MolmoSpaces asset '{self.spec.asset}' not found under {assets.asset_root()}; "
                "fetch it with python -m sim_envs.molmospaces.download_assets --objects '<Archive>'")
        return xml

    def required_robot(self):
        return "franka"

    def _candidates(self, m):
        mj = _mj()
        want = mj.mjtJoint.mjJNT_SLIDE if self.params["joint_type"] == "slide" else mj.mjtJoint.mjJNT_HINGE
        prefix = self.params.get("body_prefix", "") if self.spec.scene else ""
        out = []
        for j in range(m.njnt):
            if m.jnt_type[j] != want or not m.jnt_limited[j]:
                continue
            body = m.body(m.jnt_bodyid[j]).name
            if prefix and not body.lower().startswith(prefix):
                continue
            if self.spec.target and self.spec.target.lower() not in body.lower():
                continue
            lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
            if hi - lo < 1e-6 or not (lo <= 0.0 <= hi):
                continue
            out.append(j)
        return out

    @staticmethod
    def _subtree_centre(m, d, root):
        ids = [b for b in range(m.nbody) if SimEnvMolmo._is_desc(m, b, root)]
        pts = [d.geom_xpos[g] for g in range(m.ngeom) if m.geom_bodyid[g] in ids]
        return np.mean(pts, axis=0) if pts else np.array(d.xpos[root])

    @staticmethod
    def _is_desc(m, b, root):
        while b > 0 and b != root:
            b = m.body_parentid[b]
        return b == root

    def _analyse(self, m, d, j):
        """Opening direction / centre of joint j's moving part (closed pose q=0)."""
        mj = _mj()
        adr = m.jnt_qposadr[j]
        lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
        open_sign = 1.0 if abs(hi) >= abs(lo) else -1.0
        body = m.jnt_bodyid[j]
        d.qpos[adr] = 0.0
        mj.mj_forward(m, d)
        c0 = self._subtree_centre(m, d, body)
        d.qpos[adr] = open_sign * PROBE_STEP
        mj.mj_forward(m, d)
        c1 = self._subtree_centre(m, d, body)
        d.qpos[adr] = 0.0
        mj.mj_forward(m, d)
        delta = c1 - c0
        n = np.array([delta[0], delta[1], 0.0])
        if np.linalg.norm(n) < 1e-6:
            return None
        n /= np.linalg.norm(n)
        # Front face: furthest geom-AABB corner of the moving part along the opening normal.
        ids = [b for b in range(m.nbody) if self._is_desc(m, b, body)]
        reach = 0.0
        across = np.array([-n[1], n[0], 0.0])
        span = {"a": [np.inf, -np.inf], "z": [np.inf, -np.inf]}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in ids:
                continue
            ctr, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            p = d.geom_xpos[g] + R @ ctr
            reach = max(reach, float((p - c0) @ n + np.abs(R.T @ n) @ half))
            for key, u in (("a", across), ("z", np.array([0.0, 0.0, 1.0]))):
                mid, ext = float((p - c0) @ u), float(np.abs(R.T @ u) @ half)
                span[key] = [min(span[key][0], mid - ext), max(span[key][1], mid + ext)]
        face = c0 + n * reach
        return dict(joint=m.joint(j).name, body=m.body(body).name, lo=lo, hi=hi,
                    open_sign=open_sign, normal=n, centre=c0, face=face,
                    span_across=span["a"], span_z=span["z"])

    def _free_distance(self, m, d, origin, direction, own_root):
        """Free space along ``direction``, ignoring the target's own furniture tree."""
        mj = _mj()
        geomid = np.zeros(1, dtype=np.int32)
        o = np.asarray(origin, float).copy()
        u = np.asarray(direction, float)
        travelled = 0.0
        for _ in range(50):
            dist = mj.mj_ray(m, d, o, u, None, 1, -1, geomid)
            if dist < 0:
                return float("inf")
            if m.body_rootid[m.geom_bodyid[geomid[0]]] != own_root:
                return travelled + float(dist)
            step = float(dist) + 0.01
            travelled += step
            o = o + u * step
        return travelled

    @staticmethod
    def _mount_height(target_z):
        if target_z <= REACH_Z_BAND[1]:
            return 0.0
        return float(np.clip(target_z - PEDESTAL_WORK_HEIGHT, 0.0, MAX_PEDESTAL))

    def _pedestal_clear(self, m, d, t, mount_z):
        n = t["normal"]
        across = np.array([-n[1], n[0], 0.0])
        base = t["face"] + n * self.params["standoff"]
        # A counter under a wall-mounted appliance need not block the arm. Check
        # the pedestal's own footprint at several heights, not a floor-level ray
        # across the entire gap between the cabinet and the mount.
        for z in (0.15, mount_z / 2, mount_z):
            for side in (-BASE_HALF_WIDTH, 0.0, BASE_HALF_WIDTH):
                centre = base + side * across
                centre[2] = z
                for direction in (n, -n):
                    near_edge = centre - BASE_HALF_WIDTH * direction
                    if self._free_distance(m, d, near_edge, direction, None) < 2 * BASE_HALF_WIDTH:
                        return False
        return True

    def _analysis_model(self):
        mj = _mj()
        if self.spec.scene:
            return mj.MjModel.from_xml_path(self.xml)

        # The standalone THOR packages retain Unity's Y-up authoring frame.
        # Convert to the kitchen's Z-up frame and place the asset on the floor.
        child = mj.MjSpec.from_file(self.xml)
        m = child.compile()
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        low = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            centre, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            up = d.geom_xmat[g].reshape(3, 3)[1]
            low.append(float(d.geom_xpos[g, 1] + up @ centre - np.abs(up) @ half))
        if not low:
            raise RuntimeError(f"No collision geometry found in {self.xml}")
        pos = [0.0, 0.0, -min(low)]
        half_sqrt = math.sqrt(0.5)
        self.asset_pose = (pos, [half_sqrt, 0.0, 0.0, half_sqrt])
        scene = mj.MjSpec()
        frame = scene.worldbody.add_frame(pos=pos, quat=[half_sqrt, half_sqrt, 0.0, 0.0])
        scene.attach(child, frame=frame, prefix=_ANALYSIS_PREFIX)
        return scene.compile()

    def _choose_target(self):
        mj = _mj()
        m = self._analysis_model()
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self._analysis = (m, d)
        need = self.params["standoff"] + BASE_HALF_WIDTH
        best, rejected = None, []
        for j in self._candidates(m):
            t = self._analyse(m, d, j)
            if t is None:
                continue
            if not self.spec.scene:
                t["body"] = t["body"].removeprefix(_ANALYSIS_PREFIX)
                t["joint"] = t["joint"].removeprefix(_ANALYSIS_PREFIX)
            z = float(t["face"][2])
            if not (REACH_Z_BAND[0] <= z <= REACH_Z_BAND[1] + MAX_PEDESTAL):
                rejected.append((t["body"], f"z={z:.2f}"))
                continue
            root = m.body_rootid[m.jnt_bodyid[j]]
            mount_z = self._mount_height(z)
            free = self._free_distance(m, d, t["face"], t["normal"], root)
            if mount_z:
                if not self._pedestal_clear(m, d, t, mount_z):
                    rejected.append((t["body"], "pedestal footprint obstructed"))
                    continue
            else:
                free = min(free, self._free_distance(m, d, t["face"] + [0, 0, 0.15 - z],
                                                     t["normal"], root))
            t["free"] = free
            if free < need:
                rejected.append((t["body"], f"free={free:.2f}<{need:.2f}"))
                continue
            key = (bool(mount_z), -min(free, 3.0), abs(z - 0.6), t["body"])
            if best is None or key < best[0]:
                best = (key, t)
        logger.info(f"[molmo] {len(self._candidates(m))} '{self.params['category']}' candidates, "
                    f"rejected={rejected}")
        if best is None:
            raise RuntimeError(f"molmospaces:{self.spec.task}: no reachable '{self.params['category']}' "
                               f"with free space in front in {self.xml}")
        return best[1]

    def configure_robot_pose(self):
        t = self.target = self._choose_target()
        n, c = t["normal"], t["face"]
        z = float(c[2])
        base_z = self._mount_height(z)
        base_xy = c[:2] + n[:2] * self.params["standoff"]
        yaw = math.atan2(-n[1], -n[0])
        config.base_start_position_franka = [float(base_xy[0]), float(base_xy[1]), base_z]
        config.base_start_orientation_e_franka = [0.0, 0.0, yaw]
        config.ee_start_position = self._home_out_of_view(np.array([base_xy[0], base_xy[1], base_z]))
        config.ee_start_orientation_e = [0.0, math.pi, yaw - math.pi]
        self.base_pose = (config.base_start_position_franka, yaw)
        logger.info(f"[molmo] setup task={self.spec.task} xml={self.xml} target={t['body']} "
                    f"joint={t['joint']} range=[{t['lo']:.3f},{t['hi']:.3f}] free={t['free']:.2f} "
                    f"base={np.round(config.base_start_position_franka, 3).tolist()} yaw={yaw:.3f} "
                    f"home={np.round(config.ee_start_position, 3).tolist()}")

    def get_ee_start_pose(self):
        return list(config.ee_start_position), list(config.ee_start_orientation_e)

    def _camera_params(self):
        """Head-camera spherical framing (target, yaw_deg) from the chosen target's face."""
        t = self.target
        n, c = t["normal"], t["face"]
        target = c + n * (self.params["standoff"] * 0.35)
        side = math.radians(CAM_SIDE_DEG)
        f = -n[:2]
        f = np.array([f[0] * math.cos(side) - f[1] * math.sin(side),
                      f[0] * math.sin(side) + f[1] * math.cos(side)])
        return target, math.degrees(math.atan2(-f[0], f[1]))

    def _face_points(self):
        """3x3 grid over the target's front face (corners, edge midpoints, centre)."""
        t = self.target
        n, c = t["normal"], t["face"]
        across = np.array([-n[1], n[0], 0.0])
        a_lo, a_hi = t.get("span_across", (0.0, 0.0))
        z_lo, z_hi = t.get("span_z", (0.0, 0.0))
        return [c + a * across + np.array([0.0, 0.0, zz])
                for a in (a_lo, (a_lo + a_hi) / 2, a_hi) for zz in (z_lo, (z_lo + z_hi) / 2, z_hi)]

    def _path_clear(self, points, clearance=HOME_CLEARANCE):
        """Scene-geometry rays along the polyline, plus around and below its end, are free."""
        m, d = self._analysis
        for a, b in zip(points[:-1], points[1:]):
            seg = np.asarray(b, float) - np.asarray(a, float)
            length = float(np.linalg.norm(seg))
            if length > 1e-6 and self._free_distance(m, d, a, seg / length, None) < length + clearance:
                return False
        end = np.asarray(points[-1], float)
        for u in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1]):
            if self._free_distance(m, d, end, np.asarray(u, float), None) < clearance:
                return False
        return True

    def _home_out_of_view(self, base):
        """EE home beside the base, out of the head camera's view of the target face.

        Candidates lie within the Panda's comfortable top-down workspace around its base
        (HOME_RADIUS, HOME_HEIGHTS above the mount). Each gets an approximate arm polyline
        (shoulder -> raised elbow -> EE); the chosen one maximises the smallest angle, seen
        from the head camera, between any arm point in front of the face and any face point.
        """
        from sim_adapter.camera_math import spherical_camera_pose
        n = self.target["normal"]
        across = np.array([-n[1], n[0], 0.0])
        target, yaw_deg = self._camera_params()
        cam = np.asarray(spherical_camera_pose([float(v) for v in target], CAM_DISTANCE, yaw_deg, CAM_PITCH)[0],
                         dtype=float)
        face = self._face_points()
        shoulder = base + np.array([0.0, 0.0, PANDA_SHOULDER_Z])
        best = None
        for fwd in HOME_FORWARD:
            for side in HOME_SIDE:
                if not HOME_RADIUS[0] <= math.hypot(fwd, side) <= HOME_RADIUS[1]:
                    continue
                for up in HOME_HEIGHTS:
                    ee = base - n * fwd + across * side + np.array([0.0, 0.0, up])
                    elbow = (shoulder + ee) / 2 + np.array([0.0, 0.0, 0.15])
                    if not self._path_clear([shoulder, elbow, ee]):
                        continue
                    arm = [shoulder + s * (elbow - shoulder) for s in np.linspace(0, 1, 4)] + \
                          [elbow + s * (ee - elbow) for s in np.linspace(0, 1, 5)[1:]]
                    score = math.pi
                    for f in face:
                        ray = f - cam
                        dist = np.linalg.norm(ray)
                        for p in arm:
                            v = p - cam
                            if np.linalg.norm(v) >= dist:
                                continue        # behind the face: cannot occlude it
                            cosang = float(v @ ray) / (np.linalg.norm(v) * dist)
                            score = min(score, math.acos(np.clip(cosang, -1.0, 1.0)))
                    key = (round(score, 3), -abs(side), up)
                    if best is None or key > best[0]:
                        best = (key, ee)
        if best is None:
            raise RuntimeError(f"molmospaces:{self.spec.task}: no collision-free EE home beside the base")
        (score, _, _), ee = best
        logger.info(f"[molmo] home out of head view: ee={np.round(ee, 3).tolist()} "
                    f"min arm-face angle={math.degrees(score):.1f} deg")
        return [float(v) for v in ee]

    def configure_cameras(self):
        target, yaw_deg = self._camera_params()
        from sim_adapter.camera_math import spherical_camera_pose
        config.camera_distance = CAM_DISTANCE
        config.camera_yaw = yaw_deg
        config.camera_pitch = CAM_PITCH
        config.camera_target_position = [float(v) for v in target]
        pos, ori_e = spherical_camera_pose(config.camera_target_position, CAM_DISTANCE, yaw_deg, CAM_PITCH)
        config.head_camera_position = pos
        config.head_camera_orientation_e = ori_e
        config.head_camera_use_debug_view = False
        config.head_camera_use_spherical_view = True

    def apply(self, env):
        self.configure_cameras()

    def load_assets(self, env):
        if self.spec.scene and getattr(self.sim, "ground_handle", None) is not None:
            self.sim.remove_body(self.sim.ground_handle)   # the scene has its own floor
            self.sim.ground_handle = None
        self.handle = self.sim.load_mjcf(self.xml, *self.asset_pose, fixed_base=True)
        base = config.base_start_position_franka
        if base[2] > 0.01:
            self._add_pedestal(base)
        start = float(self.params.get("start_frac", 0.0))
        if start > 0:
            t = self.target
            q = t["open_sign"] * start * (t["hi"] - t["lo"])
            self.sim.reset_joint_state(self.handle, self._jh(), q)
            logger.info(f"[molmo] pre-opened {t['joint']} to {q:.3f} ({start:.0%})")

    def _add_pedestal(self, base):
        h = float(base[2])
        col = self.sim.create_collision_shape("box", halfExtents=[BASE_HALF_WIDTH, BASE_HALF_WIDTH, h / 2])
        vis = self.sim.create_visual_shape("box", halfExtents=[BASE_HALF_WIDTH, BASE_HALF_WIDTH, h / 2],
                                           rgbaColor=[0.3, 0.3, 0.32, 1])
        self.sim.create_body(mass=0.0, collision_shape=col, visual_shape=vis,
                             position=[base[0], base[1], h / 2])

    def _jh(self):
        if getattr(self, "_jhandle", None) is None:
            self._jhandle = self.sim.get_joint_index_by_name(self.handle, self.target["joint"])
        return self._jhandle

    # ------------------------------------------------------------------ eval (log only)
    def _percent_open(self):
        t = self.target
        q = self.sim.get_joint_state(self.handle, self._jh()).position
        return abs(q) / (t["hi"] - t["lo"]), q

    def eval_state(self):
        """EVALUATION ONLY (child log); never sent to the agent."""
        frac, q = self._percent_open()
        reward = frac if self.params["direction"] == "open" else 1.0 - frac
        return {"target_body": self.target["body"], "joint": self.target["joint"], "q": round(q, 4),
                "percent_open": round(frac, 3), "reward": round(reward, 3),
                "success": bool(reward >= self.params["success_threshold"])}

    def get_success_criteria(self):
        return {"metric": "MolmoSpaces OpeningTask reward", "direction": self.params["direction"],
                "success_threshold": self.params["success_threshold"]}

    def check_success(self):
        try:
            return self.eval_state()["success"]
        except Exception:
            return None

    def step_hook(self):
        if self.handle is None:
            return
        try:
            st = self.eval_state()
        except Exception:
            return
        b = int(st["percent_open"] * 10)
        if b != self._last_eval_bin or st["success"] != self._success_logged:
            self._last_eval_bin, self._success_logged = b, st["success"]
            logger.info(f"MOLMO_EVAL task={self.spec.task} success={st['success']} "
                        f"open_frac={st['percent_open']} reward={st['reward']} target={st['target_body']}")

    def get_state(self):
        # Agent-facing (handshake + GET_STATE): intentionally empty - no privileged state.
        return {}

    def get_3d_coordinates_prompt_section(self):
        (x, y, z), yaw = self.base_pose
        return (
            "The 3D coordinate system of the environment (world frame, metres) is as follows:\n"
            "  1. The z-axis is vertical, increasing upwards; the floor is at z = 0.\n"
            "  2. The x- and y-axes are horizontal; read directions from the camera images and "
            "3D points you measure, not from assumptions about the screen layout.\n"
            f"  3. The robot arm base is mounted at ({x:.2f}, {y:.2f}, {z:.2f}), facing yaw "
            f"{math.degrees(yaw):.0f} deg (direction ({math.cos(yaw):.2f}, {math.sin(yaw):.2f}, 0)); "
            "its reach is about 0.85 m from the base."
        )
