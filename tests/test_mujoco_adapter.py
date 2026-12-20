"""MuJoCo adapter contracts (runs under the vlm_mujoco env; skips elsewhere).

    venvs\\vlm_mujoco\\Scripts\\python.exe -m pytest tests\\test_mujoco_adapter.py -q

Pins what the app layer relies on: name lookups with the attach prefix stripped,
pre-build handles, PyBullet-like IK return order, xyzw quaternions, and the camera
contract (OpenGL view/projection + linear metric depth along the optical axis, image
not flipped). A wrong camera fact shows up as wrong 3D points, not as a crash.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import mujoco  # noqa: F401
    MUJOCO_ERR = None
except Exception as exc:  # pragma: no cover
    MUJOCO_ERR = exc

W = H = 256


def unproject(u, v, z, view16, proj16):
    """Pixel (u right, v down) + linear depth -> world point (OpenGL conventions)."""
    P = np.asarray(proj16).reshape(4, 4, order="F")
    V = np.asarray(view16).reshape(4, 4, order="F")
    x_ndc = 2.0 * (u + 0.5) / W - 1.0
    y_ndc = 1.0 - 2.0 * (v + 0.5) / H
    eye = np.array([x_ndc * z / P[0, 0], y_ndc * z / P[1, 1], -z, 1.0])
    return (np.linalg.inv(V) @ eye)[:3]


@unittest.skipIf(MUJOCO_ERR is not None, f"mujoco not importable ({MUJOCO_ERR})")
class TestMuJoCoAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import config
        from robot_profiles import get_robot_profile
        from sim_adapter.mujoco_adapter import MuJoCoAdapter

        cls.config = config
        cls.profile = get_robot_profile("franka")
        a = MuJoCoAdapter()
        a.connect(False)
        a.set_asset_search_path()
        a.load_urdf("plane.urdf")
        cls.robot = a.load_urdf(cls.profile.urdf, [0, 0, 0], [0, 0, 0, 1], fixed_base=True)
        # Pre-build: names resolve and resets stick (Robot() does this before build()).
        cls.joints = [j.index for j in a.get_movable_joints(cls.robot)]
        cls.ee = a.get_link_index_by_name(cls.robot, cls.profile.ee_link_name)
        for j, q in zip(cls.joints, config.joint_start_positions_franka):
            a.reset_joint_state(cls.robot, j, q)
        a.configure_motor_gains(cls.robot, cls.joints)
        # Off-axis red marker cube for the camera test (static: no mass).
        cls.cube_pos = [0.6, 0.45, 0.05]
        a.create_body(0.0, a.create_collision_shape("box", halfExtents=[0.05] * 3),
                      a.create_visual_shape("box", halfExtents=[0.05] * 3, rgbaColor=[1, 0, 0, 1]),
                      cls.cube_pos)
        a.build()
        cls.a = a

    def test_movable_joints_names_and_order(self):
        names = [self.a.get_joint_info(self.robot, j).name for j in self.joints]
        self.assertEqual(names, [f"panda_joint{i}" for i in range(1, 8)]
                         + ["panda_finger_joint1", "panda_finger_joint2"])
        self.assertIsNotNone(self.ee)

    def test_pre_build_reset_survived_build(self):
        q, _ = self.a.get_joint_positions_velocities(self.robot, self.joints)
        np.testing.assert_allclose(q, self.config.joint_start_positions_franka, atol=1e-6)

    def test_ik_reaches_and_leaves_state_untouched(self):
        q0, _ = self.a.get_joint_positions_velocities(self.robot, self.joints)
        target = [0.45, -0.1, 0.35]
        orn = self.a.quat_from_euler([np.pi, 0.0, 0.0])
        sol = self.a.inverse_kinematics(self.robot, self.ee, target, orn,
                                        rest_poses=self.config.joint_start_positions_franka)
        self.assertEqual(len(sol), 9)
        np.testing.assert_allclose(sol[7:], q0[7:])  # fingers = current
        q1, _ = self.a.get_joint_positions_velocities(self.robot, self.joints)
        np.testing.assert_allclose(q0, q1)  # scratch data only
        for j, q in zip(self.joints, sol):
            self.a.reset_joint_state(self.robot, j, q)
        p, o = self.a.get_link_pose(self.robot, self.ee)
        self.assertLess(np.linalg.norm(np.subtract(p, target)), 5e-3)
        self.assertGreater(abs(float(np.dot(o, orn))), np.cos(np.deg2rad(2) / 2))
        for j, q in zip(self.joints, q0):
            self.a.reset_joint_state(self.robot, j, q)

    def test_ik_keeps_joint_branch_on_unreachable_neighboring_waypoints(self):
        # The drawer hover/descent, in the arm base frame, without kitchen contacts.
        a = self.a
        q0, _ = a.get_joint_positions_velocities(self.robot, self.joints)
        rest = [(j.lower_limit + j.upper_limit) / 2 for j in a.get_movable_joints(self.robot)]
        home, hover, grasp = (np.array(p) for p in
                              ([0.50, 0, 0.2445], [0.739, 0.003, 0.903], [0.739, 0.003, 0.743]))
        try:
            home_q = a.inverse_kinematics(self.robot, self.ee, home,
                                          a.quat_from_euler([0, np.pi, -np.pi]), rest_poses=rest)
            for joint, value in zip(self.joints, home_q):
                a.reset_joint_state(self.robot, joint, value)
            positions = np.vstack([np.linspace(home, hover, 20), np.linspace(hover, grasp, 15)[1:]])
            yaws = np.r_[np.linspace(-np.pi, -np.pi - 1.571, 20), np.full(14, -np.pi - 1.571)]
            max_jump = 0.0
            for position, yaw in zip(positions, yaws):
                q = a.inverse_kinematics(self.robot, self.ee, position,
                                         a.quat_from_euler([0, np.pi, yaw]), rest_poses=rest)
                max_jump = max(max_jump, np.max(np.abs(np.subtract(q[:7], home_q[:7]))))
                a.set_joint_positions(self.robot, self.joints[:7], q[:7])
                a.step()
                a.step()
                home_q = q
            self.assertLess(max_jump, 0.21)
        finally:
            for joint, value in zip(self.joints, q0):
                a.reset_joint_state(self.robot, joint, value)

    def test_camera_unprojection_off_axis(self):
        a = self.a
        for eye in ([0.0, 0.0, 2.0], [1.5, -0.8, 1.2]):
            up = [0, 1, 0] if eye[0] == 0.0 else [0, 0, 1]
            view = a.compute_view_matrix(eye, [0.2, 0.1, 0.0], up)
            proj = a.compute_projection_matrix(60.0, 1.0, 0.01, 10.0)
            f = a.render_camera(W, H, view, proj)
            red = (f.rgb[..., 0] > 150) & (f.rgb[..., 1] < 80) & (f.rgb[..., 2] < 80)
            self.assertGreater(red.sum(), 20, f"cube not visible from {eye}")
            vs, us = np.nonzero(red)
            pts = np.array([unproject(u, v, f.depth[v, u], view, proj) for u, v in zip(us, vs)])
            # Every red pixel unprojects onto the cube's surface (within 1 cm).
            lo = np.array(self.cube_pos) - 0.05 - 0.01
            hi = np.array(self.cube_pos) + 0.05 + 0.01
            inside = np.all((pts > lo) & (pts < hi), axis=1)
            self.assertGreater(inside.mean(), 0.95, f"unprojection off from {eye}")

    def test_camera_image_not_mirrored(self):
        # Looking straight down with +Y up in the image: +X world is on the image's right.
        view = self.a.compute_view_matrix([0.6, 0.0, 2.0], [0.6, 0.0, 0.0], [0, 1, 0])
        proj = self.a.compute_projection_matrix(60.0, 1.0, 0.01, 10.0)
        f = self.a.render_camera(W, H, view, proj)
        red = (f.rgb[..., 0] > 150) & (f.rgb[..., 1] < 80) & (f.rgb[..., 2] < 80)
        vs, us = np.nonzero(red)
        self.assertGreater(len(us), 0)
        self.assertAlmostEqual(us.mean(), W / 2, delta=8)  # x matches camera x
        self.assertLess(vs.mean(), H / 2)                  # +Y world is up in the image

    def test_step_advances_control_dt(self):
        t0 = self.a.data.time
        self.a.step()
        self.assertAlmostEqual(self.a.data.time - t0, self.config.control_dt, places=9)

    def test_grasp_profile_loads_scaled_ycb_mesh(self):
        from sim_adapter.mujoco_adapter import MuJoCoAdapter
        from sim_envs.pybullet.grasp import SimEnvGrasp

        sim = MuJoCoAdapter()
        sim.connect(False)
        try:
            sim.set_asset_search_path()
            profile = SimEnvGrasp(sim)
            profile.load_assets(None)
            self.assertIsNotNone(profile.object_id)
            position = self.config.object_start_position
            orientation = sim.quat_from_euler(self.config.object_start_orientation_e)
            reference = sim.load_urdf("ycb_assets/003_cracker_box.urdf", position, orientation)
            sim.build()
            lo, hi = sim.get_aabb(profile.object_id)
            ref_lo, ref_hi = sim.get_aabb(reference)
            np.testing.assert_allclose(np.subtract(hi, lo),
                                       np.subtract(ref_hi, ref_lo) * self.config.global_scaling,
                                       atol=1e-6)
        finally:
            sim.disconnect()

    def test_markers_render_and_clear(self):
        h = self.a.draw_marker_sphere([0.0, 0.5, 0.3], 0.03, [0, 1, 0, 1])
        self.assertIn(h, self.a._markers)
        self.a.remove_marker(h)
        self.assertNotIn(h, self.a._markers)


@unittest.skipIf(MUJOCO_ERR is not None, f"mujoco not importable ({MUJOCO_ERR})")
class TestMuJoCoTorque(unittest.TestCase):
    """Torque interface used by touch skills: Jacobian, gravity, torque mode, external wrench."""

    def setUp(self):
        import config
        from robot_profiles import get_robot_profile
        from sim_adapter.mujoco_adapter import MuJoCoAdapter

        profile = get_robot_profile("franka")
        a = MuJoCoAdapter()
        a.connect(False)
        a.set_asset_search_path()
        self.robot = a.load_urdf(profile.urdf, [0, 0, 0], [0, 0, 0, 1], fixed_base=True)
        self.joints = [j.index for j in a.get_movable_joints(self.robot)]
        self.arm = self.joints[:7]
        self.ee = a.get_link_index_by_name(self.robot, profile.ee_link_name)
        for j, q in zip(self.joints, config.joint_start_positions_franka):
            a.reset_joint_state(self.robot, j, q)
        a.configure_motor_gains(self.robot, self.joints, kp=profile.genesis_kp, kv=profile.genesis_kv,
                                force_range=profile.genesis_force_range)
        a.set_gravity(0, 0, -9.81)
        a.build()
        self.a = a
        self.addCleanup(a.disconnect)

    def _tip(self, local):
        p, q = self.a.get_link_pose(self.robot, self.ee)
        from scipy.spatial.transform import Rotation
        return np.asarray(p) + Rotation.from_quat(q).apply(local)

    def test_jacobian_matches_finite_difference(self):
        local = [0.0, 0.0, 0.05]
        J = self.a.get_link_jacobian(self.robot, self.ee, self.arm, local_point=local)
        self.assertEqual(J.shape, (6, 7))
        q0, _ = self.a.get_joint_positions_velocities(self.robot, self.arm)
        p0, eps = self._tip(local), 1e-5
        for i, j in enumerate(self.arm):
            self.a.reset_joint_state(self.robot, j, q0[i] + eps)
            np.testing.assert_allclose((self._tip(local) - p0) / eps, J[:3, i], atol=1e-3)
            self.a.reset_joint_state(self.robot, j, q0[i])

    def test_torque_mode_round_trip(self):
        m = self.a.model
        aid = self.a._actuator_id(m.joint(self.a._joint_id(self.arm[0])).name)
        gain = float(m.actuator_gainprm[aid, 0])
        g = self.a.get_gravity_torques(self.robot, self.arm)
        self.assertLess(np.abs(g).max(), 0.05)          # arm links are gravity-compensated
        q0 = self.a.get_joint_state(self.robot, self.arm[0]).position
        self.a.set_joint_torques(self.robot, self.arm, [5.0] + [0.0] * 6)
        for _ in range(100):
            self.a.step()
        self.assertGreater(self.a.get_joint_state(self.robot, self.arm[0]).position, q0 + 0.05)
        self.a.set_joint_position(self.robot, self.arm[0], q0)
        self.assertEqual(float(m.actuator_gainprm[aid, 0]), gain)
        for _ in range(500):
            self.a.step()
        self.assertAlmostEqual(self.a.get_joint_state(self.robot, self.arm[0]).position, q0, places=2)

    def test_external_force_from_joint_torques(self):
        from touch.state import wrench_from_joint_torques

        m, d = self.a.model, self.a.data
        kind, lid = self.a._link_ref(self.robot, self.ee)
        bid = int(m.site_bodyid[lid]) if kind == "site" else int(lid)
        link = f"b:{m.body(bid).name}"        # xfrc_applied acts at this body's origin
        force = np.array([0.0, 8.0, -6.0])
        d.xfrc_applied[bid, :3] = force
        for _ in range(1500):
            self.a.step()
        tau = [self.a.get_joint_state(self.robot, j).applied_torque for j in self.arm]
        J = self.a.get_link_jacobian(self.robot, link, self.arm)
        w = wrench_from_joint_torques(J, tau, self.a.get_gravity_torques(self.robot, self.arm))
        np.testing.assert_allclose(w[:3], force, atol=1.0)


if __name__ == "__main__":
    unittest.main()
