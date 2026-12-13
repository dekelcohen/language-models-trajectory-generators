"""Calibrated wrist projection for side-view planning."""

import math
from dataclasses import dataclass

import numpy as np

from sim_adapter.camera_math import gl_view_matrix, virtual_wrist_look_at
from sim_adapter.transforms import (
    ee_euler_from_approach, euler_from_matrix, matrix_from_euler, quat_angle_between, quat_from_euler,
)


@dataclass
class WristOptics:
    projection: np.ndarray
    virtual_mount: dict = None
    hand_to_camera: np.ndarray = None

    @classmethod
    def from_capture(cls, projection, view, eef_pose, virtual_mount=None):
        if virtual_mount is not None:
            return cls(projection, virtual_mount=virtual_mount)
        hand = np.eye(4)
        hand[:3, :3] = np.asarray(matrix_from_euler(eef_pose[3:])).reshape(3, 3)
        hand[:3, 3] = eef_pose[:3]
        return cls(projection, hand_to_camera=np.linalg.solve(hand, np.linalg.inv(view)))

    def extrinsics(self, euler):
        """Camera-to-world for a hand with this orientation and zero translation."""
        rotation = np.asarray(matrix_from_euler(euler)).reshape(3, 3)
        if self.virtual_mount is None:
            result = self.hand_to_camera.copy()
            result[:3] = rotation @ result[:3]
            return result
        axis = rotation[:, 2]
        mount = self.virtual_mount
        eye, aim = virtual_wrist_look_at([0., 0., mount["link_z_offset"]], axis, mount)
        return np.linalg.inv(np.asarray(gl_view_matrix(eye, aim, [0., 0., 1.])).reshape(4, 4, order="F"))

    def nearest_equivalent_pose(self, start, pose):
        if self.virtual_mount is None:
            return pose
        # A half-turn around the tool axis changes the hand, but not a virtual look-at view.
        rotation = np.asarray(matrix_from_euler(pose[3:])).reshape(3, 3)
        flipped = euler_from_matrix((rotation * [-1., -1., 1.]).ravel())
        current = quat_from_euler(start[3:])
        euler = min((pose[3:], flipped), key=lambda e: quat_angle_between(current, quat_from_euler(e)))
        return list(pose[:3]) + list(euler)

    def candidates(self, target, tangent, segment_length, normal, width, headings):
        """Invert the calibrated projection, best resolved views first."""
        targets = target + np.array([-segment_length / 2, segment_length / 2,
                                     -width / 2, width / 2])[:, None] * tangent
        normal_yaw = math.atan2(-normal[1], -normal[0])
        lo = max(.16, segment_length * abs(self.projection[0, 0]) / 2)
        image_to_ray = np.linalg.inv(self.projection[[0, 1, 3], :3])
        results = []
        for elevation in (20., 30., 40., 50., 60., 10.):
            tilt = math.radians(90. - elevation)
            for roll in (0., math.pi):
                zero = self.extrinsics(ee_euler_from_approach(tilt, 0., roll))
                forward = -zero[:3, 2]
                if not -.65 < forward[2] < -.025:
                    continue
                correction = math.atan2(forward[1], forward[0])
                for heading in headings:
                    azimuth = normal_yaw + math.radians(heading) - correction
                    euler = ee_euler_from_approach(tilt, azimuth, roll)
                    camera = self.extrinsics(euler)
                    eye_offset = camera[:3, 3]
                    axes = camera[:3, :3]
                    # Permit a small off-center aim when the gripper is on the optical axis.
                    offsets = ((0., 0.), (0., -.50), (0., .50), (-.50, 0.), (.50, 0.))
                    virtual_offsets = ((0., 0.), (0., -.32), (-.28, 0.), (.28, 0.))
                    for x, y in (offsets if self.virtual_mount is None else virtual_offsets):
                        ray = axes @ image_to_ray @ [x, y, 1.]
                        for distance in np.linspace(lo, max(.75, lo + .12), 11):
                            eye = target - distance * ray
                            hand = eye - eye_offset
                            outward = (eye - target) / np.linalg.norm(eye - target)
                            elevation_view = outward[2]
                            if outward @ normal < .45 or not .10 <= elevation_view <= .60:
                                continue
                            clip = np.c_[(targets - eye) @ axes, np.ones(4)] @ self.projection.T
                            if np.any(clip[:, 3] <= 0) or np.any(abs(clip[:, :3]) >= clip[:, 3, None] *
                                                                 [.86, .86, 1.]):
                                continue
                            uv = clip[:, :2] / clip[:, 3, None]
                            resolution = np.linalg.norm(uv[3] - uv[2])
                            score = resolution * (1. - abs(elevation_view - .24)) * (1. - .3 * math.hypot(x, y))
                            results.append((score, hand, eye, tilt, azimuth, roll))
        return sorted(results, key=lambda view: -view[0])
