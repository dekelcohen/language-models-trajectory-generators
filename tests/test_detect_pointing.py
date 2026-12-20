"""detect_object: the planner's affordance point overrides a disagreeing segmentation mask."""
import types
import unittest
from unittest import mock

import numpy as np

import utils
from api import API
from sim_adapter import camera_math

W = H = 64
NEAR, FAR = 0.01, 100.0


def _perspective(fov_deg=60.0):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (FAR + NEAR) / (NEAR - FAR), 2 * FAR * NEAR / (NEAR - FAR)],
                     [0, 0, -1, 0]])


class PlannerPointingTest(unittest.TestCase):
    def setUp(self):
        api = API.__new__(API)
        api.logger = mock.MagicMock()
        api.task = types.SimpleNamespace(attempt_number=0)
        # Head camera at the origin looking down -z; a wall 0.5 m in front.
        api.head_camera_position, api.head_camera_orientation_q = [0, 0, 0], [0, 0, 0, 1]
        api.cam_info = {"head": {"viewMatrix": np.eye(4).flatten(order="F").tolist(),
                                 "projectionMatrix": _perspective().flatten(order="F").tolist(),
                                 "znear": NEAR, "zfar": FAR},
                        "depth_encoding": camera_math.DEPTH_LINEAR_METRIC, "new_3d_proj": True}
        utils.logger = api.logger
        utils.args = types.SimpleNamespace(save_grasp_inputs=False)
        self.depth = np.full((H, W), 0.5, np.float32)
        centre = utils.get_world_point_world_frame([0, 0, 0], [0, 0, 0, 1], "head", (W, H),
                                                   [W // 2, H // 2, 0.5], cam_info=api.cam_info)
        api.planner_pointing = [{"label": "fridge door handle",
                                 "position": [float(v) for v in np.asarray(centre).flatten()[:3]]}]
        self.api = api
        self.arm = np.zeros((H, W), np.uint8)
        self.arm[:12, :12] = 1                     # a mask far from the pointed pixel
        self.on_point = np.zeros((H, W), np.uint8)
        self.on_point[28:36, 28:36] = 1

    def _apply(self, masks, text="handle"):
        return self.api._apply_planner_pointing(text, masks, [text] * len(masks), self.depth)

    def test_disagreeing_mask_is_replaced_by_patch_around_point(self):
        masks, texts = self._apply([self.arm])
        self.assertEqual(texts, ["handle"])
        patch = masks[0]
        self.assertTrue(patch[H // 2, W // 2])
        self.assertFalse(patch[:12, :12].any())

    def test_agreeing_mask_kept_and_others_rejected(self):
        masks, _ = self._apply([self.arm, self.on_point])
        self.assertEqual(len(masks), 1)
        self.assertIs(masks[0], self.on_point)

    def test_later_attempts_and_other_objects_use_segmentation(self):
        self.api.task.attempt_number = 2
        self.assertIs(self._apply([self.arm])[0][0], self.arm)
        self.api.task.attempt_number = 0
        self.assertIs(self._apply([self.arm], text="table")[0][0], self.arm)


if __name__ == "__main__":
    unittest.main()
