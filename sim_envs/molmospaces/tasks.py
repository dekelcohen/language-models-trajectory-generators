"""MolmoSpaces task table and task-name grammar (pure data + string logic, no mujoco).

Imported by the main process (main.py, api gating) as well as the sim child, so it must
not import mujoco or anything heavy.

Grammar::

    molmospaces:<task>                         default kitchen scene (FloorPlan1), fixed base
    molmospaces:<task>@<asset_id>              object-only: a standalone THOR asset (e.g. Fridge_1)
    molmospaces:<task>@<FloorPlanN>[:<obj>]    iTHOR kitchen, fixed base near the target
    ...+mobile                                 mobile base, starts away from the target
"""

from dataclasses import dataclass
import re
from typing import Optional

SUITE = "molmospaces"
PREFIX = SUITE + ":"

# Success follows MolmoSpaces OpeningTask.get_reward (molmo_spaces/tasks/opening_tasks.py):
#   percent_open = |q| / |range|   (closed is always q=0)
#   open:  success when percent_open      >= success_threshold
#   close: success when 1 - percent_open  >= success_threshold
# Their task_success_threshold lives in experiment configs; ours are per-task data here.
# ``body_prefix`` = iTHOR scene body-name prefix of the category (scene-structure prior).
# ``standoff`` = horizontal distance from the target face to the robot base (setup prior, m).
_ART = dict(kind="articulate", default_scene="FloorPlan1", standoff=0.65)
MOLMO_TASKS = {
    "open_drawer": dict(_ART, category="drawer", body_prefix="drawer_", joint_type="slide",
                        direction="open", standoff=0.7, start_frac=0.0, success_threshold=0.5,
                        instruction="open the drawer"),
    "close_drawer": dict(_ART, category="drawer", body_prefix="drawer_", joint_type="slide",
                         direction="close", standoff=0.7, start_frac=0.8, success_threshold=0.9,
                         instruction="close the drawer"),
    "open_cabinet": dict(_ART, category="cabinet", body_prefix="cabinet_", joint_type="hinge",
                         direction="open", start_frac=0.0, success_threshold=0.5,
                         instruction="open the cabinet door"),
    "close_cabinet": dict(_ART, category="cabinet", body_prefix="cabinet_", joint_type="hinge",
                          direction="close", start_frac=0.8, success_threshold=0.9,
                          instruction="close the cabinet door"),
    "open_fridge": dict(_ART, category="fridge", body_prefix="refrigerator_", joint_type="hinge",
                        direction="open", start_frac=0.0, success_threshold=0.5,
                        instruction="open the fridge door"),
    "open_microwave": dict(_ART, category="microwave", body_prefix="microwaveoven_",
                           joint_type="hinge", direction="open", start_frac=0.0,
                           success_threshold=0.5, instruction="open the microwave door"),
    "open_dishwasher": dict(_ART, category="dishwasher", body_prefix="dishwasher_",
                            joint_type="hinge", direction="open", start_frac=0.0,
                            success_threshold=0.5,
                            instruction="open the dishwasher door"),
    # Not implemented yet (SimEnvMolmo raises NotImplementedError with a clear message).
    "pick_and_place": dict(kind="pick_place", category="apple", receptacle="plate",
                           default_scene="FloorPlan1", instruction="put the apple on the plate"),
    "nav_to_obj": dict(kind="nav", category="fridge", mobile_only=True,
                       instruction="go to the fridge"),
}


@dataclass(frozen=True)
class MolmoTaskSpec:
    task: str                      # key of MOLMO_TASKS
    asset: Optional[str] = None    # asset id override (object-only stage)
    scene: Optional[str] = None    # e.g. "FloorPlan1" (kitchen stage)
    target: Optional[str] = None   # pinned object name inside the scene
    mobile: bool = False

    @property
    def params(self):
        return MOLMO_TASKS[self.task]


def is_molmo_task(name):
    return isinstance(name, str) and name.strip().lower().startswith(PREFIX)


def parse_task_name(name):
    """``molmospaces:<task>[@<asset|FloorPlanN[:obj]>][+mobile]`` -> MolmoTaskSpec (ValueError if bad)."""
    if not is_molmo_task(name):
        raise ValueError(f"not a {SUITE} task: {name!r}")
    rest = name.strip()[len(PREFIX):]
    mobile = False
    if rest.lower().endswith("+mobile"):
        mobile = True
        rest = rest[: -len("+mobile")]
    task, separator, where = rest.partition("@")
    task = task.strip().lower()
    if task not in MOLMO_TASKS:
        raise ValueError(f"unknown {SUITE} task '{task}'. Known: {sorted(MOLMO_TASKS)}")
    asset = scene = target = None
    if separator:
        if not where or "@" in where or "+" in where:
            raise ValueError("expected @<asset> or @FloorPlanN[:object]")
        if where.lower().startswith("floorplan"):
            scene, colon, target = where.partition(":")
            match = re.fullmatch(r"floorplan(\d+)", scene, re.IGNORECASE)
            if not match or (colon and not target):
                raise ValueError("expected @FloorPlanN[:object]")
            scene, target = f"FloorPlan{match[1]}", target or None
        else:
            asset = where
    if asset is None and scene is None:
        scene = MOLMO_TASKS[task].get("default_scene")
    if MOLMO_TASKS[task].get("mobile_only") and not mobile:
        raise ValueError(f"{SUITE}:{task} needs a mobile base: use '{SUITE}:{task}@FloorPlan1+mobile'")
    if mobile and scene is None:
        raise ValueError(f"'+mobile' needs a kitchen scene, e.g. '{SUITE}:{task}@FloorPlan1+mobile'")
    return MolmoTaskSpec(task=task, asset=asset, scene=scene, target=target, mobile=mobile)


def is_mobile_task(name):
    if not is_molmo_task(name):
        return False
    try:
        return parse_task_name(name).mobile
    except ValueError:
        return False


def list_task_ids():
    return [PREFIX + t for t, params in MOLMO_TASKS.items() if params["kind"] == "articulate"]


def validate_mujoco_task(name):
    if isinstance(name, str) and name.strip().lower() == "grasp":
        return
    if not is_molmo_task(name):
        raise ValueError("--sim mujoco supports only molmospaces:* tasks and grasp")
    spec = parse_task_name(name)
    if spec.mobile or spec.params["kind"] != "articulate":
        raise ValueError(f"{name} is not implemented on MuJoCo yet")
