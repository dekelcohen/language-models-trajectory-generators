from types import SimpleNamespace

import pytest

from sim_envs.molmospaces import assets
from sim_envs.molmospaces.simenv import SimEnvMolmo
from sim_envs.registry import get_simenv, list_task_ids


@pytest.mark.parametrize(("task", "scene", "asset", "target"), [
    ("open_drawer", "FloorPlan1", None, None),
    ("open_fridge@Fridge_1", None, "Fridge_1", None),
    ("open_drawer@floorplan1:Drawer_2", "FloorPlan1", None, "Drawer_2"),
])
def test_molmo_routing_without_local_assets(monkeypatch, task, scene, asset, target):
    monkeypatch.setattr(assets, "find_scene_xml", lambda name: f"{name}.xml")
    monkeypatch.setattr(assets, "find_object_xml", lambda name: f"{name}.xml")
    adapter = object()
    profile = get_simenv(f"molmospaces:{task}", adapter)
    assert isinstance(profile, SimEnvMolmo)
    assert profile.sim is adapter
    assert (profile.spec.scene, profile.spec.asset, profile.spec.target) == (scene, asset, target)
    assert profile.xml == f"{scene or asset}.xml"
    assert profile.get_state() == {}


def test_object_lookup_prefers_detailed_collision_mesh(monkeypatch):
    monkeypatch.setattr(assets.glob, "glob", lambda *args, **kwargs: [
        "Fridge_1_mesh.xml", "Fridge_1.xml", "Drawer_1.xml", "Fridge_1_prim.xml",
    ])
    assert assets.find_object_xml("fridge_1") == "Fridge_1_mesh.xml"
    assert assets.find_object_xml("Fridge_1_prim") == "Fridge_1_prim.xml"
    assert assets.find_object_xml("Drawer_1") == "Drawer_1.xml"


def test_unknown_task_and_legacy_routing():
    from sim_envs.genesis.usb import SimEnvUSB
    from sim_envs.pybullet.door import SimEnvDoor
    from sim_envs.pybullet.franka_kitchen import SimEnvKitchen

    with pytest.raises(ValueError, match="unknown molmospaces task"):
        get_simenv("molmospaces:not_a_task")
    with pytest.raises(ValueError, match="expected @"):
        get_simenv("molmospaces:open_drawer@")
    for name, cls in (("door", SimEnvDoor), ("door:hidden", SimEnvDoor),
                      ("franka_kitchen:microwave", SimEnvKitchen), ("usb", SimEnvUSB)):
        assert type(get_simenv(name)) is cls
    assert not any(name.startswith("molmospaces:") for name in list_task_ids())


def test_close_task_starts_open_and_evaluates_without_exposing_state(monkeypatch):
    import config

    monkeypatch.setattr(assets, "find_scene_xml", lambda name: f"{name}.xml")
    monkeypatch.setattr(config, "base_start_position_franka", [0, 0, 0])
    joint_state = SimpleNamespace(position=0.0)

    def reset_joint(body, joint, value):
        joint_state.position = value

    sim = SimpleNamespace(load_mjcf=lambda *args, **kwargs: 1, get_joint_index_by_name=lambda *args: 2,
                          reset_joint_state=reset_joint, get_joint_state=lambda *args: joint_state)
    profile = get_simenv("molmospaces:close_drawer", sim)
    profile.target = {"joint": "slide", "body": "drawer", "lo": 0.0, "hi": 0.4, "open_sign": 1.0}
    profile.load_assets(None)
    assert joint_state.position == pytest.approx(0.32)
    assert not profile.check_success()
    joint_state.position = 0.03
    assert profile.check_success()
    assert profile.get_state() == {}


def test_cli_selects_mujoco_only_when_compatible():
    pytest.importorskip("llm_providers.dispatch", exc_type=ImportError)
    from main import build_arg_parser, resolve_task_defaults

    parser = build_arg_parser()
    resolve = lambda *argv: resolve_task_defaults(parser.parse_args(argv))
    args = resolve("--task", "molmospaces:open_drawer")
    assert (args.sim, args.robot) == ("mujoco", "franka")
    assert resolve("--task", "door").sim == "pybullet"
    with pytest.raises(SystemExit, match="require --sim mujoco"):
        resolve("--task", "molmospaces:open_drawer", "--sim=pybullet")
    with pytest.raises(SystemExit, match="not implemented"):
        resolve("--task", "molmospaces:open_drawer@FloorPlan1+mobile")
