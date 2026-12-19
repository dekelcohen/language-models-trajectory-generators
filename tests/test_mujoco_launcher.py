import os
from types import SimpleNamespace

import pytest

from providers import genesis_launcher, mujoco_launcher as launch


def test_explicit_interpreter_wins_and_missing_path_is_an_error(monkeypatch):
    exe = os.path.join("custom", "python.exe")
    monkeypatch.setattr(launch.os.path, "exists", lambda path: path == exe)
    env = {"MUJOCO_PYTHON": f'"{exe}"', "MUJOCO_CONDA_ENV": "not-the-default"}
    assert launch.resolve_mujoco_python(env, repo_root="repo") == exe
    with pytest.raises(launch.MujocoInterpreterNotFound, match="does not exist"):
        launch.resolve_mujoco_python({"MUJOCO_PYTHON": "missing"}, repo_root="repo")


def test_repo_venv_then_named_conda_discovery(monkeypatch):
    env_name = "custom_mujoco"
    local = os.path.join("repo", "venvs", env_name, "Scripts", "python.exe")
    conda = genesis_launcher._interpreter_in(os.path.join("conda", env_name))
    files = {local, conda}
    monkeypatch.setattr(launch.os.path, "exists", files.__contains__)
    monkeypatch.setattr(genesis_launcher, "_conda_env_dirs", lambda: ["conda"])
    env = {"MUJOCO_CONDA_ENV": env_name}
    assert launch.resolve_mujoco_python(env, repo_root="repo") == local
    files.remove(local)
    assert launch.resolve_mujoco_python(env, repo_root="repo") == conda


def test_child_command_and_endpoint():
    host, port = launch.mujoco_endpoint({})
    args = SimpleNamespace(task="molmospaces:open_drawer", robot="franka", mode="default")
    argv = launch.mujoco_child_command(args, host, port, "python.exe", repo_root="repo")
    assert argv == [
        "python.exe", os.path.join("repo", "sim_envs", "mujoco", "mujoco_env.py"),
        "--host", "127.0.0.1", "--port", "8771", "--task", args.task,
        "--robot", "franka", "--mode", "default",
    ]
