"""Resolve and launch the MuJoCo child process (MolmoSpaces tasks, ``--sim mujoco``).

Mirrors :mod:`providers.genesis_launcher`: MuJoCo lives in its own env (``vlm_mujoco``) so
its ``numpy``/``Pillow`` pins never collide with the main app's ``requirements.txt``. The
child talks to the parent over the same JSON-lines TCP transport (:mod:`providers.json_ipc`).

Configuration, highest precedence first:

``MUJOCO_PYTHON``
    Absolute path to the interpreter. Wins over everything; never silently replaced.
``MUJOCO_CONDA_ENV``
    Conda env name to auto-discover (default ``vlm_mujoco``). A project-local env at
    ``<repo>/venvs/vlm_mujoco`` (conda prefix or plain venv) is checked first.
``MUJOCO_HOST`` / ``MUJOCO_PORT``
    Endpoint the child serves on (default ``127.0.0.1:8771``, distinct from Genesis 8770).
"""

import os
import subprocess
import sys

from providers.genesis_launcher import _conda_env_dirs, find_conda_env_python, genesis_child_env

MUJOCO_PYTHON_ENV_VAR = "MUJOCO_PYTHON"
MUJOCO_CONDA_ENV_VAR = "MUJOCO_CONDA_ENV"
DEFAULT_MUJOCO_CONDA_ENV = "vlm_mujoco"

MUJOCO_HOST_ENV_VAR = "MUJOCO_HOST"
MUJOCO_PORT_ENV_VAR = "MUJOCO_PORT"
DEFAULT_MUJOCO_HOST = "127.0.0.1"
DEFAULT_MUJOCO_PORT = 8771

MOLMOSPACES_ASSETS_ENV_VAR = "MOLMOSPACES_ASSETS"

MUJOCO_CHILD_SCRIPT = os.path.join("sim_envs", "mujoco", "mujoco_env.py")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MujocoInterpreterNotFound(RuntimeError):
    """Raised when no usable MuJoCo interpreter can be located."""


def _local_env_python(repo_root, env_name):
    """``<repo>/venvs/<env>`` as a conda prefix (python.exe at root) or a venv (Scripts/bin)."""
    prefix = os.path.join(repo_root, "venvs", env_name)
    for candidate in (os.path.join(prefix, "python.exe"),
                      os.path.join(prefix, "Scripts", "python.exe"),
                      os.path.join(prefix, "bin", "python")):
        if os.path.exists(candidate):
            return candidate
    return None


def _current_interpreter_has_mujoco():
    try:
        import mujoco  # noqa: F401
    except Exception:
        return False
    return True


def resolve_mujoco_python(env=None, repo_root=None):
    """``MUJOCO_PYTHON`` -> ``<repo>/venvs/<env>`` -> conda env -> current interpreter (if it has mujoco)."""
    env = os.environ if env is None else env
    repo_root = repo_root or _REPO_ROOT

    configured = (env.get(MUJOCO_PYTHON_ENV_VAR) or "").strip().strip('"')
    if configured:
        if not os.path.exists(configured):
            raise MujocoInterpreterNotFound(
                f"{MUJOCO_PYTHON_ENV_VAR} is set to '{configured}' but that file does not exist. "
                f"Point it at the python.exe of your MuJoCo env, or unset it to auto-discover "
                f"'{DEFAULT_MUJOCO_CONDA_ENV}'."
            )
        return configured

    env_name = (env.get(MUJOCO_CONDA_ENV_VAR) or DEFAULT_MUJOCO_CONDA_ENV).strip()
    found = _local_env_python(repo_root, env_name) or find_conda_env_python(env_name)
    if found:
        return found

    if _current_interpreter_has_mujoco():
        return sys.executable

    searched = "\n  ".join([os.path.join(repo_root, "venvs", env_name)]
                           + [os.path.join(d, env_name) for d in _conda_env_dirs()])
    raise MujocoInterpreterNotFound(
        f"Could not find a Python interpreter with MuJoCo installed.\n"
        f"Looked for env '{env_name}' in:\n  {searched}\n\n"
        f"Fix it either way:\n"
        f"  1. Create the env:  python -m venv venvs\\{env_name}\n"
        f"                      venvs\\{env_name}\\Scripts\\python.exe -m pip install -r sim_envs\\mujoco\\requirements.mujoco.txt\n"
        f"  2. Or point at an existing one:  set {MUJOCO_PYTHON_ENV_VAR}=<...>\\python.exe"
    )


def mujoco_endpoint(env=None):
    env = os.environ if env is None else env
    host = (env.get(MUJOCO_HOST_ENV_VAR) or DEFAULT_MUJOCO_HOST).strip()
    raw_port = (env.get(MUJOCO_PORT_ENV_VAR) or "").strip()
    try:
        port = int(raw_port) if raw_port else DEFAULT_MUJOCO_PORT
    except ValueError:
        raise ValueError(f"{MUJOCO_PORT_ENV_VAR}={raw_port!r} is not an integer port number.")
    return host, port


def mujoco_child_env(env=None, repo_root=None):
    """Same scrubbing as Genesis (parent venv vars removed, repo on PYTHONPATH)."""
    return genesis_child_env(env, repo_root or _REPO_ROOT)


def mujoco_child_command(args, host, port, python_exe, repo_root=None):
    """Pure argv builder - the one place that decides how the child is invoked."""
    repo_root = repo_root or _REPO_ROOT
    script = os.path.join(repo_root, MUJOCO_CHILD_SCRIPT)
    cmd = [python_exe, script, "--host", str(host), "--port", str(port)]
    for flag, value in (("--task", getattr(args, "task", None)),
                        ("--robot", getattr(args, "robot", None)),
                        ("--mode", getattr(args, "mode", None))):
        if value:
            cmd += [flag, str(value)]
    return cmd


def launch_mujoco_child(args, logger=None, env=None, repo_root=None):
    """Returns ``(process, host, port, python_exe)``."""
    env = os.environ if env is None else env
    repo_root = repo_root or _REPO_ROOT
    python_exe = resolve_mujoco_python(env, repo_root)
    host, port = mujoco_endpoint(env)
    cmd = mujoco_child_command(args, host, port, python_exe, repo_root)
    if logger is not None:
        logger.info(f"[MuJoCo] interpreter : {python_exe}")
        logger.info(f"[MuJoCo] endpoint    : {host}:{port}")
        logger.info(f"[MuJoCo] assets      : {env.get(MOLMOSPACES_ASSETS_ENV_VAR) or '<default cache/molmospaces>'}")
        logger.info(f"[MuJoCo] command     : {' '.join(cmd)}")
    process = subprocess.Popen(cmd, cwd=repo_root, env=mujoco_child_env(env, repo_root))
    return process, host, port, python_exe
