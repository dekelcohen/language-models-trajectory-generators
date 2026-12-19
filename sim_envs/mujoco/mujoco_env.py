"""MuJoCo child-process entry point (``--sim mujoco``; MolmoSpaces tasks).

MuJoCo lives in its own env (``venvs/vlm_mujoco`` or conda ``vlm_mujoco``), so it runs
as a child process. The parent starts it via
:func:`providers.mujoco_launcher.launch_mujoco_child` and talks to it over the
JSON-lines TCP transport in :mod:`providers.json_ipc`, exactly like Genesis.

Bootstrap only: every IPC command is handled by ``env.run_simulation_environment``.

Modes:

* server - pass ``--port``; accept the parent's connection, then run the shared app loop.
* standalone (no ``--port``) - ``env.run_sim_demo``: MuJoCo viewer by default,
  ``--direct`` for a headless smoke test::

      python sim_envs/mujoco/mujoco_env.py --task grasp --direct
"""

import argparse
import os
import sys
import traceback

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config  # noqa: E402

DEFAULT_HOST = "127.0.0.1"


def build_arg_parser():
    parser = argparse.ArgumentParser(description="MuJoCo simulation child process")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="Host the parent is listening for (server mode).")
    parser.add_argument("--port", type=int, default=None,
                        help="TCP port for the IPC endpoint. Omit for standalone mode.")
    parser.add_argument("--task", default="grasp", help="Sim-env profile to load.")
    parser.add_argument("--robot", default="franka", help="Robot model (franka only).")
    parser.add_argument("--mode", default="default", help="Env mode, forwarded to env.Environment.")
    parser.add_argument("--direct", action="store_true",
                        help="Standalone mode only: headless instead of the MuJoCo viewer.")
    from tracking.session import add_tracking_args

    add_tracking_args(parser, include_enable=False)
    return parser


def make_adapter(args):
    from sim_adapter.mujoco_adapter import MuJoCoAdapter

    sim = MuJoCoAdapter(dt=config.control_dt)
    sim.reserve_camera(config.image_width, config.image_height,
                       fov=config.fov, near=config.near_plane, far=config.far_plane)
    return sim


def run_server(args):
    from providers.json_ipc import JsonIpcServer

    server = JsonIpcServer(args.host, args.port)
    print(f"[MuJoCoEnv] listening on {args.host}:{args.port}", flush=True)
    try:
        endpoint = server.accept(timeout=120.0)
    finally:
        server.close()
    print(f"[MuJoCoEnv] parent connected: task={args.task} robot={args.robot}", flush=True)

    import env as envmod

    args.sim = "mujoco"
    sim = make_adapter(args)
    try:
        envmod.run_simulation_environment(args, endpoint, None, sim=sim)
    finally:
        endpoint.close()
        try:
            sim.disconnect()
        except Exception:
            traceback.print_exc()


def run_gui_demo(args):
    import env as envmod

    gui = not args.direct
    print(f"[MuJoCoEnv] {'GUI' if gui else 'headless'} demo: task={args.task}", flush=True)
    envmod.run_sim_demo(task_p=args.task, gui=gui, sim_name="mujoco")


def main(argv=None):
    from sim_envs.molmospaces.tasks import validate_mujoco_task

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_mujoco_task(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    if args.robot != "franka":
        parser.error("--sim mujoco requires --robot franka")
    args.sim = "mujoco"
    if args.port is None:
        run_gui_demo(args)
        return 0
    try:
        run_server(args)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
