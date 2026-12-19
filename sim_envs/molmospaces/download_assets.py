"""Download the THOR packages needed for local MuJoCo runs."""

import argparse
import re

from sim_envs.molmospaces import assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", default=[], metavar="FloorPlanN",
                        help="Download a scene and its referenced object packages; repeat for more scenes.")
    parser.add_argument("--objects", nargs="+", default=[], metavar="ARCHIVE",
                        help='Download THOR archives by name, e.g. --objects "Kitchen Objects".')
    args = parser.parse_args(argv)
    if not (args.scene or args.objects):
        parser.error("specify --scene and/or --objects")

    scenes = []
    for scene in args.scene:
        match = re.fullmatch(r"floorplan(\d+)", scene, re.IGNORECASE)
        if not match:
            parser.error(f"invalid scene {scene!r}; expected FloorPlanN")
        scenes.append(f"FloorPlan{match[1]}")

    print(f"Asset root: {assets.asset_root()}", flush=True)
    for scene in dict.fromkeys(scenes):
        print(f"{scene}: {assets.ensure_scene(scene)}", flush=True)
    if args.objects:
        paths = {row["path"].casefold(): row["path"] for row in assets.load_index("thor_objects")}
        members = []
        for name in args.objects:
            key = name.casefold()
            if not key.startswith("thor_"):
                key = "thor_" + key
            if not key.endswith(".tar.zst"):
                key += ".tar.zst"
            if key not in paths:
                parser.error(f"unknown THOR archive {name!r}; available: {', '.join(sorted(paths.values()))}")
            members.append(paths[key])
        fetched = assets.fetch("thor_objects", dict.fromkeys(members))
        print(f"Explicit object downloads: {fetched:.1f} MB transferred", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
