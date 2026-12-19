"""MolmoSpaces MuJoCo assets: local cache layout + selective download from HF.

HF dataset ``allenai/molmospaces`` stores ~2 GB tar *shards* of ``.tar.zst`` archives,
indexed by a parquet table (``<source with / -> __>/pkgs-*.parquet``: path, shard_id,
offset, size). We fetch **only the archives we need** with HTTP Range requests on the
shard (no 1.5 GB download), decompress and extract them under the cache root. No
symlinks (Windows-safe), unlike the upstream ``download.py``.

Cache root: ``$MOLMOSPACES_ASSETS`` (see :func:`asset_root` for defaults); extracted
files live under ``<root>/<kind>/<name>/`` so scene-relative object paths work.

Needs (download only): pyarrow, zstandard, huggingface_hub (+ truststore behind an
SSL-intercepting proxy). Lookups (``find_*``) need nothing.
"""

import glob
import io
import os
import tarfile

REPO_ID = "allenai/molmospaces"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Pinned dataset versions (MuJoCo flavour).
SOURCES = {
    "thor_objects": "mujoco/objects/thor/20251117",
    "ithor_scenes": "mujoco/scenes/ithor/20251217",
}


def asset_root():
    """``$MOLMOSPACES_ASSETS``, else ``<repo>/cache/molmospaces``; on Windows a short
    ``<repo drive>:\\molmo_assets`` instead, because THOR mesh paths are ~190 chars and
    MuJoCo's file reads fail past MAX_PATH unless LongPathsEnabled is set."""
    if os.environ.get("MOLMOSPACES_ASSETS"):
        return os.environ["MOLMOSPACES_ASSETS"]
    if os.name == "nt":
        return os.path.splitdrive(_REPO_ROOT)[0] + "\\molmo_assets"
    return os.path.join(_REPO_ROOT, "cache", "molmospaces")


def source_dir(source):
    """Upstream layout without the version level (scenes reference objects by relative
    path ``../../objects/thor/...``): ``<root>/<kind>/<name>``."""
    _sim, kind, name, _version = SOURCES[source].split("/")
    return os.path.join(asset_root(), kind, name)


def _log(msg):
    print(f"[molmospaces.assets] {msg}", flush=True)


def _long_path(path):
    """Windows: THOR asset paths exceed MAX_PATH (260); use the extended-length prefix."""
    path = os.path.abspath(path)
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        return "\\\\?\\" + path
    return path


def _ssl_trust_system_store():
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:
        pass


def safe_rel(name):
    """Archive member path -> local relative path (':' is illegal on Windows)."""
    return name.replace(":", "_") if os.name == "nt" else name


def _extract_windows_safe(tar, out_dir):
    renamed = 0
    for info in tar:
        rel = safe_rel(info.name)
        if rel != info.name:
            renamed += 1
        if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            continue
        dest = os.path.join(out_dir, *rel.split("/"))
        if info.isdir():
            os.makedirs(dest, exist_ok=True)
        elif info.isfile():
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            src = tar.extractfile(info)
            with open(dest, "wb") as fh:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
    return renamed


def load_index(source):
    """Parquet index rows ``{path, shard_id, offset, size}`` of a source (cached locally)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    _ssl_trust_system_store()
    cfg = SOURCES[source].replace("/", "__")
    p = hf_hub_download(REPO_ID, f"{cfg}/pkgs-00000-of-00001.parquet", repo_type="dataset",
                        local_dir=os.path.join(asset_root(), "_meta"))
    return pq.read_table(p).to_pylist()


def _marker(source, member):
    return os.path.join(source_dir(source), ".extracted", member.replace("/", "_") + ".ok")


def fetch(source, members):
    """Download + extract the named ``.tar.zst`` archives (idempotent). Returns MB fetched."""
    import zstandard
    from huggingface_hub import get_session, hf_hub_url

    _ssl_trust_system_store()
    rows = {r["path"]: r for r in load_index(source)}
    out_dir = source_dir(source)
    os.makedirs(os.path.join(out_dir, ".extracted"), exist_ok=True)
    total = 0
    for member in members:
        if member not in rows:
            raise KeyError(f"'{member}' not in {source}; e.g. {sorted(rows)[:5]}")
        if os.path.exists(_marker(source, member)):
            continue
        row = rows[member]
        url = hf_hub_url(REPO_ID, f"{SOURCES[source]}/shards/{row['shard_id']:05d}.tar", repo_type="dataset")
        start, end = int(row["offset"]), int(row["offset"]) + int(row["size"]) - 1
        _log(f"fetching {member} ({row['size'] / 1e6:.1f} MB) from shard {row['shard_id']}")
        headers = {"Range": f"bytes={start}-{end}"}
        token = os.environ.get("HF_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        resp = get_session().get(url, headers=headers, follow_redirects=True, timeout=600)
        resp.raise_for_status()
        data = resp.content
        if len(data) != int(row["size"]):
            raise IOError(f"{member}: got {len(data)} bytes, expected {row['size']} (Range unsupported?)")
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                renamed = _extract_windows_safe(tar, _long_path(out_dir))
        if renamed:
            _log(f"{member}: {renamed} member paths had ':' (mapped to '_', Windows)")
        open(_marker(source, member), "w").close()
        total += len(data)
    return total / 1e6


def scene_member(scene):
    return f"ithor_{scene}_physics.tar.zst"


def scene_object_archives(scene_xml):
    """THOR object archives a scene XML references (``../../objects/thor/<Archive>/...``)."""
    import re

    with open(scene_xml, "r", encoding="utf-8") as fh:
        txt = fh.read()
    names = set(re.findall(r'objects/thor/([^/"]+)/', txt))
    return sorted(f"thor_{n}.tar.zst" for n in names)


def ensure_scene(scene):
    """Download a scene + every THOR object archive it references; returns its XML path."""
    fetch("ithor_scenes", [scene_member(scene)])
    xml = find_scene_xml(scene)
    if xml is None:
        raise FileNotFoundError(f"scene '{scene}' not found under {source_dir('ithor_scenes')}")
    deps = scene_object_archives(xml)
    _log(f"{scene}: object archives {deps}")
    fetch("thor_objects", deps)
    return xml


def find_scene_xml(scene):
    """Main MJCF of an iTHOR scene (e.g. ``FloorPlan1``), case-insensitive; None if absent."""
    root = source_dir("ithor_scenes")
    hits = [p for p in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True)
            if os.path.splitext(os.path.basename(p))[0].lower() in (scene.lower(), f"{scene.lower()}_physics")]
    return sorted(hits, key=len)[0] if hits else None


def find_object_xml(asset_id):
    """MJCF for a THOR asset; prefer detailed collision meshes over visual-only handles."""
    root = source_dir("thor_objects")
    want = safe_rel(asset_id).casefold()
    exact = detailed = None
    for p in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True):
        name = os.path.splitext(os.path.basename(p))[0].casefold()
        if name == want:
            exact = p
        elif name == want + "_mesh":
            detailed = p
    return detailed or exact
