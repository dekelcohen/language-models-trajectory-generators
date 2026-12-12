from helpers.rollout_report import _attempt_folders


def test_watchdog_cutoff_preserves_unfinished_held_pointing_evidence(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pointing = raw / "head_locate_tip_11_1_points.png"
    pointing.write_bytes(b"pointing overlay")
    snapshot = raw / "active_vision_0001_wrist.png"
    snapshot.write_bytes(b"inspection snapshot")
    frame = raw / "frame.png"
    frame.write_bytes(b"captured frame")
    dst = tmp_path / "package"
    run = {"subtasks": [{"attempts": []}], "end": None}

    folders = _attempt_folders(run, raw, dst, lambda camera, index: frame, 12)

    assert folders == [("s1_a1", "UNFINISHED", 2)]
    assert (dst / "s1_a1" / pointing.name).read_bytes() == pointing.read_bytes()
    assert (dst / "s1_a1" / snapshot.name).read_bytes() == snapshot.read_bytes()
    assert (dst / "s1_a1" / "wrist_end_12.png").read_bytes() == frame.read_bytes()
