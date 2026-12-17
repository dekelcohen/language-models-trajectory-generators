import pytest

from helpers.rollout_report import _attempt_folders, overall_result, parse_log


@pytest.mark.parametrize(("line", "outcome"), [
    ("Record was: {'message': 'call plan_completed() or plan_failed()'}", "INCOMPLETE"),
    ("Planner: overall command completed.", "SUCCESS"),
    ("Planner: overall command marked unreachable.", "FAIL"),
    ("[planner] plan_failed()", "FAIL"),
])
def test_only_actual_planner_terminal_events_determine_rollout_result(tmp_path, line, outcome):
    log = tmp_path / "vlm_traj.log"
    log.write_text(f"17/12 02:32 | INFO     | {line}\n", encoding="utf-8")
    assert overall_result(parse_log(log)) == outcome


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
