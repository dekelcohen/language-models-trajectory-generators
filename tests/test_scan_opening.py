import numpy as np
import pytest

from touch.scan_opening import measure_opening_face, select_local_opening, select_opening


def _view(y, hits):
    return dict(center=[.09, .5, .07], normal=[-1., 0., 0.], camera_pos=[0., y, .15],
                hits=[{"position": p} for p in hits])


def test_distinct_views_confirm_the_local_inlier_not_alternatives():
    v1 = _view(.4, [[.091, .496, .070], [.091, .519, .070], [.091, .542, .070]])
    v2 = _view(.45, [[.092, .498, .071], [.110, .520, .070], [.092, .610, .070]])
    result = select_opening([v1, v2], .012)
    assert result["outcome"] == "confirmed"
    assert result["votes"] == 2
    assert result["position"] == pytest.approx([.0915, .497, .0705])
    assert result["search_half"] == pytest.approx(.003)


def test_same_pose_or_several_dots_in_one_image_do_not_confirm():
    view = _view(.4, [[.091, .497, .070], [.092, .500, .070], [.091, .505, .071]])
    assert select_opening([view, view.copy()], .012)["votes"] == 1
    assert select_opening([view], .012)["outcome"] == "unconfirmed"


def test_equally_supported_different_openings_are_ambiguous():
    a = [.091, .497, .070]
    b = [.091, .530, .070]
    result = select_opening([_view(.4, [a, b]), _view(.45, [a, b])], .012)
    assert result["votes"] == 2
    assert result["ambiguous"]
    assert result["outcome"] == "unconfirmed"


def test_local_face_requires_vertical_depth_support():
    hit = [.10, .50, .07]
    eye = [-.15, .55, .18]
    face = np.array([[.10, y, z] for y in np.linspace(.47, .53, 14)
                     for z in np.linspace(.063, .077, 5)])
    result = measure_opening_face(face, hit, eye, .012)
    assert result["normal"] == pytest.approx([-1., 0., 0.])
    face[:, 2] = .07
    assert measure_opening_face(face, hit, eye, .012) is None


def test_wrong_overview_plane_can_only_be_replaced_by_two_agreeing_depth_views():
    v1 = _view(.4, [[.12, .496, .070]])
    v2 = _view(.45, [[.121, .498, .071]])
    local_face = dict(center=[.12, .50, .07], normal=[-1., 0., 0.])
    v1["hits"][0]["face"] = local_face
    v2["hits"][0]["face"] = dict(local_face, normal=[0., -1., 0.])
    assert select_opening([v1, v2], .012)["outcome"] == "no_opening"
    assert select_local_opening([v1, v2], .012)["outcome"] == "unconfirmed"
    v2["hits"][0]["face"] = local_face
    assert select_local_opening([v1, v2], .012)["outcome"] == "confirmed"


def test_multiple_plausible_slots_need_an_isolated_view():
    face = dict(center=[.09, .50, .07], normal=[-1., 0., 0.])
    target, other, distractor = [.09, .50, .07], [.09, .525, .07], [.09, .476, .07]
    overview = _view(.4, [target, other])
    close = _view(.45, [target, distractor])
    isolated = _view(.30, [target])
    for view in (overview, close, isolated):
        for hit in view["hits"]:
            hit["face"] = face
    assert select_local_opening([overview, close], .012)["outcome"] == "unconfirmed"
    assert select_local_opening([overview, close, isolated], .012)["outcome"] == "confirmed"


def test_two_close_views_resolve_a_broad_overview_hit_without_a_competing_pair():
    face = dict(center=[.09, .50, .07], normal=[-1., 0., 0.])
    overview = dict(_view(.4, [[.09, .490, .07], [.09, .460, .07]]), mode="overview")
    first = dict(_view(.45, [[.09, .500, .07], [.09, .483, .07]]), mode="close")
    second = dict(_view(.30, [[.09, .502, .07], [.09, .526, .07]]), mode="close")
    for view in (overview, first, second):
        for hit in view["hits"]:
            hit["face"] = face

    assert select_local_opening([overview, first], .012)["outcome"] == "unconfirmed"
    assert select_local_opening([first, second], .012)["outcome"] == "unconfirmed"
    result = select_local_opening([overview, first, second], .012)
    assert result["outcome"] == "confirmed"
    assert result["position"] == pytest.approx([.09, .501, .07])

    repeated = dict(second, camera_pos=first["camera_pos"])
    assert select_local_opening([overview, first, repeated], .012)["outcome"] == "unconfirmed"
    second["hits"][1]["position"][1] = .484
    assert select_local_opening([overview, first, second], .012)["outcome"] == "unconfirmed"
