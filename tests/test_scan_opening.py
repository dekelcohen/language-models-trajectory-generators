import pytest

from touch.scan_opening import select_opening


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
