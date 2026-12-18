"""ByteTrack/BoT-SORT adapter: duplicate IDs on one person and detection-to-polygon join.

Real Ultralytics trackers on synthetic boxes; no YOLO weights are loaded.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.tracking.detector import Detection
from app.tracking.ultralytics_adapter import UltralyticsTrackerAdapter

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def _det(bbox: tuple[int, int, int, int], score: float) -> Detection:
    x1, y1, x2, y2 = bbox
    # Distinct polygon per detection so a wrong join is visible.
    return Detection(bbox=bbox, score=score, polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


class ScriptedDetector:
    device = "cpu"

    def __init__(self, frames: list[list[Detection]]) -> None:
        self._frames = list(frames)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return list(self._frames.pop(0))


def _session(kind: str, frames: list[list[Detection]], tracker_factory=None, confirm_frames=1):
    adapter = UltralyticsTrackerAdapter(
        kind,
        detector=ScriptedDetector(frames),
        tracker_factory=tracker_factory,
        confirm_frames=confirm_frames,
    )
    return adapter.create_session("cam-a", {})


def _run(session, frame_count: int) -> list[list[tuple[int, bool]]]:
    """(track_id, is_new) per frame, acknowledging new tracks like the stream manager."""
    seen = []
    for t in range(frame_count):
        tracks = session.update(FRAME, float(t))
        seen.append([(track.track_id, track.is_new) for track in tracks])
        session.acknowledge_new_tracks([track.track_id for track in tracks if track.is_new])
    return seen


def _polygon_owner(track, detections: list[Detection]) -> Detection:
    """Detection whose box is nearest the track box (the person the track follows)."""
    tx1, ty1, tx2, ty2 = track.bbox
    return min(
        detections,
        key=lambda d: sum(abs(a - b) for a, b in zip(d.bbox, (tx1, ty1, tx2, ty2))),
    )


KINDS = ["yolo-bytetrack", "yolo-botsort"]

# Item 9 ---------------------------------------------------------------------

FULL_BODY = (100, 100, 200, 400)
UPPER_BODY = (105, 100, 195, 250)  # inside FULL_BODY: IoA = 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_second_box_on_same_person_does_not_add_a_second_id(kind):
    full = _det(FULL_BODY, 0.9)
    upper = _det(UPPER_BODY, 0.9)
    # Person seen alone first, then YOLO adds an upper-body box on the same person.
    session = _session(kind, [[full], [full, upper], [full, upper], [full, upper]])

    first = session.update(FRAME, 1.0)
    assert len(first) == 1
    original_id = first[0].track_id

    later = [session.update(FRAME, float(t)) for t in (2.0, 3.0, 4.0)]

    for tracks in later:
        assert [t.track_id for t in tracks] == [original_id]


@pytest.mark.parametrize("kind", KINDS)
def test_hidden_duplicate_does_not_take_the_person_when_the_full_box_drops_out(kind):
    full = _det(FULL_BODY, 0.9)
    upper = _det(UPPER_BODY, 0.9)
    # Duplicate upper-body box for 3 frames, then legs hidden so YOLO only gives the upper box.
    frames = [[full]] * 4 + [[full, upper]] * 3 + [[upper]] * 4 + [[full, upper]] * 2
    session = _session(kind, frames, confirm_frames=3)

    seen = _run(session, len(frames))

    # Confirmed on frame 3, then the same ID on every later frame and announced once.
    assert seen[:2] == [[], []]
    assert seen[2] == [(1, True)]
    assert all(tracks == [(1, False)] for tracks in seen[3:])


A_STILL = (100, 100, 220, 400)


def _b_walking(x: int) -> tuple[int, int, int, int]:
    return (x, 120, x + 80, 390)


@pytest.mark.parametrize("kind", KINDS)
def test_confirmed_person_passing_behind_another_keeps_their_id(kind):
    # B walks into A's box (IoA 1.0 at x=130) and back out. B was confirmed
    # before, so hiding B must not cost B's ID when B reappears.
    xs = list(range(300, 129, -10)) + [130] * 3 + list(range(140, 301, 10))
    frames = [[_det(A_STILL, 0.9), _det(_b_walking(x), 0.85)] for x in xs]
    session = _session(kind, frames, confirm_frames=3)

    seen = _run(session, len(frames))

    assert {track_id for tracks in seen for track_id, _ in tracks} == {1, 2}
    assert sorted(seen[-1]) == [(1, False), (2, False)]


FRONT = (100, 100, 200, 400)
BEHIND = (150, 60, 260, 380)  # overlaps FRONT, IoA = 14000 / 30000 = 0.47


@pytest.mark.parametrize("kind", KINDS)
def test_two_people_front_and_behind_keep_both_ids(kind):
    front = _det(FRONT, 0.9)
    behind = _det(BEHIND, 0.85)
    session = _session(kind, [[front, behind]] * 4)

    ids_per_frame = [
        sorted(t.track_id for t in session.update(FRAME, float(t)))
        for t in (1.0, 2.0, 3.0, 4.0)
    ]

    assert all(len(ids) == 2 for ids in ids_per_frame)
    assert all(ids == ids_per_frame[0] for ids in ids_per_frame)


# Item 10 --------------------------------------------------------------------

PERSON_A = (40, 40, 120, 300)
PERSON_B = (400, 60, 480, 320)


@pytest.mark.parametrize("kind", KINDS)
def test_polygon_follows_tracker_association_when_a_low_score_detection_comes_first(kind):
    # The tracker drops the 0.2 detection from its high-score list, so its
    # returned index 0 means person B, not detections[0].
    a_low = _det(PERSON_A, 0.2)
    b_high = _det(PERSON_B, 0.9)
    detections = [a_low, b_high]
    session = _session(kind, [detections])

    tracks = session.update(FRAME, 1.0)

    assert len(tracks) == 1
    assert _polygon_owner(tracks[0], detections) is b_high
    assert tracks[0].polygon == b_high.polygon


def _bytetrack_without_score_fusion():
    from ultralytics.trackers import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    cfg = YAML.load(check_yaml("bytetrack.yaml"))
    cfg["fuse_score"] = False  # lets the low-score second association run
    return BYTETracker(args=IterableSimpleNamespace(**cfg), frame_rate=30)


def test_polygon_follows_second_stage_association_into_the_low_score_list():
    a = _det(PERSON_A, 0.9)
    b = _det(PERSON_B, 0.9)
    b_low = _det(PERSON_B, 0.2)
    # Frame 2 is sorted by score like YOLO output; B's track re-associates
    # through the low-score list where B has index 0.
    session = _session(
        "yolo-bytetrack",
        [[a, b], [a, b_low]],
        tracker_factory=_bytetrack_without_score_fusion,
    )
    session.update(FRAME, 1.0)

    detections = [a, b_low]
    tracks = session.update(FRAME, 2.0)

    assert len(tracks) == 2
    for track in tracks:
        assert track.polygon == _polygon_owner(track, detections).polygon


@pytest.mark.parametrize("kind", KINDS)
def test_confirmed_person_standing_inside_another_box_past_the_ttl_keeps_their_id(kind):
    # B stands inside A's box longer than the 300-frame TTL; B's hidden ID must stay alive.
    xs = list(range(300, 129, -10)) + [130] * 330 + list(range(140, 301, 10))
    frames = [[_det(A_STILL, 0.9), _det(_b_walking(x), 0.85)] for x in xs]
    session = _session(kind, frames, confirm_frames=3)

    seen = _run(session, len(frames))

    assert [track_id for tracks in seen for track_id, is_new in tracks if is_new] == [1, 2]
    assert sorted(seen[-1]) == [(1, False), (2, False)]
