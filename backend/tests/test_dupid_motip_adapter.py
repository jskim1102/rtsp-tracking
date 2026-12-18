"""MOTIP adapter YOLO person confirmation: one-to-one matching and expiry of unconfirmed people."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import third_party.motip.models.runtime_tracker as runtime_tracker
from app.tracking import motip_adapter
from app.tracking.registry import create_tracker

PERSON = (20, 10, 60, 50)
DUPLICATE = (22, 10, 62, 50)  # the same person boxed twice, IoU ~0.9 with PERSON
OTHER = (100, 10, 140, 50)


class FakeRuntime:
    """Stands in for MOTIP's RuntimeTracker: emits the scripted (id, xyxy box) rows."""

    rows: list[tuple[int, tuple[int, int, int, int]]] = []

    def __init__(self, model, **_kwargs):
        pass

    def update(self, _frames):
        pass

    def get_track_results(self):
        rows = type(self).rows
        return {
            "id": torch.tensor([track_id for track_id, _ in rows], dtype=torch.int64),
            "bbox": torch.tensor(
                [[x1, y1, x2 - x1, y2 - y1] for _, (x1, y1, x2, y2) in rows], dtype=torch.float32
            ).reshape(-1, 4),
            "score": torch.full((len(rows),), 0.9),
        }


class FakeDetector:
    boxes: list[tuple[int, int, int, int]] = []
    calls = 0

    def __init__(self, **_kwargs):
        pass

    def detect(self, _frame):
        type(self).calls += 1
        return [SimpleNamespace(bbox=box) for box in self.boxes]


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(motip_adapter, "_load_model", lambda device, dtype: object())
    monkeypatch.setattr(motip_adapter, "YoloSegDetector", FakeDetector)
    monkeypatch.setattr(runtime_tracker, "RuntimeTracker", FakeRuntime)
    monkeypatch.setattr(FakeRuntime, "rows", [])
    monkeypatch.setattr(FakeDetector, "boxes", [])
    monkeypatch.setattr(FakeDetector, "calls", 0)
    adapter = create_tracker("motip", config={"device": "cpu", "input_size": 32, "confirm_frames": 1})
    return adapter.create_session("cam", {})


FRAME = np.zeros((60, 160, 3), np.uint8)


def step(session, rows, people):
    FakeRuntime.rows = rows
    FakeDetector.boxes = people
    return sorted(track.track_id for track in session.update(FRAME, 0))


def test_dupid_yolo_box_does_not_confirm_a_duplicate_of_a_confirmed_track(session):
    # Item 11: the one YOLO person already belongs to track 0, so MOTIP's second box on it stays hidden.
    assert step(session, [(0, PERSON)], [PERSON]) == [0]
    for _ in range(5):
        assert step(session, [(0, PERSON), (1, DUPLICATE)], [PERSON]) == [0]


def test_dupid_duplicate_stays_hidden_when_yolo_box_jitters_toward_it(session):
    # Item 11 on real video: the YOLO box moves a few px, so some frames it overlaps the duplicate best.
    assert step(session, [(0, PERSON)], [PERSON]) == [0]
    for frame in range(100):
        yolo = PERSON if frame % 2 else DUPLICATE
        assert step(session, [(0, PERSON), (1, DUPLICATE)], [yolo]) == [0], frame


def test_dupid_duplicate_stays_hidden_under_random_box_jitter(session):
    rng = random.Random(1)
    person = (100, 50, 200, 300)
    duplicate = (105, 50, 205, 300)  # IoU 0.90 with person

    def jitter(box, r=4):
        dx, dy = rng.randint(-r, r), rng.randint(-r, r)
        return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)

    assert step(session, [(0, person)], [person]) == [0]
    for frame in range(300):
        assert step(session, [(0, jitter(person)), (1, jitter(duplicate))], [jitter(person)]) == [0], frame


def test_dupid_yolo_box_confirms_only_the_best_overlapping_new_track(session):
    # Item 11: two unverified boxes on one person; only the higher-IoU one is confirmed.
    assert step(session, [(0, DUPLICATE), (1, PERSON)], [PERSON]) == [1]


def test_dupid_two_people_each_confirm_their_own_track(session):
    assert step(session, [(0, PERSON), (1, OTHER)], [PERSON, OTHER]) == [0, 1]


def test_dupid_confirmed_track_without_a_person_for_30_updates_is_dropped(session):
    # Item 12: YOLO saw a person once, then the box turned out to be an object YOLO never sees again.
    assert step(session, [(0, PERSON)], [PERSON]) == [0]
    for missed in range(1, 30):
        assert step(session, [(0, PERSON)], []) == [0], missed
    assert step(session, [(0, PERSON)], []) == []
    # A person YOLO sees again is shown again.
    assert step(session, [(0, PERSON)], [PERSON]) == [0]


def test_dupid_person_yolo_keeps_seeing_stays_and_yolo_mostly_rests(session):
    for _ in range(100):
        assert step(session, [(0, PERSON)], [PERSON]) == [0]
    assert FakeDetector.calls <= 10


def test_dupid_person_yolo_misses_at_a_recheck_is_kept(session):
    assert step(session, [(0, PERSON)], [PERSON]) == [0]
    for _ in range(20):  # YOLO misses the person for a while, then sees it again in time
        assert step(session, [(0, PERSON)], []) == [0]
    for _ in range(40):
        assert step(session, [(0, PERSON)], [PERSON]) == [0]


def test_dupid_two_adjacent_people_each_keep_their_own_yolo_box(session):
    # Item 11: confirmed track 0 overlaps person 1 best, but track 1 overlaps person 1 more (IoU 1.0),
    # so track 1 takes person 1 and track 0 its own person 0; neither is dropped as a duplicate.
    a, b = (25, 0, 125, 200), (40, 0, 140, 200)  # IoU(a, b) 0.74: two people standing close
    p0, p1 = (0, 0, 100, 200), (40, 0, 140, 200)
    for _ in range(3):
        step(session, [(0, a)], [p0])
    FakeDetector.calls = 0
    for frame in range(100):
        assert step(session, [(0, a), (1, b)], [p0, p1]) == [0, 1], frame
    assert FakeDetector.calls <= 10


def test_dupid_two_confirmed_tracks_on_one_person_collapse_to_one_id(session):
    # Both tracks got a YOLO person once; then YOLO sees one person and jitters between the two boxes.
    t0, t1 = (0, 0, 12, 10), (1, 0, 13, 10)  # IoU 0.85: one person boxed twice
    for _ in range(5):
        step(session, [(0, t0)], [t0])
    step(session, [(0, t0), (1, t1)], [(5, 0, 17, 10)])  # one YOLO jump confirms the duplicate
    both = 0
    for frame in range(300):
        last = step(session, [(0, t0), (1, t1)], [t0 if frame % 2 else t1])
        both += last == [0, 1]
    # The duplicate is found at the next YOLO pass, which comes within _PERSON_RECHECK updates.
    assert both < motip_adapter._PERSON_RECHECK
    assert len(last) == 1


def test_dupid_two_close_people_keep_both_tracks_when_greedy_iou_would_drop_one(session):
    # Track 0 fits person 1 best (IoU .96), but only track 0 -> person 0 and track 1 -> person 1
    # pairs both: the largest-sum one-to-one match keeps both people shown.
    pa, pb = (0, 0, 100, 200), (30, 0, 130, 200)
    ta, tb = (28, 0, 128, 200), (40, 0, 140, 200)
    for _ in range(3):
        step(session, [(0, pa), (1, pb)], [pa, pb])
    for frame in range(100):
        assert step(session, [(0, ta), (1, tb)], [pa, pb]) == [0, 1], frame
