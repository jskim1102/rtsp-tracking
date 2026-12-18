import os
from importlib.util import find_spec
from pathlib import Path

import cv2
import pytest

from app.tracking import samurai_adapter
from app.tracking.confirm import RawTrack
from app.tracking.detector import Detection
from app.tracking.registry import create_tracker


class Backend:
    device = "cpu"

    def __init__(self):
        self.removed = []
        self.added = []
        self.reanchored = []
        self.tracks = []

    def create_session(self, camera_id):
        return {"next": 0}

    def add_object(self, handle, bbox):
        track_id = handle["next"]
        handle["next"] += 1
        self.added.append((track_id, bbox))
        return track_id

    def reanchor_object(self, handle, track_id, bbox):
        self.reanchored.append((track_id, bbox))

    def propagate(self, handle, frame):
        return self.tracks

    def remove_object(self, handle, track_id):
        self.removed.append(track_id)

    def close(self, handle):
        handle.clear()


class Detector:
    def detect(self, frame):
        return self.detections


def test_track_without_a_person_is_dropped_after_the_miss_budget():
    backend, detector = Backend(), Detector()
    session = create_tracker("samurai", backend=backend, detector=detector).create_session(
        "camera", {"confirm_frames": 1, "person_miss_frames": 2}
    )
    bbox, polygon = (0, 0, 10, 10), [(0, 0), (9, 0), (9, 9), (0, 9)]
    backend.tracks = [RawTrack(0, bbox, polygon, 0.9)]
    detector.detections = [Detection(bbox, 0.9, polygon)]
    assert [t.track_id for t in session.update(None, 0)] == [0]
    detector.detections = []  # the person left; SAM2 still reports a mask
    assert [t.track_id for t in session.update(None, 1)] == [0]
    assert session.update(None, 2) == [] and backend.removed == [0]
    detector.detections = [Detection(bbox, 0.9, polygon)]  # one sighting resets the count
    backend.tracks, backend.removed = [RawTrack(1, bbox, polygon, 0.9)], []
    session.update(None, 3)
    detector.detections = []
    session.update(None, 4)
    detector.detections = [Detection(bbox, 0.9, polygon)]
    session.update(None, 5)
    detector.detections = []
    assert [t.track_id for t in session.update(None, 6)] == [1] and backend.removed == []


def test_mask_association_newborn_and_ttl():
    backend, detector = Backend(), Detector()
    session = create_tracker("samurai", backend=backend, detector=detector).create_session(
        "camera", {"confirm_frames": 1, "track_state_ttl_frames": 1}
    )
    bbox = (0, 0, 20, 10)
    def polygon(start, end):
        return [(start, 0), (end, 0), (end, 9), (start, 9)]
    detector.detections = [Detection(bbox, 0.69, polygon(0, 9)), Detection(bbox, 0.7, polygon(0, 9))]
    assert session.update(None, 0) == []
    assert backend.added == [(0, bbox)]
    backend.tracks = [RawTrack(0, bbox, polygon(0, 9), 0.9)]
    # Same declared bbox, mask intersections of exactly 0.1 and 0.5.
    detector.detections = [Detection(bbox, 1., polygon(0, 0))]
    track, = session.update(None, 1)
    # IoU 0.1 on the box the track was born on is a drifted mask: re-anchor it, no new ID.
    assert track.is_new and session.unmatched_tracks == set() and len(backend.added) == 1
    assert backend.reanchored == [(0, bbox)]
    session.acknowledge_new_tracks([0])
    detector.detections = [Detection(bbox, 1., polygon(0, 4)), Detection(bbox, 0.71, polygon(12, 18))]
    assert not session.update(None, 2)[0].is_new
    assert not session.unmatched_tracks and backend.added[-1] == (1, bbox)
    backend.tracks, detector.detections = [], []
    assert session.update(None, 3) == [] and not backend.removed
    assert session.update(None, 4) == [] and backend.removed == [0, 1]
    session.reset()
    assert session.handle["next"] == 0
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.update(None, 5)


@pytest.mark.parametrize("mode", ["0", "1"])
def test_mode_reaches_backend_at_adapter_creation(monkeypatch, mode):
    modes = []
    def build(config, *, motion):
        modes.append(motion)
        return Backend()
    monkeypatch.setenv("SAMURAI_MOTION", mode)
    monkeypatch.setattr(samurai_adapter, "Sam2Backend", build)
    create_tracker("samurai", detector=Detector())
    assert modes == [mode == "1"]


@pytest.mark.skipif(os.getenv("SAMURAI_SMOKE") != "1", reason="requires SAM2 and YOLO model weights")
@pytest.mark.parametrize("mode", ["1", "0"])
def test_real_people_polygons(monkeypatch, mode):
    monkeypatch.setenv("SAMURAI_MOTION", mode)
    assets = Path(find_spec("ultralytics").origin).parent / "assets"
    adapter = create_tracker("samurai")
    session = adapter.create_session("smoke", {})
    for scene, name in enumerate(("bus.jpg", "zidane.jpg")):
        photo = cv2.imread(str(assets / name))
        scale = 640 / max(photo.shape[:2])
        image = cv2.resize(photo, None, fx=scale, fy=scale)
        h, w = image.shape[:2]
        frame = cv2.copyMakeBorder(image, 0, 640-h, 0, 640-w, cv2.BORDER_CONSTANT)
        ids = []
        for i in range(19):
            tracks = session.update(frame, scene * 19 + i)
            if i >= 4:
                assert tracks and all(t.polygon and len(t.polygon) >= 3 for t in tracks)
                ids.append({t.track_id for t in tracks})
        assert set.intersection(*ids)
        result = [(t.track_id, t.bbox, len(t.polygon)) for t in tracks]
        print(f"SAMURAI motion={mode} image={name} frames=19 device={adapter.device} id_bbox_polygon_points={result}")
    session.close()
