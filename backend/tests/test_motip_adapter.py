import os
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from app.tracking import motip_adapter
from app.tracking.registry import create_tracker


class FakeModel(torch.nn.Module):
    num_id_vocabulary = 2

    def __init__(self):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(2.0))
        self.active = True
        self.history_lengths = []

    def forward(self, *, part, frames=None, seq_info=None):
        if part == "detr":
            # A red BGR input must reach the model in normalized RGB order.
            assert frames.tensors[0, 0, 0, 0] > frames.tensors[0, 2, 0, 0]
            return {
                "pred_logits": (self.logit if self.active else -self.logit).reshape(1, 1, 1),
                "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5]]]),
                "outputs": torch.zeros(1, 1, 256),
            }
        if part == "trajectory_modeling":
            self.history_lengths.append(seq_info["trajectory_masks"].shape[2])
            return seq_info
        assert part == "id_decoder"
        return torch.tensor([[[[[9., 0., 0.]]]]]), None, None


class FakeDetector:
    boxes = [(20, 10, 60, 30)]
    calls = 0

    def __init__(self, **_kwargs):
        pass

    def detect(self, frame):
        type(self).calls += 1
        return [SimpleNamespace(bbox=box) for box in self.boxes]


@pytest.fixture
def fake_detector(monkeypatch):
    monkeypatch.setattr(motip_adapter, "YoloSegDetector", FakeDetector)
    monkeypatch.setattr(FakeDetector, "boxes", [(20, 10, 60, 30)])
    monkeypatch.setattr(FakeDetector, "calls", 0)


def test_only_tracks_yolo_saw_a_person_on_are_shown(monkeypatch, fake_detector):
    monkeypatch.setattr(motip_adapter, "_load_model", lambda device, dtype: FakeModel())
    adapter = create_tracker("motip", config={"device": "cpu", "input_size": 32, "confirm_frames": 1})
    session = adapter.create_session("a", {})
    frame = np.full((40, 80, 3), [0, 0, 255], np.uint8)
    monkeypatch.setattr(FakeDetector, "boxes", [(0, 0, 10, 10)])  # no person on the MOTIP box
    assert session.update(frame, 0) == [] and session.update(frame, 1) == []
    monkeypatch.setattr(FakeDetector, "boxes", [(20, 10, 60, 30)])
    assert [t.track_id for t in session.update(frame, 2)] == [0]
    calls = FakeDetector.calls
    monkeypatch.setattr(FakeDetector, "boxes", [])  # once verified the track stays, and YOLO rests
    assert [t.track_id for t in session.update(frame, 3)] == [0]
    assert FakeDetector.calls == calls


def test_step_confirmation_isolation_reset_and_close(monkeypatch, fake_detector):
    model = FakeModel()
    loads = []

    def load(device, dtype):
        loads.append((device, dtype))
        return model

    monkeypatch.setattr(motip_adapter, "_load_model", load)
    adapter = create_tracker("motip", config={"device": "cpu", "input_size": 32, "confirm_frames": 2})
    assert loads == [("cpu", torch.float32)]
    a = adapter.create_session("a", {})
    b = adapter.create_session("b", {})
    frame = np.full((40, 80, 3), [0, 0, 255], np.uint8)
    model.active = False
    assert a.update(frame, 0) == []
    model.active = True
    assert a.update(frame, 1) == []
    track, = a.update(frame, 2)
    assert (track.track_id, track.bbox, track.polygon, track.is_new) == (0, (20, 10, 60, 30), None, True)
    assert track.score == pytest.approx(torch.sigmoid(model.logit).item())
    a.acknowledge_new_tracks([0])
    assert model.history_lengths == [2]
    assert b.update(frame, 3) == []
    assert model.history_lengths == [2]
    assert b.update(frame, 4)[0].is_new
    assert model.history_lengths == [2, 1]
    b.reset()
    assert not a.update(frame, 5)[0].is_new
    assert b.update(frame, 6) == []
    restarted, = b.update(frame, 7)
    assert (restarted.track_id, restarted.is_new) == (0, True)
    model.active = False
    assert a.update(frame, 8) == []
    a.close()
    a.close()
    with pytest.raises(RuntimeError, match="closed"):
        a.update(frame, 9)
    assert loads == [("cpu", torch.float32)]


@pytest.mark.skipif(os.getenv("MOTIP_SMOKE") != "1", reason="requires the DanceTrack checkpoint")
def test_real_checkpoint_tracks_people():
    image_path = Path(find_spec("ultralytics").origin).parent / "assets/bus.jpg"
    frame = cv2.imread(str(image_path))
    adapter = create_tracker("motip")
    session = adapter.create_session("smoke", {"confirm_frames": 1})
    ids = []
    for index in range(2):
        tracks = session.update(frame, index)
        boxes = [(t.track_id, t.bbox, round(t.score, 3)) for t in tracks]
        print(f"MOTIP frame={index + 1} device={adapter.device} dtype={adapter.dtype} tracks={boxes}")
        assert tracks and all(t.polygon is None and t.bbox[2] > t.bbox[0] and t.bbox[3] > t.bbox[1] for t in tracks)
        ids.append({t.track_id for t in tracks})
    assert ids[0] & ids[1]
    session.close()
