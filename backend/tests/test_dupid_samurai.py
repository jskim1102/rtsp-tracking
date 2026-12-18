"""One person, one SAMURAI ID: claims, misses, same-frame births, re-anchoring, duplicates, split masks."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

from app.tracking import detector as detector_module
from app.tracking.detector import Detection, YoloSegDetector
from app.tracking.registry import create_tracker
from app.tracking.sam2_backend import Sam2Backend


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def box(polygon):
    xs, ys = [x for x, _ in polygon], [y for _, y in polygon]
    return (min(xs), min(ys), max(xs) + 1, max(ys) + 1)


PERSON = rect(0, 0, 19, 39)
BACKGROUND = rect(200, 0, 219, 39)


def shifted(polygon, dx):
    return [(x + dx, y) for x, y in polygon]


class Backend:
    """SAM2 stand-in: each object shows the polygon the test placed, None = SAM2 says not visible."""

    device = "cpu"

    def __init__(self):
        self.added, self.reanchored, self.removed = [], [], []
        self.shapes = {}

    def create_session(self, camera_id):
        return {"next": 0, "objects": []}

    def place(self, track_id, polygon, mask=None):
        self.shapes[track_id] = (polygon, mask)

    def add_object(self, handle, bbox):
        track_id = handle["next"]
        handle["next"] += 1
        handle["objects"].append(track_id)
        self.added.append((track_id, bbox))
        self.place(track_id, rect(bbox[0], bbox[1], bbox[2] - 1, bbox[3] - 1))
        return track_id

    def reanchor_object(self, handle, track_id, bbox):
        self.reanchored.append((track_id, bbox))
        self.place(track_id, rect(bbox[0], bbox[1], bbox[2] - 1, bbox[3] - 1))

    def propagate(self, handle, frame):
        tracks = []
        for track_id in handle["objects"]:
            polygon, mask = self.shapes[track_id]
            if polygon is not None:
                tracks.append(SimpleNamespace(track_id=track_id, bbox=box(polygon), polygon=polygon,
                                              score=0.9, mask=mask))
        return tracks

    def remove_object(self, handle, track_id):
        if track_id in handle["objects"]:
            handle["objects"].remove(track_id)
        self.removed.append(track_id)

    def close(self, handle):
        handle.clear()


class Detector:
    detections = ()

    def detect(self, frame):
        return list(self.detections)


def start(**config):
    backend, detector = Backend(), Detector()
    session = create_tracker("samurai", backend=backend, detector=detector).create_session(
        "camera", {"confirm_frames": 1, **config}
    )
    return backend, detector, session


def person(polygon=PERSON, score=0.9):
    return Detection(box(polygon), score, polygon)


def ids(tracks):
    return sorted(t.track_id for t in tracks)


def test_drift_off_the_person_is_reanchored_instead_of_a_new_id():
    backend, detector, session = start()
    detector.detections = [person()]
    for dx in (0, 0, 0, 12, 30, 30, 30):
        # After a re-anchor the fresh SAM2 session follows the person again.
        if backend.added and not backend.reanchored:
            backend.place(0, shifted(PERSON, dx))
        session.update(None, 0)
    assert backend.added == [(0, box(PERSON))]
    assert backend.reanchored == [(0, box(PERSON))]
    assert ids(session.update(None, 0)) == [0]


def test_a_neighbour_does_not_take_the_id_of_a_person_yolo_missed_once():
    backend, detector, session = start()
    b, a = rect(10, 0, 29, 39), rect(0, 0, 19, 39)  # A stands half in front of B: mask IoU 1/3
    detector.detections = [person(b)]
    session.update(None, 0)
    detector.detections = [person(a), person(b)]
    session.update(None, 0)
    detector.detections = [person(a)]  # YOLO misses the half-hidden B for one frame
    session.update(None, 0)
    assert backend.reanchored == []
    assert backend.shapes[0][0] == b and session.unmatched_tracks == {0}


def test_old_track_returning_to_its_person_does_not_survive_forever():
    backend, detector, session = start()
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, BACKGROUND)  # SAM2 jumps to the background: the person gets ID 1
    session.update(None, 0)
    assert [track_id for track_id, _ in backend.added] == [0, 1]
    backend.place(0, PERSON)  # SAM2 memory brings track 0 back onto the same person
    for _ in range(40):
        tracks = session.update(None, 0)
    assert len(tracks) == 1
    assert len(session.handle["objects"]) == 1


def test_frames_where_sam2_hides_the_mask_still_count_as_misses():
    backend, detector, session = start(person_miss_frames=5)
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    detector.detections = []  # the person left; the mask stays on the background but blinks out
    for frame in range(12):
        backend.place(0, None if frame % 3 == 2 else BACKGROUND)
        session.update(None, 0)
    assert backend.removed == [0]
    assert session.handle["objects"] == []


def test_two_detections_of_one_person_in_one_frame_make_one_id():
    backend, detector, session = start()
    detector.detections = [person(), person(rect(0, 0, 19, 19), 0.8)]  # whole body and upper body
    session.update(None, 0)
    assert [track_id for track_id, _ in backend.added] == [0]


def test_of_two_tracks_on_one_person_the_detected_one_is_kept_even_if_newer():
    backend, detector, session = start()
    detector.detections = [person()]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, rect(6, 0, 13, 7))  # track 0 shrinks to the head: IoU 0.08, so the person gets ID 1
    session.update(None, 0)
    assert [track_id for track_id, _ in backend.added] == [0, 1]
    assert backend.removed == [0]
    assert ids(session.update(None, 0)) == [1]


@pytest.mark.parametrize("claimed", ["neither", "both"])
def test_of_two_tracks_on_one_person_the_older_is_kept_when_detections_do_not_decide(claimed):
    backend, detector, session = start()
    upper = rect(0, 0, 19, 19)
    detector.detections = [person(), person(BACKGROUND)]
    session.update(None, 0)
    backend.place(0, PERSON)
    backend.place(1, upper)  # track 1 collapsed onto the upper body of track 0's person
    detector.detections = [] if claimed == "neither" else [person(), person(upper)]
    tracks = session.update(None, 0)
    assert backend.removed == [1]
    assert ids(tracks) == [0]


def test_two_tracks_drifted_onto_the_same_pixels_are_one_id_on_the_reanchor_frame():
    backend, detector, session = start()
    a, b, drift = rect(25, 0, 64, 39), rect(100, 0, 139, 39), rect(15, 0, 34, 39)
    detector.detections = [person(a), person(b)]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, drift)  # both masks slide onto the same pixels, partly on A (IoU 0.2); B is gone
    backend.place(1, drift)
    detector.detections = [person(a)]
    tracks = session.update(None, 0)
    assert backend.reanchored == [(0, box(a))]
    assert backend.removed == [1]
    assert ids(tracks) == [0]


def test_a_drifted_mask_over_a_neighbour_yolo_missed_does_not_remove_the_neighbour():
    backend, detector, session = start()
    a, b = rect(0, 0, 19, 39), rect(17, 0, 36, 39)  # two people, B half behind A
    detector.detections = [person(a), person(b)]
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, rect(15, 0, 28, 39))  # A's mask straddles A and B; B's mask stays on B
    detector.detections = [person(a)]  # YOLO misses half-hidden B for one frame
    assert ids(session.update(None, 0)) == [0, 1]
    assert backend.reanchored == [(0, box(a))]
    detector.detections = [person(a), person(b)]
    for _ in range(3):
        tracks = session.update(None, 0)
    assert backend.removed == []
    assert ids(tracks) == [0, 1]
    assert [track_id for track_id, _ in backend.added] == [0, 1]


def test_a_reanchored_track_does_not_come_out_on_the_pixels_it_drifted_onto():
    backend, detector, session = start()
    upper, lower = rect(0, 0, 39, 59), rect(0, 40, 39, 99)  # upper and lower body of one person
    detector.detections = [person(upper)]
    session.update(None, 0)
    backend.place(0, None)  # SAM2 hides track 0 and YOLO sees only the legs: ID 1
    detector.detections = [person(lower)]
    session.update(None, 0)
    backend.place(0, upper)  # track 0 comes back on the upper body
    for _ in range(30):
        backend.place(1, upper)  # track 1 slides onto the same pixels and is re-anchored on the legs
        tracks = session.update(None, 0)
        assert [t.bbox for t in tracks if t.track_id == 1] == [box(lower)]
        assert len({t.bbox for t in tracks}) == len(tracks)
    assert backend.reanchored == [(1, box(lower))] * 30


def two_pieces(*columns, size=40):
    mask = np.zeros((size, size), np.uint8)
    for x0, x1 in columns:
        mask[:, x0:x1 + 1] = 1
    return mask


def test_a_neighbour_split_in_two_by_the_person_in_front_is_not_removed():
    backend, detector, session = start()
    a = rect(20, 0, 40, 39)  # A stands in front of the middle of B
    b_mask = two_pieces((0, 19), (41, 60), size=61)  # B is visible on both sides of A
    b = SimpleNamespace(bbox=(0, 0, 61, 40), score=0.9, polygon=rect(0, 0, 19, 39), mask=b_mask)
    detector.detections = [person(a), b]
    session.update(None, 0)
    backend.place(1, rect(0, 0, 19, 39), b_mask)  # SAM2's outline is B's larger (left) piece only
    session.update(None, 0)
    session.update(None, 0)
    backend.place(0, rect(37, 0, 56, 39))  # A's mask drifts onto B's right piece
    detector.detections = [person(a)]  # YOLO misses half-hidden B for one frame
    assert ids(session.update(None, 0)) == [0, 1]
    assert backend.removed == []
    detector.detections = [person(a), b]
    for _ in range(3):
        tracks = session.update(None, 0)
    assert ids(tracks) == [0, 1]
    assert [track_id for track_id, _ in backend.added] == [0, 1]


def test_person_split_by_a_pillar_is_matched_on_the_whole_mask():
    backend, detector, session = start()
    # YOLO's largest piece is the left one, SAM2's is the right one; the largest outlines do not overlap.
    found = two_pieces((0, 11), (16, 25))
    tracked = two_pieces((2, 11), (16, 27))
    detector.detections = [SimpleNamespace(bbox=(0, 0, 26, 40), score=0.9, polygon=rect(0, 0, 11, 39), mask=found)]
    session.update(None, 0)
    backend.place(0, rect(16, 0, 27, 39), tracked)
    for _ in range(3):
        assert ids(session.update(None, 0)) == [0]
    assert [track_id for track_id, _ in backend.added] == [0]
    assert session.unmatched_tracks == set()


class FakeProcessor:
    def __init__(self):
        self.prompts = []

    def __call__(self, images, **kwargs):
        return SimpleNamespace(pixel_values=torch.ones(1, 3, 32, 32))

    def init_video_session(self, **kwargs):
        return Sam2VideoInferenceSession(**kwargs)

    def add_inputs_to_inference_session(self, session, *, frame_idx, obj_ids, input_boxes, **kwargs):
        self.prompts.append((frame_idx, obj_ids, input_boxes))
        session.obj_id_to_idx(obj_ids)
        session.point_inputs_per_obj[0][frame_idx] = {}


class FakeModel:
    def __init__(self, logits):
        self.mask_decoder = torch.nn.Identity()
        self.logits = logits

    def __call__(self, inference_session, frame_idx, frame):
        s = inference_session
        s.add_new_frame(frame, frame_idx)
        s.cache.cache_vision_features(frame_idx, {})
        s.frames_tracked_per_obj[0][frame_idx] = {}
        key = "cond_frame_outputs" if not s.output_dict_per_obj[0]["cond_frame_outputs"] else "non_cond_frame_outputs"
        s.output_dict_per_obj[0][key][frame_idx] = {}
        masks, _, _, logit = self.mask_decoder((
            self.logits[None, None, None], torch.tensor([[[0.9]]]), torch.zeros(1, 1, 1, 2), torch.tensor(2.),
        ))
        return SimpleNamespace(object_score_logits=logit, pred_masks=masks[0])


def sam2(logits, motion=True):
    backend = Sam2Backend.__new__(Sam2Backend)
    backend.model, backend.processor = FakeModel(logits), FakeProcessor()
    backend.device, backend.dtype, backend.motion = "cpu", torch.float32, motion
    backend.window, backend.cache_size = 3, 1
    backend.side, backend.input_size = 32, 32
    return backend


def test_sam2_track_carries_every_piece_of_its_mask():
    logits = torch.full((8, 8), 10.)
    logits[:, 4:6] = -10.  # a pillar splits the person into a wide left and a narrow right piece
    backend = sam2(logits)
    handle = backend.create_session("camera")
    frame = np.zeros((32, 32, 3), np.uint8)
    backend.propagate(handle, frame)
    backend.add_object(handle, (0, 0, 32, 32))
    track, = backend.propagate(handle, frame)
    assert max(x for x, _ in track.polygon) < 16  # the outline is still only the largest (left) piece
    assert track.mask.shape == (32, 32)
    assert cv2.connectedComponents(np.asarray(track.mask, np.uint8))[0] - 1 == 2


@pytest.mark.parametrize("motion", [True, False])
def test_reanchor_opens_a_fresh_conditioning_session_under_the_same_id(motion):
    backend = sam2(torch.full((8, 8), 10.), motion)
    handle = backend.create_session("camera")
    frame = np.zeros((32, 32, 3), np.uint8)
    backend.propagate(handle, frame)
    assert backend.add_object(handle, (0, 0, 8, 8)) == 0
    for _ in range(5):
        backend.propagate(handle, frame)
    before = handle.objects[0]
    backend.reanchor_object(handle, 0, (2, 4, 20, 30))
    after = handle.objects[0]
    assert after.session is not before.session and after.session.cache is handle.cache
    assert (after.motion is not None) == motion and (after.motion is not before.motion or not motion)
    # The box must be the new session's conditioning frame, not a forgettable non-conditioning one.
    assert list(after.session.output_dict_per_obj[0]["cond_frame_outputs"]) == [handle.frame_idx]
    assert backend.processor.prompts[-1] == (handle.frame_idx, 0, [[[2, 4, 20, 30]]])
    assert handle.next_id == 1 and list(handle.objects) == [0]
    assert [t.track_id for t in backend.propagate(handle, frame)] == [0]


def test_detector_keeps_the_whole_mask_beside_the_largest_outline(monkeypatch):
    mask = np.zeros((8, 8), np.uint8)
    mask[1:7, 0:4] = mask[1:7, 6:8] = 1
    result = SimpleNamespace(
        boxes=SimpleNamespace(xyxy=np.array([[0., 1., 8., 7.]]), conf=np.array([0.9]), cls=np.array([0])),
        masks=SimpleNamespace(data=mask[None]),
    )
    model = SimpleNamespace(predict=lambda frame, **kwargs: [result])
    monkeypatch.setattr(detector_module, "_load_yolo_model", lambda _: model)
    detection, = YoloSegDetector("yolo26n-seg.pt", "cpu", 0.5, 480).detect(np.zeros((8, 8, 3), np.uint8))
    assert set(detection.polygon) == {(0, 1), (3, 1), (3, 6), (0, 6)}
    assert np.count_nonzero(detection.mask) == 36
