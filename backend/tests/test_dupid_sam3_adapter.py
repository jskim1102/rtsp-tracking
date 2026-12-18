"""SAM3 streaming cleanup: stale unmatched tracks and contained duplicate IDs.

The fakes mimic only the HF Transformers pieces the adapter reads: the model
appends this frame to ``unmatched_frame_inds`` for non-empty tracks that no
detection matched, returns pre-overlap ``obj_id_to_mask``, and the processor
applies a pixel non-overlap step after computing boxes (as HF does).
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from app.tracking.sam3_adapter import HFSam3Backend

_SIZE = 20


def _rect(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    mask = np.zeros((_SIZE, _SIZE), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


_EMPTY = np.zeros((_SIZE, _SIZE), dtype=bool)


class _FakeInferenceSession:
    def __init__(self) -> None:
        self.obj_ids: list[int] = []
        self.unmatched_frame_inds: defaultdict[int, list[int]] = defaultdict(list)
        # Partial overlap keeps HF keep-alive near its cap; the fix must not use it.
        self.trk_keep_alive: dict[int, int] = {}
        self.removed: list[int] = []

    def remove_object(self, obj_id: int, strict: bool = False) -> None:
        self.removed.append(obj_id)
        if obj_id in self.obj_ids:
            self.obj_ids.remove(obj_id)


class _FakeInputs:
    pixel_values = np.zeros((1, 3, _SIZE, _SIZE), dtype=np.float32)
    original_sizes = [(_SIZE, _SIZE)]

    def to(self, device):
        return self


class _FakeModel:
    device = "cpu"

    def __init__(self, script: list[tuple[dict[int, np.ndarray], set[int]]]) -> None:
        self.script = script
        self.seen: set[int] = set()

    def __call__(self, *, inference_session, frame_idx, frame, reverse=False):
        masks, unmatched = self.script[frame_idx]
        for obj_id in masks:
            if obj_id not in self.seen:
                self.seen.add(obj_id)
                inference_session.obj_ids.append(obj_id)
        alive = [obj_id for obj_id in masks if obj_id in inference_session.obj_ids]
        for obj_id in alive:
            if obj_id in unmatched and masks[obj_id].any():
                inference_session.unmatched_frame_inds[obj_id].append(frame_idx)
                inference_session.trk_keep_alive[obj_id] = 29
        return {
            "frame_idx": frame_idx,
            # Low-res logits before any non-overlap step.
            "obj_id_to_mask": {
                obj_id: np.where(masks[obj_id], 5.0, -5.0)[None].astype(np.float32)
                for obj_id in alive
            },
        }


class _FakeProcessor:
    def init_video_session(self, **kwargs):
        return _FakeInferenceSession()

    def add_text_prompt(self, *, inference_session, text):
        return inference_session

    def __call__(self, **kwargs):
        return _FakeInputs()

    def postprocess_outputs(self, inference_session, outputs, original_sizes=None):
        low_res = outputs["obj_id_to_mask"]
        ids = sorted(obj_id for obj_id, mask in low_res.items() if (mask > 0).any())
        binary = [np.squeeze(low_res[obj_id] > 0) for obj_id in ids]
        boxes = []
        for mask in binary:
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
        # HF pixel non-overlap after boxes: each pixel goes to one object only.
        owner = np.full((_SIZE, _SIZE), -1)
        for index, mask in enumerate(binary):
            owner[mask] = index
        exclusive = [owner == index for index in range(len(binary))]
        return {
            "object_ids": np.array(ids, dtype=np.int64),
            "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
            "scores": np.full(len(ids), 0.9, dtype=np.float32),
            "masks": np.array(exclusive, dtype=bool).reshape(-1, _SIZE, _SIZE),
        }


def _backend(script):
    backend = object.__new__(HFSam3Backend)
    backend.device = "cpu"
    backend.dtype = np.float32
    backend.memory_bank_size = 7
    backend.max_vision_features_cache_size = 1
    backend.processor = _FakeProcessor()
    backend.model = _FakeModel(script)
    handle = backend.create_session("cam", prompt="person", config={})
    return backend, handle


def _run(backend, handle, frames: int) -> list[list[int]]:
    frame = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)
    return [
        [track.track_id for track in backend.update(handle, frame, float(index))]
        for index in range(frames)
    ]


_BODY = _rect(2, 2, 12, 18)


# Item 7 -------------------------------------------------------------------


def test_dupid_sam3_track_unmatched_30_consecutive_frames_is_removed():
    script = [({1: _BODY}, set())] + [({1: _BODY}, {1}) for _ in range(31)]
    backend, handle = _backend(script)

    outputs = _run(backend, handle, len(script))

    assert all(ids == [1] for ids in outputs[:30])  # birth + 29 misses
    assert outputs[30] == [] and outputs[31] == []  # 30th miss removes it
    assert handle.inference_session.removed == [1]


def test_dupid_sam3_matched_frame_resets_the_miss_counter():
    script = (
        [({1: _BODY}, set())]
        + [({1: _BODY}, {1}) for _ in range(29)]
        + [({1: _BODY}, set())]
        + [({1: _BODY}, {1}) for _ in range(29)]
    )
    backend, handle = _backend(script)

    outputs = _run(backend, handle, len(script))

    assert all(ids == [1] for ids in outputs)
    assert handle.inference_session.removed == []


def test_dupid_sam3_empty_mask_frames_do_not_reset_the_miss_counter():
    script = (
        [({1: _BODY}, set())]
        + [({1: _BODY}, {1}) for _ in range(20)]
        + [({1: _EMPTY}, set()) for _ in range(5)]
        + [({1: _BODY}, {1}) for _ in range(10)]
    )
    backend, handle = _backend(script)

    outputs = _run(backend, handle, len(script))

    assert outputs[-2] == [1]  # 29th miss
    assert outputs[-1] == []  # 30th miss
    assert handle.inference_session.removed == [1]


# Item 8 -------------------------------------------------------------------

_HEAD = _rect(5, 2, 9, 6)  # 16 px, fully inside _BODY
_LEFT = _rect(0, 0, 4, 4)
_RIGHT = _rect(14, 14, 18, 18)


@pytest.mark.parametrize(
    ("unmatched", "kept", "removed"),
    [
        ({1}, 2, 1),  # older one lost its detection: keep the matched newer ID
        ({2}, 1, 2),
        (set(), 1, 2),  # both matched: keep the older ID
        ({1, 2}, 1, 2),  # neither matched: keep the older ID
    ],
)
def test_dupid_sam3_contained_duplicate_drops_the_unmatched_or_newer_id(
    unmatched, kept, removed
):
    script = [
        ({1: _LEFT, 2: _RIGHT}, set()),
        ({1: _HEAD, 2: _BODY}, unmatched),
    ]
    backend, handle = _backend(script)

    outputs = _run(backend, handle, len(script))

    assert outputs[0] == [1, 2]
    assert outputs[1] == [kept]
    assert handle.inference_session.removed == [removed]


def test_dupid_sam3_partial_overlap_below_containment_threshold_keeps_both():
    partly_inside = _rect(10, 2, 14, 6)  # 8 of 16 px inside _BODY
    script = [
        ({1: _LEFT, 2: _RIGHT}, set()),
        ({1: partly_inside, 2: _BODY}, {1}),
    ]
    backend, handle = _backend(script)

    outputs = _run(backend, handle, len(script))

    assert outputs[1] == [1, 2]
    assert handle.inference_session.removed == []


def test_dupid_sam3_polygon_of_kept_track_comes_from_processed_mask():
    script = [({1: _LEFT, 2: _RIGHT}, set()), ({1: _HEAD, 2: _BODY}, {1})]
    backend, handle = _backend(script)
    frame = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)

    backend.update(handle, frame, 0.0)
    (track,) = backend.update(handle, frame, 1.0)

    assert track.track_id == 2
    assert track.bbox == (2, 2, 11, 17)
    assert track.polygon is not None and len(track.polygon) >= 3


def test_dupid_sam3_handle_without_miss_counter_can_still_remove_object():
    session = _FakeInferenceSession()
    session.obj_ids = [7]
    backend = object.__new__(HFSam3Backend)

    backend.remove_object(SimpleNamespace(inference_session=session), 7)

    assert session.removed == [7]
