import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

from app.tracking.sam2_backend import Sam2Backend, _Motion


def store_sizes(obj):
    s = obj.session
    outputs = s.output_dict_per_obj[0]
    return {
        "processed": len(s.processed_frames), "points": len(s.point_inputs_per_obj[0]),
        "masks": len(s.mask_inputs_per_obj[0]), "tracked": len(s.frames_tracked_per_obj[0]),
        "cond": len(outputs["cond_frame_outputs"]), "non_cond": len(outputs["non_cond_frame_outputs"]),
        "vision": len(s.cache._vision_features),
    }


class FakeProcessor:
    def __call__(self, images, **kwargs):
        return SimpleNamespace(pixel_values=torch.ones(1, 3, 32, 32))

    def init_video_session(self, **kwargs):
        return Sam2VideoInferenceSession(**kwargs)

    def add_inputs_to_inference_session(self, session, *, frame_idx, obj_ids, **kwargs):
        session.obj_id_to_idx(obj_ids)
        session.point_inputs_per_obj[0][frame_idx] = {}


class FakeModel:
    def __init__(self):
        self.mask_decoder = torch.nn.Identity()
        self.affinity = 0.9

    def __call__(self, inference_session, frame_idx, frame):
        s = inference_session
        s.add_new_frame(frame, frame_idx)
        s.cache.cache_vision_features(frame_idx, {})
        s.frames_tracked_per_obj[0][frame_idx] = {}
        s.mask_inputs_per_obj[0][frame_idx] = {}
        key = "cond_frame_outputs" if not s.output_dict_per_obj[0]["cond_frame_outputs"] else "non_cond_frame_outputs"
        s.output_dict_per_obj[0][key][frame_idx] = {}
        masks, _, _, logit = self.mask_decoder((
            torch.ones(1, 1, 1, 8, 8), torch.tensor([[[self.affinity]]]),
            torch.zeros(1, 1, 1, 2), torch.tensor(2.),
        ))
        return SimpleNamespace(object_score_logits=logit, pred_masks=masks[0])


@pytest.mark.parametrize("motion", [True, False])
def test_streaming_objects_are_isolated_and_all_stores_are_bounded(motion):
    backend = Sam2Backend.__new__(Sam2Backend)
    backend.model, backend.processor = FakeModel(), FakeProcessor()
    backend.device, backend.dtype, backend.motion = "cpu", torch.float32, motion
    backend.window, backend.cache_size = 3, 1
    backend.side, backend.input_size = 32, 30
    a, b = backend.create_session("a"), backend.create_session("b")
    frame = np.zeros((16, 24, 3), np.uint8)
    assert backend.propagate(a, frame) == backend.propagate(b, frame) == []
    assert backend.add_object(a, (0, 0, 8, 8)) == backend.add_object(b, (0, 0, 8, 8)) == 0
    for _ in range(20):
        backend.model.affinity = 0.4 if a.frame_idx % 2 else 0.9
        track, = backend.propagate(a, frame)
        assert track.bbox == (0, 0, 24, 16)
        assert max(store_sizes(a.objects[0]).values()) <= 3
        memory = a.objects[0].session.output_dict_per_obj[0]["non_cond_frame_outputs"]
        assert (a.frame_idx in memory) == (not motion or backend.model.affinity > 0.5)
    assert a.frame_idx == 20 and b.frame_idx == 0 and a.cache is not b.cache
    backend.remove_object(a, 0)
    assert backend.add_object(a, (0, 0, 8, 8)) == 1
    backend.close(a)
    assert not a.objects and a.pixels is None and a.cache is None
    assert backend.propagate(b, frame)[0].track_id == 0


def test_motion_selects_corresponding_mask_token_and_gates_memory():
    motion = _Motion()
    masks = torch.zeros(1, 1, 2, 16, 16)
    masks[:, :, 0, :4, :4] = masks[:, :, 1, 8:12, 8:12] = 1
    tokens = torch.tensor([[[[0.], [1.]]]])
    def select(scores, logit=1.):
        return motion.select(None, (), (masks, torch.tensor([[scores]]), tokens, torch.tensor(logit)))
    for _ in range(15):
        select([0.7, 0.6])
    selected, _, token, _ = select([0.7, 0.8])
    assert torch.equal(selected, masks[:, :, :1]) and token.item() == 0 and motion.keep_memory
    select([0.45, 0.45])
    assert not motion.keep_memory
    select([0.9, 0.9], -1.)
    assert not motion.keep_memory


@pytest.mark.skipif(os.getenv("SAM2_PROBE") != "1", reason="requires the SAM2 checkpoint")
def test_real_blank_stream_memory():
    backend = Sam2Backend({}, motion=False)
    handle = backend.create_session("blank")
    frame = np.zeros((240, 320, 3), np.uint8)
    backend.propagate(handle, frame)
    track_id = backend.add_object(handle, (50, 30, 180, 200))
    maxima = {}
    for _ in range(150):
        backend.propagate(handle, frame)
        sizes = store_sizes(handle.objects[track_id])
        for name, size in sizes.items():
            maxima[name] = max(maxima.get(name, 0), size)
            assert size <= (backend.cache_size if name == "vision" else backend.window)
    assert handle.frame_idx == 150 and maxima["non_cond"] == backend.window
    print(f"SAM2 blank=150 prompted_objects=1 window={backend.window} max={maxima} final={sizes}")
    backend.close(handle)
