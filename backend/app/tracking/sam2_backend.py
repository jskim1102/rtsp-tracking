"""Streaming SAM2. Each object owns its prompt and memory, each camera shares image features."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from math import lcm
from typing import Any

import cv2
import numpy as np

from app import config as settings
from app.tracking.detector import _auto_device
from app.tracking.sam3_adapter import BackendTrack, _mask_polygon, _prune_mapping


class _Motion:
    # Base+ settings and stable-track update rule:
    # https://github.com/yangchris11/samurai/blob/76ba195984892b0d1e3db5d9c9f90bb62175680a/sam2/sam2/configs/samurai/sam2.1_hiera_b+.yaml
    # https://github.com/yangchris11/samurai/blob/76ba195984892b0d1e3db5d9c9f90bb62175680a/sam2/sam2/modeling/sam2_base.py#L418-L499
    def __init__(self):
        from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

        self.kalman = KalmanFilterXYAH()
        self.state = None
        self.stable = 0
        self.object_logit = 0.0
        self.keep_memory = False

    def select(self, module, args, output):
        from torch.nn.functional import interpolate

        masks, scores, tokens, object_logit = output
        affinity = scores[0, 0].float().tolist()
        selected = int(np.argmax(affinity))
        motion_iou = None
        self.object_logit = object_logit.item()
        if len(affinity) > 1 and self.object_logit > -1:
            # HF upsamples stride-four logits with bilinear interpolation before forming masks.
            high_res = interpolate(masks[0].float(), scale_factor=4, mode="bilinear", align_corners=False)
            boxes = np.array([cv2.boundingRect(mask) for mask in (high_res[0] > 0).byte().cpu().numpy()])
            if self.stable:
                self.state = self.kalman.predict(*self.state)
                if self.stable >= 15:
                    cx, cy, aspect, h = self.state[0][:4]
                    wh = np.maximum([aspect * h, h], 0)
                    xy = np.array([cx, cy]) - wh / 2
                    overlap = np.maximum(0, np.minimum(xy + wh, boxes[:, :2] + boxes[:, 2:]) -
                                         np.maximum(xy, boxes[:, :2])).prod(axis=1)
                    union = wh.prod() + boxes[:, 2:].prod(axis=1) - overlap
                    ious = overlap / np.maximum(union, 1e-9)
                    selected = int(np.argmax(0.75 * np.asarray(affinity) + 0.25 * ious))
                    motion_iou = ious[selected]
            x, y, w, h = boxes[selected]
            reliable = affinity[selected] >= 0.3 if self.stable >= 15 else affinity[selected] > 0.3
            if w and h and (self.stable == 0 or reliable):
                measurement = np.array([x + w / 2, y + h / 2, w / h, h])
                if self.stable:
                    self.state = self.kalman.update(*self.state, measurement)
                else:
                    self.state = self.kalman.initiate(measurement)
                self.stable += 1
            else:
                self.stable = 0
        elif self.object_logit <= -1:
            self.stable = 0
        self.keep_memory = affinity[selected] > 0.5 and self.object_logit > 0 and (motion_iou is None or motion_iou > 0)
        pick = slice(selected, selected + 1)
        # HF tests logit > 0 for mask/pointer visibility. SAMURAI's base+ cutoff is -1.
        return masks[:, :, pick], scores[:, :, pick], tokens[:, :, pick], object_logit + 1


@dataclass(frozen=True, slots=True)
class _Sam2Track(BackendTrack):
    # Matching reads every piece; the polygon keeps only the largest outline.
    mask: Any = field(default=None, compare=False, repr=False)


@dataclass
class _Object:
    session: Any
    motion: _Motion | None


@dataclass
class _Camera:
    objects: dict[int, _Object] = field(default_factory=dict)
    next_id: int = 0
    frame_idx: int = -1
    pixels: Any = None
    shape: tuple[int, int] | None = None
    cache: Any = None


def _prune(session, limit):
    _prune_mapping(session.processed_frames, limit)
    for store in (session.point_inputs_per_obj, session.mask_inputs_per_obj, session.frames_tracked_per_obj):
        for frames in store.values():
            _prune_mapping(frames, limit)
    for outputs in session.output_dict_per_obj.values():
        for frames in outputs.values():
            _prune_mapping(frames, limit)


class Sam2Backend:
    def __init__(self, config: dict, *, motion: bool):
        import torch
        from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor

        self.motion = motion
        self.device = _auto_device(config.get("device") or os.getenv("TRACKER_DEVICE", ""))
        self.dtype = (torch.float16 if self.device.startswith("cuda") and config.get("fp16", settings.TRACKER_FP16)
                      else torch.float32)
        self.input_size = int(config.get("input_size", settings.TRACKER_INPUT_SIZE))
        self.window = max(1, int(config.get("memory_bank_size", settings.TRACKER_MEMORY_BANK_SIZE)))
        self.cache_size = max(1, int(config.get("max_vision_features_cache_size", settings.TRACKER_MAX_VISION_FEATURES_CACHE_SIZE)))
        checkpoint = os.getenv("SAMURAI_CHECKPOINT") or "facebook/sam2.1-hiera-base-plus"
        cfg = Sam2VideoConfig.from_pretrained(checkpoint)
        # Hiera tiles its positional window and its FPN upsamples by two at stride 32.
        backbone = cfg.vision_config.backbone_config
        multiple = lcm(32, backbone.patch_stride[0] * backbone.window_size_per_stage[0])
        self.side = (self.input_size + multiple - 1) // multiple * multiple
        cfg.image_size = cfg.prompt_encoder_config.image_size = self.side
        cfg.vision_config.backbone_feature_sizes = [[self.side // s] * 2 for s in (4, 8, 16)]
        cfg.memory_attention_rope_feat_sizes = [self.side // 16] * 2
        self.model = Sam2VideoModel.from_pretrained(checkpoint, config=cfg, dtype=self.dtype).to(self.device).eval()
        self.model.num_maskmem = min(self.model.num_maskmem, self.window)
        self.processor = Sam2VideoProcessor.from_pretrained(checkpoint, target_size=self.input_size)
        self.processor.image_processor.size = {"height": self.input_size, "width": self.input_size}

    def create_session(self, camera_id: str) -> _Camera:
        return _Camera()

    def propagate(self, handle, frame_bgr) -> list[BackendTrack]:
        from torch.nn.functional import pad

        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        pixels = self.processor(images=rgb, return_tensors="pt").pixel_values[0]
        padding = self.side - self.input_size
        handle.pixels = pad(pixels, (0, padding, 0, padding)).to(dtype=self.dtype)
        handle.shape = frame_bgr.shape[:2]
        handle.frame_idx += 1
        tracks = []
        for track_id, obj in handle.objects.items():
            track = self._step(handle, track_id, obj)
            if track is not None:
                tracks.append(track)
        return tracks

    def _step(self, handle, track_id, obj):
        import torch
        from torch.nn.functional import interpolate

        session = obj.session
        # The tracker worker processes one camera/object at a time; the hook is removed on exceptions too.
        hook = (self.model.mask_decoder.register_forward_hook(obj.motion.select) if obj.motion else nullcontext())
        with torch.inference_mode(), hook:
            output = self.model(inference_session=session, frame_idx=handle.frame_idx, frame=handle.pixels)
            # Both HF spatial memory and object pointers read from this non-conditioning store.
            if obj.motion and not obj.motion.keep_memory:
                session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(handle.frame_idx, None)
            _prune(session, self.window)
            if output.object_score_logits.item() <= 0:
                return None
            logits = output.object_score_logits.float()
            score = (logits - 1 if obj.motion else logits).sigmoid().item()
            mask = interpolate(output.pred_masks.float(), (self.side, self.side), mode="bilinear", align_corners=False)
            mask = mask[:, :, :self.input_size, :self.input_size]
            mask = interpolate(mask, handle.shape, mode="bilinear", align_corners=False)
            binary = (mask[0, 0] > 0).byte().cpu().numpy()
            polygon = _mask_polygon(binary)
            if polygon is None:
                return None
            x, y, w, h = cv2.boundingRect(np.asarray(polygon, np.int32))
            return _Sam2Track(track_id, (x, y, x + w, y + h), polygon, score, binary)

    def add_object(self, handle, bbox) -> int:
        track_id = handle.next_id
        self._prompt(handle, track_id, bbox)
        handle.next_id += 1
        return track_id

    def reanchor_object(self, handle, track_id, bbox):
        # A box re-added to a tracked frame is stored as non-conditioning memory and pruned; a fresh session keeps it.
        self._prompt(handle, track_id, bbox)

    def _prompt(self, handle, track_id, bbox):
        if handle.pixels is None:
            raise ValueError("propagate a frame before adding a SAM2 prompt")
        session = self.processor.init_video_session(
            inference_device=self.device, inference_state_device=self.device, video_storage_device="cpu",
            dtype=self.dtype, max_vision_features_cache_size=self.cache_size,
        )
        if handle.cache is None:
            handle.cache = session.cache
        session.cache = handle.cache
        self.processor.add_inputs_to_inference_session(
            session, frame_idx=handle.frame_idx, obj_ids=track_id,
            input_boxes=[[list(bbox)]], original_size=handle.shape,
        )
        obj = _Object(session, _Motion() if self.motion else None)
        self._step(handle, track_id, obj)
        handle.objects[track_id] = obj

    def remove_object(self, handle, track_id):
        handle.objects.pop(track_id, None)

    def close(self, handle):
        handle.objects.clear()
        handle.pixels = handle.cache = None
