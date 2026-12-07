"""Discover people with YOLO-seg and propagate each person's SAM2 mask."""

from __future__ import annotations

import cv2
import numpy as np

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import TrackConfirmer
from app.tracking.detector import YoloSegDetector
from app.tracking.sam2_backend import Sam2Backend


class _Mask:
    def __init__(self, polygon):
        self.area = 0
        if polygon:
            points = np.asarray(polygon, np.int32)
            self.x, self.y, w, h = cv2.boundingRect(points)
            self.pixels = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self.pixels, [points - np.array([self.x, self.y], np.int32)], 1)
            self.area = cv2.countNonZero(self.pixels)

    def iou(self, other):
        if not self.area or not other.area:
            return 0.0
        x, y = max(self.x, other.x), max(self.y, other.y)
        right = min(self.x + self.pixels.shape[1], other.x + other.pixels.shape[1])
        bottom = min(self.y + self.pixels.shape[0], other.y + other.pixels.shape[0])
        if right <= x or bottom <= y:
            return 0.0
        a = self.pixels[y-self.y:bottom-self.y, x-self.x:right-self.x]
        b = other.pixels[y-other.y:bottom-other.y, x-other.x:right-other.x]
        intersection = cv2.countNonZero(a & b)
        return intersection / (self.area + other.area - intersection)


class SamuraiAdapter:
    name = "samurai"
    capabilities = {"concept_prompt": False}

    def __init__(self, *, config=None, backend=None, detector=None):
        self.config = dict(config or {})
        motion, _ = settings._env_bool("SAMURAI_MOTION", True)
        self.backend = backend if backend is not None else Sam2Backend(self.config, motion=motion)
        self.device = self.backend.device
        self.detector = detector if detector is not None else YoloSegDetector(
            model_name=self.config.get("model") or PRESET_MODELS[0],
            device=self.device,
            conf=self.config.get("detector_conf", settings.DETECTOR_CONF),
            imgsz=self.config.get("input_size", settings.TRACKER_INPUT_SIZE),
        )

    def create_session(self, camera_id, config):
        return _SamuraiSession(self, camera_id, self.config | config)


class _SamuraiSession:
    def __init__(self, adapter, camera_id, config):
        self.adapter = adapter
        self.camera_id = camera_id
        self.handle = adapter.backend.create_session(camera_id)
        self.frame_index = 0
        self.unmatched_tracks = set()
        # SAM2 keeps a mask alive after the person has left (it slides onto the background).
        # A track YOLO has not seen a person on for this many frames in a row is dropped.
        self.person_miss_frames = int(config.get("person_miss_frames", 30))
        self.misses: dict[int, int] = {}
        self.confirmer = TrackConfirmer(
            int(config.get("confirm_frames", settings.TRACK_CONFIRM_FRAMES)),
            int(config.get("track_state_ttl_frames", 300)),
            lambda track_id: adapter.backend.remove_object(self.handle, track_id),
        )

    def update(self, frame, ts):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.frame_index += 1
        detections = self.adapter.detector.detect(frame)
        tracks = self.adapter.backend.propagate(self.handle, frame)
        masks = {t.track_id: _Mask(t.polygon) for t in tracks}
        self.unmatched_tracks = set(masks)
        # D18: track-side misses are bookkeeping only. SAM2 owns the output masks and lifetime observations.
        for detection in detections:
            mask = _Mask(detection.polygon)
            overlaps = {track_id: mask.iou(other) for track_id, other in masks.items()}
            self.unmatched_tracks.difference_update(i for i, overlap in overlaps.items() if overlap >= 0.5)
            if detection.score >= 0.7 and max(overlaps.values(), default=0.0) < 0.1:
                track_id = self.adapter.backend.add_object(self.handle, detection.bbox)
                self.confirmer.register(self.frame_index, track_id)
        self.misses = {i: self.misses.get(i, 0) + 1 if i in self.unmatched_tracks else 0 for i in masks}
        gone = {i for i, count in self.misses.items() if count >= self.person_miss_frames}
        for track_id in gone:
            self.adapter.backend.remove_object(self.handle, track_id)
        return self.confirmer.observe(self.frame_index, [t for t in tracks if t.track_id not in gone])

    def acknowledge_new_tracks(self, track_ids):
        self.confirmer.acknowledge_new_tracks(track_ids)

    def reset(self):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.close()
        self.handle = self.adapter.backend.create_session(self.camera_id)
        self.frame_index = 0

    def close(self):
        if self.handle is not None:
            self.adapter.backend.close(self.handle)
            self.handle = None
        self.confirmer.reset()
        self.unmatched_tracks.clear()
        self.misses.clear()
