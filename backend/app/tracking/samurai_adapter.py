"""Discover people with YOLO-seg and propagate each person's SAM2 mask."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from app import config as settings
from app.inference.models_dir import PRESET_MODELS
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.tracking.detector import YoloSegDetector
from app.tracking.sam2_backend import Sam2Backend

# A detection claims one track at this mask IoU or more; an unclaimed track counts a miss.
CLAIM_IOU = 0.5
# A confident detection under this IoU with every track is a new person; at or above it an unclaimed track may have drifted.
NEW_TRACK_IOU = 0.1
NEW_TRACK_SCORE = 0.7
# Two tracks are one person when the smaller mask lies this much inside the other.
DUPLICATE_CONTAINMENT = 0.8


def _box_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


class _Mask:
    def __init__(self, polygon, mask=None):
        self.area = 0
        if mask is not None and np.any(mask):
            # An occluder can split one person; YOLO and SAM2 may each keep a different largest piece.
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            self.x, self.y, w, h = cv2.boundingRect(mask)
            self.pixels = mask[self.y:self.y + h, self.x:self.x + w]
        elif polygon:
            points = np.asarray(polygon, np.int32)
            self.x, self.y, w, h = cv2.boundingRect(points)
            self.pixels = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self.pixels, [points - np.array([self.x, self.y], np.int32)], 1)
        else:
            return
        self.area = cv2.countNonZero(self.pixels)

    def _shared(self, other):
        if not self.area or not other.area:
            return 0
        x, y = max(self.x, other.x), max(self.y, other.y)
        right = min(self.x + self.pixels.shape[1], other.x + other.pixels.shape[1])
        bottom = min(self.y + self.pixels.shape[0], other.y + other.pixels.shape[0])
        if right <= x or bottom <= y:
            return 0
        a = self.pixels[y-self.y:bottom-self.y, x-self.x:right-self.x]
        b = other.pixels[y-other.y:bottom-other.y, x-other.x:right-other.x]
        return cv2.countNonZero(a & b)

    def iou(self, other):
        intersection = self._shared(other)
        return intersection / (self.area + other.area - intersection) if intersection else 0.0

    def containment(self, other):
        intersection = self._shared(other)
        return intersection / min(self.area, other.area) if intersection else 0.0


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
        # Box of the detection that last held each track: a drifted mask leaves its person there, a neighbour stands elsewhere.
        self.anchors: dict[int, tuple] = {}
        self.confirmer = TrackConfirmer(
            int(config.get("confirm_frames", settings.TRACK_CONFIRM_FRAMES)),
            int(config.get("track_state_ttl_frames", 300)),
            self._remove,
        )

    def _remove(self, track_id):
        self.adapter.backend.remove_object(self.handle, track_id)
        self.misses.pop(track_id, None)
        self.anchors.pop(track_id, None)

    def update(self, frame, ts):
        if self.handle is None:
            raise RuntimeError("tracker session is closed")
        self.frame_index += 1
        backend = self.adapter.backend
        detections = self.adapter.detector.detect(frame)
        tracks = backend.propagate(self.handle, frame)
        # Plain RawTrack fakes carry no mask; Sam2Backend tracks do.
        masks = {t.track_id: _Mask(t.polygon, getattr(t, "mask", None)) for t in tracks}
        found = [_Mask(d.polygon, getattr(d, "mask", None)) for d in detections]
        overlaps = {(index, track_id): mask.iou(other)
                    for index, mask in enumerate(found) for track_id, other in masks.items()}
        # One detection claims one track, best first, so a returning or neighbouring track cannot share it.
        claimed, matched, reanchored, moved = set(), set(), {}, {}
        for (index, track_id), overlap in sorted(overlaps.items(), key=lambda pair: -pair[1]):
            if overlap >= CLAIM_IOU and index not in matched and track_id not in claimed:
                matched.add(index)
                claimed.add(track_id)
                self.anchors[track_id] = detections[index].bbox
        for index, detection in enumerate(detections):
            if index in matched or detection.score < NEW_TRACK_SCORE:
                continue
            overlap = {track_id: found[index].iou(other) for track_id, other in masks.items()}
            if max(overlap.values(), default=0.0) < NEW_TRACK_IOU:
                track_id = backend.add_object(self.handle, detection.bbox)
                self.confirmer.register(self.frame_index, track_id)
            else:
                # Only where the track was last held: a person YOLO missed beside this detection has not drifted.
                drifted = [i for i, value in overlap.items() if value >= NEW_TRACK_IOU and i not in claimed
                           and i in self.anchors and _box_iou(detection.bbox, self.anchors[i]) >= CLAIM_IOU]
                if not drifted:
                    continue
                # The mask is sliding off this person: put the track back on the person instead of adding an ID.
                track_id = max(drifted, key=overlap.get)
                backend.reanchor_object(self.handle, track_id, detection.bbox)
                # A track left on the pixels it drifted onto is its twin, so the duplicate check below must see them.
                reanchored[track_id] = masks[track_id]
                moved[track_id] = detection
            # Later detections of this frame see this track, so one person cannot get a second ID now.
            masks[track_id] = found[index]
            claimed.add(track_id)
            self.anchors[track_id] = detection.bbox
        # D18: track-side misses are bookkeeping only. SAM2 owns the output masks and lifetime observations.
        # Every live object counts, so a frame where SAM2 hides a track's mask is still a miss.
        live = set(self.misses) | set(masks)
        self.unmatched_tracks = live - claimed
        self.misses = {i: self.misses.get(i, 0) + 1 if i in self.unmatched_tracks else 0 for i in live}
        gone = {i for i, count in self.misses.items() if count >= self.person_miss_frames}
        # An unclaimed track on the pixels a re-anchored track drifted onto is its twin; a claimed neighbour
        # or one whose mask still sits on its own anchor (a person YOLO missed) stays.
        # Whole-mask extent, not the largest-piece outline: a neighbour split in two by the person in front
        # still covers its anchor.
        boxes = {i: (m.x, m.y, m.x + m.pixels.shape[1], m.y + m.pixels.shape[0]) for i, m in masks.items() if m.area}
        for drifted in reanchored.values():
            gone.update(i for i in masks if i not in claimed and drifted.containment(masks[i]) >= DUPLICATE_CONTAINMENT
                        and not (i in self.anchors and i in boxes and _box_iou(boxes[i], self.anchors[i]) >= CLAIM_IOU))
        for a, b in combinations(sorted(masks), 2):
            if a in gone or b in gone or masks[a].containment(masks[b]) < DUPLICATE_CONTAINMENT:
                continue
            # Keep the track a detection confirms; the older ID wins only when detections do not decide.
            gone.add(a if b in claimed and a not in claimed else b)
        for track_id in gone:
            self._remove(track_id)
        # A re-anchored track comes out on its detection: the drifted mask may sit on another ID's pixels.
        out = [RawTrack(t.track_id, moved[t.track_id].bbox, moved[t.track_id].polygon, t.score)
               if t.track_id in moved else t for t in tracks if t.track_id not in gone]
        return self.confirmer.observe(self.frame_index, out)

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
        self.anchors.clear()
