"""YOLO-seg with per-camera BoT-SORT or ByteTrack state."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from app import config as app_config
from app.inference.models_dir import PRESET_MODELS
from app.tracking.base import Track
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.tracking.detector import Detection, YoloSegDetector

_KINDS = {
    "yolo-botsort": "botsort.yaml",
    "yolo-bytetrack": "bytetrack.yaml",
}
_TRACKER_ID_LOCK = threading.RLock()
_DUPLICATE_IOA = 0.8


def _ioa(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over the smaller box's area."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller


def _drop_contained_duplicates(raw: list[RawTrack]) -> list[RawTrack]:
    # Ultralytics hands out IDs in birth order, so the larger ID is the shorter-lived track.
    kept: list[RawTrack] = []
    for item in sorted(raw, key=lambda value: value.track_id):
        if all(_ioa(item.bbox, other.bbox) < _DUPLICATE_IOA for other in kept):
            kept.append(item)
    kept_ids = {item.track_id for item in kept}
    return [item for item in raw if item.track_id in kept_ids]


def _default_tracker_factory(kind: str) -> Any:
    from ultralytics.trackers import BOTSORT, BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(_KINDS[kind])))
    tracker_type = BOTSORT if kind == "yolo-botsort" else BYTETracker
    return tracker_type(args=cfg, frame_rate=30)


class _NativeIdCounter:
    """Isolate Ultralytics' process-global BaseTrack counter per camera session."""

    def __init__(self) -> None:
        self.value = 0

    @contextmanager
    def use(self) -> Iterator[None]:
        from ultralytics.trackers.basetrack import BaseTrack

        with _TRACKER_ID_LOCK:
            previous = BaseTrack._count
            BaseTrack._count = self.value
            try:
                yield
            finally:
                self.value = BaseTrack._count
                BaseTrack._count = previous

    def reset(self) -> None:
        self.value = 0


class _TrackerDetections:
    """Minimal Boxes-compatible input consumed by Ultralytics trackers."""

    def __init__(self, detections: list[Detection]) -> None:
        self.xyxy = np.asarray([item.bbox for item in detections], dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray([item.score for item in detections], dtype=np.float32)
        self.cls = np.zeros(len(detections), dtype=np.float32)
        self.xywh = self.xyxy.copy()
        if len(self.xywh):
            self.xywh[:, 2:] -= self.xywh[:, :2]
            self.xywh[:, :2] += self.xywh[:, 2:] / 2

    @classmethod
    def _from_arrays(
        cls,
        xyxy: np.ndarray,
        xywh: np.ndarray,
        conf: np.ndarray,
        classes: np.ndarray,
    ) -> _TrackerDetections:
        value = object.__new__(cls)
        value.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        value.xywh = np.asarray(xywh, dtype=np.float32).reshape(-1, 4)
        value.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        value.cls = np.asarray(classes, dtype=np.float32).reshape(-1)
        return value

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index: Any) -> _TrackerDetections:
        return self._from_arrays(
            self.xyxy[index],
            self.xywh[index],
            self.conf[index],
            self.cls[index],
        )


class _UltralyticsSession:
    def __init__(
        self,
        *,
        kind: str,
        detector: YoloSegDetector,
        tracker_factory: Callable[[], Any],
        confirm_frames: int,
        ttl_frames: int,
        isolate_native_ids: bool,
    ) -> None:
        self._kind = kind
        self._detector = detector
        self._tracker_factory = tracker_factory
        self._id_counter = _NativeIdCounter() if isolate_native_ids else None
        self._tracker = self._new_tracker()
        self._confirmed_ids: set[int] = set()
        self._confirmer = TrackConfirmer(
            confirm_frames=confirm_frames,
            ttl_frames=ttl_frames,
            on_expire=self._confirmed_ids.discard,
        )
        self._frame_index = 0
        self._closed = False

    def _new_tracker(self) -> Any:
        if self._id_counter is None:
            return self._tracker_factory()
        with self._id_counter.use():
            return self._tracker_factory()

    def _update_tracker(
        self,
        detections: _TrackerDetections,
        frame: np.ndarray,
    ) -> np.ndarray:
        def update() -> Any:
            if self._kind == "yolo-botsort":
                return self._tracker.update(detections, img=frame)
            return self._tracker.update(detections)

        if self._id_counter is None:
            output = update()
        else:
            with self._id_counter.use():
                output = update()
        array = np.asarray(output, dtype=np.float32)
        if array.size == 0:
            return np.empty((0, 8), dtype=np.float32)
        return array.reshape(1, -1) if array.ndim == 1 else array

    def _detection_rows(self, conf: np.ndarray, score: np.float32) -> np.ndarray:
        # The tracker's returned index counts within the high- or low-score list it split detections into.
        args = getattr(self._tracker, "args", None)
        if args is None:
            return np.arange(len(conf))
        high = args.track_high_thresh
        if score >= high:
            return np.flatnonzero(conf >= high)
        return np.flatnonzero((conf > args.track_low_thresh) & (conf < high))

    def _retire_native_tracks(self, track_ids: set[int]) -> None:
        # A duplicate left alive in the tracker later takes the person's box under a new ID.
        stracks = getattr(self._tracker, "tracked_stracks", None)
        if not track_ids or stracks is None:
            return
        for strack in stracks:
            if strack.track_id in track_ids:
                strack.mark_removed()
                self._tracker.removed_stracks.append(strack)
        self._tracker.tracked_stracks = [s for s in stracks if s.track_id not in track_ids]

    def update(self, frame: np.ndarray, ts: float) -> list[Track]:
        if self._closed:
            raise RuntimeError("tracker session is closed")
        detections = self._detector.detect(frame)
        tracker_input = _TrackerDetections(detections)
        tracker_output = self._update_tracker(tracker_input, frame)
        raw: list[RawTrack] = []
        for row in tracker_output:
            if len(row) < 8:
                continue
            rows = self._detection_rows(tracker_input.conf, row[5])
            detection_index = int(row[-1])
            if detection_index < 0 or detection_index >= len(rows):
                continue
            detection = detections[rows[detection_index]]
            raw.append(
                RawTrack(
                    track_id=int(row[4]),
                    bbox=tuple(int(round(float(value))) for value in row[:4]),
                    polygon=detection.polygon,
                    score=float(row[5]),
                )
            )
        self._frame_index += 1
        kept = _drop_contained_duplicates(raw)
        dropped_ids = {item.track_id for item in raw} - {item.track_id for item in kept}
        # A confirmed person briefly inside another's box keeps their ID for when they step out.
        self._retire_native_tracks(dropped_ids - self._confirmed_ids)
        # Hidden confirmed IDs are still on screen, so their TTL must not run out.
        for track_id in dropped_ids & self._confirmed_ids:
            self._confirmer.register(self._frame_index, track_id)
        tracks = self._confirmer.observe(self._frame_index, kept)
        self._confirmed_ids.update(track.track_id for track in tracks)
        return tracks

    def acknowledge_new_tracks(self, track_ids: list[int]) -> None:
        if not self._closed:
            self._confirmer.acknowledge_new_tracks(track_ids)

    def reset(self) -> None:
        if self._closed:
            raise RuntimeError("tracker session is closed")
        if self._id_counter is not None:
            self._id_counter.reset()
        self._tracker = self._new_tracker()
        self._confirmer.reset()
        self._confirmed_ids.clear()
        self._frame_index = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._tracker = None
        self._confirmer.reset()


class UltralyticsTrackerAdapter:
    capabilities = {"concept_prompt": False}

    def __init__(
        self,
        kind: str,
        *,
        detector: YoloSegDetector | None = None,
        tracker_factory: Callable[[], Any] | None = None,
        confirm_frames: int | None = None,
        config: dict | None = None,
    ) -> None:
        if kind not in _KINDS:
            raise ValueError(f"unsupported ultralytics tracker: {kind}")
        self.name = kind
        self._kind = kind
        self._config = dict(config or {})
        self._confirm_frames = (
            app_config.TRACK_CONFIRM_FRAMES
            if confirm_frames is None
            else max(1, int(confirm_frames))
        )
        if detector is None:
            detector = YoloSegDetector(
                model_name=str(self._config.get("model") or PRESET_MODELS[0]),
                device=str(
                    self._config.get("device")
                    or os.getenv("TRACKER_DEVICE")
                    or app_config.TRACKER_DEVICE
                ),
                conf=float(
                    self._config.get("detector_conf")
                    or app_config.DETECTOR_CONF
                ),
                imgsz=int(
                    self._config.get("input_size")
                    or app_config.TRACKER_INPUT_SIZE
                ),
            )
        self._detector = detector
        self.device = str(getattr(detector, "device", ""))
        self._tracker_factory = tracker_factory or (
            lambda: _default_tracker_factory(self._kind)
        )
        self._isolate_native_ids = tracker_factory is None

    def create_session(self, camera_id: str, config: dict) -> _UltralyticsSession:
        session_config = dict(self._config)
        session_config.update(config)
        return _UltralyticsSession(
            kind=self._kind,
            detector=self._detector,
            tracker_factory=self._tracker_factory,
            confirm_frames=self._confirm_frames,
            ttl_frames=int(session_config.get("track_state_ttl_frames", 300)),
            isolate_native_ids=self._isolate_native_ids,
        )
