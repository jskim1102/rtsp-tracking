"""MOTIP person tracking with shared weights and one runtime per camera."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from app import config as app_config
from app.tracking.base import Track
from app.tracking.confirm import RawTrack, TrackConfirmer
from app.inference.models_dir import PRESET_MODELS
from app.tracking.detector import YoloSegDetector, _auto_device

_BACKEND = Path(__file__).resolve().parents[2]
_MODEL = "r50_deformable_detr_motip_dancetrack"


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def _load_model(device, dtype):
    import torch
    import yaml
    from third_party.motip.models.motip import build

    checkpoint = _BACKEND / (os.getenv("MOTIP_CHECKPOINT") or f"weights/motip/{_MODEL}.pth")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MOTIP checkpoint missing: {checkpoint}")
    config_path = _BACKEND / "third_party/motip/configs" / f"{_MODEL}.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["DEVICE"] = device
    model, _ = build(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state["model"])
    return model.eval().to(device=device, dtype=dtype)


class MotipAdapter:
    name = "motip"
    capabilities = {"concept_prompt": False}

    def __init__(self, *, config: dict | None = None):
        import torch

        self._config = dict(config or {})
        self.device = _auto_device(self._config.get("device") or os.getenv("TRACKER_DEVICE", ""))
        fp16 = self._config.get("fp16", app_config.TRACKER_FP16)
        self.dtype = torch.float16 if fp16 and self.device.startswith("cuda") else torch.float32
        self.model = _load_model(self.device, self.dtype)
        # MOTIP's one class is "dancer": on CCTV it also boxes things that are not people.
        self.detector = YoloSegDetector(
            model_name=self._config.get("model") or PRESET_MODELS[0],
            device=self.device,
            conf=0.25,  # a second opinion on MOTIP's own box, so weaker evidence is enough
            imgsz=self._config.get("input_size", app_config.TRACKER_INPUT_SIZE),
        )

    def create_session(self, camera_id: str, config: dict) -> _MotipSession:
        return _MotipSession(self, self._config | config)


class _MotipSession:
    def __init__(self, adapter: MotipAdapter, config: dict):
        self._adapter = adapter
        self._runtime = None
        self._frame_index = 0
        self._people: set[int] = set()
        self._input_size = int(config.get("input_size", app_config.TRACKER_INPUT_SIZE))
        self._confirmer = TrackConfirmer(
            confirm_frames=int(config.get("confirm_frames", app_config.TRACK_CONFIRM_FRAMES)),
            ttl_frames=int(config.get("track_state_ttl_frames", 300)),
            on_expire=lambda _track_id: None,
        )

    def update(self, frame: np.ndarray, ts: float) -> list[Track]:
        import torch
        from torchvision.transforms import functional as F
        from third_party.motip.models.runtime_tracker import RuntimeTracker
        from third_party.motip.utils.nested_tensor import nested_tensor_from_tensor_list

        if self._adapter is None:
            raise RuntimeError("tracker session is closed")
        if self._runtime is None:
            self._runtime = RuntimeTracker(
                self._adapter.model, sequence_hw=frame.shape[:2], assignment_protocol="object-max",
                id_thresh=0.2, dtype=self._adapter.dtype,
            )
        with torch.inference_mode():
            image = F.to_tensor(frame[:, :, ::-1].copy())
            # The demo uses 800 for the short edge. Honor the worker's input-size budget.
            image = F.resize(image, size=self._input_size, max_size=1440)
            image = F.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            image = image.to(device=self._adapter.device, dtype=self._adapter.dtype)
            self._runtime.update(nested_tensor_from_tensor_list([image]))
            result = self._runtime.get_track_results()
            raw = [
                RawTrack(track_id, (round(x), round(y), round(x + w), round(y + h)), None, score)
                for track_id, (x, y, w, h), score in zip(
                    result["id"].tolist(), result["bbox"].tolist(), result["score"].tolist(), strict=True
                )
            ]
        # A track is shown only after YOLO has seen a person on it once. YOLO runs only while
        # some track is still unverified, so a settled scene costs nothing extra.
        self._people &= {track.track_id for track in raw}
        if any(track.track_id not in self._people for track in raw):
            people = [detection.bbox for detection in self._adapter.detector.detect(frame)]
            self._people |= {
                track.track_id for track in raw
                if any(_iou(track.bbox, box) >= 0.5 for box in people)
            }
        raw = [track for track in raw if track.track_id in self._people]
        self._frame_index += 1
        return self._confirmer.observe(self._frame_index, raw)

    def acknowledge_new_tracks(self, track_ids: list[int]) -> None:
        self._confirmer.acknowledge_new_tracks(track_ids)

    def reset(self) -> None:
        if self._adapter is None:
            raise RuntimeError("tracker session is closed")
        self._runtime = None
        self._frame_index = 0
        self._people.clear()
        self._confirmer.reset()

    def close(self) -> None:
        self._runtime = None
        self._adapter = None
        self._confirmer.reset()
