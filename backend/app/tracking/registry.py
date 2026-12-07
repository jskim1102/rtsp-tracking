"""Tracker adapter registry.

Future names are deliberately reserved so UI/API slots remain stable, but attempting
to instantiate an unimplemented adapter fails explicitly.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Any

from app.tracking.base import TrackerAdapter
from app.tracking.motip_adapter import MotipAdapter
from app.tracking.sam3_adapter import Sam3Adapter
from app.tracking.samurai_adapter import SamuraiAdapter
from app.tracking.ultralytics_adapter import UltralyticsTrackerAdapter

_RESERVED = ("sam3", "yolo-botsort", "yolo-bytetrack", "motip", "samurai")
_FACTORIES: dict[str, Callable[..., TrackerAdapter]] = {
    "sam3": Sam3Adapter,
    "yolo-botsort": partial(UltralyticsTrackerAdapter, "yolo-botsort"),
    "yolo-bytetrack": partial(UltralyticsTrackerAdapter, "yolo-bytetrack"),
    "motip": MotipAdapter,
    "samurai": SamuraiAdapter,
}
_CAPABILITIES = {
    "sam3": Sam3Adapter.capabilities,
    "yolo-botsort": UltralyticsTrackerAdapter.capabilities,
    "yolo-bytetrack": UltralyticsTrackerAdapter.capabilities,
    "motip": MotipAdapter.capabilities,
    "samurai": SamuraiAdapter.capabilities,
}


def reserved_trackers() -> list[str]:
    return list(_RESERVED)


def available_trackers() -> list[str]:
    return [name for name in _RESERVED if name in _FACTORIES]


def tracker_capabilities(name: str) -> dict[str, bool]:
    capabilities = _CAPABILITIES.get(name)
    if capabilities is None:
        raise ValueError(f"tracker is not available: {name}")
    return dict(capabilities)


def create_tracker(name: str | None = None, **kwargs: Any) -> TrackerAdapter:
    selected = name or os.getenv("TRACKER_DEFAULT") or "sam3"
    if selected not in _RESERVED:
        raise ValueError(f"unregistered tracker: {selected}")
    factory = _FACTORIES.get(selected)
    if factory is None:
        raise NotImplementedError(f"reserved tracker is not implemented: {selected}")
    return factory(**kwargs)
