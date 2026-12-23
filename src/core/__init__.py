"""Core tracking and conflict-detection package exports and tracker factory."""

from __future__ import annotations

from .schema import TrackerParams
from .tracker import BaseTracker, ByteTrackTracker, GreedyTracker, KalmanTracker

TRACKER_REGISTRY: dict[str, type[BaseTracker]] = {
    "greedy": GreedyTracker,
    "kalman": KalmanTracker,
    "bytetrack": ByteTrackTracker,
}


def create_tracker(mode: str = "greedy", params: TrackerParams = TrackerParams()) -> BaseTracker:
    """Instantiate a registered ground-plane tracker by mode name."""
    if mode not in TRACKER_REGISTRY:
        raise ValueError(f"Unsupported tracker mode: {mode}. Choose from {sorted(TRACKER_REGISTRY)}")
    return TRACKER_REGISTRY[mode](params)


__all__ = [
    "BaseTracker",
    "ByteTrackTracker",
    "GreedyTracker",
    "KalmanTracker",
    "TRACKER_REGISTRY",
    "TrackerParams",
    "create_tracker",
]
