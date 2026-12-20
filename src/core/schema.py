"""Typed contract for CT-2 (spatial representation, conflict) and CT-5 (tracking).

PROPOSAL: numbers below are starting values, not measured or tuned.
Frames: image pixels (px) -> ground plane (metres) through one homography per video.
"""

from __future__ import annotations

from dataclasses import dataclass

# (length, width) in metres, assumed per class; used instead of the detector box size.
FOOTPRINT_M: dict[str, tuple[float, float]] = {
    "car": (4.5, 1.8),
    "van": (4.8, 1.9),
    "truck": (8.0, 2.5),
    "bus": (11.0, 2.5),
    "trailer": (14.0, 2.5),
    "tricycle": (2.8, 1.3),
    "moped": (1.8, 0.7),
    "pedestrian": (0.5, 0.5),
}


@dataclass(frozen=True)
class Calibration:
    video_id: str
    # Row-major 3x3 homography: full-resolution image px -> ground metres.
    H_img_to_ground: tuple[float, float, float, float, float, float, float, float, float]


@dataclass(frozen=True)
class Detection:
    frame_id: int
    cls: str  # key of FOOTPRINT_M
    conf: float
    xyxy_px: tuple[float, float, float, float]  # axis-aligned, full resolution


@dataclass(frozen=True)
class TrackState:
    track_id: int
    cls: str
    frame_id: int
    t_s: float  # video time, never wall-clock time
    pos_m: tuple[float, float]  # box centre on the ground plane
    vel_mps: tuple[float, float]  # least-squares slope over velocity_window frames
    heading_rad: float  # from velocity; held at the last value when slow
    hits: int
    missed: int  # 0 = detected this frame, >0 = predicted only


@dataclass(frozen=True)
class ConflictEvent:
    frame_id: int
    id_a: int  # id_a < id_b
    id_b: int
    ttc_s: float | None
    closing_mps: float | None
    point_m: tuple[float, float]  # midpoint of the two centres at predicted contact
    probability: float | None = None  # ConflictNet score; not a TTC measurement


@dataclass(frozen=True)
class ConflictParams:
    ttc_max_s: float = 2.0
    dgt_max_s: float = 1.5  # Dynamic Gap Time threshold for crossing paths
    closing_min_mps: float = 1.0
    stop_speed_mps: float = 1.0  # skip a pair when both are slower (queues, parked mopeds)
    pregate_m: float = 30.0  # centre distance beyond which a pair is not evaluated
    persist_hits: int = 2  # emit when a pair is flagged persist_hits times ...
    persist_window: int = 5  # ... within the last persist_window frames
    min_hits: int = 5  # ignore tracks too young to have a velocity


@dataclass(frozen=True)
class TrackerParams:
    velocity_window: int = 5  # frames (0.5 s at 10 FPS)
    heading_min_speed_mps: float = 0.5
    match_gate_m: float = 2.5  # predicted position to detection
    max_age_frames: int = 30  # keep predicting through occlusion for 3 s
    # A box smaller than this share of the track's median area (pole, image edge)
    # does not update position or velocity. 0 disables the check.
    min_area_ratio: float = 0.0
    # Kalman filter 
    high_conf_th: float = 0.25 
    low_conf_th: float = 0.10
