"""End-to-end integration pipeline: YOLO26 Detection -> Tracker -> ConflictEvent."""

from __future__ import annotations

import time
from collections import defaultdict, deque

import numpy as np

from src.evaluation_report import ProcessLatency

from .conflict import find_conflicts, find_conflicts_with_dgt
from .conflict_net import ConflictNetPredictor, compute_pair_step_features
from .schema import (
    Calibration,
    ConflictEvent,
    ConflictParams,
    Detection,
    TrackerParams,
)
from .tracker import GreedyTracker

COCO_TO_FLUID: dict[str, str] = {
    "person": "pedestrian",
    "bicycle": "moped",
    "motorcycle": "moped",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
}


def project_centers_to_ground(
    boxes_xyxy: np.ndarray, calib: Calibration
) -> np.ndarray:
    """Project bbox centres (px) to ground plane (metres) via homography."""
    if len(boxes_xyxy) == 0:
        return np.empty((0, 2), dtype=np.float64)
    cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) * 0.5
    cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) * 0.5
    pts = np.stack([cx, cy, np.ones_like(cx)], axis=1)
    H = np.asarray(calib.H_img_to_ground, dtype=np.float64).reshape(3, 3)
    proj = pts @ H.T
    return proj[:, :2] / proj[:, 2:3]


class IntersectionPipeline:
    """Runs tracking + conflict detection on per-frame Detection lists."""

    def __init__(
        self,
        calib: Calibration,
        video_fps: float = 10.0,
        tracker_params: TrackerParams = TrackerParams(),
        conflict_params: ConflictParams = ConflictParams(),
        mode: str = "ttc",
        conflict_net: ConflictNetPredictor | None = None,
    ) -> None:
        if mode not in {"ttc", "ttc_dgt", "conflict_net"}:
            raise ValueError(f"Unsupported conflict mode: {mode}")
        self.calib = calib
        self.video_fps = video_fps
        self.tracker = GreedyTracker(tracker_params)
        self.conflict_params = conflict_params
        self.mode = mode
        self.conflict_net = conflict_net
        self.last_track_ids: list[int] = []
        self._last_heading: dict[int, float] = {}
        self._area_hist: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=30))
        self._pair_history: dict[tuple[int, int], deque[bool]] = defaultdict(
            lambda: deque(maxlen=conflict_params.persist_window)
        )

    def step(
        self,
        frame_id: int,
        detections: list[Detection],
        latency_detect_ms: float = 0.0,
        latency_nms_ms: float = 0.0,
    ) -> tuple[list[ConflictEvent], ProcessLatency]:
        """Process one frame of detections and return ConflictEvents + ProcessLatency."""
        t_trk0 = time.perf_counter()
        if detections:
            boxes = np.array([d.xyxy_px for d in detections], dtype=np.float64)
            cls_list = [d.cls for d in detections]
            pos_m = project_centers_to_ground(boxes, self.calib)
        else:
            cls_list = []
            pos_m = np.empty((0, 2), dtype=np.float64)

        track_ids = self.tracker.update(frame_id, pos_m, cls_list)
        self.last_track_ids = track_ids
        for d, tid in zip(detections, track_ids):
            x1, y1, x2, y2 = d.xyxy_px
            self._area_hist[tid].append(max(0.0, (x2 - x1) * (y2 - y1)))
        t_trk1 = time.perf_counter()

        t_cnf0 = t_trk1
        events = self._evaluate_conflicts(frame_id, track_ids, pos_m, cls_list)
        t_cnf1 = time.perf_counter()

        latency = ProcessLatency(
            latency_detect=latency_detect_ms,
            latency_nms=latency_nms_ms,
            latency_tracking=(t_trk1 - t_trk0) * 1000.0,
            latency_conflict_process=(t_cnf1 - t_cnf0) * 1000.0,
        )
        return events, latency

    def _evaluate_conflicts(
        self,
        frame_id: int,
        track_ids: list[int],
        pos_m: np.ndarray,
        cls_list: list[str],
    ) -> list[ConflictEvent]:
        eligible_idx: list[int] = []
        vel_mps_list: list[np.ndarray] = []
        headings: list[float] = []

        for idx, tid in enumerate(track_ids):
            trk = self.tracker.tracks[tid]
            if len(trk["frames"]) < self.conflict_params.min_hits:
                continue
            v_mps = trk["vel"] * self.video_fps
            speed = float(np.hypot(v_mps[0], v_mps[1]))
            if speed >= self.tracker.p.heading_min_speed_mps:
                hdg = float(np.arctan2(v_mps[1], v_mps[0]))
                self._last_heading[tid] = hdg
            else:
                hdg = self._last_heading.get(tid, 0.0)
            eligible_idx.append(idx)
            vel_mps_list.append(v_mps)
            headings.append(hdg)

        if len(eligible_idx) < 2:
            return []

        sub_pos = pos_m[eligible_idx]
        sub_vel = np.asarray(vel_mps_list, dtype=np.float64)
        sub_hdg = np.asarray(headings, dtype=np.float64)
        sub_cls = [cls_list[i] for i in eligible_idx]
        sub_tids = [track_ids[i] for i in eligible_idx]

        hit_map: dict[tuple[int, int], tuple[float, float, tuple[float, float]]] = {}
        if self.mode == "conflict_net" and self.conflict_net is not None:
            cand_pairs, cand_feats, cand_mid = [], [], {}
            for a_i in range(len(sub_tids)):
                for b_i in range(a_i + 1, len(sub_tids)):
                    dist = float(np.hypot(sub_pos[b_i][0] - sub_pos[a_i][0], sub_pos[b_i][1] - sub_pos[a_i][1]))
                    if dist >= self.conflict_params.pregate_m:
                        continue
                    ta, tb = sub_tids[a_i], sub_tids[b_i]
                    ar_a = self._area_hist[ta][-1] / max(float(np.median(self._area_hist[ta])), 1.0) if self._area_hist[ta] else 1.0
                    ar_b = self._area_hist[tb][-1] / max(float(np.median(self._area_hist[tb])), 1.0) if self._area_hist[tb] else 1.0
                    pair = (min(ta, tb), max(ta, tb))
                    cand_pairs.append(pair)
                    cand_feats.append(compute_pair_step_features(sub_pos[a_i], sub_vel[a_i], sub_hdg[a_i], ar_a, sub_pos[b_i], sub_vel[b_i], sub_hdg[b_i], ar_b))
                    cand_mid[pair] = (float((sub_pos[a_i][0] + sub_pos[b_i][0]) * 0.5), float((sub_pos[a_i][1] + sub_pos[b_i][1]) * 0.5))
            for ta, tb, prob in self.conflict_net.score_pairs(cand_pairs, cand_feats):
                hit_map[(ta, tb)] = (1.0 - prob, prob, cand_mid[(ta, tb)])
        else:
            fn = find_conflicts_with_dgt if self.mode == "ttc_dgt" else find_conflicts
            hits = fn(sub_pos, sub_vel, sub_hdg, sub_cls, self.conflict_params)
            for i, j, ttc_s, closing_mps in hits:
                tid_a, tid_b = sub_tids[i], sub_tids[j]
                pos_a, pos_b = sub_pos[i] + sub_vel[i] * ttc_s, sub_pos[j] + sub_vel[j] * ttc_s
                pt = (float((pos_a[0] + pos_b[0]) * 0.5), float((pos_a[1] + pos_b[1]) * 0.5))
                pair = (min(tid_a, tid_b), max(tid_a, tid_b))
                hit_map[pair] = (ttc_s, closing_mps, pt)

        # Update persistence window for all active eligible pairs
        events: list[ConflictEvent] = []
        for a_idx in range(len(sub_tids)):
            for b_idx in range(a_idx + 1, len(sub_tids)):
                pair = (min(sub_tids[a_idx], sub_tids[b_idx]), max(sub_tids[a_idx], sub_tids[b_idx]))
                is_hit = pair in hit_map
                self._pair_history[pair].append(is_hit)
                if is_hit and sum(self._pair_history[pair]) >= self.conflict_params.persist_hits:
                    ttc_s, closing_mps, pt = hit_map[pair]
                    events.append(
                        ConflictEvent(
                            frame_id=frame_id,
                            id_a=pair[0],
                            id_b=pair[1],
                            ttc_s=ttc_s,
                            closing_mps=closing_mps,
                            point_m=pt,
                        )
                    )
        return events
