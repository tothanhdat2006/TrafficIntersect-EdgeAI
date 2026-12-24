"""Reference implementation of the proposed CT-5 tracker (see schema.py).

Constant-velocity prediction and greedy nearest matching on the ground plane.
No appearance features.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from ..schema import TrackerParams

LIGHT = {"moped", "pedestrian"}  # may not be matched to a motor vehicle

class BaseTracker(ABC):
    """Shared contract (Strategy interface) for all ground-plane trackers."""

    def __init__(self, params: TrackerParams = TrackerParams()):
        self.p = params
        # Active tracks keyed by track_id: {frames, pos, vel, cls}
        self.tracks: dict[int, dict] = {}
        self._next = 0  # Monotonic counter for assigning new track IDs

    def _prune_stale(self, frame: int) -> None:
        stale = [
            tid for tid, k in self.tracks.items()
            if frame - k["frames"][-1] > self.p.max_age_frames + 1
        ]
        for tid in stale:
            del self.tracks[tid]

    @abstractmethod
    def update(
        self,
        frame: int,
        pos: np.ndarray,
        cls: list[str],
        confs: np.ndarray | None = None,
    ) -> list[int]:
        """Assign a track ID per detection (-1 if unmatched)."""
        raise NotImplementedError


class GreedyTracker(BaseTracker):
    def update(
        self,
        frame: int,
        pos: np.ndarray,
        cls: list[str],
        confs: np.ndarray | None = None,
    ) -> list[int]:
        """Assign a track ID to every detection of one frame (positions in metres)."""
        # 1. Prune tracks unseen for longer than max_age_frames + 1
        self._prune_stale(frame)

        keys = list(self.tracks)  # Ordered track IDs aligned with matrix rows
        out = [-1] * len(pos)     # Assigned track_id per detection (-1 = unmatched)

        if keys and len(pos):
            # 2. Constant-velocity prediction: p_last + v * delta_frames
            pred = np.array([k["pos"][-1] + k["vel"] * (frame - k["frames"][-1]) for k in self.tracks.values()])
            # Pairwise Euclidean distance matrix (num_tracks, num_dets) in metres
            cost = np.linalg.norm(pred[:, None, :] - pos[None, :, :], axis=2)

            # 3. Class gate: block matching between LIGHT (moped/pedestrian) and motor vehicles
            light_t = np.array([k["cls"] in LIGHT for k in self.tracks.values()])
            light_d = np.array([c in LIGHT for c in cls])
            cost[light_t[:, None] != light_d[None, :]] = np.inf

            # 4. Greedy nearest-neighbour matching within match_gate_m (smallest distance first)
            t_idx, d_idx = np.nonzero(cost <= self.p.match_gate_m)
            used = set()  # Track row indices already assigned in this frame
            for n in np.argsort(cost[t_idx, d_idx]):
                t, d = int(t_idx[n]), int(d_idx[n])
                if t not in used and out[d] < 0:
                    out[d] = keys[t]
                    used.add(t)

        # 5. Spawn new tracks for unmatched detections and update history/velocity
        for d in range(len(pos)):
            if out[d] < 0:
                out[d] = self._next
                self._next += 1
                self.tracks[out[d]] = {"frames": [], "pos": [], "vel": np.zeros(2), "cls": cls[d]}
            k = self.tracks[out[d]]
            # Keep only the most recent velocity_window observations
            k["frames"] = (k["frames"] + [frame])[-self.p.velocity_window:]
            k["pos"] = (k["pos"] + [pos[d]])[-self.p.velocity_window:]
            # Ordinary least-squares slope: vel = cov(t, pos) / var(t) (metres/frame)
            if len(k["frames"]) > 1:
                t = np.array(k["frames"], float)
                t -= t.mean()
                k["vel"] = t @ np.array(k["pos"]) / (t @ t)  # metres per frame
        return out


class KalmanTracker(BaseTracker):
    def __init__(self, params: TrackerParams = TrackerParams()):
        """
        Kalman filter use (x, y, v_x, v_y) where:
            (x, y) is box center position
            (v_x, v_y) are rate of change relative to x and y
        Note: 
            We currently project detections onto the ground plane via Homography.
            Therefore the car won't change in size
            and we would omit the s (size of object), s' (change relative to s) 
            and r (ratio between width/height) parameter        
        """
        super().__init__(params)
        # Observation matrix H: trim v_x and v_y
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)
        # Measurement noise R
        std_a = std_b = 0.15 # guessed covariance values
        self.R = np.diag([std_a**2, std_b**2])
        # Process noise Q
        self.Q = np.diag([0.05**2, 0.05**2, 0.25**2, 0.25**2]) # guessed covariance values
        self.P_init = np.diag([1.0, 1.0, 10.0, 10.0]) # guessed uncertainty value (updatable)

    def _predict(self, x: np.ndarray, P: np.ndarray, num_passed_frames: float):
        """
        Args:
            x (np.ndarray): current params
            P (np.ndarray): expectation of error (E[e @ e.T] with e = x - x_pred)
            num_passed_frames (float): number of frame passed since the last time
        """
        F = np.eye(4, dtype=float)
        F[0, 2] = F[1, 3] = num_passed_frames
        x_pred = F @ x
        P_pred = F @ P @ F.T + self.Q * num_passed_frames
        return x_pred, P_pred

    def _correct(self, x_pred: np.ndarray, P_pred: np.ndarray, z: np.ndarray):
        # intermediate values
        y = z - self.H @ x_pred # error
        S = self.H @ P_pred @ self.H.T + self.R # combined uncertainty
        # Kalman Gain
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        
        x_new = x_pred + K @ y
        P_new = (np.eye(4) - K @ self.H) @ P_pred
        return x_new, P_new

    def _match_and_update(self, frame: int, tracks: list[int], pos: np.ndarray, cls: list[str]) -> list[int]:
        """Match `tracks` against `pos`/`cls`, update matched tracks in place, return track ID per det (-1 = unmatched)."""
        out = [-1] * len(pos)
        if not (tracks and len(pos)):
            return out

        all_preds = {}
        preds_xy = []
        for tid in tracks:
            k = self.tracks[tid]
            dt = frame - k["frames"][-1]
            x_pred, P_pred = self._predict(k["x"], k["P"], dt)
            all_preds[tid] = (x_pred, P_pred)
            preds_xy.append(x_pred[:2])
        preds_xy = np.array(preds_xy)

        cost = np.linalg.norm(preds_xy[:, None, :] - pos[None, :, :], axis=2)
        pred_light = np.array([self.tracks[tid]["cls"] in LIGHT for tid in tracks])
        det_light = np.array([c in LIGHT for c in cls])
        cost[pred_light[:, None] != det_light[None, :]] = 1e6
        # Gate before Hungarian solving so out-of-gate pairs cannot distort valid matches
        cost[cost > self.p.match_gate_m] = 1e6

        from scipy.optimize import linear_sum_assignment

        row_inds, col_inds = linear_sum_assignment(cost)
        for row, col in zip(row_inds, col_inds):
            if cost[row, col] > self.p.match_gate_m:
                continue
            tid = tracks[row]
            out[col] = tid
            x_pred, P_pred = all_preds[tid]
            x_new, P_new = self._correct(x_pred, P_pred, pos[col])
            k = self.tracks[tid]
            k["x"], k["P"] = x_new, P_new
            k["vel"] = x_new[2:4]
            k["frames"] = (k["frames"] + [frame])[-self.p.velocity_window:]
            k["pos"] = (k["pos"] + [pos[col]])[-self.p.velocity_window:]
        return out

    def update(
        self,
        frame: int,
        pos: np.ndarray,
        cls: list[str],
        confs: np.ndarray | None = None,
    ) -> list[int]:
        self._prune_stale(frame)

        tracks = list(self.tracks)  # Ordered track IDs aligned with matrix rows
        out = self._match_and_update(frame, tracks, pos, cls)

        # Spawn new tracks for unmatched detections
        for i in range(len(pos)):
            if out[i] < 0:
                tid = self._next
                self._next += 1
                out[i] = tid
                self.tracks[tid] = {
                    "frames": [frame],
                    "pos": [pos[i]],
                    "vel": np.zeros(2, dtype=float),
                    "cls": cls[i],
                    "x": np.array([pos[i, 0], pos[i, 1], 0.0, 0.0], dtype=float),
                    "P": self.P_init.copy(),
                }
        return out


class ByteTrackTracker(KalmanTracker):
    def __init__(self, params: TrackerParams = TrackerParams()):
        super().__init__(params)

    def update(self, frame: int, pos: np.ndarray, cls: list[str], confs: np.ndarray | None = None) -> list[int]:
        if confs is None:
            return super().update(frame, pos, cls)

        high_idx = np.flatnonzero(confs >= self.p.high_conf_th)
        low_idx = np.flatnonzero((confs >= self.p.low_conf_th) & (confs < self.p.high_conf_th))
        high_pos, high_cls = pos[high_idx], [cls[i] for i in high_idx]
        low_pos, low_cls = pos[low_idx], [cls[i] for i in low_idx]

        prev_keys = set(self.tracks)
        high_out = super().update(frame, high_pos, high_cls) # Stage 1, update and spawn for high conf matches only

        unmatched_keys = [tid for tid in prev_keys if tid in self.tracks and self.tracks[tid]["frames"][-1] != frame]
        low_out = self._match_and_update(frame, unmatched_keys, low_pos, low_cls)  # Stage 2, no spawn

        out = [-1] * len(pos)
        for idx, tid in zip(high_idx, high_out):
            out[idx] = tid
        for idx, tid in zip(low_idx, low_out):
            out[idx] = tid
        return out
