"""Reference implementation of the proposed CT-5 tracker (see schema.py).

Constant-velocity prediction and greedy nearest matching on the ground plane.
No appearance features.
"""

from __future__ import annotations

import numpy as np

from ..schema import TrackerParams

LIGHT = {"moped", "pedestrian"}  # may not be matched to a motor vehicle


class GreedyTracker:
    def __init__(self, params: TrackerParams = TrackerParams()):
        self.p = params
        self.tracks: dict[int, dict] = {}
        self._next = 0

    def update(self, frame: int, pos: np.ndarray, cls: list[str]) -> list[int]:
        """Assign a track ID to every detection of one frame (positions in metres)."""
        for tid in [t for t, k in self.tracks.items() if frame - k["frames"][-1] > self.p.max_age_frames + 1]:
            del self.tracks[tid]
        keys = list(self.tracks)
        out = [-1] * len(pos)
        if keys and len(pos):
            pred = np.array([k["pos"][-1] + k["vel"] * (frame - k["frames"][-1]) for k in self.tracks.values()])
            cost = np.linalg.norm(pred[:, None, :] - pos[None, :, :], axis=2)
            light_t = np.array([k["cls"] in LIGHT for k in self.tracks.values()])
            light_d = np.array([c in LIGHT for c in cls])
            cost[light_t[:, None] != light_d[None, :]] = np.inf
            t_idx, d_idx = np.nonzero(cost <= self.p.match_gate_m)
            used = set()
            for n in np.argsort(cost[t_idx, d_idx]):
                t, d = int(t_idx[n]), int(d_idx[n])
                if t not in used and out[d] < 0:
                    out[d] = keys[t]
                    used.add(t)
        for d in range(len(pos)):
            if out[d] < 0:
                out[d] = self._next
                self._next += 1
                self.tracks[out[d]] = {"frames": [], "pos": [], "vel": np.zeros(2), "cls": cls[d]}
            k = self.tracks[out[d]]
            k["frames"] = (k["frames"] + [frame])[-self.p.velocity_window:]
            k["pos"] = (k["pos"] + [pos[d]])[-self.p.velocity_window:]
            if len(k["frames"]) > 1:
                t = np.array(k["frames"], float)
                t -= t.mean()
                k["vel"] = t @ np.array(k["pos"]) / (t @ t)  # metres per frame
        return out
