"""ConflictNet: NPU-safe lightweight 1D-CNN/MLP conflict predictor (Level 3).

Input tensor shape is fixed at (MAX_PAIRS=32, NUM_FEATURES=12, 1, WINDOW_T=5)
so it compiles cleanly to QNN DLC on Arduino VENTUNO Q with zero dynamic shapes.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

MAX_PAIRS = 32
WINDOW_T = 5
NUM_FEATURES = 12


def compute_pair_step_features(
    pos_a: np.ndarray,
    vel_a: np.ndarray,
    hdg_a: float,
    area_ratio_a: float,
    pos_b: np.ndarray,
    vel_b: np.ndarray,
    hdg_b: float,
    area_ratio_b: float,
) -> np.ndarray:
    """Compute 12 translation- and rotation-invariant features for one pair (A, B)."""
    dx, dy = float(pos_b[0] - pos_a[0]), float(pos_b[1] - pos_a[1])
    c, s = float(np.cos(-hdg_a)), float(np.sin(-hdg_a))
    dx_loc = c * dx - s * dy
    dy_loc = s * dx + c * dy
    dist = float(np.hypot(dx, dy))

    dvx, dvy = float(vel_b[0] - vel_a[0]), float(vel_b[1] - vel_a[1])
    dvx_loc = c * dvx - s * dvy
    dvy_loc = s * dvx + c * dvy
    closing = -(dx * dvx + dy * dvy) / (dist + 1e-6)

    d_theta = float(hdg_b - hdg_a)
    sp_a = float(np.hypot(vel_a[0], vel_a[1]))
    sp_b = float(np.hypot(vel_b[0], vel_b[1]))
    return np.array(
        [
            dx_loc / 30.0,
            dy_loc / 30.0,
            dist / 30.0,
            dvx_loc / 15.0,
            dvy_loc / 15.0,
            closing / 15.0,
            float(np.cos(d_theta)),
            float(np.sin(d_theta)),
            sp_a / 15.0,
            sp_b / 15.0,
            float(np.clip(area_ratio_a, 0.0, 2.0)),
            float(np.clip(area_ratio_b, 0.0, 2.0)),
        ],
        dtype=np.float32,
    )


def compute_pair_features_batch(
    pos_a: np.ndarray, vel_a: np.ndarray, hdg_a: np.ndarray, area_ratio_a: np.ndarray,
    pos_b: np.ndarray, vel_b: np.ndarray, hdg_b: np.ndarray, area_ratio_b: np.ndarray,
) -> np.ndarray:
    """Vectorized compute_pair_step_features for N pairs at once -> float32 array of shape (N, 12)."""
    pos_a, vel_a = np.asarray(pos_a, dtype=np.float64), np.asarray(vel_a, dtype=np.float64)
    pos_b, vel_b = np.asarray(pos_b, dtype=np.float64), np.asarray(vel_b, dtype=np.float64)
    hdg_a, hdg_b = np.asarray(hdg_a, dtype=np.float64), np.asarray(hdg_b, dtype=np.float64)
    dx, dy = pos_b[:, 0] - pos_a[:, 0], pos_b[:, 1] - pos_a[:, 1]
    c, s = np.cos(-hdg_a), np.sin(-hdg_a)
    dist = np.hypot(dx, dy)
    dvx, dvy = vel_b[:, 0] - vel_a[:, 0], vel_b[:, 1] - vel_a[:, 1]
    closing = -(dx * dvx + dy * dvy) / (dist + 1e-6)
    d_theta = hdg_b - hdg_a
    sp_a, sp_b = np.hypot(vel_a[:, 0], vel_a[:, 1]), np.hypot(vel_b[:, 0], vel_b[:, 1])
    return np.stack(
        [
            (c * dx - s * dy) / 30.0,
            (s * dx + c * dy) / 30.0,
            dist / 30.0,
            (c * dvx - s * dvy) / 15.0,
            (s * dvx + c * dvy) / 15.0,
            closing / 15.0,
            np.cos(d_theta),
            np.sin(d_theta),
            sp_a / 15.0,
            sp_b / 15.0,
            np.clip(np.asarray(area_ratio_a, dtype=np.float64), 0.0, 2.0),
            np.clip(np.asarray(area_ratio_b, dtype=np.float64), 0.0, 2.0),
        ],
        axis=1,
    ).astype(np.float32)


def build_conflict_net():
    """Build PyTorch ConflictNet using only NPU-safe 4D Conv2d + Linear ops."""
    import torch
    import torch.nn as nn

    class ConflictNet(nn.Module):
        def __init__(self, in_ch: int = NUM_FEATURES) -> None:
            super().__init__()
            self.temporal = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=(1, 3), padding=(0, 1)),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=(1, 3), padding=(0, 1)),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.temporal(x))  # logits (B, 1)

    return ConflictNet()


class ConflictNetPredictor:
    """Wraps ONNX Runtime or custom callable to score up to MAX_PAIRS=32 candidate pairs."""

    def __init__(self, model_path: str | Path | None = None, infer_fn: Callable[[np.ndarray], np.ndarray] | None = None, prob_th: float = 0.5) -> None:
        self.prob_th = prob_th
        self._pair_buf: dict[tuple[int, int], deque[np.ndarray]] = {}
        self._infer_fn = infer_fn
        self._sess = None
        self._inp_name = ""

        if model_path is not None and infer_fn is None:
            import onnxruntime as ort
            self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self._inp_name = self._sess.get_inputs()[0].name

    def score_pairs(
        self,
        pairs: list[tuple[int, int]],
        pair_features: list[np.ndarray],
    ) -> list[tuple[int, int, float]]:
        """Update temporal buffers and return [(tid_a, tid_b, prob), ...] above prob_th."""
        if not pairs:
            return []
        batch = np.zeros((MAX_PAIRS, NUM_FEATURES, 1, WINDOW_T), dtype=np.float32)
        active = pairs[:MAX_PAIRS]
        for k, (pair, feat) in enumerate(zip(active, pair_features[:MAX_PAIRS])):
            buf = self._pair_buf.setdefault(pair, deque(maxlen=WINDOW_T))
            buf.append(feat)
            arr = np.stack(list(buf), axis=1)  # (12, len)
            batch[k, :, 0, -arr.shape[1]:] = arr

        if self._infer_fn is not None:
            logits = self._infer_fn(batch)
        elif self._sess is not None:
            logits = self._sess.run(None, {self._inp_name: batch})[0]
        else:
            return []

        logits = np.asarray(logits, dtype=np.float32).reshape(-1)[:len(active)]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return [(a, b, float(p)) for (a, b), p in zip(active, probs) if p >= self.prob_th]
