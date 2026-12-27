"""Reference implementation of the proposed CT-2 conflict rule (see schema.py)."""

from __future__ import annotations

import numpy as np

from ..schema import FOOTPRINT_M, ConflictParams

MAX_CIRCLES = 6


def footprint_circles(pos: np.ndarray, heading: np.ndarray, cls: list[str]):
    """Return (N, MAX_CIRCLES, 2) circle centres (NaN padded) and (N,) radii."""
    off = np.full((len(pos), MAX_CIRCLES), np.nan)
    rad = np.empty(len(pos))
    for i, name in enumerate(cls):
        length, width = FOOTPRINT_M[name]
        k = max(1, int(np.ceil(length / width)))
        half = (length - width) / 2
        off[i, :k] = np.linspace(-half, half, k) if k > 1 else 0.0
        rad[i] = width / 2
    axis = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    return pos[:, None, :] + off[..., None] * axis[:, None, :], rad


def find_conflicts(pos, vel, heading, cls, params: ConflictParams):
    """Single-frame test. Returns [(i, j, ttc_s, closing_mps), ...] with i < j."""
    if len(pos) < 2:
        return []
    i, j = np.triu_indices(len(pos), 1)
    sep = pos[j] - pos[i]
    dist = np.hypot(sep[:, 0], sep[:, 1])
    dv = vel[j] - vel[i]
    closing = -(sep * dv).sum(1) / (dist + 1e-9)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    keep = (
        (dist < params.pregate_m)
        & (closing >= params.closing_min_mps)
        & ((speed[i] >= params.stop_speed_mps) | (speed[j] >= params.stop_speed_mps))
    )
    i, j, dv, closing = i[keep], j[keep], dv[keep], closing[keep]
    if not len(i):
        return []
    circ, rad = footprint_circles(pos, heading, cls)
    dp = circ[j][:, None, :, :] - circ[i][:, :, None, :]
    a = (dv**2).sum(1)[:, None, None]
    b = 2 * (dp * dv[:, None, None, :]).sum(-1)
    c = (dp**2).sum(-1) - ((rad[i] + rad[j]) ** 2)[:, None, None]
    with np.errstate(invalid="ignore"):
        root = np.sqrt(b**2 - 4 * a * c)
        t_in, t_out = (-b - root) / (2 * a), (-b + root) / (2 * a)
        t = np.where(t_out >= 0, np.maximum(t_in, 0), np.inf)
    t = t.reshape(len(i), -1).min(1)
    hit = t <= params.ttc_max_s
    return [(int(p), int(q), float(s), float(v)) for p, q, s, v in zip(i[hit], j[hit], t[hit], closing[hit])]


def find_conflicts_with_dgt(pos, vel, heading, cls, params: ConflictParams, horizon_s: float = 3.0):
    """Baseline TTC + DGT (Dynamic Gap Time) for crossing trajectories."""
    ttc_hits = find_conflicts(pos, vel, heading, cls, params)
    hit_map: dict[tuple[int, int], tuple[float, float]] = {(i, j): (t, v) for i, j, t, v in ttc_hits}
    if len(pos) < 2:
        return []

    i, j = np.triu_indices(len(pos), 1)
    sep = pos[j] - pos[i]
    dist = np.hypot(sep[:, 0], sep[:, 1])
    speed = np.hypot(vel[:, 0], vel[:, 1])
    keep = (dist < params.pregate_m) & (speed[i] >= params.stop_speed_mps) & (speed[j] >= params.stop_speed_mps)

    for p, q in zip(i[keep], j[keep]):
        p, q = int(p), int(q)
        if (p, q) in hit_map:
            continue
        vi, vj = vel[p], vel[q]
        det = float(vi[0] * vj[1] - vi[1] * vj[0])
        if abs(det) < 1e-3:  # parallel paths
            continue
        dp = pos[q] - pos[p]
        ti = float((dp[0] * vj[1] - dp[1] * vj[0]) / det)
        tj = float((dp[0] * vi[1] - dp[1] * vi[0]) / det)
        if 0.0 <= ti <= horizon_s and 0.0 <= tj <= horizon_s and abs(ti - tj) <= params.dgt_max_s:
            dv = vj - vi
            closing = float(-(dp * dv).sum() / (np.hypot(dp[0], dp[1]) + 1e-9))
            hit_map[(p, q)] = (min(ti, tj), closing)

    return [(p, q, tv[0], tv[1]) for (p, q), tv in sorted(hit_map.items())]
