"""Traffic engineering & surrogate-safety analytics endpoints (FLUID reference + recorded model)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException, Query
from pydantic import BaseModel

PCU_WEIGHTS: dict[str, float] = {
    "car": 1.0,
    "moped": 0.3,
    "tricycle": 0.5,
    "van": 1.2,
    "truck": 2.0,
    "bus": 2.2,
    "trailer": 2.5,
    "pedestrian": 0.0,  # Tracked separately as VRU; excluded from vehicular PCU
}

MOTOR_4W_CLASSES = {"car", "van"}
TWO_WHEELER_CLASSES = {"moped", "tricycle"}
HEAVY_CLASSES = {"truck", "bus", "trailer"}

_RECORDING_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


class CordonLine(BaseModel):
    id: str
    name: str
    p1: list[float]
    p2: list[float]


class CordonRequest(BaseModel):
    site: str | None = None
    video: str | None = None
    recording: str | None = None
    start: float = 0.0
    end: float | None = None
    lines: list[CordonLine]


def default_cordon_lines(site: str | None = None) -> list[dict[str, Any]]:
    """Return 4 directional cordon lines (±18 m from origin), oriented so cross > 0 = inward."""
    _ = site
    return [
        {"id": "cordon_N", "name": "Nhánh Bắc (N)", "p1": [16.0, 18.0], "p2": [-16.0, 18.0]},
        {"id": "cordon_E", "name": "Nhánh Đông (E)", "p1": [18.0, -16.0], "p2": [18.0, 16.0]},
        {"id": "cordon_S", "name": "Nhánh Nam (S)", "p1": [-16.0, -18.0], "p2": [16.0, -18.0]},
        {"id": "cordon_W", "name": "Nhánh Tây (W)", "p1": [-18.0, 16.0], "p2": [-18.0, -16.0]},
    ]


def _hcm_los_grade(delay_s: float | None) -> str | None:
    """Signalized intersection control delay thresholds (HCM A–F)."""
    if delay_s is None or not np.isfinite(delay_s):
        return None
    if delay_s <= 10.0:
        return "A"
    if delay_s <= 20.0:
        return "B"
    if delay_s <= 35.0:
        return "C"
    if delay_s <= 55.0:
        return "D"
    if delay_s <= 80.0:
        return "E"
    return "F"


def _load_calibrations(root: Path) -> dict[str, list[float]]:
    calib_path = root / "data" / "calibrations.json"
    if not calib_path.is_file():
        return {}
    return json.loads(calib_path.read_text(encoding="utf-8"))


def _infer_site_video(source_str: str) -> tuple[str | None, str]:
    p = Path(source_str)
    site = next((part.upper() for part in p.parts if part.upper() in {"FI", "FIDRT", "TI"}), None)
    if site is None and "fluid/video" in p.as_posix().lower():
        site = "FIDRT"
    return site, p.stem


def _resolve_calib_for_source(source_str: str, calibrations: dict[str, list[float]]) -> list[float] | None:
    site, stem = _infer_site_video(source_str)
    if site and f"{site}/{stem}" in calibrations:
        return calibrations[f"{site}/{stem}"]
    for k, H in calibrations.items():
        if "/" not in k and k in stem:
            return H
    return None


def _summarize_recording(jsonl_path: Path, calib_matrix: list[float] | None) -> dict[str, Any]:
    """Parse and cache per-track trajectories, deduplicated conflict episodes, and latency metrics."""
    st = jsonl_path.stat()
    cache_key = (str(jsonl_path), st.st_mtime_ns, st.st_size)
    cached = _RECORDING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Evict older stale versions of the same file path
    for old_key in [k for k in _RECORDING_CACHE if k[0] == str(jsonl_path)]:
        _RECORDING_CACHE.pop(old_key, None)

    H = np.asarray(calib_matrix, dtype=np.float64).reshape(3, 3) if calib_matrix else None

    tracks: dict[tuple[int, int], dict[str, Any]] = {}
    active_episodes: dict[tuple[int, int, int], dict[str, Any]] = {}
    completed_episodes: list[dict[str, Any]] = []
    conflict_points_m: list[list[float]] = []
    latency_lists: dict[str, list[float]] = {
        "detect": [],
        "decode_nms": [],
        "tracking": [],
        "conflict": [],
        "pipeline_total": [],
    }

    backend = "—"
    conflict_mode = "—"
    source = ""
    frames = 0
    min_ts_ms: float | None = None
    max_ts_ms: float | None = None

    with jsonl_path.open("rb") as stream:
        for raw_line in stream:
            if not raw_line.endswith(b"\n"):
                continue
            try:
                row = json.loads(raw_line)
            except ValueError:
                continue
            if "frame_id" not in row:
                continue

            if frames == 0:
                backend = str(row.get("backend", "—"))
                conflict_mode = str(row.get("conflict_mode", "—"))
                source = str(row.get("source", ""))

            frames += 1
            fid = int(row["frame_id"])
            ts_ms = float(row.get("timestamp_ms", fid * 100.0))
            ts_s = ts_ms / 1000.0
            epoch = int(row.get("track_epoch", 0))
            if min_ts_ms is None or ts_ms < min_ts_ms:
                min_ts_ms = ts_ms
            if max_ts_ms is None or ts_ms > max_ts_ms:
                max_ts_ms = ts_ms

            lat = row.get("latency_ms") or {}
            for k in latency_lists:
                val = lat.get(k)
                if val is not None:
                    latency_lists[k].append(float(val))

            dets = row.get("detections") or []
            if dets and H is not None:
                centers = np.array(
                    [
                        [
                            (d["xyxy_px"][0] + d["xyxy_px"][2]) * 0.5,
                            (d["xyxy_px"][1] + d["xyxy_px"][3]) * 0.5,
                            1.0,
                        ]
                        for d in dets
                    ],
                    dtype=np.float64,
                )
                proj = centers @ H.T
                denom = proj[:, 2]
                valid = np.abs(denom) > 1e-12
                xs = np.where(valid, proj[:, 0] / np.where(valid, denom, 1.0), 0.0)
                ys = np.where(valid, proj[:, 1] / np.where(valid, denom, 1.0), 0.0)
            else:
                xs = ys = None

            for idx, det in enumerate(dets):
                tid = int(det.get("track_id", -1))
                if tid < 0:
                    continue
                tkey = (epoch, tid)
                trk = tracks.get(tkey)
                if trk is None:
                    trk = {
                        "cls_counts": Counter(),
                        "first_ts_s": ts_s,
                        "last_ts_s": ts_s,
                        "obs_count": 0,
                        "points": [],
                    }
                    tracks[tkey] = trk
                trk["cls_counts"][det.get("class", "car")] += 1
                trk["last_ts_s"] = ts_s
                trk["obs_count"] += 1
                if xs is not None and valid[idx]:
                    pts = trk["points"]
                    if not pts or ts_s - pts[-1][0] >= 0.25:
                        pts.append((round(ts_s, 3), round(float(xs[idx]), 3), round(float(ys[idx]), 3)))

            for ev in row.get("conflicts") or []:
                ia, ib = int(ev["id_a"]), int(ev["id_b"])
                lo, hi = (ia, ib) if ia <= ib else (ib, ia)
                pkey = (epoch, lo, hi)
                pm = ev.get("point_m")
                prob = ev.get("probability")
                ttc = ev.get("ttc_s")

                if isinstance(pm, list) and len(pm) == 2 and all(np.isfinite(pm)):
                    weight = float(prob) if prob is not None else (max(0.2, 1.0 - min(float(ttc or 3.0), 3.0) / 3.0))
                    conflict_points_m.append([round(float(pm[0]), 2), round(float(pm[1]), 2), round(weight, 3)])

                ep = active_episodes.get(pkey)
                if ep is not None and fid - ep["last_frame"] <= 15:
                    ep["last_frame"] = fid
                    ep["end_time_s"] = round(ts_s, 2)
                    ep["duration_frames"] += 1
                    if prob is not None and (ep["max_prob"] is None or float(prob) > ep["max_prob"]):
                        ep["max_prob"] = round(float(prob), 3)
                        ep["peak_frame"] = fid
                        if pm:
                            ep["point_m"] = [round(float(pm[0]), 2), round(float(pm[1]), 2)]
                    if ttc is not None and (ep["min_ttc_s"] is None or float(ttc) < ep["min_ttc_s"]):
                        ep["min_ttc_s"] = round(float(ttc), 2)
                        ep["peak_frame"] = fid
                else:
                    if ep is not None:
                        completed_episodes.append(ep)
                    active_episodes[pkey] = {
                        "id_a": lo,
                        "id_b": hi,
                        "track_epoch": epoch,
                        "first_frame": fid,
                        "last_frame": fid,
                        "peak_frame": fid,
                        "seek_frame": max(0, fid - 20),
                        "time_s": round(ts_s, 2),
                        "end_time_s": round(ts_s, 2),
                        "duration_frames": 1,
                        "max_prob": round(float(prob), 3) if prob is not None else None,
                        "min_ttc_s": round(float(ttc), 2) if ttc is not None else None,
                        "point_m": [round(float(pm[0]), 2), round(float(pm[1]), 2)] if pm else None,
                    }

    completed_episodes.extend(active_episodes.values())
    completed_episodes.sort(key=lambda e: (e["first_frame"], e["id_a"], e["id_b"]))

    # Finalize compact track representations
    track_list: list[dict[str, Any]] = []
    for (epoch, tid), trk in tracks.items():
        cls = trk["cls_counts"].most_common(1)[0][0]
        track_list.append(
            {
                "epoch": epoch,
                "id": tid,
                "class": cls,
                "first_ts_s": trk["first_ts_s"],
                "last_ts_s": trk["last_ts_s"],
                "obs_count": trk["obs_count"],
                "points": trk["points"],
            }
        )

    duration_s = (max_ts_ms - min_ts_ms) / 1000.0 if (min_ts_ms is not None and max_ts_ms is not None and max_ts_ms > min_ts_ms) else frames / 10.0

    # Downsample conflict points for heatmap if very dense
    if len(conflict_points_m) > 4000:
        step = max(1, len(conflict_points_m) // 4000)
        conflict_points_m = conflict_points_m[::step][:4000]

    latency_summary = {
        k: {
            "mean": round(float(np.mean(vals)), 2),
            "p95": round(float(np.percentile(vals, 95)), 2),
        }
        for k, vals in latency_lists.items()
        if vals
    }

    summary = {
        "recording": jsonl_path.name,
        "bytes": st.st_size,
        "source": source,
        "backend": backend,
        "conflict_mode": conflict_mode,
        "frames": frames,
        "duration_s": round(duration_s, 2),
        "tracks": track_list,
        "episodes": completed_episodes,
        "heatmap_points_m": conflict_points_m,
        "latency_summary": latency_summary,
    }
    _RECORDING_CACHE[cache_key] = summary
    return summary


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    px: float, py: float, qx: float, qy: float,
) -> float | None:
    """Return cross((qx-px, qy-py), (bx-ax, by-ay)) if AB intersects PQ, else None."""
    rdx, rdy = bx - ax, by - ay
    sdx, sdy = qx - px, qy - py
    denom = rdx * sdy - rdy * sdx
    if abs(denom) < 1e-9:
        return None
    qpx, qpy = px - ax, py - ay
    t = (qpx * sdy - qpy * sdx) / denom
    u = (qpx * rdy - qpy * rdx) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return sdx * rdy - sdy * rdx
    return None


def evaluate_counting_lines(
    tracks: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    window_start_s: float,
    window_end_s: float,
) -> list[dict[str, Any]]:
    """Count deduplicated directional crossings and PCU/h for each counting line."""
    window_s = max(1.0, window_end_s - window_start_s)
    results: list[dict[str, Any]] = []
    for line in lines:
        p1 = line["p1"]
        p2 = line["p2"]
        px, py = float(p1[0]), float(p1[1])
        qx, qy = float(p2[0]), float(p2[1])
        fwd = 0
        rev = 0
        pcu = 0.0
        by_group = {"motor_4w": 0, "two_wheeler": 0, "heavy": 0, "pedestrian": 0}

        for trk in tracks:
            if trk["obs_count"] < 3 or trk["last_ts_s"] < window_start_s or trk["first_ts_s"] > window_end_s:
                continue
            pts = trk["points"]
            if len(pts) < 2:
                continue
            crossed_dir: float | None = None
            for i in range(len(pts) - 1):
                t0, x0, y0 = pts[i]
                t1, x1, y1 = pts[i + 1]
                if t1 < window_start_s or t0 > window_end_s:
                    continue
                cross = _segments_intersect(x0, y0, x1, y1, px, py, qx, qy)
                if cross is not None:
                    crossed_dir = cross
                    break
            if crossed_dir is None:
                continue
            if crossed_dir >= 0:
                fwd += 1
            else:
                rev += 1
            cls = trk["class"]
            pcu += PCU_WEIGHTS.get(cls, 1.0)
            if cls in MOTOR_4W_CLASSES:
                by_group["motor_4w"] += 1
            elif cls in TWO_WHEELER_CLASSES:
                by_group["two_wheeler"] += 1
            elif cls in HEAVY_CLASSES:
                by_group["heavy"] += 1
            elif cls == "pedestrian":
                by_group["pedestrian"] += 1

        total = fwd + rev
        veh_total = total - by_group["pedestrian"]
        results.append(
            {
                "id": line["id"],
                "name": line["name"],
                "p1": [px, py],
                "p2": [qx, qy],
                "total": total,
                "forward": fwd,
                "reverse": rev,
                "pcu": round(pcu, 1),
                "pcu_per_hour": round(pcu * 3600.0 / window_s, 1),
                "veh_per_hour": round(veh_total * 3600.0 / window_s, 1),
                "by_group": by_group,
            }
        )
    return results


def _find_matching_recordings(
    recordings_dir: Path,
    site: str | None,
    video: str | None,
) -> list[Path]:
    if not recordings_dir.is_dir():
        return []
    matches: list[Path] = []
    for path in sorted(recordings_dir.glob("*.jsonl"), key=lambda p: p.stat().st_size, reverse=True):
        try:
            with path.open("rb") as stream:
                first_line = stream.readline(1024 * 1024)
            if not first_line.endswith(b"\n"):
                continue
            row = json.loads(first_line)
            if "frame_id" not in row:
                continue
            rec_site, rec_stem = _infer_site_video(str(row.get("source", "")))
            if video and rec_stem != video:
                continue
            if site and rec_site and rec_site != site:
                continue
            matches.append(path)
        except (OSError, ValueError):
            continue
    return matches


def _compute_speed_stats(
    tracks: list[dict[str, Any]],
    start_s: float = 0.0,
    end_s: float | None = None,
) -> dict[str, Any]:
    """Compute V15/V50/V85, per-class speeds (km/h), and 5-bin histogram from calibrated tracks."""
    track_speeds: list[float] = []
    by_cls: dict[str, list[float]] = {}
    bins = {"0–10": 0, "10–20": 0, "20–30": 0, "30–40": 0, "40+": 0}

    for trk in tracks:
        pts = [
            p for p in trk.get("points", [])
            if p[2] >= start_s and (end_s is None or p[2] <= end_s)
        ]
        if len(pts) < 2:
            continue
        seg_speeds: list[float] = []
        # Step by ~0.3-0.5s when dense (or adjacent points) to suppress 1-frame jitter.
        anchor = pts[0]
        for pt in pts[1:]:
            dt = float(pt[2] - anchor[2])
            if dt < 0.25:
                continue
            if dt <= 2.5:
                spd = float(np.hypot(pt[0] - anchor[0], pt[1] - anchor[1]) / dt * 3.6)
                if 0.0 <= spd <= 130.0:
                    seg_speeds.append(spd)
            anchor = pt
        if not seg_speeds:
            continue
        med = float(np.median(seg_speeds))
        track_speeds.append(med)
        by_cls.setdefault(trk["class"], []).append(med)
        if med < 10.0:
            bins["0–10"] += 1
        elif med < 20.0:
            bins["10–20"] += 1
        elif med < 30.0:
            bins["20–30"] += 1
        elif med < 40.0:
            bins["30–40"] += 1
        else:
            bins["40+"] += 1

    if not track_speeds:
        return {
            "sample_tracks": 0,
            "v15_kmh": None,
            "v50_kmh": None,
            "v85_kmh": None,
            "mean_kmh": None,
            "max_kmh": None,
            "by_class": {},
            "histogram": bins,
        }

    arr = np.asarray(track_speeds, dtype=np.float64)
    cls_summary = {
        cls: {
            "count": len(vals),
            "mean_kmh": round(float(np.mean(vals)), 1),
            "median_kmh": round(float(np.median(vals)), 1),
        }
        for cls, vals in sorted(by_cls.items())
    }
    return {
        "sample_tracks": len(track_speeds),
        "v15_kmh": round(float(np.percentile(arr, 15)), 1),
        "v50_kmh": round(float(np.percentile(arr, 50)), 1),
        "v85_kmh": round(float(np.percentile(arr, 85)), 1),
        "mean_kmh": round(float(np.mean(arr)), 1),
        "max_kmh": round(float(np.max(arr)), 1),
        "by_class": cls_summary,
        "histogram": bins,
    }


def _percentile_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p15": None, "p50": None, "p85": None, "sample": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p15": round(float(np.percentile(arr, 15)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p85": round(float(np.percentile(arr, 85)), 2),
        "sample": int(arr.size),
    }


def _build_reference_engineering(record: dict[str, Any], start: float, end: float | None) -> dict[str, Any]:
    duration = float(record["duration_s"])
    begin = max(0.0, min(start, duration))
    stop = max(0.0, min(end if end is not None else duration, duration))
    if stop <= begin:
        raise HTTPException(400, "Thời gian kết thúc phải lớn hơn thời gian bắt đầu.")

    window_s = stop - begin
    window_h = window_s / 3600.0

    movements = [
        m for m in record["movements"]
        if m.get("time_s") is not None and begin <= float(m["time_s"]) < stop
    ]
    events = [
        e for e in record["events"]
        if begin <= float(e["time_s"]) < stop
    ]
    signals = [
        s for s in record["signals"]
        if s.get("start") is not None and s.get("end") is not None
        and float(s["start"]) < stop and float(s["end"]) > begin
    ]

    # 1. Flow, PCU & PHF / Peak Factor
    class_counts = Counter(m.get("class") or "car" for m in movements)
    vru_count = int(class_counts.get("pedestrian", 0))
    veh_count = len(movements) - vru_count
    pcu_total = sum(PCU_WEIGHTS.get(cls, 1.0) * cnt for cls, cnt in class_counts.items())
    modal_split = [
        {
            "class": cls,
            "count": cnt,
            "share_pct": round(100.0 * cnt / max(1, len(movements)), 1),
            "pcu": round(PCU_WEIGHTS.get(cls, 1.0) * cnt, 1),
        }
        for cls, cnt in class_counts.most_common()
    ]

    bin_s = 300.0 if window_s >= 900.0 else 60.0
    bin_label = "PHF (5 phút)" if bin_s == 300.0 else "Peak Factor (1 phút)"
    num_bins = max(1, int(np.ceil(window_s / bin_s)))
    bin_counts = [0] * num_bins
    for m in movements:
        idx = min(num_bins - 1, max(0, int((float(m["time_s"]) - begin) // bin_s)))
        bin_counts[idx] += 1
    peak_bin = max(bin_counts) if bin_counts else 0
    phf_val = round(len(movements) / (num_bins * peak_bin), 3) if peak_bin > 0 and num_bins > 1 else None

    # 2. Delay & Estimated HCM LOS
    all_travels = [
        float(m["out_time_s"]) - float(m["time_s"])
        for m in movements
        if m.get("out_time_s") is not None and float(m["out_time_s"]) >= float(m["time_s"])
    ]
    free_flow_p15 = float(np.percentile(all_travels, 15)) if len(all_travels) >= 5 else (min(all_travels) if all_travels else None)
    mean_delay = max(0.0, float(np.mean(all_travels)) - free_flow_p15) if (all_travels and free_flow_p15 is not None) else None

    by_approach_travels: dict[str, list[float]] = {}
    for m in movements:
        ent = m.get("entry") or "Unknown"
        if m.get("out_time_s") is not None and float(m["out_time_s"]) >= float(m["time_s"]):
            by_approach_travels.setdefault(ent, []).append(float(m["out_time_s"]) - float(m["time_s"]))

    by_approach_los = []
    for app_name in ["N", "E", "S", "W"]:
        ts = by_approach_travels.get(app_name, [])
        if not ts:
            continue
        p15_app = float(np.percentile(ts, 15)) if len(ts) >= 5 else min(ts)
        app_delay = max(0.0, float(np.mean(ts)) - p15_app)
        by_approach_los.append(
            {
                "approach": app_name,
                "sample": len(ts),
                "median_travel_s": round(float(np.median(ts)), 2),
                "p95_travel_s": round(float(np.percentile(ts, 95)), 2),
                "mean_delay_s": round(app_delay, 2),
                "los_grade": _hcm_los_grade(app_delay),
            }
        )

    # 3. O-D Matrix (Entry x Exit)
    active_dirs = sorted(
        {d for m in movements for d in (m.get("entry"), m.get("exit")) if d in {"N", "E", "S", "W"}},
        key=lambda d: ["N", "E", "S", "W"].index(d),
    )
    if not active_dirs:
        active_dirs = ["N", "E", "S", "W"]
    cells: dict[str, dict[str, int]] = {e: {x: 0 for x in active_dirs} for e in active_dirs}
    row_totals: dict[str, int] = {e: 0 for e in active_dirs}
    col_totals: dict[str, int] = {x: 0 for x in active_dirs}
    for m in movements:
        ent, ext = m.get("entry"), m.get("exit")
        if ent in cells and ext in cells[ent]:
            cells[ent][ext] += 1
            row_totals[ent] += 1
            col_totals[ext] += 1

    turn_counts = Counter(m.get("turn") or "unknown" for m in movements)
    turn_shares = {
        k: {"count": v, "pct": round(100.0 * v / max(1, len(movements)), 1)}
        for k, v in turn_counts.items()
    }

    # 4. Surrogate Safety Measures (SSM)
    severity_tiers = {"critical": 0, "moderate": 0, "interaction": 0}
    ttc_vals: list[float] = []
    pet_vals: list[float] = []
    by_type_sev: dict[str, dict[str, int]] = {}
    heatmap_points_m: list[list[float]] = []

    for ev in events:
        ttc = ev.get("ttc_s")
        pet = ev.get("dgt_pet_s")
        if ttc is not None and np.isfinite(ttc):
            ttc_vals.append(float(ttc))
        if pet is not None and np.isfinite(pet):
            pet_vals.append(float(pet))

        is_crit = (ttc is not None and float(ttc) <= 1.5) or (pet is not None and float(pet) <= 1.5)
        is_mod = not is_crit and ((ttc is not None and float(ttc) <= 3.0) or (pet is not None and float(pet) <= 3.0))
        tier = "critical" if is_crit else ("moderate" if is_mod else "interaction")
        severity_tiers[tier] += 1

        etype = ev.get("type") or "unknown"
        bucket = by_type_sev.setdefault(etype, {"critical": 0, "moderate": 0, "interaction": 0, "total": 0})
        bucket[tier] += 1
        bucket["total"] += 1

        pa, pb = ev.get("pos_a"), ev.get("pos_b")
        if isinstance(pa, list) and isinstance(pb, list) and len(pa) == 2 and len(pb) == 2:
            mx = (float(pa[0]) + float(pb[0])) * 0.5
            my = (float(pa[1]) + float(pb[1])) * 0.5
            w = 1.0 if is_crit else (0.65 if is_mod else 0.35)
            heatmap_points_m.append([round(mx, 2), round(my, 2), w])

    # 5. Signal Timing Split (G / y / r)
    sig_dir_dur: dict[str, dict[str, float]] = {}
    for s in signals:
        d = s.get("direction") or "—"
        st = s.get("state") or "unknown"
        ov = max(0.0, min(float(s["end"]), stop) - max(float(s["start"]), begin))
        if ov <= 0:
            continue
        grp = sig_dir_dur.setdefault(d, {"G": 0.0, "y": 0.0, "r": 0.0, "total": 0.0})
        if st in grp:
            grp[st] += ov
        grp["total"] += ov
    signal_splits = [
        {
            "direction": d,
            "green_pct": round(100.0 * vals["G"] / max(1e-6, vals["total"]), 1),
            "yellow_pct": round(100.0 * vals["y"] / max(1e-6, vals["total"]), 1),
            "red_pct": round(100.0 * vals["r"] / max(1e-6, vals["total"]), 1),
        }
        for d, vals in sorted(sig_dir_dur.items())
    ]
    entry_sig = Counter(m.get("signal") or "Không rõ" for m in movements)

    return {
        "site": record["site"],
        "video": record["video"],
        "duration_s": round(duration, 2),
        "start_s": round(begin, 2),
        "end_s": round(stop, 2),
        "window_hours": round(window_h, 4),
        "flow": {
            "total_movements": len(movements),
            "veh_count": veh_count,
            "veh_per_hour": round(veh_count / window_h, 1),
            "pcu_total": round(pcu_total, 1),
            "pcu_per_hour": round(pcu_total / window_h, 1),
            "vru_count": vru_count,
            "phf_label": bin_label,
            "phf_value": phf_val,
            "modal_split": modal_split,
        },
        "delay_los": {
            "sample_size": len(all_travels),
            "free_flow_p15_s": round(free_flow_p15, 2) if free_flow_p15 is not None else None,
            "median_travel_s": round(float(np.median(all_travels)), 2) if all_travels else None,
            "p95_travel_s": round(float(np.percentile(all_travels, 95)), 2) if all_travels else None,
            "mean_delay_s": round(mean_delay, 2) if mean_delay is not None else None,
            "los_grade": _hcm_los_grade(mean_delay),
            "by_approach": by_approach_los,
        },
        "od_matrix": {
            "approaches": active_dirs,
            "cells": cells,
            "row_totals": row_totals,
            "col_totals": col_totals,
            "turn_shares": turn_shares,
        },
        "ssm": {
            "total_conflicts": len(events),
            "conflicts_per_hour": round(len(events) / window_h, 1),
            "severity_tiers": severity_tiers,
            "ttc_percentiles": _percentile_stats(ttc_vals),
            "pet_percentiles": _percentile_stats(pet_vals),
            "by_type_severity": by_type_sev,
            "heatmap_points_m": heatmap_points_m,
        },
        "signals": {
            "splits": signal_splits,
            "entry_states": dict(entry_sig),
        },
    }


def _resolve_recording_and_calib(
    recordings_dir: Path,
    root: Path,
    site: str | None,
    video: str | None,
    recording: str | None,
) -> tuple[Path | None, list[Path], list[float] | None]:
    matches = _find_matching_recordings(recordings_dir, site, video)
    chosen: Path | None = None
    if recording:
        cand = (recordings_dir / recording).resolve()
        if cand.parent == recordings_dir.resolve() and cand.suffix == ".jsonl" and cand.is_file():
            chosen = cand
    if chosen is None and matches:
        chosen = matches[0]
    calibrations = _load_calibrations(root)
    calib = None
    if site and video and f"{site}/{video}" in calibrations:
        calib = calibrations[f"{site}/{video}"]
    elif chosen is not None:
        # Resolve from first line of chosen recording
        with chosen.open("rb") as f:
            row = json.loads(f.readline(1024 * 1024))
        calib = _resolve_calib_for_source(str(row.get("source", "")), calibrations)
    return chosen, matches, calib


def install_engineering_routes(app, state: dict, root: Path, analysis_catalog_fn) -> None:
    def _recordings_dir() -> Path:
        return Path(state.get("recordings_dir", root / "outputs/stream-runs")).resolve()

    @app.get("/api/engineering")
    def get_engineering(
        site: str,
        video: str,
        recording: str | None = None,
        start: float = Query(0.0, ge=0.0),
        end: float | None = Query(None, ge=0.0),
    ) -> dict[str, Any]:
        record = analysis_catalog_fn().get((site, video))
        if record is None:
            raise HTTPException(404, "Không có dữ liệu phân tích cho video này.")

        reference = _build_reference_engineering(record, start, end)
        begin, stop = reference["start_s"], reference["end_s"]
        window_h = max(1e-4, (stop - begin) / 3600.0)

        rec_dir = _recordings_dir()
        chosen, matches, calib = _resolve_recording_and_calib(rec_dir, root, site, video, recording)

        available_recordings = []
        benchmark_comparison = []
        chosen_summary = None

        for path in matches:
            rec_calib = calib
            if rec_calib is None:
                with path.open("rb") as f:
                    row = json.loads(f.readline(1024 * 1024))
                rec_calib = _resolve_calib_for_source(str(row.get("source", "")), _load_calibrations(root))
            summ = _summarize_recording(path, rec_calib)
            available_recordings.append(
                {
                    "id": summ["recording"],
                    "backend": summ["backend"],
                    "frames": summ["frames"],
                    "bytes": summ["bytes"],
                }
            )
            benchmark_comparison.append(
                {
                    "recording": summ["recording"],
                    "backend": summ["backend"],
                    "frames": summ["frames"],
                    "latency_ms": summ["latency_summary"],
                }
            )
            if chosen is not None and path.resolve() == chosen.resolve():
                chosen_summary = summ

        if chosen_summary is None:
            return {
                "reference": reference,
                "available_recordings": available_recordings,
                "benchmark_comparison": benchmark_comparison,
                "model": {"available": False},
            }

        filtered_tracks = [
            t for t in chosen_summary["tracks"]
            if t["obs_count"] >= 5 and t["last_ts_s"] >= begin and t["first_ts_s"] <= stop
        ]
        cls_counts = Counter(t["class"] for t in filtered_tracks)
        pcu_est = sum(PCU_WEIGHTS.get(c, 1.0) * n for c, n in cls_counts.items())
        episodes = [
            ep for ep in chosen_summary["episodes"]
            if begin <= ep["time_s"] < stop
        ]
        default_lines = evaluate_counting_lines(
            chosen_summary["tracks"],
            default_cordon_lines(site),
            begin,
            stop,
        )
        speed_stats = _compute_speed_stats(filtered_tracks, begin, stop)

        return {
            "reference": reference,
            "available_recordings": available_recordings,
            "benchmark_comparison": benchmark_comparison,
            "model": {
                "available": True,
                "recording": chosen_summary["recording"],
                "backend": chosen_summary["backend"],
                "conflict_mode": chosen_summary["conflict_mode"],
                "frames": chosen_summary["frames"],
                "duration_s": chosen_summary["duration_s"],
                "unique_tracks_filtered": len(filtered_tracks),
                "class_counts": dict(cls_counts),
                "pcu_estimated": round(pcu_est, 1),
                "pcu_per_hour_estimated": round(pcu_est / window_h, 1),
                "episode_count": len(episodes),
                "episodes_per_hour": round(len(episodes) / window_h, 1),
                "conflict_episodes": episodes,
                "heatmap_points_m": chosen_summary["heatmap_points_m"],
                "default_lines": default_lines,
                "speed": speed_stats,
                "latency_summary": chosen_summary["latency_summary"],
            },
        }

    @app.post("/api/engineering/cordon")
    def post_cordon_lines(payload: CordonRequest) -> dict[str, Any]:
        rec_dir = _recordings_dir()
        chosen, _, calib = _resolve_recording_and_calib(
            rec_dir, root, payload.site, payload.video, payload.recording
        )
        if chosen is None:
            raise HTTPException(404, "Chưa có bản ghi JSONL đã lưu để đếm qua vạch.")
        summ = _summarize_recording(chosen, calib)
        begin = max(0.0, payload.start)
        stop = payload.end if payload.end is not None else summ["duration_s"]
        if stop <= begin:
            stop = max(begin + 1.0, summ["duration_s"])
        lines_dict = [line.model_dump() for line in payload.lines]
        evaluated = evaluate_counting_lines(summ["tracks"], lines_dict, begin, stop)
        return {
            "recording": summ["recording"],
            "backend": summ["backend"],
            "start_s": begin,
            "end_s": stop,
            "lines": evaluated,
        }
