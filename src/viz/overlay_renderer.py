"""Video/frame overlay renderer ([AI - DEFERRED] AD-1, UNLOCKED).

Directly consumes Detection and ConflictEvent from src.core.schema.
Uses Pillow (python3-pil) for zero-OpenCV compatibility on Arduino VENTUNO Q.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from src.core.schema import ConflictEvent, Detection


class OverlayRenderer:
    """Draw tracked detections, heading vectors, and ConflictEvent alerts."""

    CLASS_COLORS: dict[str, tuple[int, int, int]] = {
        "car": (56, 189, 248),
        "moped": (250, 204, 21),
        "tricycle": (251, 146, 60),
        "van": (52, 211, 153),
        "truck": (167, 139, 250),
        "bus": (236, 72, 153),
        "trailer": (192, 132, 252),
        "pedestrian": (34, 197, 94),
    }
    NORMAL_COLOR = (255, 165, 0)
    CONFLICT_COLOR = (239, 68, 68)
    VECTOR_COLOR = (56, 189, 248)
    GT_COLOR = (34, 197, 94)
    GT_CONFLICT_COLOR = (168, 85, 247)
    TEXT_BG = (15, 23, 42)

    @staticmethod
    def expand_conflict_zone(
        box_a: tuple[float, float, float, float],
        box_b: tuple[float, float, float, float],
        img_w: int,
        img_h: int,
        factor: float = 1.75,
    ) -> tuple[int, int, int, int]:
        """Compute a 1.75x expanded union bounding box around two conflicting vehicles."""
        ux1 = min(box_a[0], box_a[2], box_b[0], box_b[2])
        uy1 = min(box_a[1], box_a[3], box_b[1], box_b[3])
        ux2 = max(box_a[0], box_a[2], box_b[0], box_b[2])
        uy2 = max(box_a[1], box_a[3], box_b[1], box_b[3])
        cx, cy = (ux1 + ux2) * 0.5, (uy1 + uy2) * 0.5
        hw = max((ux2 - ux1) * 0.5 * factor, 16.0)
        hh = max((uy2 - uy1) * 0.5 * factor, 16.0)
        x1 = max(0, int(round(cx - hw)))
        y1 = max(0, int(round(cy - hh)))
        x2 = min(img_w, int(round(cx + hw)))
        y2 = min(img_h, int(round(cy + hh)))
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))

    @classmethod
    def render(
        cls,
        image_rgb: np.ndarray,
        detections: list[Detection],
        track_ids: list[int],
        events: list[ConflictEvent],
        fps: float | None = None,
        track_vectors_px: dict[int, tuple[float, float]] | None = None,
        H_ground_to_img: np.ndarray | None = None,
        gt_boxes: list[tuple[int, str, float, float, float, float]] | None = None,
        gt_conflicts: list[tuple[int, int, str]] | None = None,
        gt_conflict_boxes: list[tuple[int, str, float, float, float, float]] | None = None,
        conflict_zones: list[tuple[int, int, int, int]] | None = None,
        conflict_mode: str = "ttc",
        track_speeds_kmh: dict[int, float] | None = None,
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        scale = max(1, w // 1280)
        im = Image.fromarray(image_rgb)
        draw = ImageDraw.Draw(im)

        conflict_ids = {ev.id_a for ev in events} | {ev.id_b for ev in events}
        centers_by_tid: dict[int, tuple[float, float]] = {}

        for det, tid in zip(detections, track_ids):
            if tid < 0:
                continue
            x1, y1, x2, y2 = det.xyxy_px
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            centers_by_tid[tid] = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            is_conflict = tid in conflict_ids
            color = cls.CONFLICT_COLOR if is_conflict else cls.CLASS_COLORS.get(det.cls, cls.NORMAL_COLOR)
            width = (3 if is_conflict else 2) * scale
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            spd = track_speeds_kmh.get(tid) if track_speeds_kmh else None
            tag = f"#{tid} {det.cls} {spd:.0f}km/h" if spd is not None else f"#{tid} {det.cls} {det.conf:.2f}"
            draw.text((x1 + 2, max(0.0, y1 - 12 * scale)), tag, fill=color)

            if track_vectors_px and tid in track_vectors_px:
                vx, vy = track_vectors_px[tid]
                cx, cy = centers_by_tid[tid]
                if abs(vx) + abs(vy) > 1.0:
                    draw.line([(cx, cy), (cx + vx, cy + vy)], fill=cls.VECTOR_COLOR, width=2 * scale)

        # Draw red conflict link between colliding pairs + predicted contact point
        for ev in events:
            ca = centers_by_tid.get(ev.id_a)
            cb = centers_by_tid.get(ev.id_b)
            if ca and cb:
                draw.line([ca, cb], fill=cls.CONFLICT_COLOR, width=3 * scale)
                mx, my = (ca[0] + cb[0]) * 0.5, (ca[1] + cb[1]) * 0.5
                metric_name = "T predict" if conflict_mode == "ttc_dgt" else "TTC"
                label = f"Score={ev.probability:.2f}" if ev.probability is not None else f"{metric_name}={ev.ttc_s:.2f}s" if ev.ttc_s is not None else "Conflict"
                draw.text((mx + 4, my - 12 * scale), label, fill=cls.CONFLICT_COLOR)
            if H_ground_to_img is not None:
                pt = np.array([ev.point_m[0], ev.point_m[1], 1.0], dtype=np.float64)
                px = H_ground_to_img @ pt
                if abs(px[2]) > 1e-6:
                    ix, iy = float(px[0] / px[2]), float(px[1] / px[2])
                    r = 8 * scale
                    draw.ellipse([ix - r, iy - r, ix + r, iy + r], outline=cls.CONFLICT_COLOR, width=2 * scale)

        status = f"Tracks: {len(detections)} | Conflicts: {len(events)}"
        ttcs = [ev.ttc_s for ev in events if ev.ttc_s is not None]
        if ttcs:
            metric_name = "min T predict" if conflict_mode == "ttc_dgt" else "min TTC"
            status += f" ({metric_name}={min(ttcs):.2f}s)"
        gt_centers: dict[int, tuple[float, float]] = {}
        if gt_boxes is not None:
            for gtid, gcls, gx1, gy1, gx2, gy2 in gt_boxes:
                gx1, gx2 = min(gx1, gx2), max(gx1, gx2)
                gy1, gy2 = min(gy1, gy2), max(gy1, gy2)
                gt_centers[gtid] = ((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5)
                draw.rectangle([gx1, gy1, gx2, gy2], outline=cls.GT_COLOR, width=2 * scale)
                draw.text((gx1 + 2, min(float(h - 12 * scale), gy2 + 2)), f"GT #{gtid} {gcls}", fill=cls.GT_COLOR)
            status += f" | GT: {len(gt_boxes)} / {len(gt_conflicts or [])} conf"
        elif gt_conflict_boxes:
            for gtid, gcls, gx1, gy1, gx2, gy2 in gt_conflict_boxes:
                gx1, gx2 = min(gx1, gx2), max(gx1, gx2)
                gy1, gy2 = min(gy1, gy2), max(gy1, gy2)
                gt_centers[gtid] = ((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5)
                draw.rectangle([gx1, gy1, gx2, gy2], outline=cls.GT_CONFLICT_COLOR, width=2 * scale)
                draw.text((gx1 + 2, min(float(h - 12 * scale), gy2 + 2)), f"GT #{gtid} {gcls}", fill=cls.GT_CONFLICT_COLOR)
        if gt_conflicts:
            for gid_a, gid_b, ctype in gt_conflicts:
                ca, cb = gt_centers.get(gid_a), gt_centers.get(gid_b)
                if ca and cb:
                    draw.line([ca, cb], fill=cls.GT_CONFLICT_COLOR, width=3 * scale)
                    mx, my = (ca[0] + cb[0]) * 0.5, (ca[1] + cb[1]) * 0.5
                    draw.text((mx + 4, my + 4), f"GT CONFLICT ({ctype})", fill=cls.GT_CONFLICT_COLOR)
            if gt_boxes is None:
                status += f" | GT Conflicts: {len(gt_conflicts)}"
        for zx1, zy1, zx2, zy2 in (conflict_zones or []):
            draw.rectangle([zx1, zy1, zx2, zy2], outline=cls.CONFLICT_COLOR, width=5 * scale)
            draw.text((zx1 + 4, max(0.0, zy1 - 14 * scale)), "CONFLICT ZONE 1.75x", fill=cls.CONFLICT_COLOR)
        if fps is not None:
            status += f" | {fps:.1f} FPS"

        bar_h = 24 * scale
        draw.rectangle([0, 0, min(w, 520 * scale), bar_h], fill=cls.TEXT_BG)
        draw.text((8 * scale, 6 * scale), status, fill=cls.CONFLICT_COLOR if events else (255, 255, 255))
        return np.asarray(im, dtype=np.uint8)
