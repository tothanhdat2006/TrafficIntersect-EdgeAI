"""Replay recorded inference on the original decoded frame, without loading a model."""
from __future__ import annotations

import asyncio
import base64
from bisect import bisect_left
import io
import json
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from PIL import Image, ImageDraw, ImageFont

from src.viz.overlay_renderer import OverlayRenderer


class RecordedVideo:
    def __init__(self, folder: Path, name: str, root: Path):
        if name.startswith("uit-adrone/"):
            base_dir = (root / "outputs" / "uit-adrone").resolve()
            path = (base_dir / name.removeprefix("uit-adrone/")).resolve()
        else:
            base_dir = folder.resolve()
            path = (base_dir / name).resolve()
        if path.parent != base_dir or path.suffix != ".jsonl" or not path.is_file():
            raise ValueError("Không tìm thấy bản ghi đã chọn.")
        self.path = path
        self.root = root
        self.stream = path.open("rb")
        self.cap = None
        self.is_hf_images = False
        self._hf_bucket = ""
        self._hf_cache_dir = (root / "data" / "hf-cache" / "uit-adrone-frames").resolve()
        self.offsets: list[int] = []
        self.times: list[float] = []
        self.frame_ids: list[int] = []
        self.events: list[int] = []
        try:
            self.refresh()
            if not self.offsets:
                raise ValueError("Bản ghi chưa có frame hoàn chỉnh.")
            self.first = self.row(0)
            source_uri = str(self.first.get("source_uri") or "")
            if (
                self.first.get("source_kind") == "image_directory"
                and source_uri.startswith("hf://buckets/")
                and self.first.get("image_path")
            ):
                parts = urlsplit(source_uri).path.strip("/").split("/", 2)
                if len(parts) < 2:
                    raise ValueError("URI HF Bucket không hợp lệ.")
                self._hf_bucket = f"{parts[0]}/{parts[1]}"
                self.is_hf_images = True
                self.source = Path(self.first["source"])
                self.fps = float(self.first.get("source_fps") or 10)
            else:
                source = Path(self.first["source"]).resolve()
                if not any(source.is_relative_to((root / d).resolve()) for d in ("data", "outputs")) or not source.is_file():
                    raise ValueError("Không tìm thấy video gốc tương ứng.")
                self.source = source
                import cv2
                self.cap = cv2.VideoCapture(str(source))
                if not self.cap.isOpened():
                    raise ValueError("Không đọc được video gốc.")
                self.fps = float(self.first.get("source_fps") or self.cap.get(cv2.CAP_PROP_FPS) or 10)
            self._default_calib = self.first.get("calibration")
            if self._default_calib is None and not self.is_hf_images:
                calib_file = root / "data" / "calibrations.json"
                if calib_file.is_file():
                    calibs = json.loads(calib_file.read_text(encoding="utf-8"))
                    s_path = Path(self.first["source"])
                    site = next((p.upper() for p in s_path.parts if p.upper() in {"FI", "FIDRT", "TI"}), None)
                    if site is None and "fluid/video" in s_path.as_posix().lower():
                        site = "FIDRT"
                    if site and f"{site}/{s_path.stem}" in calibs:
                        self._default_calib = calibs[f"{site}/{s_path.stem}"]
            self.next_decoded_frame = 0
            self.cached_frame = None
            self.cached_id = -1
            self._track_hist: dict[int, tuple[float, float, float, float | None]] = {}
            self._last_speed_index = -1
            self._last_speeds: dict[int, float] = {}
        except Exception:
            self.close()
            raise

    def refresh(self):
        """Index complete lines only, including while the recording is growing."""
        self.stream.seek(getattr(self, "end_offset", 0))
        while True:
            offset = self.stream.tell()
            line = self.stream.readline()
            if not line or not line.endswith(b"\n"):
                self.end_offset = offset
                return
            row = json.loads(line)
            frame = int(row["frame_id"])
            stamp = float(row["timestamp_ms"])
            if frame < 0 or not np.isfinite(stamp) or stamp < 0 or (self.frame_ids and frame <= self.frame_ids[-1]):
                raise ValueError("Chọn bản ghi một lượt có frame tăng liên tiếp.")
            if self.times and stamp < self.times[-1]:
                raise ValueError("Timestamp bản ghi không tăng theo video.")
            if self.offsets and row["source"] != self.row(0)["source"]:
                raise ValueError("Bản ghi chứa nhiều nguồn video.")
            self.offsets.append(offset)
            self.times.append(stamp)
            self.frame_ids.append(frame)
            if row.get("conflicts"):
                self.events.append(len(self.offsets) - 1)

    def row(self, index: int) -> dict:
        position = self.stream.tell()
        self.stream.seek(self.offsets[index])
        result = json.loads(self.stream.readline())
        self.stream.seek(position)
        return result

    def _fetch_hf_image(self, image_path: str) -> np.ndarray:
        import cv2
        rel = image_path.lstrip("/")
        if ".." in Path(rel).parts:
            raise ValueError("Đường dẫn ảnh HF không hợp lệ.")
        cache_path = (self._hf_cache_dir / rel).resolve()
        if not cache_path.is_relative_to(self._hf_cache_dir):
            raise ValueError("Đường dẫn cache ảnh không hợp lệ.")
        if not cache_path.is_file():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/buckets/{self._hf_bucket}/resolve/uit-adrone-yolo/{quote(rel, safe='/')}"
            tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
            with urlopen(url, timeout=30) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(cache_path)
        bgr = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
        if bgr is None:
            cache_path.unlink(missing_ok=True)
            raise ValueError(f"Không đọc được ảnh từ HF Bucket: {rel}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def render(self, index: int, conf: float = 0.25, labels: bool = False, boxes: bool = True, show_zone: bool = True) -> dict:
        import cv2
        row = self.row(index)
        frame_id = int(row["frame_id"])
        if frame_id == self.cached_id:
            rgb = self.cached_frame
        elif self.is_hf_images:
            rgb = self._fetch_hf_image(row["image_path"])
            self.cached_frame, self.cached_id = rgb, frame_id
        else:
            if frame_id != self.next_decoded_frame:
                if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id) or abs(self.cap.get(cv2.CAP_PROP_POS_FRAMES) - frame_id) > 0.5:
                    raise ValueError(f"Không seek được frame {frame_id} của video gốc.")
            ok, bgr = self.cap.read()
            if not ok:
                raise ValueError(f"Video kết thúc trước frame {frame_id} đã ghi.")
            self.next_decoded_frame = frame_id + 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.cached_frame, self.cached_id = rgb, frame_id
        h, w = rgb.shape[:2]
        if (int(row["width"]), int(row["height"])) != (w, h):
            raise ValueError("Kích thước video gốc không khớp bbox trong bản ghi.")
        image = Image.fromarray(rgb)
        image.thumbnail((1440, 1440), Image.Resampling.BILINEAR)
        sx, sy = image.width / w, image.height / h
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=12)
        events = row.get("conflicts", [])
        conflict_ids = {event[key] for event in events for key in ("id_a", "id_b")}
        calib_raw = row.get("calibration") or self._default_calib
        speeds_kmh: dict[int, float] = {}
        if calib_raw is not None and len(calib_raw) == 9:
            if index == self._last_speed_index:
                speeds_kmh = self._last_speeds
            else:
                if index < self._last_speed_index or index > self._last_speed_index + 3:
                    self._track_hist.clear()
                H_mat = np.asarray(calib_raw, dtype=np.float64).reshape(3, 3)
                ts_ms = float(row.get("timestamp_ms", frame_id * 100.0))
                active_tids: set[int] = set()
                for detection in row["detections"]:
                    tid = int(detection["track_id"])
                    active_tids.add(tid)
                    x1, y1, x2, y2 = detection["xyxy_px"]
                    pt = H_mat @ np.array([(x1 + x2) * 0.5, y2, 1.0], dtype=np.float64)
                    if abs(pt[2]) <= 1e-6:
                        continue
                    xm, ym = float(pt[0] / pt[2]), float(pt[1] / pt[2])
                    prev = self._track_hist.get(tid)
                    ema_spd: float | None = prev[3] if prev else None
                    if prev is not None:
                        dt = (ts_ms - prev[2]) / 1000.0
                        if 0.02 <= dt <= 2.0:
                            inst = float(np.hypot(xm - prev[0], ym - prev[1]) / dt * 3.6)
                            if inst <= 140.0:
                                ema_spd = inst if ema_spd is None else (0.35 * inst + 0.65 * ema_spd)
                    self._track_hist[tid] = (xm, ym, ts_ms, ema_spd)
                    if ema_spd is not None:
                        speeds_kmh[tid] = ema_spd
                for old_tid in [k for k in self._track_hist if k not in active_tids]:
                    if ts_ms - self._track_hist[old_tid][2] > 2000.0:
                        del self._track_hist[old_tid]
                self._last_speed_index = index
                self._last_speeds = speeds_kmh
        visible = []
        for detection in row["detections"]:
            if detection["confidence"] < conf:
                continue
            coords = np.asarray(detection["xyxy_px"], dtype=float)
            if coords.size != 4 or not np.isfinite(coords).all():
                raise ValueError("Bbox không hợp lệ trong bản ghi.")
            x1, y1, x2, y2 = coords
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 <= x1 or y2 <= y1:
                continue
            visible.append(detection)
            if not boxes:
                continue
            tid = int(detection["track_id"])
            is_conflict = tid in conflict_ids
            color = OverlayRenderer.CONFLICT_COLOR if is_conflict else OverlayRenderer.CLASS_COLORS.get(detection["class"], (251, 191, 36))
            bounds = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            draw.rectangle(bounds, outline=color, width=2 if is_conflict else 1)
            spd = speeds_kmh.get(tid)
            if labels or is_conflict:
                text = f"#{tid} {detection['class']} {spd:.0f}km/h" if spd is not None else f"#{tid} {detection['class']}"
                left, top = bounds[0], max(0, bounds[1] - 16)
                tw = draw.textlength(text, font=font)
                left = min(left, max(0, image.width - tw - 6))
                draw.rectangle((left, top, left + tw + 5, top + 15), fill="#0f172a")
                draw.text((left + 2, top), text, font=font, fill=color)
        boxes_by_tid = {det["track_id"]: tuple(det["xyxy_px"]) for det in visible}
        event_zones = []
        for event in events:
            ba, bb = boxes_by_tid.get(event.get("id_a")), boxes_by_tid.get(event.get("id_b"))
            zone = OverlayRenderer.expand_conflict_zone(ba, bb, w, h, 1.75) if (ba and bb) else None
            event_zones.append((event, zone))
        if show_zone and any(z is not None for _, z in event_zones):
            overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
            ov_draw = ImageDraw.Draw(overlay)
            for _, zone in event_zones:
                if zone is None:
                    continue
                zx1, zy1, zx2, zy2 = zone[0] * sx, zone[1] * sy, zone[2] * sx, zone[3] * sy
                ov_draw.rectangle((zx1, zy1, zx2, zy2), fill=(241, 129, 129, 42), outline=(241, 129, 129, 230), width=2)
                if zx2 - zx1 > 12 and zy2 - zy1 > 12:
                    ov_draw.rectangle((zx1 + 3, zy1 + 3, zx2 - 3, zy2 - 3), outline=(241, 129, 129, 130), width=1)
            image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        rendered_events = []
        for event, zone in event_zones:
            ev_copy = dict(event)
            if zone is not None:
                cx1 = max(0, int(zone[0] * sx))
                cy1 = max(0, int(zone[1] * sy))
                cx2 = min(image.width, int(zone[2] * sx))
                cy2 = min(image.height, int(zone[3] * sy))
                if cx2 > cx1 + 4 and cy2 > cy1 + 4:
                    crop = image.crop((cx1, cy1, cx2, cy2))
                    if crop.width > 360:
                        crop = crop.resize((360, max(1, round(crop.height * 360 / crop.width))), Image.Resampling.BILINEAR)
                    cbuf = io.BytesIO()
                    crop.save(cbuf, "JPEG", quality=82)
                    ev_copy["crop_b64"] = base64.b64encode(cbuf.getvalue()).decode()
            rendered_events.append(ev_copy)
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=88)
        latency = row["latency_ms"]
        source_parts = self.source.parts
        site = next((p.upper() for p in source_parts if p.upper() in {"FI", "TI", "FIDRT"}), None)
        if site is None and "fluid/video" in self.source.as_posix():
            site = "FIDRT"
        matrix = row.get("calibration") or self.first.get("calibration")
        if matrix is None and site:
            calibration = self.root / "data/calibrations.json"
            if calibration.is_file():
                matrix = json.loads(calibration.read_text()).get(f"{site}/{self.source.stem}")
        map_tracks = []
        if matrix is not None:
            H = np.asarray(matrix).reshape(3, 3)
            for det in visible:
                x1, y1, x2, y2 = det["xyxy_px"]
                point = H @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1])
                if abs(point[2]) > 1e-12:
                    map_tracks.append({"id": det["track_id"], "class": det["class"],
                                       "pos": (point[:2] / point[2]).tolist(), "conflict": det["track_id"] in conflict_ids})
        return {"action": "replay_frame", "image_b64": base64.b64encode(buf.getvalue()).decode(),
                "frame_id": frame_id, "timestamp_ms": row["timestamp_ms"], "record_index": index,
                "available_frames": len(self.offsets), "last_timestamp_ms": self.times[-1],
                "runtime": row["backend"], "mode": row["conflict_mode"], "track_epoch": row.get("track_epoch", 0),
                "recording": self.path.name, "tracks": len(visible), "saved_tracks": len(row["detections"]),
                "image_tracks": [{"id": det["track_id"], "class": det["class"],
                                  "pos": [(det["xyxy_px"][0] + det["xyxy_px"][2]) / (2 * w),
                                          (det["xyxy_px"][1] + det["xyxy_px"][3]) / (2 * h)],
                                  "conflict": det["track_id"] in conflict_ids} for det in visible],
                "conflicts": rendered_events, "gt_conflicts": [], "map_site": site, "map_tracks": map_tracks,
                "latency": {"detect": latency["detect"], "nms": latency["decode_nms"],
                            "tracking": latency["tracking"], "conflict": latency["conflict"],
                            "total": latency["pipeline_total"], "fps": round(1000 / max(latency["pipeline_total"], 0.001), 1)},
                "roundtrip_ms": latency.get("roundtrip"), "source_fps": self.fps}

    def close(self):
        self.stream.close()
        if self.cap is not None:
            self.cap.release()


def install_replay_routes(app, state: dict, root: Path):
    @app.websocket("/ws/replay")
    async def replay(ws: WebSocket):
        await ws.accept()
        video = None
        playing = False
        awaiting_ack = False
        index = 0
        speed, confidence, labels, boxes, show_zone = 1.0, 0.25, False, True, True
        next_due = 0.0
        try:
            while True:
                if playing and not awaiting_ack:
                    delay = max(0.001, next_due - asyncio.get_running_loop().time())
                else:
                    delay = 30.0
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=delay)
                except asyncio.TimeoutError:
                    msg = {"action": "tick"}
                action = msg.get("action")
                render_index = None
                if action == "start":
                    if video is not None:
                        video.close()
                    folder = Path(state.get("recordings_dir", root / "outputs/stream-runs"))
                    video = await asyncio.to_thread(RecordedVideo, folder, str(msg.get("recording", "")), root)
                    if msg.get("start_frame_id") is not None:
                        target_fid = int(msg["start_frame_id"])
                        index = min(max(0, bisect_left(video.frame_ids, target_fid)), len(video.offsets) - 1)
                    else:
                        index = 0
                    playing, awaiting_ack = True, False
                    confidence = float(msg.get("conf", 0.25))
                    if not 0 <= confidence <= 1:
                        raise ValueError("Ngưỡng confidence không hợp lệ.")
                    labels, boxes = bool(msg.get("labels", False)), bool(msg.get("boxes", True))
                    show_zone = bool(msg.get("show_zone", True))
                    await ws.send_json({"action": "replay_ready", "source": str(video.source),
                                        "recording": video.path.name, "backend": video.first["backend"],
                                        "available_frames": len(video.offsets), "last_timestamp_ms": video.times[-1],
                                        "conflict_frames": len(video.events),
                                        "conflict_indices": video.events[:2000],
                                        "first_frame_id": video.frame_ids[0],
                                        "last_frame_id": video.frame_ids[-1]})
                    next_due = 0
                elif action == "ack":
                    awaiting_ack = False
                elif action == "pause":
                    playing = False
                    await ws.send_json({"action": "replay_state", "playing": playing})
                elif action == "resume" and video:
                    if index >= len(video.offsets):
                        index = 0
                    playing, next_due = True, 0
                    await ws.send_json({"action": "replay_state", "playing": playing})
                elif action == "stop":
                    playing = False
                elif action == "config":
                    speed = float(msg.get("speed", speed))
                    confidence = float(msg.get("conf", confidence))
                    labels, boxes = bool(msg.get("labels", labels)), bool(msg.get("boxes", boxes))
                    show_zone = bool(msg.get("show_zone", show_zone))
                    if not 0.1 <= speed <= 4 or not 0 <= confidence <= 1:
                        raise ValueError("Tốc độ hoặc ngưỡng confidence không hợp lệ.")
                    if video and not playing:
                        render_index = max(0, min(index - 1, len(video.offsets) - 1))
                elif action in {"seek", "seek_frame", "step", "next_conflict"} and video:
                    await asyncio.to_thread(video.refresh)
                    playing = False
                    target = int(msg.get("index", index))
                    if action == "seek_frame":
                        target = bisect_left(video.frame_ids, int(msg.get("frame_id", 0)))
                    elif action == "step":
                        target = index - 1 + int(msg.get("delta", 1))
                    elif action == "next_conflict":
                        target = next((i for i in video.events if i >= index), video.events[0] if video.events else index - 1)
                    render_index = max(0, min(target, len(video.offsets) - 1))
                    index = render_index + 1
                    await ws.send_json({"action": "replay_state", "playing": playing})
                elif action == "tick" and playing and not awaiting_ack and video:
                    if index >= len(video.offsets):
                        await asyncio.to_thread(video.refresh)
                    if index >= len(video.offsets):
                        playing = False
                        await ws.send_json({"action": "replay_end", "available_frames": len(video.offsets)})
                    else:
                        render_index = index
                        index += 1
                if render_index is not None:
                    started = asyncio.get_running_loop().time()
                    payload = await asyncio.to_thread(video.render, render_index, confidence, labels, boxes, show_zone)
                    payload["playing"] = playing
                    payload["playback_speed"] = speed
                    await ws.send_json(payload)
                    awaiting_ack = True
                    if index < len(video.times):
                        gap = max(1, video.times[index] - video.times[render_index]) / 1000
                    else:
                        gap = 1 / video.fps
                    next_due = started + gap / speed
        except WebSocketDisconnect:
            pass
        except (ValueError, KeyError, OSError, TypeError) as exc:
            await ws.send_json({"action": "replay_error", "message": str(exc)})
        finally:
            if video is not None:
                video.close()
