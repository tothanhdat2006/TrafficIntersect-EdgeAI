"""Replay recorded bbox/latency JSONL on a source video without running inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a saved TrafficIntersect JSONL recording")
    parser.add_argument("--source", required=True, help="Original video used to produce the JSONL")
    parser.add_argument("--results", required=True, help="frames_*.jsonl from the device or CLI")
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument("--fps", type=float, default=None, help="Output FPS (defaults to source FPS)")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum records to replay; 0 means all")
    args = parser.parse_args()
    if args.max_frames < 0 or (args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0)):
        parser.error("max-frames must be nonnegative and FPS must be positive")

    import cv2

    records = []
    with Path(args.results).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.max_frames > 0:
        records = records[:args.max_frames]
    if not records:
        raise SystemExit("No JSONL records found")
    for prev, row in zip(records, records[1:]):
        if row["frame_id"] <= prev["frame_id"] or row.get("source") != prev.get("source"):
            raise SystemExit("Use a single ordered recording; choose its segment in the web player for looped logs")

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open source video: {args.source}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    out_fps = args.fps or source_fps
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    rendered = 0
    by_frame = {int(record["frame_id"]): record for record in records}
    first, last = int(records[0]["frame_id"]), int(records[-1]["frame_id"])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for frame_id in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Source ended before recorded frame {frame_id}")
            record = by_frame.get(frame_id, {})
            conflict_ids = {event[key] for event in record.get("conflicts", []) for key in ("id_a", "id_b")}
            for det in record.get("detections", []):
                x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy_px"]]
                cls = det.get("class", "object")
                tid = det.get("track_id")
                label = f"{cls} #{tid}" if tid is not None else cls
                color = (50, 50, 255) if tid in conflict_ids else (0, 220, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            latency = record.get("latency_ms", {})
            text = f"frame {frame_id} | {latency.get('pipeline_total', 0):.1f} ms | {len(record.get('detections', []))} boxes"
            cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 900), 42), (0, 0, 0), -1)
            cv2.putText(frame, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {out_path}")
            writer.write(frame)
            rendered += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if writer is None:
        raise SystemExit("No source frames matched the JSONL records")
    print(f"[OK] Replayed {len(records)} records over {rendered} source frames -> {out_path}")


if __name__ == "__main__":
    main()
