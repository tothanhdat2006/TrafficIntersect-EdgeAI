"""Save model detections and processing latency for each processed frame."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.core.schema import ConflictEvent, Detection
from src.eval.evaluation_report import ProcessLatency


def make_frame_record(
    *, source: str, source_kind: str, backend: str, record_index: int,
    frame_id: int, timestamp_ms: float, image_size: tuple[int, int],
    conflict_mode: str, track_epoch: int = 0, preprocess_ms: float,
    latency: ProcessLatency, detections: list[Detection], track_ids: list[int],
    events: list[ConflictEvent] | None = None,
) -> dict:
    """Coordinates and timestamps always refer to the original source frame."""
    width, height = image_size
    return {
        "schema_version": 2,
        "record_index": record_index,
        "source": source,
        "source_kind": source_kind,
        "frame_id": frame_id,
        "timestamp_ms": round(timestamp_ms, 3),
        "width": width,
        "height": height,
        "backend": backend,
        "conflict_mode": conflict_mode,
        "track_epoch": track_epoch,
        "latency_ms": {
            "preprocess": round(preprocess_ms, 4),
            "detect": round(latency.latency_detect, 4),
            "decode_nms": round(latency.latency_nms, 4),
            "tracking": round(latency.latency_tracking, 4),
            "conflict": round(latency.latency_conflict_process, 4),
            "pipeline_total": round(preprocess_ms + latency.total_ms, 4),
        },
        "detections": [
            {"class": det.cls, "confidence": det.conf, "track_id": tid, "xyxy_px": det.xyxy_px}
            for det, tid in zip(detections, track_ids, strict=True)
            if tid >= 0
        ],
        "conflicts": [asdict(event) for event in events or []],
    }


class FrameResultWriter:
    """Write one JSON Lines record per frame, including frames with no detections."""

    def __init__(self, output_dir: Path, *, source: str, source_kind: str, backend: str) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = output_dir / f"frames_{started}_{uuid4().hex[:12]}.jsonl"
        self._file = self.path.open("x", encoding="utf-8", buffering=1)
        self.source = source
        self.source_kind = source_kind
        self.backend = backend
        self._index = 0

    def __enter__(self) -> FrameResultWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    def write(
        self, *, frame_id: int, timestamp_ms: float, image_size: tuple[int, int],
        conflict_mode: str, track_epoch: int = 0,
        preprocess_ms: float, latency: ProcessLatency,
        detections: list[Detection], track_ids: list[int],
        events: list[ConflictEvent] | None = None,
    ) -> dict:
        record = make_frame_record(
            source=self.source, source_kind=self.source_kind, backend=self.backend,
            record_index=self._index, frame_id=frame_id, timestamp_ms=timestamp_ms,
            image_size=image_size, conflict_mode=conflict_mode, track_epoch=track_epoch,
            preprocess_ms=preprocess_ms, latency=latency, detections=detections,
            track_ids=track_ids, events=events,
        )
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        self._index += 1
        return record
