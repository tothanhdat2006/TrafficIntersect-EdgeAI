"""Run a small inference smoke check before starting the QDC web application.

This reports host-observed time, not end-to-end video FPS or NPU-only latency.
Use --backend onnx locally to exercise the same checks without a QNN device.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.server import InferenceEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["npu", "onnx"], default="npu")
    args = parser.parse_args()
    is_npu = args.backend == "npu"
    detector = ROOT / "models/yolo26n_fluid" / ("yolo26n_fluid_w8a16.dlc" if is_npu else "best.onnx")
    conflict = ROOT / "models/conflict_net_kaggle/conflict_net_work" / ("conflict_net_w8a16.dlc" if is_npu else "conflict_net.onnx")
    alternate = ROOT / "models" / conflict.name
    if not conflict.is_file():
        conflict = alternate
    if not detector.is_file() or not conflict.is_file():
        raise SystemExit(f"Missing detector or conflict model: {detector}, {conflict}")
    worker = ROOT / "c_worker/npu_worker"
    if is_npu and not worker.is_file() and not shutil.which("qnn-net-run"):
        raise SystemExit("No NPU worker or qnn-net-run found; run scripts/qdc_setup.sh on the device first.")
    engine = None
    try:
        engine = InferenceEngine(detector, conflict, backend=args.backend, size_hw=(384, 640))
        t0 = time.perf_counter()
        outputs = engine.detect(np.zeros((1, 3, 384, 640), dtype=np.float32))
        elapsed_ms = (time.perf_counter() - t0) * 1000
        sizes = sorted(int(np.asarray(output).size) for output in outputs)
        if sizes != [4 * 5040, 8 * 5040] or any(not np.isfinite(output).all() for output in outputs):
            raise RuntimeError(f"Unexpected detector outputs: element counts {sizes}; expected 20160 and 40320 finite floats")
        predictor = engine.make_conflict_predictor()
        if predictor is None:
            raise RuntimeError("ConflictNet could not be initialized")
        predictor.prob_th = 0.0
        t1 = time.perf_counter()
        scores = predictor.score_pairs([(1, 2)], [np.zeros(12, dtype=np.float32)])
        conflict_ms = (time.perf_counter() - t1) * 1000
        if len(scores) != 1 or not np.isfinite(scores[0][2]) or not 0 <= scores[0][2] <= 1:
            raise RuntimeError("ConflictNet did not return a finite probability")
        print(json.dumps({"backend": engine.runtime_label, "detector_output_elements": sizes,
                          "detector_host_ms": round(elapsed_ms, 2), "conflict_host_ms": round(conflict_ms, 2),
                          "test": "synthetic zero tensors", "note": "host-observed, not end-to-end video FPS"}, indent=2))
    finally:
        if engine is not None:
            for runner in (engine.worker, engine.cnet_worker):
                if runner is not None:
                    runner.proc.terminate()
                    runner.proc.wait(timeout=5)


if __name__ == "__main__":
    main()
