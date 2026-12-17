#!/usr/bin/env bash
set -euo pipefail

# Prepare the TrafficIntersect runtime on a Qualcomm Device Cloud shell.
# The adapter ships in c_worker; only Qualcomm's SDK headers are external.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

find_first() {
  find /opt /usr /home /data -type f -name "$1" 2>/dev/null | head -n 1 || true
}

QNN_HEADER="${QNN_H:-$ROOT/c_worker}"
WORKER_READY=0
if [[ -n "$QNN_HEADER" ]]; then
  if [[ -f "$QNN_HEADER" ]]; then QNN_HEADER_DIR="$(dirname "$QNN_HEADER")"; else QNN_HEADER_DIR="$QNN_HEADER"; fi
  if [[ -z "${QNN_INC:-}" ]]; then
    if [[ -f /usr/include/QNN/QnnInterface.h ]]; then
      QNN_INC=/usr/include/QNN
    else
      QNN_INTERFACE="$(find_first QnnInterface.h)"
      QNN_INC="${QNN_INTERFACE%/*}"
    fi
  fi
  if [[ -f "$QNN_HEADER_DIR/qnn.h" && -f "$QNN_INC/QnnInterface.h" ]] && command -v gcc >/dev/null && command -v make >/dev/null; then
    if make -C c_worker all QNN_H="$QNN_HEADER_DIR" QNN_INC="$QNN_INC"; then WORKER_READY=1; fi
  fi
fi
if [[ "$WORKER_READY" != 1 && ! -x c_worker/npu_worker ]] && ! command -v qnn-net-run >/dev/null; then
  echo "[ERROR] No compiled NPU worker or qnn-net-run found. The worker requires the project's qnn.h wrapper and QNN SDK headers." >&2
  echo "[ERROR] Set QNN_H to the wrapper directory and QNN_INC to the SDK header directory." >&2
  exit 2
fi

MODEL="${DET_MODEL:-models/yolo26n/yolo26n_fluid_w8a16.dlc}"
CONFLICT_MODEL="${CONFLICT_MODEL:-models/conflict_net/conflict_net_w8a16.dlc}"
test -f "$MODEL" || { echo "[ERROR] Missing detector model: $MODEL" >&2; exit 2; }
test -f "$CONFLICT_MODEL" || { echo "[WARN] ConflictNet model not found: $CONFLICT_MODEL"; }

if command -v qnn-net-run >/dev/null; then
  echo "[OK] qnn-net-run: $(command -v qnn-net-run)"
else
  echo "[WARN] qnn-net-run is unavailable; persistent c_worker is the only NPU path."
fi
if [[ -x c_worker/npu_worker ]]; then echo "[OK] NPU worker available: c_worker/npu_worker"; else echo "[WARN] Falling back to qnn-net-run per frame; verify output format and performance."; fi
echo "[OK] Detector: $MODEL"
echo "[NEXT] Verify both models: timeout 90s .venv/bin/python scripts/deploy/qdc_probe.py --backend npu"
echo "[NEXT] Start: .venv/bin/python web/server.py --backend npu --host 127.0.0.1 --port 8000 --results-dir outputs/qdc-runs"
