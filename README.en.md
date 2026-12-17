# TrafficIntersect-EdgeAI

**Real-time Urban Intersection Traffic Conflict Early-Warning System on Arduino VENTUNO Q (Qualcomm NPU)**

**Language:** [Tiếng Việt](README.md) | **English** | [简体中文](README.zh.md)

![Platform](https://img.shields.io/badge/Platform-Arduino_VENTUNO_Q_(Qualcomm_NPU)-00979D?style=flat-square)
![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=flat-square)
![Detector](https://img.shields.io/badge/Detector-YOLO26n_(W8A16)-FF6F00?style=flat-square)
![Conflict Model](https://img.shields.io/badge/Conflict-ConflictNet-6A1B9A?style=flat-square)
![Level](https://img.shields.io/badge/Capstone-Level_3_%C2%B7_Custom_Models-0F766E?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-FLUID-2E7D32?style=flat-square)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)

---

## Table of Contents

- [Overview & Implementation Level](#overview--implementation-level)
- [Presentation Slides & Video Demos](#presentation-slides--video-demos)
- [System Architecture](#system-architecture)
- [Quick Start](#quick-start)
  - [1. Run on PC (ONNX CPU)](#1-run-on-pc-onnx-cpu)
  - [2. Deploy on Arduino VENTUNO Q (NPU)](#2-deploy-on-arduino-ventuno-q-npu)
  - [3. Deploy via Qualcomm Device Cloud](#3-deploy-via-qualcomm-device-cloud)
  - [4. Command-Line Evaluation (CLI)](#4-command-line-evaluation-cli)
- [Experimental Results](#experimental-results)
- [References & Team Contributions](#references--team-contributions)
- [Directory Structure](#directory-structure)
- [License](#license)
- [Citation](#citation)

---

## Overview & Implementation Level

- **Selected Capstone Level:** **Level 3 · Custom Problem, Custom Models** (custom fine-tuned 8-class top-down `YOLO26n` detector, custom-designed and trained temporal `ConflictNet` model, end-to-end inference pipeline, persistent C-QNN NPU worker, and interactive monitoring UI).
- **Problem Statement:** Naive vehicle counters or 2D pixel-distance rules trigger frequent false alarms when vehicles wait in red-light queues or travel in adjacent parallel lanes. **TrafficIntersect-EdgeAI** addresses this by detecting 8 top-down road-user classes, projecting trajectories onto real-world ground coordinates (in meters) via a homography matrix, and predicting near-miss collision risks over temporal windows with **ConflictNet** directly on the edge device.

![TrafficIntersect-EdgeAI Web Dashboard Demo](demo/demo_preview.gif)

---

## Presentation Slides & Video Demos

- **Presentation Deck (11 slides):** [slides/TrafficIntersect_EdgeAI.pptx](slides/TrafficIntersect_EdgeAI.pptx) | [slides/slides.pdf](slides/slides.pdf) | Talk Script & Q&A: [slides/talk_script.md](slides/talk_script.md)
- **Local Demo Video (2m 45s, 3 intersections):** [demo/demo_3intersections.mp4](demo/demo_3intersections.mp4)
- **Merged 3-Intersection Walkthrough (FIDRT → FI → TI, GT-matched conflicts):** https://drive.google.com/open?id=1PSFzy_sTv3VH36E2ZbUwRTODNX6zd-5m
- **45s Clip — FIDRT (`20250120_video`, GT-matched conflict `score=0.71` & `0.63`):** https://drive.google.com/open?id=1cQeGA2O2fsJGA3f1_kMJOWxlHblDSgDI
- **45s Clip — FI (`20250121_video-2`, GT-matched conflict `score=0.68`):** https://drive.google.com/open?id=1LsbyGpx8L6FJ9YOvpfe4IS24dCR04DCu
- **45s Clip — TI (`20250529_video-2`, GT-matched conflict `score=0.69`):** https://drive.google.com/open?id=1kkc2sPEN1wpmMm33tLW9Gwjg8JJa7d9t
- **Operations Demo 2m44s (Continuous NPU, conflicts, 8-class colors & km/h speed):** https://drive.google.com/open?id=1lc_qwfi5udNvDAy49DFOkAzjGvJmU2lh
- **Operations Demo (Continuous NPU, 8-class bounding boxes & km/h speeds):** https://drive.google.com/open?id=1sGQyVkSLvuQX591MQNgGAtj9L0-ljBuf
- **Full Traffic Engineering UI Walkthrough (with feature captions):** https://drive.google.com/open?id=1tbD4BJ91elowXN80J3YvL6j7R7dEliHX
- **Shared Google Drive Folder:** https://drive.google.com/open?id=1Z1XxoiqrS5Dgmjs9UTZfr1TDvjxDXLaF

The web interface (`FastAPI` + `WebSocket`) enables live frame-by-frame observation, validation, and debugging:

- **Live Processing Stream:** Select local clips in `data/`, upload any MP4 file, or connect a browser camera to visualize bounding boxes, motion vectors, and predicted conflict points.
- **Realtime Conflict Alerts with `1.75x` Crops:** Whenever a vehicle pair triggers an alert, the UI crops a `1.75x` context box around the interacting pair, deduplicates repeated pair alerts, and pushes the latest event to the top of the feed.
- **Interactive Verification Tools:** Toggle the red conflict zone (`🟥 Zone: ON/OFF`), pause to overlay ground-truth boxes and IoU (`👁 Show GT`), switch live between heuristic (**TTC + DGT**) and **ConflictNet**, and inspect stage-by-stage timing in **Pipeline Latency**.

---

## System Architecture

```mermaid
flowchart LR
    A["4K Frame<br/>(Resize 384×640)"] --> B["1. YOLO26n W8A16<br/>(NPU / c_worker)"]
    B --> C["2. NMS & Homography H<br/>(CPU → Ground Meters)"]
    C --> D["3. GreedyTracker<br/>(CPU → Tracks & Velocity)"]
    D --> E["4. ConflictNet / TTC+DGT<br/>(NPU / CPU)"]
    E --> F["WebSocket UI &<br/>Realtime Alerts"]
```

The end-to-end pipeline consists of four stages:

1. **Vehicle Detection (NPU):** Each 4K frame is letterboxed to `384×640` and processed by **YOLO26n** (fine-tuned on 8 FLUID classes: `car`, `moped`, `bus`, `trailer`, `truck`, `pedestrian`, `tricycle`, `van`; quantized to **W8A16** at `3.2 MB`). On VENTUNO Q, `c_worker/npu_worker.c` keeps both models resident in NPU memory to eliminate per-frame initialization overhead.
2. **Ground-Plane Projection (CPU):** After NMS, bounding-box centers are projected from 2D image coordinates onto the physical road plane (in meters) via a per-video homography matrix ($H$).
3. **Trajectory Tracking (CPU):** `GreedyTracker` associates detections across consecutive frames to construct trajectories and estimate smooth least-squares velocity vectors.
4. **Conflict Prediction (NPU / CPU):** Users can toggle live between the geometric rule baseline (**TTC + DGT**) and **ConflictNet** (a static `(32, 12, 1, 5)` 4D `Conv2d` + `Linear` network with `4,833` parameters operating directly on 5-frame pair motion sequences).

---

## Quick Start

### Prerequisites
- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/) package manager (recommended) or `pip`

### 1. Run on PC (ONNX CPU)

Install all dependencies and launch the web server:

```bash
uv sync
uv run python web/server.py --backend onnx --port 8000
```

Open `http://localhost:8000` in your browser.

To prepare all 14 FLUID videos locally, place the trajectory and conflict CSV files under `data/fluid/sites/{FI,FIDRT,TI}/derived_data/`, then run:

```bash
uv run python scripts/prepare_fluid_web.py
uv run python scripts/download_fluid_web.py
uv run python scripts/prepare_traffic_analysis.py
```

The first command computes per-video homography calibration matrices and prepares conflict ground truth; the second downloads the FI and TI video archives from Figshare (~13.7 GB) with checksum verification and resume support; the third builds lookup indices for conflict events, turning movements, and signal timings. Place the three FIDRT videos inside `data/fluid/video/` or `data/fluid/video/FIDRT/`. Note that calibrations match FLUID coordinates rather than an external survey, and drone reference images come from FLUID rather than live satellite tiles.

The UI also supports browser cameras and `rtsp://` / `rtsps://` streams under **Live Video Source** (RTSP is opened server-side; browser webcam requires localhost or HTTPS). Without a camera homography matrix, the system performs detection and tracking without metric conflict alerts; supplying a 3×3 pixel-to-meter matrix (matched to 640 px width for browser webcams) enables conflict analysis.

### 2. Deploy on Arduino VENTUNO Q (NPU)

Package the runtime code and compiled models into `dist/ventunoq_bundle.zip`:

```bash
uv run python scripts/package_for_ventunoq.py
```

Copy the archive to VENTUNO Q, extract it, build the persistent C-QNN worker, and start the NPU-backed server:

```bash
# Build persistent C-QNN worker keeping models resident on NPU
cd c_worker && make && cd ..

# Start web server using NPU backend
python3 web/server.py --backend npu --port 8000
```

### 3. Deploy via Qualcomm Device Cloud

After opening a QDC Interactive Shell + SSH session and uploading `dist/ventunoq_bundle.zip`:

```bash
unzip -o ventunoq_bundle.zip -d trafficintersect
cd trafficintersect
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
chmod +x scripts/qdc_setup.sh
./scripts/qdc_setup.sh
timeout 90s .venv/bin/python scripts/qdc_probe.py --backend npu
.venv/bin/python web/server.py --backend npu --host 127.0.0.1 --port 8000 --results-dir outputs/qdc-runs
```

`qdc_setup.sh` locates the QNN SDK and compiles the NPU worker (set `QNN_INC` if headers live in a custom directory). Access the web server via the SSH/port-forwarding command shown in QDC's Connect panel. The public dataset bucket is [`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset) — fetch a single clip first rather than copying the full 18 GB into a cloud session. See [docs/qdc-ventunoq.md](docs/qdc-ventunoq.md) for the tested Ubuntu 24.04 ARM64 / QAIRT 2.49 setup guide.

### 4. Command-Line Evaluation (CLI)

```bash
uv run python scripts/run_ventunoq.py --backend onnx \
  --model models/yolo26n_fluid/best.onnx --source data/fluid/video/20250120_video.mp4
```

The CLI saves `frames_*.jsonl` under `--output-dir` (and the web server writes the same schema under `--results-dir`), logging per-frame metadata, stage latencies, normalized/pixel post-NMS boxes, track IDs, and conflict events.

Use `--no-render --max-frames 0` for benchmark-only runs, or add `--stream-json` to emit lightweight JSONL over SSH without transferring overlay frames:

```bash
python3 scripts/run_ventunoq.py --backend npu --source clip.mp4 \
  --model models/yolo26n_fluid/yolo26n_fluid_w8a16.dlc \
  --no-render --stream-json --max-frames 0 > frames.jsonl
```

Render an offline replay MP4 locally from saved JSONL with `scripts/replay_results.py`:

```bash
python3 scripts/replay_results.py --source clip.mp4 \
  --results frames.jsonl --output replay.mp4
```

To stream pre-letterboxed model-size frames over WebSocket to `/ws/infer` (see [docs/streaming.md](docs/streaming.md)):

```bash
uv run python scripts/stream_video.py --url ws://127.0.0.1:8002/ws/infer \
  --source data/fluid/video/20250120_video.mp4 \
  --calib-json data/calibrations.json --require-npu
```

Open `/replay` in replay-only mode (no local model loaded) to inspect saved JSONL results or record live streamed inference from an HF Bucket video via tunnel:

```bash
uv run python web/server.py --replay-only --host 127.0.0.1 --port 8010
```

`pipeline_total` sums preprocessing, detector inference, decode/NMS, tracking, and conflict analysis (excluding video decoding, drawing, or web transport).

---

## Experimental Results

All models were trained and evaluated on held-out videos across the three **FLUID** intersections (`FI`, `FIDRT`, and `TI`).

### 1. Vehicle Detection (`YOLO26n`)

Stock COCO weights barely detect small top-down vehicles. After 50 epochs of fine-tuning on FLUID (`4,561` train / `806` val / `816` test images), tested on 4 held-out videos (`24,501` labels):

| Metric | COCO Pretrained | YOLO26n Fine-tuned | Notes |
| :--- | :---: | :---: | :--- |
| **Recall (8 classes)** | `0.011` | **`0.864`** | Captures most top-down road users |
| **Precision (8 classes)** | — | **`0.823`** | `car`: `0.911`, `moped`: `0.754` |
| **Recall (`car` / `moped`)** | `0.020` / `0.000` | **`0.965`** / **`0.828`** | Dominates >92% of traffic volume |
| **Median Center Error (4K)** | `8.7 px` | **`2.3 px`** | ~3.8x tighter ground localization |

Quantization and NPU latency results on Qualcomm AI Hub (`Arduino VENTUNO Q`, checked on 20 val images / 774 labels):

| Variant | File Size | NPU Latency | Recall | Precision | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ONNX Float (CPU) | — | — | `0.804` | `0.722` | Uncompressed baseline |
| Float (`qnn_dlc`) | `10 MB` | `2.86 ms` | `0.802` | `0.718` | Direct float execution on NPU |
| **W8A16 (`qnn_dlc`, selected)** | **`3.2 MB`** | **`2.95 ms`** | **`0.804`** | `0.712` | >3x smaller, zero Recall loss |
| W8A8 (rejected) | — | `1.69 ms` | `0.186` | `0.109` | ~`2.5 px` step destroys `8×4 px` mopeds |

### 2. Trajectory Tracking (`GreedyTracker`)

Evaluated across `1,200` frames of `20250120`: default parameters (`2.5 m / 30 frames / 5`) maintain a single ID for **`144 / 198`** objects (**`72.7%`**), nearly matching the grid-search optimum (`145 / 198` at `3.5 m`).

### 3. Conflict Detection: Rule-Based vs. `ConflictNet`

Evaluated on 3 held-out test videos across `FI` and `TI` (`FI_20250530_video-1`, `FI_20250530_video-2`, `TI_20250529_video-3`):

| Evaluation Scope | Method | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| Combined (3 test videos) | Rule-based (`TTC only`) | `0.0508` | `0.2215` | `0.0826` |
| Combined (3 test videos) | Rule-based (`TTC + DGT`) | `0.0515` | **`0.2468`** | `0.0852` |
| Combined (3 test videos) | **ConflictNet (`th=0.5`)** | **`0.2545`** | `0.2247` | **`0.2387`** |

By learning directly from 5-frame relative trajectory dynamics instead of rigid extrapolation rules, **ConflictNet** cuts false positives dramatically (**~5x higher Precision** and **~2.8x higher F1** than `TTC + DGT`), running 32 vehicle pairs in just **`0.091 ms`** on the VENTUNO Q NPU (Qualcomm AI Hub job `jgz61mzk5`).

### 4. Qualcomm AI Hub Job Ledger (`Arduino VENTUNO Q`, `qnn_dlc`)

- **YOLO26n (8-class FLUID — stored in [`models/yolo26n_fluid/aihub_jobs.json`](models/yolo26n_fluid/aihub_jobs.json)):**
  - Float: Compile `jgdj1ojkg` | Profile `j5qjq3kmg` | Inference check `jpvjkvomp`
  - **W8A16 (selected):** Quantize `jp8lyz98g` | Compile `jgkjx3nop` | Profile `jgoj630d5` | Inference check `jpejmk105`
  - W8A8 (ablation, rejected): Quantize `jgoj63j45` | Compile `j5wj6qjjg` | Profile `j5mjx3rq5` | Inference check `jprz3eke5`
- **ConflictNet (stored in [`models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log`](models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log)):**
  - **W8A16:** Quantize `jgldjxw85` | Compile & Profile `jgz61mzk5` | Inference check `jp19rj125`

### 5. End-to-End Pipeline Speed

| Stage | ONNX CPU (PC) | NPU VENTUNO Q (AI Hub) |
| :--- | :---: | :---: |
| Detect (`YOLO26n W8A16`) | `190.08 ms` | **`2.95 ms`** |
| NMS | `19.47 ms` | *(runs on CPU)* |
| Tracking | `4.47 ms` | *(runs on CPU)* |
| ConflictNet (32 pairs) | `80.23 ms` | **`0.091 ms`** |
| **Total / Throughput** | `294.25 ms` (**`3.40 FPS`**) | **Meets `10 FPS` camera budget** |

*(Note: All packaged model files are `< 10 MB`; raw 13.7–18 GB FLUID videos are excluded from git/archives and downloaded via `scripts/download_fluid_web.py` or [`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset).)*

---

## References & Team Contributions

- **Reused Foundations & Open-Source Tooling:**
  - Ultralytics `YOLO26n` base architecture for fine-tuning; `qai-hub` CLI/SDK for quantization, compilation, and cloud device profiling.
  - Qualcomm QNN runtime libraries and headers (`libQnnHtp.so`, `/usr/include/QNN`) provided on VENTUNO Q.
  - **FLUID** urban intersection dataset (`FI`, `FIDRT`, `TI`) providing raw videos, trajectory/conflict annotations, calibration homographies, and drone reference maps.
- **Original Team Design & Implementation:**
  - Dataset preparation, 8-class `YOLO26n` fine-tuning, and ONNX graph export splitting static `(1,4,5040)` / `(1,8,5040)` outputs (`scripts/finetune_yolo.py`, `scripts/aihub_deploy.py`).
  - Design and training of **`ConflictNet`** (12 translation- and rotation-invariant pair features, static `(32,12,1,5)` 4D `Conv2d` + `Linear` model with `4,833` parameters) alongside `TTC` / `TTC+DGT` baselines (`src/core/conflict_net.py`, `notebooks/05_train_conflict_net.ipynb`).
  - Core inference pipeline in `src/core/` (`pipeline.py`, `tracker.py`, `conflict.py`, `schema.py`), overlay renderer, and stage latency profiler (`src/`).
  - Persistent C-QNN NPU binary-pipe worker (`c_worker/npu_worker.c`, `c_worker/qnn.h`, `c_worker/Makefile`) and QDC deployment scripts (`scripts/qdc_setup.sh`, `scripts/package_for_ventunoq.py`).
  - Real-time `FastAPI + WebSocket` web UI, 6-tab Traffic Engineering workspace, `1.75x` conflict-zone alert crops, and streaming/replay tools (`web/`, `scripts/stream_video.py`, `scripts/replay_results.py`).
  - 11-slide Capstone presentation deck and speaker notes (`slides/`, `scripts/generate_slides.py`).

---

## Directory Structure

```text
TrafficIntersect-EdgeAI/
├── c_worker/                 # Persistent C-QNN NPU worker (npu_worker.c, qnn.h, Makefile)
├── configs/                  # YAML model, device, and profiler configuration (default.yaml)
├── data/                     # Sample videos, homographies (calibrations.json), GT labels, and uploads
├── demo/                     # Merged 3-intersection demo video (demo_3intersections.mp4) & GIF (demo_preview.gif)
├── docs/                     # Technical notes (detector_finetune.md, ct2_observations.md, qdc-ventunoq.md)
├── models/                   # YOLO26n & ConflictNet weights (.pt, .onnx, .dlc) + aihub_jobs.json
├── notebooks/                # AI Hub compile/profile, training, demo export, and clean evaluation notebooks
├── scripts/                  # Training, AI Hub quantization, CLI benchmark, and VENTUNO Q / submission packagers
├── slides/                   # Presentation deck (.pptx, .pdf, .tex) and talk script + Q&A (talk_script.md)
├── src/                      # Core system modules:
│   ├── core/                 #   pipeline.py, tracker.py, conflict.py, conflict_net.py, schema.py
│   ├── config_loader.py      #   YAML configuration loader
│   ├── frame_reader.py       #   Video / camera frame reader
│   ├── overlay_renderer.py   #   Bounding box, trajectory, red conflict zone, and 1.75x alert crops
│   ├── latency_profiler.py   #   Per-stage latency profiler
│   └── evaluation_report.py  #   Evaluation metrics & report generator
├── web/                      # FastAPI + WebSocket server (server.py) and dashboard frontend
├── LICENSE                   # Apache License 2.0
├── pyproject.toml            # uv project configuration and dependencies
├── requirements.txt          # pip-compatible dependencies
├── README.md                 # Vietnamese README
├── README.en.md              # English README
└── README.zh.md              # Simplified Chinese README
```

---

## License

The source code of **TrafficIntersect-EdgeAI** is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details. The **FLUID** dataset and third-party components (`Ultralytics YOLO`, `Qualcomm AI Hub / QNN SDK`) remain subject to their respective licenses and citation terms.

---

## Citation

This project uses the **FLUID** dataset (*A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories*). If you use this dataset or reference its benchmark, please cite:

```bibtex
@article{Chen2026,
  author = {Chen, Yiyang and Wu, Zhigang and Zheng, Guohong and Wu, Xuesong and Xu, Liwen and Tang, Haoyuan and He, Zhaocheng and Zeng, Haipeng},
  title = {A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories},
  journal = {Scientific Data},
  year = {2026},
  volume = {},
  number = {},
  pages = {},
  doi = {10.1038/s41597-026-07110-9},
  url = {https://doi.org/10.1038/s41597-026-07110-9},
  issn = {2052-4463},
  note = {Accepted: 2026-03-19}
}

@article{Chen2025,
author = "Yiyang Chen and Zhigang Wu and Guohong Zheng and Xuesong Wu and Liwen Xu and Haoyuan Tang and Zhaocheng He and Haipeng Zeng",
title = "{FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories}",
year = "2025",
month = "8",
url = "https://figshare.com/articles/dataset/FLUID_A_Fine-Grained_Lightweight_Urban_Signalized-Intersection_Dataset_of_Dense_Conflict_Trajectories/29974954",
doi = {10.6084/m9.figshare.29974954.v1}
}

@article{chen2025fluid,
  title = {FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories},
  author = {Chen, Yiyang and Wu, Zhigang and Zheng, Guohong and Wu, Xuesong and Xu, Liwen and Tang, Haoyuan and He, Zhaocheng and Zeng, Haipeng},
  journal = {arXiv preprint arXiv:2509.00497},
  year = {2025},
  note = {Guangdong Provincial Key Laboratory of Intelligent Transportation Systems, Sun Yat-sen University},
  url = {https://arxiv.org/abs/2509.00497}
}
```
