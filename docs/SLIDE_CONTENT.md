# TrafficIntersect-EdgeAI — Nội dung Slide Thuyết Trình

> **Mục tiêu**: Phát hiện xung đột giao thông thời gian thực tại nút giao từ camera góc cao (4K, 10 FPS) trên **Arduino VENTUNO Q (Qualcomm NPU)**.

---

## 1. Tổng quan Kiến trúc Pipeline

1. **Tiền xử lý (CPU)**: Đọc frame RGB (`3840×2160`), letterbox về kích thước tĩnh **`1×3×384×640`**.
2. **Stage 1 — Object Detection (NPU)**: **YOLO26n** finetune trên bộ dữ liệu FLUID (8 lớp: `car`, `moped`, `bus`, `trailer`, `truck`, `pedestrian`, `tricycle`, `van`), quantize **W8A16** (`yolo26n_fluid_w8a16.dlc`, `3.2 MB`), thực thi trên NPU qua **Persistent C-QNN Worker** (`c_worker/npu_worker.c`) giữ model thường trực thay vì cold-start từng frame.
3. **Stage 2 — Post-process & NMS (CPU)**: Lọc ngưỡng `conf ≥ 0.25`, NMS, khôi phục tọa độ bbox về ảnh gốc.
4. **Stage 3 — Ground Projection & Tracking (CPU)**: Chiếu tâm đáy bbox xuống mặt phẳng đường bằng Homography $H$ (`data/calibrations.json`), theo dõi quỹ đạo bằng `GreedyTracker` (`match_gate_m = 2.5 m`, `max_age_frames = 30`, `velocity_window = 5`).
5. **Stage 4 — Conflict Detection (NPU / CPU)**:
   - *Baseline*: Luật **TTC + DGT** (*Time-to-Collision + Dynamic Geometric Threshold*).
   - *Đề xuất (Level 3)*: **ConflictNet v2** (mạng 1D-CNN nhẹ học trên chuỗi đặc trưng cặp quỹ đạo `pair_seq`), quantize **W8A16** (`conflict_net_w8a16.dlc`).
6. **Stage 5 — Edge Web Visualizer**: FastAPI + WebSocket (`web/server.py`, `web/index.html`) stream realtime, vẽ vector hướng đi, điểm va chạm dự đoán, GT conflict (`[cf, cf + 10]`), khung vùng xung đột **1.75x**, bảng **Realtime Conflict Alerts** kèm ảnh crop 1.75x và thanh **Pipeline Latency** 4 màu.

---

## 2. Metric Detector — YOLO26n Finetune trên FLUID

*(Nguồn: `docs/detector_finetune.md` — 4.561 ảnh train / 806 val / 816 test từ cả 3 nút giao FI, FIDRT, TI; 50 epoch, `imgsz=640`, Colab T4)*

### 2.1. So sánh với COCO Pretrained (tập test 4 video — 24.501 nhãn, `conf=0.25`, `IoU=0.5`)

| Chỉ số | COCO Pretrained | YOLO26n Finetuned | Ghi chú |
| :--- | :---: | :---: | :--- |
| **Recall (tất cả 8 lớp)** | `0.011` | **`0.864`** | Tăng ~78x ở góc nhìn từ trên cao |
| **Precision (tất cả 8 lớp)** | — | **`0.823`** | `car`: `0.911`, `moped`: `0.754` |
| **Recall `car` / `moped`** | `0.020` / `0.000` | **`0.965`** / **`0.828`** | 2 lớp chiếm >92% tổng số nhãn |
| **Sai số tâm bbox (trung vị 4K)** | `8.7 px` | **`2.3 px`** | Giảm ~3.8x sai số định vị |
| **Val mAP50 / mAP50-95** | — | `0.50` / `0.34` | `car` đạt `0.975`; lớp hiếm (`van`, `tricycle`) kéo trung bình xuống |

### 2.2. Quantization & Latency NPU trên Qualcomm AI Hub (`Arduino VENTUNO Q`, 20 ảnh val — 774 nhãn)

| Phiên bản | Dung lượng | Latency NPU | Recall | Precision | Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ONNX Float (CPU) | — | — | `0.804` | `0.722` | Baseline float |
| Float (`qnn_dlc`) | `10 MB` | `2.86 ms` | `0.802` | `0.718` | Chính xác tương đương |
| **W8A16 (`qnn_dlc` — chọn)** | **`3.2 MB`** | **`2.95 ms`** | **`0.804`** | `0.712` | Giảm ~3x dung lượng, giữ nguyên Recall |
| W8A8 (loại) | — | `1.69 ms` | `0.186` | `0.109` | Mất recall do xe máy chỉ `8×4 px` (bước lượng tử ~`2.5 px`) |

---

## 3. Metric Tracking (`GreedyTracker`)

*(Nguồn: `docs/detector_finetune.md` — đoạn 1.200 frame trên `20250120`)*

| Cấu hình (`match_gate_m / max_age / vel_win`) | Đối tượng giữ đúng 1 ID | Số lần đổi ID |
| :--- | :---: | :---: |
| Mặc định (`2.5 m / 30 / 5`) | `144 / 198` (`72.7%`) | `955` |
| Grid search tốt nhất (`3.5 m / 30 / 5`) | `145 / 198` (`73.2%`) | `945` |

- Tham số tracker gần như không tạo khác biệt lớn; nguyên nhân ID switch chủ yếu do xe máy nhỏ ở góc nhìn 4K (recall `0.828` và rung bbox).

---

## 4. Metric Conflict Detection — Rule-based vs. ConflictNet v2

*(Nguồn: `models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log` — Test trên 3 video thuộc 3 nút giao: `FI_20250530_video-1`, `FI_20250530_video-2`, `TI_20250529_video-3`)*

| Tập đánh giá | Phương pháp | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| **ALL (3 nút giao)** | Rule-based (`TTC only`) | `0.0508` | `0.2215` | `0.0826` |
| **ALL (3 nút giao)** | Rule-based (`TTC + DGT`) | `0.0515` | `0.2468` | `0.0852` |
| **ALL (3 nút giao)** | **ConflictNet v2 (`th=0.5`)** | **`0.2545`** | `0.2247` | **`0.2387`** |
| `FI_20250530_video-1` | TTC + DGT / **ConflictNet v2** | `0.0798` / **`0.1724`** | `0.3333` / `0.0980` | `0.1288` / `0.1250` |
| `FI_20250530_video-2` | TTC + DGT / **ConflictNet v2** | `0.0259` / **`0.2909`** | `0.1653` / **`0.3967`** | `0.0448` / **`0.3357`** |
| `TI_20250529_video-3` | TTC + DGT / **ConflictNet v2** | `0.0667` / **`0.2963`** | `0.1667` / **`0.1905`** | `0.0952` / **`0.2319`** |

- **Điểm nhấn thuyết trình**:
  - **ConflictNet v2** tăng **Precision lên ~5x** (`0.0515 → 0.2545`) và **F1 lên ~2.8x** (`0.0852 → 0.2387`) so với `TTC + DGT` nhờ học ngữ cảnh quỹ đạo, giảm báo động giả ở hàng chờ đèn đỏ và xe chạy song song.
  - **ConflictNet NPU latency** (32 cặp xe, Qualcomm AI Hub job `jgz61mzk5`): **`0.091 ms`**.

---

## 5. Latency Pipeline (CPU Fallback vs. NPU VENTUNO Q)

*(Nguồn: `outputs/cpu_finetuned_cnet/ventunoq_report.json` & Qualcomm AI Hub)*

| Stage | ONNX CPU (PC Fallback) | NPU VENTUNO Q (AI Hub) |
| :--- | :---: | :---: |
| **Detect (YOLO26n W8A16)** | `190.08 ms` | **`2.95 ms`** |
| **NMS** | `19.47 ms` | *(CPU)* |
| **Tracking** | `4.47 ms` | *(CPU)* |
| **ConflictNet (32 cặp)** | `80.23 ms` | **`0.091 ms`** |
| **Tổng / FPS** | `294.25 ms` (**`3.40 FPS`**) | Đáp ứng realtime >10 FPS của camera |
