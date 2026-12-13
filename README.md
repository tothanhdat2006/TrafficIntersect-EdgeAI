# TrafficIntersect-EdgeAI

**Hệ thống cảnh báo sớm xung đột giao thông tại nút giao đô thị trên thiết bị biên Arduino VENTUNO Q (Qualcomm NPU)**

![Platform](https://img.shields.io/badge/Platform-Arduino_VENTUNO_Q_(Qualcomm_NPU)-00979D?style=flat-square)
![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=flat-square)
![Detector](https://img.shields.io/badge/Detector-YOLO26n_(W8A16)-FF6F00?style=flat-square)
![Conflict Model](https://img.shields.io/badge/Conflict-ConflictNet_v2-6A1B9A?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-FLUID-2E7D32?style=flat-square)

---

## Tổng quan

Các giải pháp đếm phương tiện hay đo khoảng cách điểm ảnh 2D đơn thuần thường phát sinh nhiều cảnh báo giả khi xe dừng chờ đèn đỏ hoặc di chuyển song song khác làn. **TrafficIntersect-EdgeAI** giải quyết bài toán này bằng cách kết hợp nhận diện 8 loại phương tiện từ góc camera trên cao, chiếu quỹ đạo xuống mặt phẳng đường thực tế (đơn vị mét) qua ma trận homography, và dự đoán nguy cơ va chạm theo chuỗi thời gian bằng mạng học sâu **ConflictNet v2** ngay trên thiết bị biên.

---

## Demo & Giao diện giám sát

<!-- Thay dòng dưới đây bằng link video MP4, GIF hoặc YouTube sau khi quay -->
> **Video demo:** `[Chèn link video hoặc GIF tại đây]`

Giao diện web (`FastAPI` + `WebSocket`) cho phép quan sát, kiểm chứng và gỡ lỗi trực tiếp từng khung hình:

- **Luồng xử lý trực tiếp:** Chọn video có sẵn trong `data/`, tải lên tệp MP4 bất kỳ từ máy cá nhân hoặc sử dụng trực tiếp camera trình duyệt để quan sát bounding box, vector hướng di chuyển và điểm giao cắt dự đoán.
- **Cảnh báo kèm ảnh cắt `1.75x` (Realtime Conflict Alerts):** Khi phát hiện cặp phương tiện có nguy cơ va chạm, hệ thống tự động cắt vùng `1.75x` quanh cặp xe để giữ nguyên bối cảnh xung quanh, gộp các cảnh báo trùng cặp và đẩy sự kiện mới nhất lên đầu danh sách.
- **Công cụ kiểm tra trực quan:** Bật/tắt vùng xung đột màu đỏ (`🟥 Zone: ON/OFF`), tạm dừng khung hình để đối chiếu với nhãn thực tế (`👁 Show GT`), chuyển đổi tức thì giữa luật hình học (**TTC + DGT**) và **ConflictNet v2**, đồng thời theo dõi chi tiết độ trễ từng bước qua thanh **Pipeline Latency**.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    A["Khung hình 4K<br/>(Resize 384×640)"] --> B["1. YOLO26n W8A16<br/>(NPU / c_worker)"]
    B --> C["2. NMS & Homography H<br/>(CPU → Tọa độ mét)"]
    C --> D["3. GreedyTracker<br/>(CPU → Quỹ đạo & Vận tốc)"]
    D --> E["4. ConflictNet v2 / TTC+DGT<br/>(NPU / CPU)"]
    E --> F["WebSocket UI &<br/>Realtime Alerts"]
```

Quy trình xử lý khép kín gồm 4 giai đoạn:

1. **Nhận diện phương tiện (NPU):** Khung hình 4K được co gọn về kích thước `384×640` và đưa qua **YOLO26n** (đã finetune trên bộ dữ liệu FLUID với 8 lớp: `car`, `moped`, `bus`, `trailer`, `truck`, `pedestrian`, `tricycle`, `van`; bản lượng tử hóa **W8A16** dung lượng `3.2 MB`). Trên board VENTUNO Q, `c_worker/npu_worker.c` giữ model nằm thường trực trên NPU để triệt tiêu độ trễ nạp lại ở mỗi frame.
2. **Quy đổi sang tọa độ thực (CPU):** Sau bước lọc NMS, tâm đáy của mỗi bounding box được chiếu từ không gian ảnh 2D xuống mặt phẳng đường thực tế (đơn vị mét) thông qua ma trận homography ($H$).
3. **Theo dõi quỹ đạo (CPU):** `GreedyTracker` liên kết các đối tượng qua từng khung hình liên tiếp để dựng quỹ đạo chuyển động và ước lượng vector vận tốc của từng phương tiện.
4. **Dự đoán xung đột (NPU / CPU):** Người dùng có thể chuyển đổi trực tiếp trên giao diện giữa bộ luật hình học (**TTC + DGT**) và mạng học sâu **ConflictNet v2** (kiến trúc 1D-CNN đánh giá trực tiếp chuỗi quỹ đạo của từng cặp xe).

---

## Bắt đầu nhanh

### Yêu cầu môi trường
- Python `>= 3.11`
- Trình quản lý gói [`uv`](https://docs.astral.sh/uv/) (khuyến nghị) hoặc `pip`

### 1. Chạy thử trên PC (ONNX CPU)

Cài đặt toàn bộ thư viện phụ thuộc và khởi chạy web server:

```bash
uv sync
uv run python web/server.py --backend onnx --port 8000
```

Sau khi server khởi động, mở trình duyệt tại địa chỉ `http://localhost:8000`.

### 2. Triển khai lên Arduino VENTUNO Q (NPU)

Đóng gói mã nguồn và trọng số thành tệp `dist/ventunoq_bundle.zip`:

```bash
uv run python scripts/package_for_ventunoq.py
```

Chép tệp zip sang board VENTUNO Q, giải nén và thực hiện biên dịch + khởi chạy:

```bash
# Biên dịch worker C-QNN giữ model thường trực trên NPU
cd c_worker && make && cd ..

# Khởi chạy web server sử dụng backend NPU
python3 web/server.py --backend npu --port 8000
```

### 3. Đánh giá nhanh qua dòng lệnh (CLI)

```bash
uv run python scripts/run_ventunoq.py --backend onnx --video data/FI_20250120_video_5min.mp4
```

---

## Kết quả thực nghiệm

Toàn bộ mô hình được huấn luyện và đánh giá trên các video tách riêng của bộ dữ liệu **FLUID** tại 3 nút giao: `FI`, `FIDRT` và `TI`.

### 1. Nhận diện phương tiện (`YOLO26n`)

Model COCO pretrained mặc định gần như không bắt được phương tiện ở góc nhìn camera trên cao. Sau khi finetune 50 epoch trên tập FLUID (`4.561` ảnh train / `806` val / `816` test) và kiểm tra trên 4 video độc lập (`24.501` nhãn):

| Chỉ số | COCO Pretrained | YOLO26n Finetuned | Ghi chú / Ý nghĩa |
| :--- | :---: | :---: | :--- |
| **Recall (8 lớp)** | `0.011` | **`0.864`** | Bắt được phần lớn phương tiện từ góc cao |
| **Precision (8 lớp)** | — | **`0.823`** | `car`: `0.911`, `moped`: `0.754` |
| **Recall (`car` / `moped`)** | `0.020` / `0.000` | **`0.965`** / **`0.828`** | Hai nhóm chiếm >92% lưu lượng thực tế |
| **Sai số tâm bbox (ảnh 4K)** | `8.7 px` | **`2.3 px`** | Định vị tâm xe chính xác hơn ~3.8x |

Kết quả lượng tử hóa và đo đạc trên NPU của VENTUNO Q (Qualcomm AI Hub, tập kiểm định 20 ảnh val):

| Phiên bản | Dung lượng | Độ trễ NPU | Recall | Precision | Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ONNX Float (CPU) | — | — | `0.804` | `0.722` | Bản gốc chưa nén (baseline) |
| Float (`qnn_dlc`) | `10 MB` | `2.86 ms` | `0.802` | `0.718` | Chạy float trực tiếp trên NPU |
| **W8A16 (`qnn_dlc`, bản chọn)** | **`3.2 MB`** | **`2.95 ms`** | **`0.804`** | `0.712` | Nhỏ gọn hơn ~3x, giữ nguyên Recall |
| W8A8 (loại) | — | `1.69 ms` | `0.186` | `0.109` | Bước lượng tử ~`2.5 px` làm mất xe máy (`8×4 px`) |

### 2. Theo dõi quỹ đạo (`GreedyTracker`)

Đánh giá trên `1.200` frame của video `20250120`: cấu hình mặc định (`2.5 m / 30 frames / 5`) duy trì ổn định 1 ID cho **`144 / 198`** đối tượng (**`72.7%`**), tiệm cận mức tốt nhất khi dò lưới tham số (`145 / 198` tại ngưỡng `3.5 m`).

### 3. Phát hiện xung đột: Luật cứng vs. `ConflictNet v2`

Đánh giá trên 3 video test thuộc cả 3 nút giao (`FI_20250530_video-1`, `FI_20250530_video-2`, `TI_20250529_video-3`):

| Tập đánh giá | Phương pháp | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| Tổng hợp 3 nút giao | Luật cứng (`TTC only`) | `0.0508` | `0.2215` | `0.0826` |
| Tổng hợp 3 nút giao | Luật cứng (`TTC + DGT`) | `0.0515` | **`0.2468`** | `0.0852` |
| Tổng hợp 3 nút giao | **ConflictNet v2 (`th=0.5`)** | **`0.2545`** | `0.2247` | **`0.2387`** |

Nhờ học trực tiếp từ chuỗi quỹ đạo thay vì chỉ dựa vào ngưỡng hình học, **ConflictNet v2** giảm mạnh cảnh báo giả (tăng Precision **~5x** và F1 **~2.8x** so với `TTC + DGT`), với độ trễ suy luận chỉ **`0.091 ms`** cho 32 cặp xe trên NPU (Qualcomm AI Hub job `jgz61mzk5`).

### 4. Tốc độ xử lý toàn pipeline

| Giai đoạn | ONNX CPU (PC) | NPU VENTUNO Q (AI Hub) |
| :--- | :---: | :---: |
| Detect (`YOLO26n W8A16`) | `190.08 ms` | **`2.95 ms`** |
| NMS | `19.47 ms` | *(chạy trên CPU)* |
| Tracking | `4.47 ms` | *(chạy trên CPU)* |
| ConflictNet (32 cặp) | `80.23 ms` | **`0.091 ms`** |
| **Tổng / Tốc độ** | `294.25 ms` (**`3.40 FPS`**) | **Đáp ứng mức `10 FPS` của camera** |

---

## Cấu trúc thư mục

```text
TrafficIntersect-EdgeAI/
├── c_worker/                 # Worker C-QNN giữ model thường trực trên NPU (npu_worker.c, Makefile)
├── configs/                  # Cấu hình đường dẫn model, tham số và thiết bị (default.yaml)
├── data/                     # Video mẫu, ma trận homography (calibrations.json), nhãn GT và uploads
├── docs/                     # Báo cáo kỹ thuật (detector_finetune.md, ct2_observations.md, SLIDE_CONTENT.md)
├── models/                   # Trọng số YOLO26n và ConflictNet (.pt, .onnx, .dlc)
├── notebooks/                # Notebook biên dịch AI Hub, huấn luyện, xuất segment và đánh giá (Kaggle/Colab)
├── scripts/                  # Script train, quantize AI Hub, smoke test, benchmark CLI và đóng gói VENTUNO Q
├── src/                      # Mã nguồn hệ thống:
│   ├── core/                 #   pipeline.py, tracker.py, conflict.py, conflict_net.py, schema.py
│   ├── config_loader.py      #   Đọc và chuẩn hóa cấu hình YAML
│   ├── frame_reader.py       #   Đọc luồng video / camera
│   ├── overlay_renderer.py   #   Vẽ bounding box, quỹ đạo, vùng xung đột và ảnh cắt 1.75x
│   ├── latency_profiler.py   #   Đo độ trễ từng giai đoạn pipeline
│   └── evaluation_report.py  #   Tổng hợp báo cáo đánh giá
├── web/                      # Web server FastAPI + WebSocket (server.py) và giao diện (index.html)
├── pyproject.toml            # Khai báo phụ thuộc và cấu hình dự án cho uv
├── requirements.txt          # Danh sách thư viện tương thích pip
└── README.md
```
