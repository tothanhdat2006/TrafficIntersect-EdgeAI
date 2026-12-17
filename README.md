# TrafficIntersect-EdgeAI

**Hệ thống cảnh báo sớm xung đột giao thông tại nút giao đô thị trên thiết bị biên Arduino VENTUNO Q (Qualcomm NPU)**

**Ngôn ngữ:** **Tiếng Việt** | [English](README.en.md) | [简体中文](README.zh.md)

![Platform](https://img.shields.io/badge/Platform-Arduino_VENTUNO_Q_(Qualcomm_NPU)-00979D?style=flat-square)
![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=flat-square)
![Detector](https://img.shields.io/badge/Detector-YOLO26n_(W8A16)-FF6F00?style=flat-square)
![Conflict Model](https://img.shields.io/badge/Conflict-ConflictNet-6A1B9A?style=flat-square)
![Level](https://img.shields.io/badge/Capstone-M%E1%BB%A9c_3_%C2%B7_Model_Ri%C3%AAng-0F766E?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-FLUID-2E7D32?style=flat-square)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)

---

## Mục lục

- [Tổng quan & Mức độ thực hiện](#tổng-quan--mức-độ-thực-hiện)
- [Slide thuyết trình & Video demo](#slide-thuyết-trình--video-demo)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
  - [1. Chạy thử trên PC (ONNX CPU)](#1-chạy-thử-trên-pc-onnx-cpu)
  - [2. Triển khai lên Arduino VENTUNO Q (NPU)](#2-triển-khai-lên-arduino-ventuno-q-npu)
  - [3. Triển khai qua Qualcomm Device Cloud](#3-triển-khai-qua-qualcomm-device-cloud)
  - [4. Đánh giá nhanh qua dòng lệnh (CLI)](#4-đánh-giá-nhanh-qua-dòng-lệnh-cli)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Nguồn tham khảo & Phần nhóm tự viết](#nguồn-tham-khảo--phần-nhóm-tự-viết)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [License](#license)
- [Citation](#citation)

---

## Tổng quan & Mức độ thực hiện

- **Mức độ đã chọn:** **Mức 3 · Bài toán riêng, model riêng** (tự tinh chỉnh `YOLO26n` cho góc nhìn trên cao 8 lớp, tự thiết kế và huấn luyện mạng `ConflictNet` dự đoán xung đột theo chuỗi thời gian, tự xây dựng pipeline, C-QNN NPU worker và giao diện giám sát).
- **Bài toán:** Các giải pháp đếm phương tiện hay đo khoảng cách điểm ảnh 2D đơn thuần thường phát sinh nhiều cảnh báo giả khi xe dừng chờ đèn đỏ hoặc di chuyển song song khác làn. **TrafficIntersect-EdgeAI** giải quyết bài toán này bằng cách kết hợp nhận diện 8 loại phương tiện từ góc camera trên cao, chiếu quỹ đạo xuống mặt phẳng đường thực tế (đơn vị mét) qua ma trận homography, và dự đoán nguy cơ va chạm theo chuỗi thời gian bằng mạng học sâu **ConflictNet** ngay trên thiết bị biên.

![Demo giao diện giám sát TrafficIntersect-EdgeAI](demo/demo_preview.gif)

---

## Slide thuyết trình & Video demo

- **Slide thuyết trình (11 slide):** [slides/TrafficIntersect_EdgeAI.pptx](slides/TrafficIntersect_EdgeAI.pptx) | [slides/slides.pdf](slides/slides.pdf) | Kịch bản & Q&A: [slides/talk_script.md](slides/talk_script.md)
- **Video demo cục bộ (2 phút 45 giây, 3 nút giao):** [demo/demo_3intersections.mp4](demo/demo_3intersections.mp4)
- **Video demo gộp 3 nút giao liên tục (chọn trực tiếp FIDRT → FI → TI, xung đột khớp GT):** https://drive.google.com/open?id=1PSFzy_sTv3VH36E2ZbUwRTODNX6zd-5m
- **Clip 45s FIDRT (`20250120_video`, xung đột khớp GT `score=0.71` & `0.63`):** https://drive.google.com/open?id=1cQeGA2O2fsJGA3f1_kMJOWxlHblDSgDI
- **Clip 45s FI (`20250121_video-2`, xung đột khớp GT `score=0.68`):** https://drive.google.com/open?id=1LsbyGpx8L6FJ9YOvpfe4IS24dCR04DCu
- **Clip 45s TI (`20250529_video-2`, xung đột khớp GT `score=0.69`):** https://drive.google.com/open?id=1kkc2sPEN1wpmMm33tLW9Gwjg8JJa7d9t
- **Video demo Operations 2m44s (NPU liên tục có xung đột, bbox 8 màu & tốc độ km/h):** https://drive.google.com/open?id=1lc_qwfi5udNvDAy49DFOkAzjGvJmU2lh
- **Video demo Operations (NPU liên tục, bbox 8 màu & tốc độ km/h):** https://drive.google.com/open?id=1sGQyVkSLvuQX591MQNgGAtj9L0-ljBuf
- **Video demo toàn bộ Traffic Engineering (có phụ đề tính năng):** https://drive.google.com/open?id=1tbD4BJ91elowXN80J3YvL6j7R7dEliHX
- **Thư mục Google Drive tổng hợp:** https://drive.google.com/open?id=1Z1XxoiqrS5Dgmjs9UTZfr1TDvjxDXLaF

Giao diện web (`FastAPI` + `WebSocket`) cho phép quan sát, kiểm chứng và gỡ lỗi trực tiếp từng khung hình:

- **Luồng xử lý trực tiếp:** Chọn video có sẵn trong `data/`, tải lên tệp MP4 bất kỳ từ máy cá nhân hoặc sử dụng trực tiếp camera trình duyệt để quan sát bounding box, vector hướng di chuyển và điểm giao cắt dự đoán.
- **Cảnh báo kèm ảnh cắt `1.75x` (Realtime Conflict Alerts):** Khi phát hiện cặp phương tiện có nguy cơ va chạm, hệ thống tự động cắt vùng `1.75x` quanh cặp xe để giữ nguyên bối cảnh xung quanh, gộp các cảnh báo trùng cặp và đẩy sự kiện mới nhất lên đầu danh sách.
- **Công cụ kiểm tra trực quan:** Bật/tắt vùng xung đột màu đỏ (`🟥 Zone: ON/OFF`), tạm dừng khung hình để đối chiếu với nhãn thực tế (`👁 Show GT`), chuyển đổi tức thì giữa luật hình học (**TTC + DGT**) và **ConflictNet**, đồng thời theo dõi chi tiết độ trễ từng bước qua thanh **Pipeline Latency**.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    A["Khung hình 4K<br/>(Resize 384×640)"] --> B["1. YOLO26n W8A16<br/>(NPU / c_worker)"]
    B --> C["2. NMS & Homography H<br/>(CPU → Tọa độ mét)"]
    C --> D["3. GreedyTracker<br/>(CPU → Quỹ đạo & Vận tốc)"]
    D --> E["4. ConflictNet / TTC+DGT<br/>(NPU / CPU)"]
    E --> F["WebSocket UI &<br/>Realtime Alerts"]
```

Quy trình xử lý khép kín gồm 4 giai đoạn:

1. **Nhận diện phương tiện (NPU):** Khung hình 4K được co gọn về kích thước `384×640` và đưa qua **YOLO26n** (đã finetune trên bộ dữ liệu FLUID với 8 lớp: `car`, `moped`, `bus`, `trailer`, `truck`, `pedestrian`, `tricycle`, `van`; bản lượng tử hóa **W8A16** dung lượng `3.2 MB`). Trên board VENTUNO Q, `c_worker/npu_worker.c` giữ model nằm thường trực trên NPU để triệt tiêu độ trễ nạp lại ở mỗi frame.
2. **Quy đổi sang tọa độ thực (CPU):** Sau bước lọc NMS, tâm của mỗi bounding box được chiếu từ không gian ảnh 2D xuống mặt phẳng đường thực tế (đơn vị mét) thông qua ma trận homography ($H$).
3. **Theo dõi quỹ đạo (CPU):** `GreedyTracker` liên kết các đối tượng qua từng khung hình liên tiếp để dựng quỹ đạo chuyển động và ước lượng vector vận tốc của từng phương tiện.
4. **Dự đoán xung đột (NPU / CPU):** Người dùng có thể chuyển đổi trực tiếp trên giao diện giữa bộ luật hình học (**TTC + DGT**) và mạng học sâu **ConflictNet** (kiến trúc 4D `Conv2d` + `Linear` tĩnh `(32, 12, 1, 5)`, `4.833` tham số, đánh giá trực tiếp chuỗi quỹ đạo của từng cặp xe).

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

Để chuẩn bị 14 video FLUID trên máy, đặt các CSV quỹ đạo và xung đột vào
`data/fluid/sites/{FI,FIDRT,TI}/derived_data/`, sau đó chạy:

```bash
uv run python scripts/prepare_fluid_web.py
uv run python scripts/download_fluid_web.py
uv run python scripts/prepare_traffic_analysis.py
```

Lệnh thứ nhất tính ma trận hiệu chỉnh cho từng video từ tọa độ của dataset và
chuẩn bị nhãn xung đột để đối chiếu. Lệnh thứ hai tải hai gói video FI và TI
từ Figshare (khoảng 13,7 GB), kiểm tra checksum và giải nén vào thư mục riêng
cho từng nút giao. Có thể chạy lại để tiếp tục tải sau khi mất kết nối. Lệnh thứ ba
chuẩn bị dữ liệu tra cứu xung đột, lộ trình và tín hiệu đèn cho dashboard. Ba video
FIDRT cần được đặt trong `data/fluid/video/` hoặc `data/fluid/video/FIDRT/`.
Web tự cập nhật danh sách video. Hiệu chỉnh khớp với tọa độ FLUID, chưa phải
phép đo khảo sát độc lập; video tải lên khác cần hiệu chỉnh riêng.
Ứng dụng cũng hiển thị ảnh bản đồ từ dataset và các xe theo từng khung hình.
Ảnh này là bản đồ drone của FLUID, không phải bản đồ vệ tinh trực tuyến;
tọa độ địa lý thực và các điểm khớp bổ sung là cần thiết để dùng ảnh vệ tinh.

Web hỗ trợ camera trình duyệt và luồng `rtsp://` / `rtsps://` ở mục **Nguồn video trực tiếp**.
RTSP được máy chạy server mở, nên máy đó phải truy cập được camera. Camera trình duyệt
cần localhost hoặc HTTPS. Khi chưa có ma trận homography của camera, hệ thống chỉ
phát hiện và theo dõi, không phát cảnh báo xung đột dựa trên tọa độ mét. Có thể
nhập ma trận 3×3 chuyển pixel của nguồn sang mét để bật phân tích xung đột. Với
camera trình duyệt, khung hình gửi đi được đổi về rộng 640 pixel; ma trận phải
phù hợp với kích thước này. Cảnh báo trực tiếp chưa được kiểm chứng trên camera thực.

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

### 3. Triển khai qua Qualcomm Device Cloud

Sau khi tạo phiên Interactive shell + SSH và chép `dist/ventunoq_bundle.zip` lên
thiết bị, giải nén rồi chạy:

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

`qdc_setup.sh` tự tìm QNN SDK và biên dịch worker giữ model trên NPU. Nếu QNN
SDK ở vị trí riêng, đặt `QNN_INC` là thư mục
headers QNN trước khi chạy script. Web server cần được truy cập qua port
forwarding do QDC hiển thị trong nút Connect. Bucket công khai của dữ liệu là
[`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset);
không nên chép toàn bộ 18 GB vào phiên nếu chỉ cần kiểm tra NPU, hãy lấy một
video hoặc một đoạn demo trước.

Hướng dẫn image Ubuntu/QAIRT 2.49 đã chạy thật trên VENTUNO Q:
[docs/qdc-ventunoq.md](docs/qdc-ventunoq.md).

### 4. Đánh giá nhanh qua dòng lệnh (CLI)

```bash
uv run python scripts/run_ventunoq.py --backend onnx \
  --model models/yolo26n_fluid/best.onnx --source data/fluid/video/20250120_video.mp4
```

CLI lưu `frames_*.jsonl` trong `--output-dir`. Web lưu cùng định dạng khi bật
`--results-dir`. Mỗi dòng ghi một frame đã xử lý, gồm nguồn, mã frame, thời
gian, kích thước ảnh, backend, latency từng bước và các bbox dự đoán sau NMS.
Bbox dùng thứ tự `[x1, y1, x2, y2]` theo pixel của khung đầu vào, kèm lớp,
điểm tin cậy và ID theo dõi. Frame không có bbox vẫn được lưu. Khi xem lại
hoặc nhảy video, `record_index` giữ thứ tự xử lý và `track_epoch` đánh dấu các
lần tracker khởi tạo lại. Timestamp của video tính từ đầu video, còn với
luồng trực tiếp thì tính từ frame đầu mà máy chủ nhận để xử lý.

Khi chỉ cần latency và bbox, dùng `--no-render --max-frames 0` để xử lý hết
video qua CLI và bỏ phần vẽ, lưu ảnh. CLI báo FPS đo theo thời gian thực tế
của lượt xử lý, gồm đọc video và ghi log.

Để đẩy kết quả nhỏ qua SSH mà không truyền ảnh overlay, dùng thêm
`--stream-json` (tùy chọn này đi cùng `--no-render`):

```bash
python3 scripts/run_ventunoq.py --backend npu --source clip.mp4 \
  --model models/yolo26n_fluid/yolo26n_fluid_w8a16.dlc \
  --no-render --stream-json --max-frames 0 > frames.jsonl
```

Mỗi dòng có `frame_id`, `timestamp_ms`, bbox sau NMS, `track_id`, xung đột
và latency từng bước. Có thể dựng lại video trên máy hiện tại mà không chạy
model bằng `scripts/replay_results.py`:

```bash
python3 scripts/replay_results.py --source clip.mp4 \
  --results frames.jsonl --output replay.mp4
```

Để gửi tensor model-size trực tiếp từ máy hiện tại sang server qua WebSocket,
chạy `scripts/stream_video.py` tới `/ws/infer`. Server trả JSON từng frame và
client lưu JSONL; frame được letterbox trên máy hiện tại, không truyền ảnh 4K
hoặc ảnh overlay. Mặc định truyền không mất dữ liệu; `--encoding jpeg` giảm
băng thông và có thể thay đổi dự đoán. Xem [hướng dẫn streaming và mô phỏng](docs/streaming.md).

```bash
uv run python scripts/stream_video.py --url ws://127.0.0.1:8002/ws/infer \
  --source data/fluid/video/20250120_video.mp4 \
  --calib-json data/calibrations.json --require-npu
```

Trang `/replay` đọc video gốc và JSONL ngay trong trình duyệt để phát lại
bbox, track ID, cảnh báo và latency theo timestamp, không gọi model. Có thể
chạy riêng trang này, không nạp bất kỳ model nào:

```bash
uv run python web/server.py --replay-only --host 127.0.0.1 --port 8010
```

Trang này cũng có mục **Vừa phân tích vừa ghi kết quả**: chọn video từ HF
Bucket, nhập URL máy xử lý qua tunnel rồi bấm **Bắt đầu và ghi JSONL**. Web
theo frame mới nhất trong lúc ghi; có thể tua lại phần đã có mà không chạy
model thêm lần nữa. Video HF được cache riêng trên máy chạy web, sau đó chỉ
gửi frame model-size tới thiết bị. File JSONL vẫn giữ khi dừng xem hoặc dừng ghi.

`pipeline_total` cộng tiền xử lý, chạy detector, giải mã/NMS, theo dõi và phân
tích xung đột. Thời gian detector đo từ phía máy chạy ứng dụng. Các số này
chưa bao gồm đọc video, vẽ ảnh hoặc truyền ảnh qua web.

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

### 3. Phát hiện xung đột: Luật cứng vs. `ConflictNet`

Đánh giá trên 3 video test thuộc cả 3 nút giao (`FI_20250530_video-1`, `FI_20250530_video-2`, `TI_20250529_video-3`):

| Tập đánh giá | Phương pháp | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| Tổng hợp 3 nút giao | Luật cứng (`TTC only`) | `0.0508` | `0.2215` | `0.0826` |
| Tổng hợp 3 nút giao | Luật cứng (`TTC + DGT`) | `0.0515` | **`0.2468`** | `0.0852` |
| Tổng hợp 3 nút giao | **ConflictNet (`th=0.5`)** | **`0.2545`** | `0.2247` | **`0.2387`** |

Nhờ học trực tiếp từ chuỗi quỹ đạo thay vì chỉ dựa vào ngưỡng hình học, **ConflictNet** giảm mạnh cảnh báo giả (tăng Precision **~5x** và F1 **~2.8x** so với `TTC + DGT`), với độ trễ suy luận chỉ **`0.091 ms`** cho 32 cặp xe trên NPU (Qualcomm AI Hub job `jgz61mzk5`).

### 4. Tổng hợp mã Job Qualcomm AI Hub (`Arduino VENTUNO Q`, `qnn_dlc`)

- **YOLO26n (FLUID 8 lớp — lưu tại [`models/yolo26n_fluid/aihub_jobs.json`](models/yolo26n_fluid/aihub_jobs.json)):**
  - Float: Compile `jgdj1ojkg` | Profile `j5qjq3kmg` | Inference check `jpvjkvomp`
  - **W8A16 (bản chọn):** Quantize `jp8lyz98g` | Compile `jgkjx3nop` | Profile `jgoj630d5` | Inference check `jpejmk105`
  - W8A8 (đối chứng, loại): Quantize `jgoj63j45` | Compile `j5wj6qjjg` | Profile `j5mjx3rq5` | Inference check `jprz3eke5`
- **ConflictNet (lưu tại [`models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log`](models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log)):**
  - **W8A16:** Quantize `jgldjxw85` | Compile & Profile `jgz61mzk5` | Inference check `jp19rj125`

### 5. Tốc độ xử lý toàn pipeline

| Giai đoạn | ONNX CPU (PC) | NPU VENTUNO Q (AI Hub) |
| :--- | :---: | :---: |
| Detect (`YOLO26n W8A16`) | `190.08 ms` | **`2.95 ms`** |
| NMS | `19.47 ms` | *(chạy trên CPU)* |
| Tracking | `4.47 ms` | *(chạy trên CPU)* |
| ConflictNet (32 cặp) | `80.23 ms` | **`0.091 ms`** |
| **Tổng / Tốc độ** | `294.25 ms` (**`3.40 FPS`**) | **Đáp ứng mức `10 FPS` của camera** |

*(Lưu ý: Mọi file trọng số đi kèm đều `< 10 MB`; bộ video thô FLUID 13,7–18 GB không đóng gói kèm kho mã nguồn mà tải bằng `scripts/download_fluid_web.py` hoặc từ [`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset).)*

---

## Nguồn tham khảo & Phần nhóm tự viết

- **Thành phần nền tảng / mã nguồn mở sử dụng lại:**
  - Kiến trúc gốc `YOLO26n` của Ultralytics làm backbone để finetune; thư viện `qai-hub` CLI/SDK để lượng tử hóa, biên dịch và đo trên Qualcomm AI Hub.
  - Bộ thư viện & header Qualcomm QNN runtime (`libQnnHtp.so`, `/usr/include/QNN`) trên thiết bị VENTUNO Q.
  - Bộ dữ liệu giao thông đô thị **FLUID** (`FI`, `FIDRT`, `TI`) gồm video, nhãn quỹ đạo, ma trận homography gốc và ảnh bản đồ drone tham chiếu.
- **Phần nhóm tự thiết kế và viết hoàn toàn:**
  - Chuẩn bị dữ liệu, finetune `YOLO26n` 8 lớp và chỉnh sửa đồ thị ONNX tách đầu ra tĩnh `(1,4,5040)` / `(1,8,5040)` (`scripts/finetune_yolo.py`, `scripts/aihub_deploy.py`).
  - Tự thiết kế, trích xuất 12 đặc trưng bất biến tịnh tiến/quay và huấn luyện mô hình **`ConflictNet`** (4D `Conv2d` + `Linear`, `4.833` tham số, tensor tĩnh `(32,12,1,5)`) kèm đối chứng `TTC` & `TTC+DGT` (`src/core/conflict_net.py`, `notebooks/05_train_conflict_net.ipynb`).
  - Toàn bộ pipeline suy luận `src/core/` (`pipeline.py`, `tracker.py`, `conflict.py`, `schema.py`) và lớp hiển thị/đo độ trễ (`overlay_renderer.py`, `latency_profiler.py`).
  - Worker C-QNN chạy thường trực trên NPU qua pipe nhị phân (`c_worker/npu_worker.c`, `c_worker/qnn.h`, `c_worker/Makefile`) và script triển khai QDC (`scripts/qdc_setup.sh`, `scripts/package_for_ventunoq.py`).
  - Hệ thống Web UI giám sát trực tiếp `FastAPI + WebSocket`, Traffic Engineering 6 tab, cảnh báo vùng xung đột `1.75x`, và công cụ streaming/replay (`web/`, `scripts/stream_video.py`, `scripts/replay_results.py`).
  - Bộ slide thuyết trình 11 trang (`slides/`, `scripts/generate_slides.py`).

---

## Cấu trúc thư mục

```text
TrafficIntersect-EdgeAI/
├── c_worker/                 # Worker C-QNN giữ model thường trực trên NPU (npu_worker.c, qnn.h, Makefile)
├── configs/                  # Cấu hình đường dẫn model, tham số và thiết bị (default.yaml)
├── data/                     # Video mẫu, ma trận homography (calibrations.json), nhãn GT và uploads
├── demo/                     # Video demo hợp nhất 3 nút giao (demo_3intersections.mp4) & GIF (demo_preview.gif)
├── docs/                     # Báo cáo kỹ thuật (detector_finetune.md, ct2_observations.md, qdc-ventunoq.md)
├── models/                   # Trọng số YOLO26n và ConflictNet (.pt, .onnx, .dlc) + aihub_jobs.json
├── notebooks/                # Notebook biên dịch AI Hub, huấn luyện, xuất segment và đánh giá (Kaggle/Colab)
├── scripts/                  # Script train, quantize AI Hub, benchmark CLI và đóng gói VENTUNO Q / nộp bài
├── slides/                   # Slide thuyết trình (.pptx, .pdf, .tex) và kịch bản + Q&A (talk_script.md)
├── src/                      # Mã nguồn hệ thống:
│   ├── core/                 #   pipeline.py, tracker.py, conflict.py, conflict_net.py, schema.py
│   ├── config_loader.py      #   Đọc và chuẩn hóa cấu hình YAML
│   ├── frame_reader.py       #   Đọc luồng video / camera
│   ├── overlay_renderer.py   #   Vẽ bounding box, quỹ đạo, vùng xung đột và ảnh cắt 1.75x
│   ├── latency_profiler.py   #   Đo độ trễ từng giai đoạn pipeline
│   └── evaluation_report.py  #   Tổng hợp báo cáo đánh giá
├── web/                      # Web server FastAPI + WebSocket (server.py) và giao diện (index.html)
├── LICENSE                   # Giấy phép mã nguồn mở Apache License 2.0
├── pyproject.toml            # Khai báo phụ thuộc và cấu hình dự án cho uv
├── requirements.txt          # Danh sách thư viện tương thích pip
├── README.md                 # Tài liệu tiếng Việt
├── README.en.md              # Tài liệu tiếng Anh
└── README.zh.md              # Tài liệu tiếng Trung Giản thể
```

---

## License

Mã nguồn của dự án **TrafficIntersect-EdgeAI** được phát hành theo giấy phép **Apache License 2.0** — xem chi tiết tại tệp [LICENSE](LICENSE). Bộ dữ liệu **FLUID** và các công cụ bên thứ ba (`Ultralytics YOLO`, `Qualcomm AI Hub / QNN SDK`) tuân theo điều khoản cấp phép và trích dẫn riêng của từng tác giả/nhà cung cấp.

---

## Citation

Dự án sử dụng bộ dữ liệu **FLUID** (*A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories*). Nếu bạn sử dụng bộ dữ liệu hoặc tham khảo tài liệu liên quan, vui lòng trích dẫn:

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
