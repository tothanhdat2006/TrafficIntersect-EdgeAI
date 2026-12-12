# Finetune YOLO26n trên FLUID

Ngày chạy: 11/12/2026, Colab T4. Dữ liệu cả 3 nút giao (FI, FIDRT, TI): 4.561 ảnh train, 806 val, 816 test.
Ảnh vào 640, 50 epoch, 1 seed (seed 0).

## Kết quả trên tập test

Video không dùng để train: `FIDRT/20250120_video`, `FI/20250530_video-2`, `FI/20250121_video-3`, `TI/20250529_video-3`.
Ghép một-một cùng lớp, conf 0,25, IoU 0,5. Cùng một cách chấm cho cả hai model.

| Lớp | Số nhãn | Recall COCO | Recall finetune | Precision finetune |
| :--- | ---: | ---: | ---: | ---: |
| car | 13.705 | 0,020 | 0,965 | 0,911 |
| moped | 8.871 | 0,000 | 0,828 | 0,754 |
| bus | 199 | 0,000 | 0,538 | 0,471 |
| trailer | 120 | 0,000 | 0,442 | 0,427 |
| truck | 775 | 0,001 | 0,383 | 0,456 |
| pedestrian | 579 | 0,000 | 0,209 | 0,502 |
| tricycle | 147 | 0,000 | 0,170 | 0,140 |
| van | 105 | 0,000 | 0,000 | 0,000 |
| **tất cả** | 24.501 | **0,011** | **0,864** | **0,823** |

Sai số tâm bbox (trung vị, ảnh 4K, chỉ tính bbox ghép được): COCO 8,7 px, finetune 2,3 px.

Trên val: mAP50 0,50, mAP50-95 0,34 (trung bình 8 lớp, nên các lớp hiếm kéo xuống; car đạt 0,975).

## Chạy lại

- Trên Colab: đưa `scripts/` và `src/` vào `/content/fluid`, chạy `scripts/colab_job.py` (tự tải dữ liệu từ Figshare).
- Từng bước: `scripts/finetune_yolo.py prepare|train|eval`, sau đó `scripts/tune_tracker.py`.

## Lưu ý về nhãn FLUID

- Bbox là bbox xoay: `w` là chiều dài, `h` là chiều rộng, `r` là góc (radian). Script đổi sang bbox ngang bao ngoài.
- Frame của nhãn trùng frame video đếm từ 1.
- Notebook `03_ct3_ct4_clean_eval.ipynb` đang coi bbox là nằm ngang và đọc video từ 0, nên IoU và `dist_mse` ở đó cần đo lại.

## Tracker

Dò lưới `match_gate_m` × `max_age_frames` × `velocity_window` trên đầu ra của model đã finetune (chọn trên `20250526`, báo cáo trên `20250120`, mỗi đoạn 1200 frame):

| | Mặc định (2,5 m / 30 / 5) | Tốt nhất (3,5 m / 30 / 5) |
|---|---|---|
| Đổi ID trên video test | 955 | 945 |
| Đối tượng giữ đúng 1 ID | 144/198 | 145/198 |

Tham số gần như không ảnh hưởng, giữ mặc định. Số đổi ID vẫn cao (khoảng 5 lần mỗi đối tượng), nhiều khả năng do detector (xe máy recall 0,83, bbox rung), chưa kiểm chứng.

## Quantize và đo trên VENTUNO Q (thiết bị do AI Hub host)

Các số latency và độ chính xác dưới đây do Qualcomm AI Hub đo trên thiết bị VENTUNO Q của họ trên cloud, chưa chạy trên board thật của nhóm. Thiết bị này do AI Hub khai báo, chưa kiểm chứng độc lập.

`scripts/aihub_deploy.py export|quantize|compile|profile|check|fetch [--act 8|16]`. Job id nằm trong `models/yolo26n_fluid/aihub_jobs.json`.

- Đầu vào tĩnh 1×3×384×640 (đúng cỡ lúc đo ở trên, không phải 640×640). Đầu ra tách hai tensor: boxes `(1,4,5040)` theo pixel và scores `(1,8,5040)`. Hậu xử lý (lọc conf, NMS, đổi tọa độ) làm ngoài model.
- Calibration: 100 ảnh lấy đều từ tập train (chỉ video FIDRT, vì dữ liệu cục bộ chỉ có FIDRT).
- Kiểm chính xác trên thiết bị: 20 ảnh val (774 nhãn), conf 0,25, NMS 0,7, IoU 0,5.

| Bản | Latency NPU | Recall | Precision | File |
|---|---|---|---|---|
| ONNX float (CPU) | không đo | 0,804 | 0,722 | `best.onnx` |
| Float (qnn_dlc) | 2,86 ms | 0,802 | 0,718 | `yolo26n_fluid_float.dlc` |
| **W8A16** | 2,95 ms | 0,804 | 0,712 | `yolo26n_fluid_w8a16.dlc` |
| W8A8 | 1,69 ms | 0,186 | 0,109 | không đưa vào repo |

- W8A8 nhanh hơn nhưng mất gần hết recall: bbox của xe máy chỉ 8×4 px, mà 8 bit trên tọa độ 0–640 có bước khoảng 2,5 px. W8A16 giữ nguyên độ chính xác nhưng không nhanh hơn float, chỉ nhỏ file hơn (3,2 MB so với 10 MB).
- Latency chỉ là thời gian suy luận trên NPU, chưa gồm tiền xử lý và hậu xử lý trên CPU.
- Mẫu kiểm chỉ 20 ảnh val (cùng video với train), chưa chạy trên tập test 4 video.

## Chưa làm

- Chạy bản `.dlc` trên board thật (hoặc Qualcomm Device Cloud) với tập test 4 video và đo end-to-end gồm hậu xử lý.
- Thử W8A8 với đầu ra boxes chuẩn hóa hoặc giữ head ở float để lấy lại tốc độ.
- Thử ảnh vào 960 hoặc lấy thêm frame có lớp hiếm.
- Tập test ở đây chưa đối chiếu với tập test CT-3.
- Nhãn do thuật toán của dataset sinh ra; mới kiểm bằng mắt vài frame.
