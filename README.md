# TrafficIntersect-EdgeAI (Arduino VENTUNO Q · Mức 2)

Kho mã nguồn cho đồ án Capstone Edge AI (FLUID), tuân thủ kế hoạch tại [`docs/TASTE_PLAN.md`](../../docs/TASTE_PLAN.md).

## Cấu trúc hiện tại (`[AI - IMMEDIATE]`)
- `configs/default.yaml`: Cấu hình đường dẫn đầu vào, model Float/Quantized, thiết bị `Arduino VENTUNO Q` và profiler.
- `src/config_loader.py`: Nạp cấu hình YAML/JSON.
- `src/frame_reader.py`: Đọc khung hình RGB từ video (OpenCV) hoặc thư mục ảnh (Pillow).
- `src/latency_profiler.py`: Đo thời gian từng chặng (`preprocess`, `npu_infer`, `postprocess`, `total_loop`) và xuất JSON/CSV.
- `notebooks/01_aihub_compile_profile.ipynb`: Khung notebook compile/quantize/profile trên Qualcomm AI Hub và lưu mã job.
- `scripts/smoke_test_immediate.py`: Kiểm tra nhanh các module `[AI - IMMEDIATE]`.

## Các thành phần đang khóa (`[AI - DEFERRED]`)
- `AD-1`: Video overlay renderer (`LOCKED`)
- `AD-2`: Bộ xuất báo cáo đánh giá (`LOCKED`)
- `AD-3`: Ứng dụng đầu cuối trên Arduino VENTUNO Q (`LOCKED`)

Để mở khóa, nhóm cần hoàn thành `[CORE TASTE]` tương ứng và cung cấp Core Schema + ghi chú `"Name the Flaw"`.
