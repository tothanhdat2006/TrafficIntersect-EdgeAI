# VENTUNO Q trên Qualcomm Device Cloud

Đã kiểm tra trên Arduino VENTUNO Q, Ubuntu 24.04.4 ARM64, QCS8275 và QAIRT
2.49. Detector YOLO26n và ConflictNet đều dùng backend `libQnnHtp.so`.
Adapter `c_worker/qnn.h` đi kèm repo, dùng header và thư viện Qualcomm đã
cài trên thiết bị; không cần header từ thư mục bài học bên ngoài.

## Chuẩn bị thiết bị

Sau khi kết nối SSH theo hai lệnh trong mục Connect của phiên QDC:

```bash
sudo apt-get update
sudo apt-get install -y qairt-tools qairt-headers python3-venv build-essential unzip
unzip -o ventunoq_bundle.zip -d trafficintersect
cd trafficintersect
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install numpy pillow pyyaml fastapi uvicorn \
  python-multipart websockets opencv-python-headless

# Đường dẫn DSP trên image VENTUNO Q đã kiểm tra; image khác có thể khác.
export ADSP_LIBRARY_PATH=/usr/share/qcom/qcs8300/Qualcomm/QCS8300-RIDE/dsp/cdsp
bash scripts/qdc_setup.sh
.venv/bin/python scripts/qdc_probe.py --backend npu
.venv/bin/python web/server.py --backend npu --host 127.0.0.1 --port 8000 \
  --results-dir outputs/device-streams
```

`make -C c_worker` dùng `/usr/include/QNN` mặc định. Với SDK ở nơi khác,
chạy `QNN_INC=/path/to/include/QNN bash scripts/qdc_setup.sh`. Adapter cần
API System DLC (`systemDlcComposeGraphs`); SDK cũ thiếu API này sẽ báo lỗi.
Không cần PyTorch hay ONNX Runtime cho đường chạy NPU.

Worker nạp và finalize mỗi model một lần, rồi nhận tensor float32 qua pipe.
Thông báo SDK đi vào stderr để không làm hỏng giao thức nhị phân stdout.
Graph I/O giữ thứ tự tensor khai báo trong DLC; hai model đã kiểm tra dùng
NCHW, input YOLO `(1,3,384,640)`, input ConflictNet `(32,12,1,5)`.

## Web trên máy hiện tại

Trong lệnh SSH thứ hai của QDC, thêm `-L 8002:127.0.0.1:8000`. Nếu cổng
tunnel SSH 2222 đã bị chiếm, dùng cổng khác ở cả hai lệnh Connect.
Máy hiện tại chạy:

```bash
.venv/bin/python web/server.py --replay-only --host 127.0.0.1 --port 8010
```

Mở `http://127.0.0.1:8010/replay`, chọn video HF và giữ **Yêu cầu NPU**.
URL thiết bị là `ws://127.0.0.1:8002/ws/infer`. Chọn giới hạn frame để thử
một đoạn trước; `0` xử lý toàn bộ video đã chọn. JSONL được ghi ở cả máy
hiện tại (`outputs/stream-runs/`) và thiết bị (`outputs/device-streams/`).
RTT và thời gian giải mã phía client chỉ có trong bản ghi trên máy hiện tại.

Xem [streaming.md](streaming.md) để biết cache HF, các trường latency và
cách xuất MP4. Worker thường trực giảm chi phí nạp model nhưng không xóa
độ trễ mạng: tốc độ xử lý toàn tuyến phải đo bằng video thật, không suy ra
từ riêng thời gian detector.
