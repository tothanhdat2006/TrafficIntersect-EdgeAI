# Streaming frame và phát lại kết quả

Máy hiện tại giữ video gốc, giải mã và letterbox từng frame về kích thước
model do server thông báo. Thiết bị chạy detector, tracking và phân tích
xung đột, rồi trả một JSON cho mỗi frame. Máy hiện tại lưu JSONL và dùng
video gốc để phát lại bbox. Thiết bị không cần chứa toàn bộ dataset hoặc
vẽ, mã hóa và gửi ảnh overlay.

Trang `/replay` có thể khởi động lượt xử lý và theo dõi JSONL trong lúc đang
ghi. Chỉ chạy model một lần; web dùng kết quả mới nhất để vẽ trên video gốc.

```mermaid
flowchart LR
    A[Video trên PC] --> B[Giải mã và letterbox trên PC]
    B -->|Frame model-size qua SSH/WebSocket| C[Thiết bị: detector và tracking]
    C -->|JSON bbox, timestamp, latency| D[JSONL trên PC]
    A --> E[Web phát lại]
    D --> E
```

## Chạy trên thiết bị

Giải nén bundle mới, chuẩn bị môi trường và kiểm tra đúng model/runtime của
thiết bị bằng `scripts/qdc_probe.py` trước. Trong thư mục dự án trên thiết bị:

```bash
.venv/bin/python web/server.py --backend npu --host 127.0.0.1 --port 8000 \
  --results-dir outputs/device-streams
```

Giữ tunnel QDC và mở port forwarding từ cổng `8002` của PC tới `8000` của
thiết bị. Với SSH tới thiết bị qua một cổng đã forward từ QDC, thêm
`-L 8002:127.0.0.1:8000` vào lệnh SSH thứ hai. Dùng tài khoản và cổng của
session hiện tại, không dùng hostname của session đã hết hạn.

Server hỗ trợ worker thường trực nếu đã biên dịch và cũng hỗ trợ fallback
`qnn-net-run`. Streaming không loại bỏ việc nạp model mỗi frame khi đang
dùng fallback này. Lỗi tương thích DLC/runtime vẫn cần xử lý trước khi chạy.

## Gửi một hoặc nhiều video từ PC

```bash
uv run python scripts/stream_video.py \
  --url ws://127.0.0.1:8002/ws/infer \
  --source data/fluid/video/20250120_video.mp4 \
  --calib-json data/calibrations.json \
  --conflict-mode conflict_net --require-npu
```

`--source` nhận nhiều đường dẫn, ví dụ `--source clip1.mp4 clip2.mp4 clip3.mp4`.
Mỗi video có một kết nối, tracker và file JSONL riêng. Mặc định xử lý mọi
frame, không bỏ frame, không giới hạn tốc độ phát. Để thử nhanh, thêm
`--max-frames 30`; giới hạn áp dụng cho mỗi video. `--realtime` chỉ thêm thời
gian chờ nếu xử lý nhanh hơn nhịp nguồn; không làm thiết bị chậm trở thành
realtime và không bỏ frame khi quá tải.

Có thể dùng URI video từ HF Bucket công khai thay đường dẫn local:

```bash
uv run python scripts/stream_video.py --url ws://127.0.0.1:8002/ws/infer \
  --source hf://buckets/bibocat/fluid-edgeai-dataset/video/20250525_video.mp4 \
  --calib-json data/calibrations.json --encoding jpeg --require-npu
```

Ứng dụng kiểm tra file HF và dùng lại file trong `data/fluid/` nếu đường dẫn
và kích thước khớp. Nếu chưa có, tải riêng video được chọn vào
`data/hf-cache/`, hỗ trợ tiếp tục file `.part` sau khi chạy lại. Đây là cache
video trước khi giải mã, không đọc trực tiếp RTSP từ bucket. Không cần thư
viện Hugging Face hay token với bucket công khai này. Tải lần đầu được ghi
riêng trong `source_prepare_s`; `total_elapsed_s` trong summary tính cả
chuẩn bị nguồn và xử lý.

Client chỉ giữ một request chưa có kết quả trên mỗi kết nối. Sau khi lưu
kết quả của frame hiện tại, client mới gửi frame tiếp theo. Nếu ngắt mạng,
file giữ những kết quả đã nhận; chưa hỗ trợ tiếp tục giữa chừng cùng lượt.

`--require-npu` từ chối server báo backend CPU. Để kiểm tra luồng dữ liệu trên
máy hiện tại, chạy server với `--backend onnx` và bỏ cờ này. Backend thực tế
luôn được ghi trong log; kết quả thử CPU không phải benchmark NPU.

Mặc định, RGB 8-bit sau letterbox được nén zlib không mất dữ liệu. Tensor
đưa vào model giống đường chạy trực tiếp. Để giảm băng thông, dùng
`--encoding jpeg --jpeg-quality 90`. JPEG có thể thay đổi bbox và độ chính
xác, nên dùng lossless khi đối chiếu model. Streaming lossless có thể cần
nhiều byte hơn video H.264 đã nén; không mặc định nhanh hơn chép MP4.

Kết quả nằm trong `outputs/stream-runs/stream_*.jsonl` cùng file
`.summary.json` ghi FPS thực tế và mean/p95 latency. Mỗi dòng JSONL có:

- `frame_id`, `timestamp_ms` từ video gốc, `width`, `height`, `source_fps`.
- `detections`: lớp, confidence, track ID và `[x1,y1,x2,y2]` theo pixel gốc.
- `conflicts`: cảnh báo model/luật thực sự phát ra; frame rỗng vẫn được lưu.
- `backend`, kiểu truyền và số byte input đã gửi.
- `latency_ms` và thời điểm gửi/nhận tính theo đồng hồ client của lượt xử lý.

Homography dùng tọa độ video gốc. Khi không có hiệu chỉnh khớp nguồn, server
chỉ phát hiện/theo dõi và tắt cảnh báo xung đột; không coi pixel là mét thật.
Server từ chối yêu cầu ConflictNet nếu không có model tương ứng.

| Trường latency (ms) | Phạm vi đo |
| --- | --- |
| `client_decode` | Đọc và giải mã frame gốc trên PC |
| `client_preprocess` | Letterbox và đóng gói/nén trên PC |
| `preprocess` | Giải nén và chuẩn hóa tensor trên thiết bị |
| `detect` | Lời gọi detector từ phía host, gồm overhead runtime/chờ worker |
| `pipeline_total` | Preprocess trên thiết bị + detector + NMS + tracking + conflict |
| `server_processing` | Xử lý request trên server, gồm ghi log nếu bật |
| `roundtrip` | Từ bắt đầu gửi input tới lúc nhận/giải mã JSON phản hồi trên PC |
| `client_frame_total` | Từ trước đọc frame tới khi nhận kết quả, chưa tính ghi JSONL client |

RTT gồm truyền input, xử lý server và truyền kết quả. Không cộng RTT với
`pipeline_total` vì sẽ tính xử lý hai lần. Không trường nào ở đây là phép đo
NPU thuần từ profiler QNN.

## Phát lại trên web hoặc xuất MP4

```bash
uv run python web/server.py --replay-only --host 127.0.0.1 --port 8010
```

Mở `http://127.0.0.1:8010/replay`, chọn video gốc và JSONL. File được đọc
ngay trong trình duyệt. Có thể tua, đổi tốc độ phát và xem bbox/latency từng
frame. Bbox đỏ đánh dấu track có cảnh báo đã lưu. Không có kết quả tại một
thời điểm thì bbox được xóa. Log lặp video được tách thành các lượt để chọn.

Để vừa xem vừa ghi:

1. Chọn **Tải danh sách HF** rồi chọn một trong 14 video, hoặc nhập đường
   dẫn video có sẵn dưới `data/` hay `outputs/` của máy chạy web.
2. Nhập URL thiết bị qua tunnel, giữ **Yêu cầu NPU** khi chạy trên QDC.
3. Chọn **Bắt đầu và ghi JSONL**. Web theo frame mới nhất, lưu cả frame
   không có bbox. Bỏ chọn **Theo frame mới nhất** để phát/tua phần đã có.
4. Dùng **Dừng ghi** khi cần; những dòng đã ghi vẫn được giữ. Link
   **Tải JSONL** và danh sách lượt ghi cho phép mở lại kết quả.

`--recordings-dir` chọn thư mục JSONL để web theo dõi; mặc định là
`outputs/stream-runs/`. Đóng tab không dừng xử lý. Dừng server sẽ dừng các
tiến trình mà web đã khởi động. Thời gian hiển thị trực tiếp bám tiến độ
thiết bị; xem lại sau khi đủ dữ liệu mới có thể giữ nhịp phát 1× ổn định.

## Hàng đợi chạy toàn bộ FLUID

`scripts/run_fluid_batch.py --manifest /đường/dẫn/batch_fluid_all14_20261215.json`
chạy lần lượt các video trong manifest đã chuẩn bị. Lượt đầy đủ đang dùng
`outputs/stream-runs/batch_fluid_all14_20261215.json`: 14 video, 182.977 frame,
không giới hạn frame. Manifest lưu URI HF, file local, số frame dự kiến,
tên JSONL, video đang chạy và số frame đã ghi. File được cập nhật nguyên tử
mỗi giây; mỗi dòng kết quả đã được nhận từ NPU trước khi lưu checkpoint.

Mỗi video có `full14_*.jsonl` trong `outputs/stream-runs/`; `.parts/` giữ
bản ghi và log từng kết nối. Hàng đợi tự thử lại sau khi mất kết nối. Nó
đọc lại các dòng JSONL hoàn chỉnh, seek tới frame đầu chưa có kết quả và
tiếp tục. Tracker được khởi tạo lại khi reconnect: `track_epoch` tăng,
vì vậy ID ở hai epoch khác nhau không được coi là cùng một xe. Web tách
chúng thành các lượt để phát lại. Sau khi đủ số frame dự kiến, hàng đợi
ghi `.summary.json` rồi chuyển sang video kế tiếp.

Tiến trình hàng đợi chạy độc lập với frontend; tải lại/đóng tab hoặc khởi
động lại web không dừng nó. Web nhận diện `batch_*.json`, hiển thị tiến độ
toàn bộ và chuyển sang video tiếp theo khi bật **Theo frame mới nhất**.
Nút **Dừng ghi** dừng cả hàng đợi, giữ kết quả đã ghi; chạy lại cùng lệnh
manifest để tiếp tục. Nếu phiên QDC hết hạn, hàng đợi giữ checkpoint và
chờ kết nối NPU hoạt động lại. Chưa tự tạo phiên QDC mới.

Lượt đầy đủ chỉ lưu JSONL và thống kê, dùng video gốc để replay; không
quay màn hình hay tự xuất thêm MP4.

Đây là phát lại đồng bộ theo thời gian nguồn. Tốc độ phát không phải tốc độ
inference, và trình phát không giả lập hàng đợi hoặc biến số đo CPU thành NPU.

Để xuất một đoạn MP4 từ một lượt có frame ID tăng liên tục:

```bash
uv run python scripts/replay_results.py --source clip.mp4 \
  --results outputs/stream-runs/stream_example.jsonl --output outputs/replay.mp4
```

Không cần nạp model để phát lại hoặc xuất MP4. Khi log chỉ chứa một phần
video, MP4 xuất từ frame đầu tới frame cuối đã ghi; các frame nguồn thiếu
kết quả được giữ lại với bbox rỗng.
