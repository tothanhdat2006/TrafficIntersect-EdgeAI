# Kịch bản thuyết trình 7 phút & Bộ Q&A — TrafficIntersect-EdgeAI

> **Tổng thời lượng:** **7 phút 00 giây** (5 phút 25 giây trình bày 10 slide + 1 phút 35 giây phát Video Demo ở Slide 9).
> **Nhịp độ nói:** tự nhiên (~130–145 từ/phút), có chỉ dấu thao tác chiếu video và chuyển slide.

---

## Phần A · Kịch bản nói chi tiết từng Slide

### Slide 1 · Mở đầu *(0:00 – 0:15 · 15 giây)*
> "Em xin chào thầy cô và các bạn. Hôm nay nhóm em trình bày đồ án cuối khóa **TrafficIntersect-EdgeAI**: hệ thống phát hiện sớm xung đột giao thông tại nút giao đô thị, chạy trực tiếp trên NPU của **Arduino VENTUNO Q**. Đồ án được nhóm thực hiện ở **Mức 3** — tự huấn luyện và triển khai hai model riêng trên bộ dữ liệu nút giao 4K **FLUID**."

---

### Slide 2 · 1A · Bài toán & Dữ liệu thực tế *(0:15 – 0:50 · 35 giây)*
*(Thao tác: bấm Play đoạn video minh họa bên trái Slide 2)*

> "Trước hết, bài toán cụ thể mà nhóm giải quyết được minh họa ngay ở đoạn video góc trên cao bên trái. Đầu vào của hệ thống là luồng camera giám sát nút giao độ phân giải **4K ở 10 FPS**, với **8 lớp đối tượng** gồm ô tô, xe máy, xe buýt, xe tải, rơ-moóc, xe van, xe ba bánh và người đi bộ.
>
> Nhiệm vụ của hệ thống là nhận diện từng phương tiện, theo dõi liên tục hướng di chuyển và vận tốc của chúng, từ đó **cảnh báo sớm các cặp xe có nguy cơ va chạm** — trong cửa sổ thời gian tới điểm va chạm **TTC dưới 2 giây** — và chạy hoàn toàn theo thời gian thực ngay trên thiết bị biên **Arduino VENTUNO Q**."

---

### Slide 3 · 1B · Khó khăn của bài toán & Vì sao chạy Edge *(0:50 – 1:30 · 40 giây)*
> "Thoạt nhìn bài toán có vẻ chỉ cần đo khoảng cách giữa các xe, nhưng thực tế góc nhìn 4K trên cao gây ra **4 khó khăn lớn** khiến khoảng cách 2D thông thường thất bại:
> 1. Hai xe chạy song song ở hai làn kề nhau tâm chỉ cách **3.5 đến 4 mét**, hay hàng xe dừng đèn đỏ sát nhau, nếu đo khoảng cách thuần túy sẽ báo động giả liên tục.
> 2. Với xe tải hoặc xe buýt dài từ **8 đến 14 mét**, tâm hai xe còn rất xa nhưng đầu hoặc đuôi xe đã áp sát nhau.
> 3. Camera giữa các đợt quay có độ lệch **70 đến 273 pixel**, nên mọi ngưỡng cố định bằng pixel đều sai khi đổi video.
> 4. Khi thu ảnh về kích thước đầu vào **384×640**, một chiếc xe máy chỉ lớn khoảng **8×4 pixel** — chỉ cần tâm bbox rung 1 pixel giữa hai frame là đã sinh nhiễu vận tốc khoảng **0.4 m/s**.
>
> Vậy vì sao nhóm phải xử lý trên thiết bị biên thay vì gửi lên Đám mây? Thứ nhất, đẩy luồng video 4K @ 10 FPS liên tục từ nút giao lên Cloud cực kỳ tốn băng thông và chi phí máy chủ; trong khi chạy biên chỉ cần gửi metadata nhẹ kèm ảnh cắt vùng xung đột. Thứ hai, một tình huống va chạm chỉ diễn ra trong khoảng **2 giây**, độ trễ gửi mạng lên Cloud rất dễ làm lỡ cảnh báo, còn xử lý trên NPU chỉ tốn khoảng **3.04 ms** cho cả hai model. Thứ ba, chạy tại chỗ giúp hệ thống vẫn hoạt động bình thường khi rớt mạng và giữ riêng tư hình ảnh đường phố."

---

### Slide 4 · 2 · Mức độ đã chọn & Sơ đồ hệ thống *(1:30 – 2:10 · 40 giây)*
> "Với tính chất bài toán như vậy, nhóm chọn làm ở **Mức 3 — Bài toán riêng, Model riêng**: tự finetune **YOLO26n** vì model gốc gần như mù xe từ góc trên cao, tự thiết kế và huấn luyện mạng **ConflictNet** thay cho luật cứng, đồng thời tự viết luồng streaming và C-Worker chạy NPU.
>
> Nhìn vào sơ đồ luồng xử lý:
> - Máy trạm giải mã khung hình 4K, thu gọn về **384×640** rồi gửi qua WebSocket sang thiết bị.
> - Trên NPU của VENTUNO Q, **Model 1 (YOLO26n bản W8A16)** nhận diện 8 lớp phương tiện và trả ra hai luồng tọa độ và độ tin cậy.
> - CPU trên thiết bị lọc trùng NMS, dùng ma trận **Homography** chiếu vị trí xe xuống mặt phẳng mét thực tế và gán ID theo dõi bằng **GreedyTracker**.
> - Với các cặp xe cách nhau dưới **30 mét**, hệ thống trích **12 đặc trưng động học bất biến theo góc xoay** trong chuỗi **5 khung hình gần nhất**, đóng gói thành mảng cố định `32 cặp × 12 đặc trưng × 5 frame` đưa vào **Model 2 (ConflictNet bản W8A16)** trên NPU — hoặc cho phép chuyển đổi qua chế độ luật **TTC + DGT** để đối chứng — rồi trả cảnh báo nhẹ về giao diện giám sát."

---

### Slide 5 · 3 · Chuẩn bị & Biên dịch model để chạy được trên NPU *(2:10 – 2:55 · 45 giây)*
> "Để đưa được cả hai model từ PyTorch sang chạy ổn định trên NPU Qualcomm — và nhóm đã kiểm chứng thực tế trên thiết bị VENTUNO Q với QAIRT 2.49 — nhóm đã phải xử lý **3 rào cản kỹ thuật chính**:
>
> 1. **Với YOLO26n**: Mặc định YOLO gộp chung tọa độ ảnh dải **0–640 px** và điểm tin cậy dải **0–1** vào cùng một mảng đầu ra. Khi nén xuống 8-bit, dải số lớn `0–640` kéo bước nhảy lượng tử lên khoảng `2.5`, làm toàn bộ độ tin cậy từ `0` đến `1` bị làm tròn về **0** — model không thấy bất kỳ chiếc xe nào. Nhóm đã phải tách đôi đầu ra thành **một nhánh vị trí riêng, một nhánh độ tin cậy riêng**, đồng thời đẩy phần lọc trùng động NMS ra CPU.
> 2. **Với ConflictNet**: Vì chip NPU đòi hỏi kích thước đầu vào tĩnh hoàn toàn, không nhận số lượng cặp xe thay đổi liên tục theo từng khung hình, nhóm thiết kế mạng bằng hoàn toàn các lớp tích chập 2D chuẩn của NPU trên một khung chứa cố định **tối đa 32 cặp xe × 5 frame**.
> 3. **Khi chạy thực tế trên board**: Nếu gọi lệnh chạy model rời rạc cho từng khung hình thì chi phí khởi tạo và nạp lại model rất chậm. Nhóm tự viết **C-Worker** nạp sẵn cả hai model vào bộ nhớ NPU đúng một lần khi khởi động, và kết hợp streaming từ máy trạm chỉ gửi khung ảnh đã thu gọn thay vì cả video 4K."

---

### Slide 6 · 4 · Lượng tử hóa: Recall · File Size · Latency *(2:55 – 3:35 · 40 giây)*
> "Sau khi biên dịch được, nhóm tiến hành lượng tử hóa bằng 100 ảnh huấn luyện và kiểm định trên 20 ảnh thực tế với 774 nhãn tại Qualcomm AI Hub. Nhóm tách thành **3 biểu đồ độc lập** để nhìn rõ đánh đổi giữa **Recall, Dung lượng và Độ trễ**:
>
> - Ở **W8A8** (8-bit cả trọng số và kích hoạt): dù độ trễ rất nhanh, chỉ **1.69 ms**, nhưng vì 8-bit chia dải 640 pixel thành bước nhảy khoảng **2.5 pixel** — lớn hơn một nửa chiều cao của chiếc xe máy **8×4 pixel** — nên xe máy mất dấu hàng loạt, khiến Recall tụt thê thảm từ **0.804 xuống còn 0.186**.
> - Chuyển sang **W8A16** (trọng số 8-bit, kích hoạt giữ 16-bit): nhóm **giữ nguyên Recall ở mức 0.804** (Precision chỉ giảm đúng **0.010** so với bản float), trong khi dung lượng model giảm hơn **3 lần từ 10.0 MB xuống còn 3.2 MB**, và độ trễ NPU đạt **2.95 ms**, tức chỉ chậm hơn bản Float đúng **0.09 ms**."

---

### Slide 7 · 5A · Số đo thiết bị: CPU vs. NPU *(3:35 – 4:10 · 35 giây)*
> "Đối chiếu tốc độ xử lý giữa chạy CPU thông thường và đưa lên NPU VENTUNO Q:
> - Khi chạy đầy đủ cả YOLO26n lẫn ConflictNet trên **CPU** bằng ONNX Runtime, bước nhận diện mất **190.08 ms** và ConflictNet mất **80.23 ms** — tổng cộng **294.25 ms mỗi frame**, chỉ đạt **3.40 FPS**, không kịp tốc độ **10 FPS** của camera.
> - Khi đưa cả hai model lên **NPU VENTUNO Q**: thời gian nhận diện giảm xuống **2.95 ms** (nhanh hơn khoảng **64 lần**), còn ConflictNet cho 32 cặp xe giảm xuống chỉ còn **0.091 ms** (nhanh hơn khoảng **881 lần**). Tổng thời gian suy luận trên NPU chỉ khoảng **3.04 ms/frame**, dư sức đáp ứng tốc độ 10 FPS của camera."

---

### Slide 8 · 5B · Chất lượng toàn pipeline *(4:10 – 4:45 · 35 giây)*
> "Về độ chính xác đầu cuối trên các video test độc lập:
> - **Bộ nhận diện YOLO26n**: So với model pretrained COCO chỉ đạt Recall **0.011** trên góc nhìn từ trên cao, bản finetune đạt Recall **0.864** và Precision **0.823** trên **24.501 nhãn test** (riêng ô tô đạt Recall **0.965**, xe máy đạt **0.828**); sai số tâm bbox trên ảnh 4K giảm từ **8.7 px xuống còn 2.3 px**.
> - **Bộ theo dõi GreedyTracker**: trên 1.200 khung hình, thuật toán giữ ổn định một ID cho **144/198** đối tượng (**72.7%**); hiện tượng đổi ID chủ yếu xảy ra ở xe máy kích thước nhỏ.
> - **Bộ phát hiện xung đột ConflictNet**: So với quy tắc hình học **TTC + DGT**, ConflictNet giảm mạnh báo động giả, nâng **Precision tăng gần 5 lần** (từ `0.052` lên `0.255`) và **F1 tăng gần 2.8 lần** (từ `0.085` lên `0.239`).
>
> Hiện cả hai model đều đã được nhóm chạy kiểm tra thực tế trên board VENTUNO Q với QAIRT 2.49 và đang tiếp tục gom dữ liệu benchmark toàn tuyến cho **14 video** bằng luồng streaming."

---

### Slide 9 · 6 · Demo hệ thống *(4:45 – 6:20 · 1 phút 35 giây)*
*(Thao tác: bấm Play video demo nhúng sẵn trên Slide 9 và thuyết minh trực tiếp theo diễn biến trong video)*

> "Mời thầy cô và các bạn xem video demo thực tế giao diện web giám sát trên **3 hình thái nút giao** khác nhau (`FI`, `FIDRT`, `TI`):
> - Trên màn hình chính, mỗi phương tiện được gán bounding box **8 màu phân biệt theo từng lớp xe**, hiển thị kèm **ID theo dõi, vận tốc tức thời tính bằng km/h** và **đường quỹ đạo chuyển động**.
> - Phía góc trên bên phải là bản đồ tổng quan nút giao; bên trái là thanh điều hướng 6 góc nhìn phục vụ cả vận hành trực tuyến lẫn phân tích kỹ thuật giao thông.
> - Khi ConflictNet phát hiện cặp phương tiện có xác suất xung đột vượt ngưỡng, khung hình chính khoanh **vùng cảnh báo đỏ mở rộng 1.75 lần**, đồng thời bảng cảnh báo bên phải tự động **cắt zoom vùng 1.75x đó** để người vận hành nhìn rõ ngay bối cảnh hai xe sắp cắt hướng hay áp sát nhau."

---

### Slide 10 & 11 · 7 · Khó khăn, cách xử lý & Hướng làm tiếp *(6:20 – 7:00 · 40 giây)*
> "Tổng kết lại, trong quá trình làm đồ án nhóm đã giải quyết 5 nút thắt chính: finetune giải quyết góc nhìn 4K trên cao; tách đôi đầu ra và chọn W8A16 cứu xe máy nhỏ; chuẩn hóa nhãn xoay và lọc nhiễu che khuất; thay luật cứng bằng ConflictNet 4D cố định để giảm báo giả; và viết C-Worker giữ sẵn model trên NPU.
>
> Về hướng làm tiếp, nhóm đặt ra 4 mục tiêu kế tiếp: hoàn tất benchmark toàn tuyến **14 video** qua QDC và đối chứng độ chính xác F1 trực tiếp cho bản lượng tử; thử đầu vào lớn hơn (`960 px`) cho các lớp hiếm hoặc giữ float phần tọa độ để lấy lại tốc độ của W8A8; nâng cấp bộ theo dõi lên **Kalman Filter / ByteTrack** để giảm đổi ID; và huấn luyện mở rộng ConflictNet trên các tập quỹ đạo đa nút giao như **UIT-ADrone, inD, CitySim**.
>
> Phần trình bày của nhóm xin kết thúc tại đây. Em cảm ơn thầy cô và các bạn đã lắng nghe, nhóm rất mong nhận được các câu hỏi góp ý ạ."

---

## Phần B · Bộ câu hỏi phản biện Q&A & Gợi ý trả lời

### 1. *Tại sao chỉ số của ConflictNet (`F1 = 0.239`, `Recall = 0.225`, `Precision = 0.255`) trông vẫn còn thấp — liệu hệ thống an toàn giao thông có bỏ sót nhiều không?*
- **Trả lời theo hướng ưu tiên Recall (hệ thống an toàn/an ninh):**
  - Hoàn toàn đồng ý với góc nhìn hệ thống an toàn: **Recall quan trọng hơn Precision** (bỏ sót một va chạm nguy hiểm là nghiêm trọng, còn báo nhầm vài cặp xe để hệ thống cắt ảnh `1.75x` cho con người kiểm tra lại hoàn toàn chấp nhận được).
  - Trước hết ở **tầng nhận diện phương tiện**, `YOLO26n` đã đạt Recall cao: **`0.864`** trên tập test (`car` **`0.965`**, `moped` **`0.828`**), giúp không bỏ sót xe ngay từ đầu.
  - Ở **tầng dự đoán xung đột**, con số **Recall `0.225` / F1 `0.239`** hiện tại là do nhóm đang đặt ngưỡng xác suất mặc định **`prob_th = 0.5`** để cân bằng F1 (và trên bộ test `FI_20250530_video-2`, Recall thực tế đã đạt tới **`0.397`** so với **`0.165`** của `TTC + DGT`). Vì `ConflictNet` xuất xác suất liên tục `[0, 1]` và đang có Precision cao gấp **~5 lần** luật cứng (`0.255` vs `0.052`), khi triển khai ưu tiên an toàn chỉ cần **hạ ngưỡng `prob_th` xuống thấp hơn `0.5`** (ví dụ `0.25–0.35`, hoặc bật song song cờ dự phòng với `TTC + DGT`) để đẩy **Recall tăng mạnh** mà lượng báo giả vẫn thấp hơn hẳn luật cứng.
  - Ngoài ra, dữ liệu gốc FLUID đánh nhãn xung đột rất chặt theo **đúng 1 khung hình đỉnh** (nếu lệch sớm/muộn 1–2 frame đã bị tính là sai ở phép đo theo từng frame) và có **61/147 nhãn ở một nút giao bị trùng với bbox cụt do cột đèn/mép ảnh**, nên Recall theo *từng sự kiện (event-level)* trong thực tế cao hơn mức đo chặt theo *từng frame*.

### 2. *Vì sao không giữ `W8A8` để lấy tốc độ `1.69 ms` thay vì `W8A16` (`2.95 ms`)?*
- **Trả lời:** Với `2.95 ms` của W8A16, riêng NPU vẫn chạy được khoảng **339 FPS**, tức dư thừa rất xa so với mức **10 FPS** của camera 4K — độ lệch `1.26 ms` không giúp ích cho nút giao, trong khi **W8A8 phá hỏng hoàn toàn xe máy**:
  1. Ở đầu vào `384×640`, xe máy chỉ cỡ `8×4 px`. Activation 8-bit trên dải `0–640 px` tạo bước lượng tử `~2.5 px`, khiến bbox xe máy lệch nặng và Recall tụt từ `0.804` xuống `0.186`.
  2. Hướng khắc phục nếu muốn lấy tốc độ `1.69 ms` (nêu ở Slide 11) là lượng tử hỗn hợp (giữ riêng nhánh xuất tọa độ ở 16-bit hoặc float, phần còn lại chạy 8-bit).

### 3. *Số đo `2.95 ms` và `0.091 ms` là thời gian suy luận thuần trên NPU (từ AI Hub). Vậy độ trễ toàn tuyến (end-to-end) gồm CPU và mạng thì sao?*
- **Trả lời minh bạch (rất được đánh giá cao):** Đúng ạ, hai con số `2.95 ms` và `0.091 ms` là kết quả profile phần cứng trên Qualcomm AI Hub cho riêng thời gian thực thi trên NPU.
- Trên luồng streaming thực tế, tổng độ trễ còn gồm giải mã 4K, letterbox trên máy trạm, truyền qua WebSocket và bước **NMS + Homography + Tracking** trên CPU. Ví dụ ở bản CPU tham chiếu, NMS + Tracking tốn khoảng **4–24 ms**. Vì vậy nhóm đang chạy lô benchmark **14 video** qua QDC để ghi nhận đầy đủ cả độ trễ toàn tuyến (client + pipe NPU + post-process) chứ không suy diễn chỉ từ `3.04 ms` NPU.

### 4. *Nếu tách máy trạm decode 4K rồi mới gửi ảnh `384×640` lên VENTUNO Q, vậy có mâu thuẫn với mục tiêu "chạy tại biên không cần gửi lên mạng" không?*
- **Trả lời:** Trong hệ thống **QDC từ xa**, file video gốc `18 GB` đang nằm sẵn trên máy trạm PC, nên PC đóng vai trò giả lập camera IP: cắt/co khung hình về đúng `384×640` để truyền qua đường hầm SSH thay vì phải copy cả `18 GB` dữ liệu lên thiết bị đám mây.
- Khi triển khai thực tế ngoài ngã tư, camera gắn trực tiếp vào board **VENTUNO Q**, board tự đọc luồng camera tại chỗ và không truyền bất kỳ video thô nào đi đâu cả.

### 5. *Tại sao tách node `Concat` cuối của YOLO26n lại cứu được model khi lượng tử hóa?*
- **Trả lời:** Vì YOLO ghép chung 4 kênh tọa độ (giá trị lớn từ `0` đến `640`) với 8 kênh xác suất lớp (giá trị nhỏ từ `0.0` đến `1.0`) vào cùng 1 tensor. Lượng tử hóa đối xứng/phi đối xứng chỉ dùng **1 hệ số scale duy nhất cho cả tensor**, nên dải `0–640` ép scale lên `~2.5`. Mọi xác suất `0.25–0.90` chia cho `2.5` đều làm tròn thành **0**! Tách thành **2 đầu ra độc lập** giúp mỗi tensor có dải scale riêng phù hợp với phân bố giá trị của nó.

### 6. *Nhóm chiếu tâm đáy bbox xuống mặt đường qua một ma trận Homography `H`. Cách này có sai số với xe tải/xe buýt cao hoặc camera có cột đèn đổ nghiêng không?*
- **Trả lời:** Có ạ! Camera góc cao vẫn có độ nghiêng phối cảnh ở rìa ảnh (thấy rõ ở cột đèn nghiêng ra ngoài), nên với phương tiện cao như xe buýt/xe tải, tâm bbox trên ảnh 2D bị dịch cao hơn vị trí tiếp xúc mặt đường một chút; đồng thời ma trận `H` hiệu chỉnh riêng cho từng góc máy (vì giữa các video cùng một nút giao góc quay cũng lệch `70–273 px`). Tuy nhiên với xe con và xe máy từ góc gần như nhìn thẳng xuống, sai số này nhỏ hơn nhiều so với việc chọn kích thước giả định (nhóm dùng kích thước tiêu chuẩn từng lớp như `car 4.5×1.8 m`, `bus 11×2.5 m`) thay vì chiều dài bbox biến thiên theo góc nhìn.

### 7. *Bộ theo dõi `GreedyTracker` chỉ giữ đúng 1 ID cho `72.7%` đối tượng (`144/198`), tức vẫn bị nhảy ID nhiều (`955` lần trong 1.200 frame). Điều này ảnh hưởng gì tới `ConflictNet`?*
- **Trả lời:** Có ảnh hưởng trực tiếp: vì `ConflictNet` lấy chuỗi **5 khung hình liên tiếp** (`WINDOW_T = 5`) của cùng một cặp track ID để tính vận tốc và dự đoán va chạm. Nếu xe máy bị mất nhận diện 1–2 frame rồi nhận lại với ID mới, tracker phải mất vài frame mới dựng lại được vận tốc ổn định. Nhóm đã thử grid search tham số cổng ghép (`2.5 m → 3.5 m`) nhưng tỷ lệ giữ ID chỉ tăng `144 → 145`, chứng tỏ nguyên nhân chính đến từ rung/sót bbox xe máy ở đầu vào `384×640` và thuật toán ghép đơn giản chưa có bộ lọc **Kalman / ByteTrack** — đây chính là ưu tiên cải tiến tiếp theo ở Slide 11.

### 8. *Lớp `van` (0.000 Recall) và `tricycle` (0.170 Recall) quá thấp thì xử lý sao?*
- **Trả lời:** Hai lớp này cực hiếm trong tập test (`105` nhãn `van` và `147` nhãn `tricycle` so với `13.705` ô tô và `8.871` xe máy), đồng thời `van` rất dễ nhầm hình dáng với `car` hoặc `truck` khi nhìn từ trên nóc xe. Cách xử lý tiếp theo: tăng độ phân giải đầu vào lên `960 px`, bổ sung dữ liệu lấy mẫu có chủ đích các frame chứa lớp hiếm, hoặc gộp nhóm hình học tương đương khi suy luận xung đột.

### 9. *Nếu khi thuyết trình có lỗi mạng hoặc video trong PowerPoint trục trặc thì nhóm xử lý thế nào?*
- **Phương án kỹ thuật sẵn có:** Cả 2 video (clip ngắn ở Slide 2 và video demo 3 nút giao `2m 45s` ở Slide 9) đều đã được **nhúng trực tiếp (`media1.mp4`, `media2.mp4`) bên trong file `.pptx`**, phát hoàn toàn offline bằng trình chiếu PowerPoint mà không cần kết nối mạng hay đường dẫn ngoài.
