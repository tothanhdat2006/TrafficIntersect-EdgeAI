# CT-2 · Quan sát frame thô và phân tích nháp

Tôi xem 24 frame (8 frame rải đều mỗi video) và vài vùng ở độ phân giải gốc. Tôi chưa xem video liên tục, nên **chưa quan sát được chuyển động, nhảy ID hay một xung đột nào diễn ra**.

---

## 1. Dữ liệu tôi đang có

| Video | Thời lượng | Điều kiện nhìn thấy |
| :--- | :--- | :--- |
| `20250120` | 21,2 phút | Mùa đông, cây trụi, nắng xiên, bóng dài |
| `20250525` | 6,8 phút | Cây xanh, sáng đều, mặt đường khô |
| `20250526` | 28,8 phút | Tối hơn, có mảng sẫm lớn giữa nút (trông như mặt đường ướt), loang lổ dần về cuối |

Cả ba đều 3840×2160, 10 FPS, và quay **cùng một nút giao**. Gói tôi tải chỉ phủ 1 nút giao, cần báo TV1 cho CT-3.

## 2. Hình học và camera

- Đây là nút giao lớn: đường ngang và đường dọc nhiều làn, làn rẽ phải tách riêng bằng đảo tam giác, có vạch đi bộ, vùng kẻ sọc và khe quay đầu.
- Camera gần như nhìn thẳng xuống. Cột đèn đổ nghiêng ra phía rìa ảnh, tức vật có chiều cao bị lệch phối cảnh.
- **Trong cùng một video**, góc nhìn rất ổn định: lệch dưới 1 px giữa 8 frame mẫu (đo bằng khớp ORB + homography).
- **Giữa các video**, cùng một điểm trên đường lệch khoảng **70–273 px** (xoay khoảng 1–1,4°, tỉ lệ chênh đến 3%). Cặp có `20250120` khớp được ít điểm (21–30 inlier) nên tôi ít tin số đó hơn; cặp `0525`/`0526` đáng tin hơn (477 inlier, lệch 234–273 px).
- Rìa ảnh có viền đen do ổn định hình.

## 3. Đối tượng

- Tôi thấy ô tô, xe van, xe buýt, xe tải, rơ-moóc dài, xe máy/xe điện và người đi bộ.
- Kích thước ước lượng bằng mắt: ô tô ~105×45 px, xe máy ~40×20 px. Nếu thu cả khung về rộng 640 px thì còn ~18×8 px và ~7×3 px.
- Quy đổi thô (**giả định** ô tô dài 4,5 m): ~4 cm/px. Chỉ để hình dung, không dùng để tính.

## 4. Che khuất và đám đông

| Loại | Thấy ở đâu |
| :--- | :--- |
| Xe máy đứng chờ sát nhau, chồng lấn một phần | Đảo góc tây bắc, `0526/frame_009727` |
| Tán cây che một phần đường nhánh | Góc tây nam, các video mùa hè |
| Cột đèn tín hiệu, dây điện vắt ngang làn và vạch đi bộ | Phía tây, `0525/frame_001273` |
| Xe con xếp hàng song song, đứng sát | Nhánh tây, `0525/frame_001273`, `frame_001782` |

Do góc nhìn từ trên, ô tô hầu như không che nhau.

## 5. Vì sao tôi cho rằng khoảng cách pixel 2D là chưa đủ

1. **Hai xe đi song song:** tâm hai xe ở hai làn kề nhau chỉ cách khoảng 3,5–4 m (ước lượng), nhỏ hơn chiều dài một xe. Ngưỡng tròn đủ lớn để bắt tình huống húc đuôi sẽ báo nhầm cả hai làn song song.
2. **Hàng chờ đèn đỏ:** xe đứng sát nhau nhưng không tiến lại gần nhau. Nếu chỉ dùng khoảng cách thì sẽ báo động liên tục.
3. **Xe cắt nhau:** hai xe còn xa nhưng đang lao vào cùng một điểm sẽ bị báo muộn, vì khoảng cách không cho biết hướng và tốc độ tiến lại gần.
4. **Kích thước xe:** xe tải dài có thể có tâm cách xa xe khác trong khi đầu hoặc đuôi đã rất gần.
5. **Góc quay:** ngưỡng hay vùng khai báo bằng pixel trên một video sẽ lệch hàng trăm px khi áp sang video khác. Độ nghiêng làm tỉ lệ pixel/mét không đều trên ảnh; ở dữ liệu này góc nghiêng nhỏ, mức ảnh hưởng tôi **chưa đo**.
6. **Nhiễu vận tốc:** ở 10 FPS, tâm bbox rung 1 px giữa hai frame đã tương đương ~0,4 m/s (theo tỉ lệ giả định ở mục 3). Xe máy chỉ vài pixel ở đầu vào nhỏ sẽ bị ảnh hưởng nhiều hơn.

## 6. Tình huống tôi định dùng để kiểm thử

| Tình huống | Frame bắt đầu | Kiểm tra điều gì |
| :--- | :--- | :--- |
| Hàng xe song song đứng chờ | `0525/frame_001273` | Không được báo xung đột |
| Xe tải dài đang rẽ, có xe con ở gần | `0120/frame_005560` | Xe dài, quỹ đạo cong |
| Nhiều hướng cùng ở giữa nút (buýt, ô tô, xe máy) | `0526/frame_014050` | Xe cắt hướng, kích thước khác nhau |
| Đám xe máy chờ ở đảo | `0526/frame_009727` | Che khuất, nhảy ID (cho CT-5) |

Đây mới là **ứng viên** chọn từ ảnh tĩnh. Tôi cần xem đoạn video quanh đó mới biết chuyện gì thực sự xảy ra.
