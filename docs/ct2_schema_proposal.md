# Đề xuất CT-2 / CT-5, bản đã thử trên dữ liệu thật (chưa được duyệt)

Code: `src/core/{schema,conflict,tracker}.py`. Chạy lại: `scripts/eval_ct2.py`, `scripts/eval_ct5.py`, `scripts/check_label_boxes.py`
(cần `derived_data` của nút FIDRT giải nén vào `data/fluid/derived/`).

**Điều kiện thử:** bbox, class (và ID cho CT-2) lấy từ quỹ đạo của FLUID, **không phải** YOLO26. Kết quả với detector thật sẽ kém hơn.

## 1. Biểu diễn

- Một homography mỗi video, pixel → mét. Khớp từ (`cx`,`cy`) → (`cx_m`,`cy_m`): sai số trung vị 1,4 cm so với toạ độ của dataset (p95 7,5 cm trên `0525`). Đây là độ khớp với dataset, không phải độ chính xác ngoài thực địa.
- Xe = tâm bbox + hướng từ vận tốc + kích thước theo class, xấp xỉ bằng chuỗi hình tròn.
- Vận tốc: bình phương tối thiểu trên 5 frame.

## 2. Quy tắc xung đột

TTC ≤ 2,0 s, tốc độ tiến lại gần ≥ 1 m/s, ít nhất một xe chạy ≥ 1 m/s, đúng ở 2 trong 5 frame gần nhất.

| So với nhãn FLUID (chỉ xe cơ giới) | `0525` (dùng để chọn) | `0526` (chỉ kiểm tra) |
| :--- | :--- | :--- |
| Khoảng cách tâm < 5 m (baseline) | 4/25 nhãn, 402 cặp bị báo | 10/42, 761 cặp |
| Quy tắc đề xuất | **13/25**, 54 cặp | **22/42**, 100 cặp |

- Chọn tham số trên `0525` (recall): TTC 1,5 s → 12/25 (47 cặp); 2,0 s → 16/25 (77 cặp); 2,0 s + 2/5 → 13/25 (54 cặp); 2,0 s + 3/5 → 8/25 (41 cặp). Bản đề xuất đầu (1,5 s, 3 frame liền) chỉ đạt 6/25.
- Cửa sổ vận tốc 3 / 5 / 9 / 15 frame: 14 / 13 / 9 / 7 trên 25.
- Chỉ khoảng 1/4 số cặp bị báo có trong nhãn. Xem ngẫu nhiên 6 cặp ngoài nhãn thì cả 6 trông như **báo nhầm**.
- Chi phí trên PC: trung vị khoảng 1 ms (chưa gồm tính vận tốc).
- Cặp có xe máy/người đi bộ bị báo rất nhiều và không có nhãn để kiểm: tạm thời chỉ nên báo xe cơ giới.

## 3. Nguyên nhân báo nhầm, và vấn đề của nhãn

- Bbox bị **cụt** do cột đèn che hoặc ở mép ảnh làm tâm nhảy, sinh vận tốc giả.
- Các nguyên nhân khác: xe đang rẽ (đi thẳng đều sai), rung nhẹ lúc đứng yên.
- **61/147 nhãn (41%) của FIDRT dính bbox cụt**, trong khi cặp xe ngẫu nhiên chỉ 9%. 6 nhãn "rear end" đã xem trên `0525` đều có bbox cụt và trông như xe chạy bình thường. Đây là dấu hiệu nhãn có lỗi, chưa phải bằng chứng cho từng nhãn. **Cần báo TV1** vì ảnh hưởng CT-3/CT-4.
- Bộ lọc bbox cụt (`min_area_ratio`) giảm số cặp bị báo, nhưng số nhãn khớp cũng giảm từ 16 còn 8 (cấu hình 2,0 s, 1/1). Đang **tắt**, chờ quyết định về nhãn.

## 4. CT-5: tracker (`0525`)

Dự đoán vận tốc không đổi, ghép tham lam trong 2,5 m, không ReID, khoảng 0,9 ms mỗi frame trên PC.

| `max_age` | Xe cơ giới giữ một ID | Xe máy/người đi bộ giữ một ID |
| :--- | :--- | :--- |
| 3 | 325/347 | 186/256 |
| 10 | 336/347 | 229/256 |
| **30** | **337/347** | **245/256** |

## 5. Name the Flaw

- **CT-2:** Giả định vận tốc không đổi và tin vào tâm bbox, nên báo nhầm khi bbox bị che cụt hoặc xe đang rẽ, và bỏ sót khoảng một nửa số nhãn của FLUID.
- **CT-5:** Chỉ dựa vào vị trí, không có ngoại hình, nên xe máy dồn cụm vẫn đổi ID.

## 6. Còn thiếu

Chạy với đầu ra YOLO26, đo trên VENTUNO Q, nút FI và TI, hiệu chỉnh không dùng nhãn (bản đồ TIFF).
`0525` và `0526` đã được dùng ở đây, nên không còn là dữ liệu test sạch.
