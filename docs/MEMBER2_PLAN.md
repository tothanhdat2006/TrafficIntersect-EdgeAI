# Kế hoạch Thành viên 2 — CT-2 & CT-5

> Nhánh: `member2/ct2-ct5-conflict-occlusion` · Nguồn: `TASTE_PLAN.md` (mục 4, 5B, 6)
> **Anti-Spoiler Contract vẫn áp dụng**: file này chỉ nêu *việc cần làm, đầu ra, cổng kiểm tra*, **không** nêu lời giải cho CT-2/CT-5.

---

## 0. Phạm vi sở hữu

| ID | Loại | Keyword | Mở khóa được |
| :--- | :--- | :--- | :--- |
| CT-2 | `[CORE TASTE]` Axis 1 | `Spatial representation & conflict invariance` | AD-1 (cùng CT-5), AD-3 (cùng CT-1, CT-4) |
| CT-5 | `[CORE TASTE]` Axis 4 | `Occlusion handling & FPS-accuracy trade-off` | AD-1 (cùng CT-2) |

**Phụ thuộc vào Thành viên 1**: go/no-go của `RA-1` (trước khi viết tracking), số đo latency của `CT-4` (để cân CT-5), tập clip của `CT-3` (để kiểm thử CT-2/CT-5).

---

## 1. Lịch 11 ngày

### Ngày 1–2 · Chuẩn bị (song song với RA-1 của TV1)
- [ ] Chạy `scripts/smoke_test_immediate.py` trên máy mình, xác nhận `FrameReader` + `LatencyProfiler` hoạt động.
- [ ] Xem **frame thô** của vài clip FLUID (không model, không code nghiệp vụ). Ghi lại vào `docs/ct2_observations.md` những gì *thấy được*: bố cục nút giao, độ nghiêng camera, các tình huống xe gần nhau, che khuất.
- [ ] Viết ra câu trả lời nháp (của riêng mình) cho Critical Question CT-2 — chưa code.
- [ ] Đồng bộ với TV1: định dạng đầu ra detector mà RA-1 dùng (để schema CT-2 biết mình nhận gì).

### Ngày 3–5 · Khóa CT-2
- [ ] Tự thiết kế **core schema / typed contract** cho biểu diễn không gian nút giao & định nghĩa xung đột → `src/core/` (file do bạn đặt tên).
- [ ] Tự viết test tối thiểu trên ≥2 tình huống bạn chọn từ `ct2_observations.md`, trong đó có tình huống làm Critical Question "khó".
- [ ] Viết ghi chú **"Name the Flaw"** (1–2 câu): biểu diễn của bạn gãy khi nào.
- [ ] Cập nhật bảng Lock Registry trong `TASTE_PLAN.md` (Schema Ref + Name the Flaw) → yêu cầu review của TV1.
- **Cổng**: CT-2 `[x]` khi schema + Name the Flaw đã được TV1 đọc và không phản đối.

### Ngày 6–8 · CT-5 + mở khóa AD
- [ ] Chỉ bắt đầu tracking **sau khi** RA-1 đã có quyết định go.
- [ ] Chọn 2–3 clip khó (che khuất, xe máy dồn chờ đèn) từ tập của CT-3; tự định nghĩa cách bạn *đo* hiện tượng nhảy ID trước khi sửa nó.
- [ ] Đo bằng `LatencyProfiler` trên VENTUNO Q; ghi lại quyết định đánh đổi của bạn + lý do + số đo đi kèm vào `docs/ct5_tradeoff.md`.
- [ ] Viết "Name the Flaw" cho CT-5.
- [ ] Đủ điều kiện → mở khóa **AD-1** (overlay renderer) cho AI sinh code bám schema của bạn.
- [ ] Cùng TV1 mở khóa **AD-3** khi CT-1, CT-2, CT-4 đều xong; chạy đo thật Float vs INT8, CPU vs NPU.

### Ngày 9–11 · Hoàn thiện
- [ ] Phần README mô tả CT-2/CT-5 (biểu diễn, đánh đổi, điểm gãy).
- [ ] Clip demo cho video 1–3 phút: chọn đoạn *có* lỗi lẫn đoạn đúng, đừng chỉ chọn đoạn dễ.
- [ ] 3–4 slide của phần mình (Problem formulation, Edge cases/Trade-off, Name the Flaw).

---

## 2. Tránh `[PSEUDO-TASTE]`
- Không đổi tracker/tham số liên tục khi chưa có số đo nhảy ID trên clip cố định.
- Không dựng UI/API trước khi AD-1 được mở khóa đúng luật.
- Không để AI đề xuất schema CT-2 — AI chỉ code **sau** khi có contract của bạn.

## 3. Quy ước Git
- Làm trên nhánh này; commit nhỏ, tiền tố `ct2:` / `ct5:` / `docs:`.
- Mở PR vào `main` sau mỗi cổng (cuối Ngày 5 cho CT-2, cuối Ngày 8 cho CT-5); TV1 review.
