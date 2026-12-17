"""Generate presentation figures, editable PPTX (with animated GIF), Beamer XeLaTeX source, and 7-min talk script."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SLIDES_DIR = ROOT / "slides"
FIG_DIR = SLIDES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_SLIDES = 11

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0


# ---------------------------------------------------------------------------
# 1. Generate clean high-DPI diagrams & single-metric charts
# ---------------------------------------------------------------------------

def make_fig1_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 4.7), dpi=240)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.7)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    def box(x, y, w, h, title, body, fc, ec, title_col="#0F172A", tag=None):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=2.0,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=10.8, color="#1E293B", linespacing=1.35)
        if tag:
            tp = patches.FancyBboxPatch(
                (x + w - 0.86, y + h - 0.16), 0.82, 0.30,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=ec, edgecolor="none",
            )
            ax.add_patch(tp)
            ax.text(x + w - 0.45, y + h - 0.01, tag, ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color="white")

    def arrow(x1, y1, x2, y2, label="", col="#475569", ls="-", lx_off=0.0, ly_off=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.38", lw=2.0, color=col, linestyle=ls),
        )
        if label:
            ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off, label, ha="center", va="center",
                    fontsize=9.8, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="none", alpha=0.95))

    box(0.15, 2.72, 1.98, 1.70, "Đầu vào (PC)", "4K @ 10 FPS\nLetterbox 384×640\nGửi qua WebSocket", "#E2E8F0", "#64748B", tag="PC")
    box(2.55, 2.72, 2.25, 1.70, "YOLO26n", "8 lớp FLUID\nW8A16 (3.2 MB)\nTách 2 output", "#DBEAFE", "#0284C7", "#0369A1", tag="NPU")
    box(5.22, 2.72, 2.18, 1.70, "Track & Chiếu", "NMS + Chiếu H\nGreedyTracker\n(mét, m/s)", "#E2E8F0", "#64748B", tag="CPU")
    box(7.82, 2.72, 2.08, 1.70, "Cặp quỹ đạo", "Cặp < 30 m\n12 đặc trưng × 5f\n(32, 12, 1, 5)", "#E2E8F0", "#64748B", tag="CPU")
    box(10.30, 2.72, 1.75, 1.70, "Web UI (PC)", "Phát lại trực quan\nCrop 1.75x & km/h\nTraffic UI 6 tab", "#DCFCE7", "#16A34A", "#15803D", tag="UI")

    arrow(2.16, 3.57, 2.52, 3.57)
    arrow(4.83, 3.57, 5.19, 3.57)
    arrow(7.43, 3.57, 7.79, 3.57)
    arrow(9.93, 3.57, 10.27, 3.57)

    box(7.52, 0.20, 2.58, 1.56, "ConflictNet", "Conv2d 4D (19.3 KB)\nProb ≥ 0.5 (≥2/5f)\nNPU: 0.091 ms", "#DBEAFE", "#0284C7", "#0369A1", tag="NPU")
    box(4.05, 0.20, 2.65, 1.56, "Baseline TTC+DGT", "TTC ≤ 2.0s | DGT ≤ 1.5s\nTham chiếu luật cứng", "#FFE4E6", "#E11D48", "#BE123C", tag="CPU")

    arrow(8.86, 2.66, 8.86, 1.84, "Tensor (32,12,1,5)", col="#0284C7", lx_off=0.0, ly_off=0.02)
    arrow(8.15, 2.66, 5.55, 1.84, "Chế độ TTC+DGT", col="#E11D48", ls="--", lx_off=-0.12, ly_off=0.05)
    arrow(10.16, 0.98, 11.18, 2.66, "ConflictEvent", col="#16A34A", lx_off=0.22, ly_off=-0.05)

    out = FIG_DIR / "fig1_pipeline.png"
    fig.tight_layout(pad=0.18)
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def make_fig2_npu_compile() -> Path:
    """Plain-language 3-row visual guide: Problem -> Fix -> Why it works on NPU."""
    fig, ax = plt.subplots(figsize=(12.0, 5.2), dpi=240)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Column headers
    headers = [
        (0.20, 2.35, "THÀNH PHẦN", "#0F172A", "#E2E8F0"),
        (2.75, 4.25, "VẤN ĐỀ KHI ĐƯA LÊN NPU", "#BE123C", "#FFE4E6"),
        (7.25, 4.55, "CÁCH NHÓM ĐÃ SỬA", "#15803D", "#DCFCE7"),
    ]
    for x, w, text, fg, fc in headers:
        ax.add_patch(patches.FancyBboxPatch((x, 4.52), w, 0.50, boxstyle="round,pad=0.04,rounding_size=0.10",
                                            facecolor=fc, edgecolor="none"))
        ax.text(x + w / 2, 4.77, text, ha="center", va="center", fontsize=11.5, fontweight="bold", color=fg)

    rows = [
        (
            2.98,
            "1. YOLO26n\n(Nhận diện xe)",
            "#DBEAFE", "#0284C7",
            "Gộp chung Tọa độ (0–640 px)\nvà Độ tin cậy (0–1) vào 1 bảng\n→ Nén 8-bit làm độ tin cậy về 0",
            "Tách thành 2 đầu ra riêng\n(Vị trí riêng, Độ tin cậy riêng)\n+ Chuyển lọc trùng (NMS) ra CPU",
        ),
        (
            1.56,
            "2. ConflictNet\n(Dự đoán va chạm)",
            "#DBEAFE", "#0284C7",
            "Số lượng xe trên đường thay đổi\nliên tục theo từng khung hình\n→ NPU không biên dịch được",
            "Đóng gói khung cố định\n(Tối đa 32 cặp xe × 5 frame)\nbằng lớp tích chập 2D chuẩn NPU",
        ),
        (
            0.14,
            "3. C-Worker &\nStreaming",
            "#E0E7FF", "#4F46E5",
            "Gọi model từng frame chậm;\ntruyền video 4K qua mạng nghẽn\n→ Trễ khởi tạo & nghẽn băng thông",
            "C-Worker (QAIRT 2.49)\ngiữ sẵn 2 model trên NPU; PC chỉ gửi\n384×640 & nhận kết quả nhẹ",
        ),
    ]

    for y, comp, comp_fc, comp_ec, prob, sol in rows:
        h = 1.24
        # Component card
        ax.add_patch(patches.FancyBboxPatch((0.20, y), 2.35, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                            facecolor=comp_fc, edgecolor=comp_ec, linewidth=1.8))
        ax.text(1.375, y + h / 2, comp, ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0F172A", linespacing=1.35)

        # Problem card
        ax.add_patch(patches.FancyBboxPatch((2.75, y), 4.15, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                            facecolor="#FFF1F2", edgecolor="#FDA4AF", linewidth=1.5))
        ax.text(4.825, y + h / 2, prob, ha="center", va="center", fontsize=11.0, color="#881337", linespacing=1.35)

        # Arrow Problem -> Solution
        ax.annotate("", xy=(7.24, y + h / 2), xytext=(6.93, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", lw=2.2, color="#16A34A"))

        # Solution card
        ax.add_patch(patches.FancyBboxPatch((7.25, y), 4.55, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                            facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.6))
        ax.text(9.525, y + h / 2, sol, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#14532D", linespacing=1.35)

    out = FIG_DIR / "fig2_split_outputs.png"
    fig.tight_layout(pad=0.16)
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def make_fig3_quantization() -> Path:
    """3 clean single-metric subplots: Recall | File Size (MB) | NPU Latency (ms)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.35), dpi=240)
    fig.patch.set_facecolor("#F8FAFC")

    labels = ["Float", "W8A16\n(Chọn)", "W8A8\n(Loại)"]
    colors = ["#0284C7", "#16A34A", "#E11D48"]
    x = np.arange(3)
    w = 0.56

    # Panel 1: Recall
    ax = axes[0]
    recalls = [0.802, 0.804, 0.186]
    bars = ax.bar(x, recalls, width=w, color=colors)
    ax.set_title("1. Recall (20 ảnh val)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall (cao hơn là tốt)", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    ax.annotate("Moped 8×4 px\nbị mất dấu", xy=(2, 0.265), xytext=(1.25, 0.54),
                arrowprops=dict(arrowstyle="->", color="#BE123C", lw=1.6),
                fontsize=9.8, fontweight="bold", color="#BE123C",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec="#FDA4AF"))

    # Panel 2: File Size (MB)
    ax = axes[1]
    sizes = [10.0, 3.2, 0.0]
    bars = ax.bar(x[:2], sizes[:2], width=w, color=colors[:2])
    ax.set_title("2. File Size (MB)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10.8, fontweight="bold")
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Dung lượng (nhỏ hơn là tốt)", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.28, f"{h:.1f} MB", ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    ax.text(1, 4.9, "Nhỏ hơn >3x\n(-68%)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#15803D",
            bbox=dict(boxstyle="round,pad=0.25", fc="#DCFCE7", ec="#86EFAC"))
    ax.text(2, 1.2, "Không lưu\n(Hỏng)", ha="center", va="center", fontsize=9.8, color="#64748B", fontweight="bold")

    # Panel 3: NPU Latency (ms)
    ax = axes[2]
    lats = [2.86, 2.95, 1.69]
    bars = ax.bar(x, lats, width=w, color=colors)
    ax.set_title("3. NPU Latency (ms)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 3.8)
    ax.set_ylabel("Độ trễ NPU (nhỏ hơn là tốt)", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.09, f"{h:.2f} ms", ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    ax.text(1, 3.42, "Chỉ +0.09 ms so với Float", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#15803D")

    out = FIG_DIR / "fig3_quantization.png"
    fig.tight_layout(pad=0.9)
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def make_fig4_cpu_vs_npu_and_quality() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.25), dpi=240)
    fig.patch.set_facecolor("#F8FAFC")

    stages = ["YOLO26n Detect\n(1 frame)", "ConflictNet\n(32 cặp xe)"]
    cpu_ms = [190.08, 80.23]
    npu_ms = [2.95, 0.091]
    x = np.arange(len(stages))
    w = 0.35

    b_cpu = ax1.bar(x - w / 2, cpu_ms, w, label="ONNX CPU (PC)", color="#E11D48")
    b_npu = ax1.bar(x + w / 2, npu_ms, w, label="VENTUNO Q NPU", color="#0284C7")
    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 750)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=11.0, fontweight="bold")
    ax1.set_ylabel("Độ trễ (ms, log)", fontsize=11.0, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=10.5)
    ax1.set_title("Độ trễ: ONNX CPU vs. NPU VENTUNO Q", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="y", which="major", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=10.2, loc="upper right")

    for b, lbl in zip(b_cpu, ["190.08 ms", "80.23 ms"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.20, lbl, ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#BE123C")
    for b, lbl in zip(b_npu, ["2.95 ms\n(~64x)", "0.091 ms\n(~881x)"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25, lbl, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#0369A1")

    metrics = ["Precision", "Recall", "F1-Score"]
    ttc_only = [0.0508, 0.2215, 0.0826]
    ttc_dgt = [0.0515, 0.2468, 0.0852]
    cnet_v2 = [0.2545, 0.2247, 0.2387]
    xm = np.arange(len(metrics))
    wm = 0.26

    r1 = ax2.bar(xm - wm, ttc_only, wm, label="TTC only", color="#94A3B8")
    r2 = ax2.bar(xm, ttc_dgt, wm, label="TTC + DGT", color="#E11D48")
    r3 = ax2.bar(xm + wm, cnet_v2, wm, label="ConflictNet", color="#16A34A")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=11.0, fontweight="bold")
    ax2.set_ylim(0, 0.40)
    ax2.set_ylabel("Điểm (3 nút giao)", fontsize=11.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=10.5)
    ax2.set_title("ConflictNet vs. Luật cứng (Test 3 nút giao)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=9.8, loc="upper center", ncol=3)

    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.007, f"{h:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.annotate("Precision ~5x\nF1 ~2.8x", xy=(2 + wm, 0.258), xytext=(1.32, 0.298),
                 arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.6),
                 fontsize=10.0, fontweight="bold", color="#15803D",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec="#86EFAC"))

    out = FIG_DIR / "fig4_latency_and_quality.png"
    fig.tight_layout(pad=0.8)
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. Build Concise Editable PPTX (11 slides, animated GIF on Slide 2)
# ---------------------------------------------------------------------------

C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_NAVY = RGBColor(0x1D, 0x4E, 0xD8)      # Bright Royal Blue (header bars, Slide 1 bg)
C_DARK = RGBColor(0x1E, 0x3A, 0x8A)      # Deep Royal Blue for headings on light cards
C_TEAL = RGBColor(0x02, 0x84, 0xC7)
C_SKY = RGBColor(0xBA, 0xE6, 0xFD)       # Light sky blue for sub-tags on blue header
C_ACCENT = RGBColor(0x38, 0xBD, 0xF8)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_GREEN = RGBColor(0x16, 0xA3, 0x4A)
C_RED_BG = RGBColor(0xFF, 0xF1, 0xF2)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_GREEN_BG = RGBColor(0xF0, 0xFD, 0xF4)


def new_slide(prs: Presentation, title: str, section_tag: str, page_num: int, notes: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_BG
    bg.line.fill.background()

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.10))
    hdr.fill.solid(); hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.fill.background()

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.10), Inches(13.333), Inches(0.05))
    strip.fill.solid(); strip.fill.fore_color.rgb = C_ACCENT
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(12.2), Inches(0.86))
    tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_top = Pt(2); tf.margin_bottom = Pt(2)
    p0 = tf.paragraphs[0]; p0.space_after = Pt(2)
    r0 = p0.add_run(); r0.text = section_tag.upper()
    r0.font.name = "Segoe UI"; r0.font.size = Pt(11); r0.font.bold = True; r0.font.color.rgb = C_SKY
    p1 = tf.add_paragraph()
    r1 = p1.add_run(); r1.text = title
    r1.font.name = "Segoe UI"; r1.font.size = Pt(22); r1.font.bold = True; r1.font.color.rgb = C_WHITE

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]; fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run(); fr.text = f"TrafficIntersect-EdgeAI · Arduino VENTUNO Q   |   {page_num} / {TOTAL_SLIDES}"
    fr.font.name = "Segoe UI"; fr.font.size = Pt(11); fr.font.color.rgb = C_MUTED

    slide.notes_slide.notes_text_frame.text = notes.strip()
    return slide


def add_card(slide, x, y, w, h, heading: str, bullets: list[str], fill=C_CARD, border=C_BORDER, head_color=C_NAVY, font_pt=16.5, head_pt=18.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.04
    card.fill.solid(); card.fill.fore_color.rgb = fill
    card.line.color.rgb = border; card.line.width = Pt(1.4)

    tb = slide.shapes.add_textbox(Inches(x + 0.22), Inches(y + 0.16), Inches(w - 0.44), Inches(h - 0.30))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.space_after = Pt(10)
    r = p.add_run(); r.text = heading
    r.font.name = "Segoe UI"; r.font.size = Pt(head_pt); r.font.bold = True; r.font.color.rgb = head_color

    for b in bullets:
        pb = tf.add_paragraph(); pb.space_after = Pt(8)
        rb = pb.add_run(); rb.text = "• " + b
        rb.font.name = "Segoe UI"; rb.font.size = Pt(font_pt); rb.font.color.rgb = C_TEXT


def add_banner(slide, x, y, w, h, text: str, fill=C_BLUE_BG, border=C_TEAL, color=C_NAVY, font_pt=16.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid(); box.fill.fore_color.rgb = fill
    box.line.color.rgb = border; box.line.width = Pt(1.4)
    tb = slide.shapes.add_textbox(Inches(x + 0.2), Inches(y + 0.12), Inches(w - 0.4), Inches(h - 0.24))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.name = "Segoe UI"; r.font.size = Pt(font_pt); r.font.bold = True; r.font.color.rgb = color


def add_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None, font_pt=14.0):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = h_text
        r.font.name = "Segoe UI"; r.font.size = Pt(font_pt); r.font.bold = True; r.font.color.rgb = C_WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg_row = C_WHITE if r_idx % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
        is_hl = any("**" in val for val in row)
        if is_hl:
            bg_row = C_GREEN_BG
        for c_idx, raw in enumerate(row):
            val = raw.replace("**", "")
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg_row
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            r.font.name = "Segoe UI"; r.font.size = Pt(font_pt)
            r.font.bold = is_hl
            r.font.color.rgb = C_NAVY if not is_hl else RGBColor(0x14, 0x53, 0x2D)


def build_pptx(fig_paths: dict[str, Path]) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1: Title
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_NAVY; bg.line.fill.background()
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.55), Inches(1.8), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0x38, 0xBD, 0xF8); bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.85), Inches(11.6), Inches(4.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.space_after = Pt(14)
    r = p.add_run(); r.text = "TrafficIntersect-EdgeAI"
    r.font.name = "Segoe UI"; r.font.size = Pt(48); r.font.bold = True; r.font.color.rgb = C_WHITE
    p2 = tf.add_paragraph(); p2.space_after = Pt(22)
    r2 = p2.add_run(); r2.text = "Phát hiện sớm xung đột giao thông thời gian thực trên Arduino VENTUNO Q"
    r2.font.name = "Segoe UI"; r2.font.size = Pt(24); r2.font.color.rgb = RGBColor(0xE0, 0xF2, 0xFE)
    p3 = tf.add_paragraph(); p3.space_after = Pt(16)
    r3 = p3.add_run(); r3.text = "Bộ dữ liệu FLUID · YOLO26n + ConflictNet (W8A16)"
    r3.font.name = "Segoe UI"; r3.font.size = Pt(16.5); r3.font.bold = True; r3.font.color.rgb = C_SKY
    p4 = tf.add_paragraph()
    r4 = p4.add_run(); r4.text = "Thành viên: Tô Thành Đạt · Lê Gia Phúc"
    r4.font.name = "Segoe UI"; r4.font.size = Pt(16.5); r4.font.bold = True; r4.font.color.rgb = C_WHITE

    s1.notes_slide.notes_text_frame.text = (
        "[0:00–0:20] Chào thầy cô và các bạn. Nhóm trình bày TrafficIntersect-EdgeAI: "
        "hệ thống cảnh báo sớm xung đột giao thông tại nút giao chạy trực tiếp trên NPU của Arduino VENTUNO Q."
    )

    # Slide 2: Mục 1A - Bài toán rõ ràng + GIF thực tế từ demoVideo.mp4 (0:33-0:38)
    s2 = new_slide(
        prs,
        "Bài toán: Giám sát nút giao góc cao & cảnh báo sớm va chạm",
        "1A · Bài toán & Dữ liệu thực tế", 2,
        "[0:20–0:55] Như trên video minh họa (đoạn 0:33–0:38), bài toán của nhóm nhận luồng video camera nút giao từ trên cao "
        "(độ phân giải 4K, 10 FPS, gồm 8 loại phương tiện như ô tô, xe buýt, xe máy, người đi bộ). Hệ thống cần nhận diện từng xe, "
        "theo dõi hướng và vận tốc di chuyển để cảnh báo sớm nguy cơ va chạm (TTC <= 2 giây) ngay trên Arduino VENTUNO Q."
    )
    # Left: MP4 clip (0:33-0:38) with static poster image so it plays cleanly in PowerPoint
    clip_mp4 = fig_paths.get("fig0_mp4")
    poster_png = fig_paths["fig0_static"]
    if clip_mp4 and clip_mp4.exists():
        s2.shapes.add_movie(
            str(clip_mp4), Inches(0.55), Inches(1.52), Inches(7.35), Inches(3.96),
            poster_frame_image=str(poster_png), mime_type="video/mp4",
        )
    else:
        s2.shapes.add_picture(str(poster_png), Inches(0.55), Inches(1.52), width=Inches(7.35))
    cap = s2.shapes.add_textbox(Inches(0.55), Inches(5.60), Inches(7.35), Inches(0.45))
    cp = cap.text_frame.paragraphs[0]; cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run(); cr.text = "Video thực tế FLUID (0:33–0:38): quỹ đạo, hướng di chuyển & vận tốc các phương tiện tại nút giao"
    cr.font.name = "Segoe UI"; cr.font.size = Pt(12); cr.font.italic = True; cr.font.color.rgb = C_MUTED

    # Right: Problem statement
    add_card(s2, 8.15, 1.45, 4.63, 1.55,
             "Đầu vào", [
                 "Camera nút giao góc cao (4K @ 10 FPS)",
                 "8 lớp: ô tô, xe máy, buýt, tải, người đi bộ..."
             ], fill=C_CARD, border=C_BORDER, head_color=C_TEAL, font_pt=14.5, head_pt=17.5)
    add_card(s2, 8.15, 3.20, 4.63, 1.65,
             "Nhiệm vụ cốt lõi", [
                 "Nhận diện xe & theo dõi quỹ đạo di chuyển",
                 "Cảnh báo sớm nguy cơ va chạm (TTC ≤ 2 s)"
             ], fill=C_BLUE_BG, border=C_TEAL, head_color=C_NAVY, font_pt=14.5, head_pt=17.5)
    add_card(s2, 8.15, 5.05, 4.63, 1.45,
             "Đầu ra mong muốn", [
                 "Khoanh vùng xe xung đột theo thời gian thực",
                 "Chạy trực tiếp trên Arduino VENTUNO Q"
             ], fill=C_GREEN_BG, border=C_GREEN, head_color=C_GREEN, font_pt=14.5, head_pt=17.5)

    # Slide 3: Mục 1B - Khó khăn & Vì sao chạy Edge thay vì Cloud
    s3 = new_slide(
        prs,
        "Thách thức góc cao 4K & Lý do xử lý tại biên thay vì Đám mây",
        "1B · Khó khăn của bài toán & Lựa chọn Edge NPU", 3,
        "[0:55–1:30] Sau khi thấy bài toán, đây là 4 khó khăn lớn khiến phép đo khoảng cách pixel 2D thông thường thất bại: "
        "xe đi song song khác làn hay hàng chờ đèn đỏ đứng sát dễ báo nhầm, xe tải dài tới 14m, và xe máy chỉ rộng ~8x4 px. "
        "Đồng thời ta buộc phải chạy tại biên (VENTUNO Q) vì stream 4K lên Cloud vừa tốn băng thông vừa trễ hơn ngưỡng 2 giây."
    )
    add_card(s3, 0.55, 1.35, 6.0, 5.45,
             "Khó khăn từ góc nhìn nút giao", [
                 "Xe song song (3.5–4 m) & hàng chờ đèn đỏ dễ báo nhầm",
                 "Xe tải/buýt dài (8–14 m): tâm xa nhưng đầu/đuôi sát",
                 "Camera giữa các video lệch 70–273 px",
                 "Xe máy chỉ ~8×4 px ở đầu vào 384×640"
             ], fill=C_CARD, border=C_BORDER, head_color=C_NAVY, font_pt=16.5, head_pt=19.5)
    add_card(s3, 6.8, 1.35, 5.98, 2.55,
             "Nếu gửi lên Đám mây (Cloud)", [
                 "Stream 4K liên tục tốn băng thông & chi phí server",
                 "Độ trễ mạng dễ lỡ cửa sổ cảnh báo TTC ≤ 2.0 s",
                 "Mất tác dụng khi rớt mạng, lộ ảnh đường phố"
             ], fill=C_RED_BG, border=RGBColor(0xFD, 0xA4, 0xAF), head_color=C_RED, font_pt=15.5, head_pt=18.5)
    add_card(s3, 6.8, 4.15, 5.98, 2.65,
             "Chạy tại biên (VENTUNO Q NPU)", [
                 "Suy luận 2 model NPU chỉ ~3.04 ms/frame — chạy offline",
                 "Chỉ gửi cảnh báo & ảnh crop 1.75x khi có xung đột",
                 "Nhanh hơn CPU ~64x (Detect) & ~881x (ConflictNet)"
             ], fill=C_GREEN_BG, border=RGBColor(0x86, 0xEF, 0xAC), head_color=C_GREEN, font_pt=15.5, head_pt=18.5)

    # Slide 4: Mục 2 - Mức độ & Sơ đồ hệ thống
    s4 = new_slide(
        prs,
        "Mức 3: Tự huấn luyện 2 model NPU + Homography & Streaming PC ↔ Board",
        "2 · Mức độ đã chọn & Sơ đồ hệ thống", 4,
        "[1:30–2:15] Nhóm chọn Mức 3 (bài toán riêng, model riêng): tự finetune YOLO26n (Recall 0.011 -> 0.864), "
        "tự thiết kế & train ConflictNet trên 12 đặc trưng bất biến trong 5 frame thay cho luật TTC+DGT. "
        "Ở kiến trúc streaming mới: PC giải mã & letterbox 4K rồi gửi frame 384x640 qua WebSocket lên board NPU, "
        "board trả dữ liệu phát hiện nhẹ về PC để hiển thị trên Traffic Engineering UI 6 tab và chế độ phát lại."
    )
    add_banner(s4, 0.55, 1.36, 12.23, 0.68,
               "Mức 3: Finetune YOLO26n  +  ConflictNet  +  C-QNN Worker & PC↔Board Streaming",
               fill=C_BLUE_BG, border=C_TEAL, color=C_DARK, font_pt=16.0)
    s4.shapes.add_picture(str(fig_paths["fig1"]), Inches(0.55), Inches(2.22), width=Inches(12.23))

    # Slide 5: Mục 3 - Biên dịch model lên NPU (Problem -> Solution, plain language)
    s5 = new_slide(
        prs,
        "3 rào cản kỹ thuật khi đưa 2 model lên NPU & Cách khắc phục",
        "3 · Chuẩn bị & Biên dịch model để chạy trên NPU", 5,
        "[2:15–3:00] Khi đưa model từ PyTorch sang NPU Qualcomm (đã kiểm tra thực tế trên VENTUNO Q QDC, Ubuntu 24.04 ARM64, QCS8275, QAIRT 2.49): "
        "(1) Tách riêng 2 đầu ra YOLO26n để nén 8-bit không làm tròn độ tin cậy về 0 và chuyển NMS về CPU; "
        "(2) Đóng gói ConflictNet vào khung tĩnh tối đa 32 cặp x 5 frame bằng Conv2d 2D; "
        "(3) Viết C-Worker nạp model 1 lần trên NPU, kết hợp streaming PC gửi 384x640 và board trả kết quả nhẹ."
    )
    s5.shapes.add_picture(str(fig_paths["fig2"]), Inches(0.55), Inches(1.38), width=Inches(12.23))

    # Slide 6: Mục 4 - Lượng tử hóa (3 single-metric panels: Recall, File Size, Latency)
    s6 = new_slide(
        prs,
        "Chọn W8A16: Giữ nguyên Recall (0.804), giảm File Size >3x, trễ chỉ +0.09 ms",
        "4 · Lượng tử hóa: Recall · File Size · Latency", 6,
        "[3:00–3:45] Tách riêng 3 chỉ số giúp nhìn rõ sự đánh đổi (đo trên 20 ảnh val — 774 nhãn tại Qualcomm AI Hub): "
        "W8A8 tuy chạy 1.69 ms nhưng bước nhảy 8-bit (~2.5 px) phá hỏng bbox xe máy 8x4 px làm Recall tụt còn 0.186. "
        "Chọn W8A16 giữ nguyên Recall 0.804 (Precision chỉ giảm 0.010), nén file từ 10 MB xuống 3.2 MB và Latency 2.95 ms (chỉ hơn Float 0.09 ms)."
    )
    s6.shapes.add_picture(str(fig_paths["fig3"]), Inches(0.55), Inches(1.34), width=Inches(12.23))
    add_banner(s6, 0.55, 5.86, 12.23, 0.92,
               "Kết luận: Chọn W8A16 — Recall 0.804 (Prec 0.712, -0.010)  |  Size 3.2 MB (-68%)  |  Latency 2.95 ms (+0.09 ms)",
               fill=C_GREEN_BG, border=C_GREEN, color=RGBColor(0x14, 0x53, 0x2D), font_pt=15.5)

    # Slide 7: Mục 5A - CPU vs NPU
    s7 = new_slide(
        prs,
        "NPU tăng tốc Detect ~64x và ConflictNet ~881x, vượt ngưỡng 10 FPS",
        "5 · Số đo trên thiết bị: CPU vs. NPU, Float vs. Lượng tử", 7,
        "[3:45–4:25] Trên ONNX CPU (PC), chạy cả 2 model mất 294.25 ms (3.40 FPS), không kịp tốc độ 10 FPS của camera. "
        "Trên NPU VENTUNO Q (AI Hub profile), YOLO26n W8A16 còn 2.95 ms và ConflictNet W8A16 chỉ 0.091 ms."
    )
    s7.shapes.add_picture(str(fig_paths["fig4"]), Inches(0.55), Inches(1.34), width=Inches(12.23))
    add_table(s7, 0.55, 5.72, 12.23, 1.18,
              ["Môi trường", "Detect", "NMS + Track (CPU)", "ConflictNet", "Tổng / Tốc độ"],
              [
                  ["ONNX CPU (PC Fallback)", "190.08 ms", "23.94 ms", "80.23 ms", "294.25 ms (3.40 FPS)"],
                  ["**NPU VENTUNO Q (W8A16)**", "**2.95 ms**", "*(CPU)*", "**0.091 ms**", "**~3.04 ms NPU (>10 FPS)**"],
              ],
              col_widths=[3.6, 1.9, 2.2, 2.0, 2.53], font_pt=14.0)

    # Slide 8: Mục 5B - Chất lượng toàn pipeline
    s8 = new_slide(
        prs,
        "Finetune tăng Recall lên 0.864; ConflictNet tăng F1 ~2.8x luật cứng",
        "5 (tiếp) · Độ chính xác toàn pipeline", 8,
        "[4:25–5:00] Detector finetune trên 4 video test (24.501 nhãn) đạt Recall 0.864 (car 0.965, moped 0.828), sai số tâm 2.3 px. "
        "GreedyTracker giữ 1 ID cho 144/198 đối tượng (72.7%). ConflictNet vượt TTC+DGT ở cả Precision (~5x) và F1 (~2.8x). "
        "Lưu ý: số NPU lấy từ AI Hub device cloud, cần đo end-to-end trên board thật."
    )
    add_table(s8, 0.55, 1.35, 12.23, 3.05,
              ["Thành phần", "Baseline", "Đề xuất", "Kết quả nổi bật"],
              [
                  ["Detector YOLO26n\n(24.501 nhãn test)", "COCO Pretrained\nRecall 0.011", "**YOLO26n Finetuned**\n**Recall 0.864 / Prec 0.823**", "Tâm bbox 4K:\n8.7 px → 2.3 px"],
                  ["Tracker\n(1.200 frame)", "Mặc định 2.5m/30/5\n144/198 (72.7%)", "Grid best 3.5m/30/5\n145/198 (73.2%)", "ID switch chủ yếu\ndo xe máy nhỏ 4K"],
                  ["Conflict Detection\n(3 video · 3 nút giao)", "TTC+DGT\nP=0.052 · F1=0.085", "**ConflictNet (th=0.5)**\n**P=0.255 · F1=0.239**", "Precision ~5x\nF1 ~2.8x · NPU 0.091 ms"],
              ],
              col_widths=[2.9, 2.9, 3.3, 3.13], font_pt=14.5)

    add_card(s8, 0.55, 4.75, 6.0, 2.05,
             "Chi tiết Detector (Test 4 video)", [
                 "car (13.705 nhãn): Recall 0.965 | Prec 0.911",
                 "moped (8.871 nhãn): Recall 0.828 | Prec 0.754"
             ], fill=C_CARD, border=C_BORDER, head_color=C_NAVY, font_pt=15.5, head_pt=17.5)
    add_card(s8, 6.78, 4.75, 6.0, 2.05,
             "Triển khai thực tế & Kiểm chứng", [
                 "Đã chạy cả 2 model trên VENTUNO Q thật (QDC · QAIRT 2.49)",
                 "Latency trên do AI Hub; đang đo batch 14 video qua streaming"
             ], fill=C_BLUE_BG, border=C_TEAL, head_color=C_TEAL, font_pt=14.5, head_pt=17.5)

    # Slide 9: Mục 6 - Demo (nhúng trực tiếp MP4 + ảnh poster ở PDF)
    s9 = new_slide(
        prs,
        "Demo hệ thống trên 3 nút giao",
        "6 · Demo trực tiếp trên giao diện Web", 9,
        "[5:00–6:25] Trình chiếu video demo hệ thống chạy trên 3 hình thái nút giao: "
        "hiển thị bbox 8 màu theo lớp, vận tốc km/h, đường tracking, khung đỏ vùng xung đột 1.75x và ảnh crop trong bảng cảnh báo."
    )
    demo_mp4 = fig_paths.get("demo_mp4")
    poster = fig_paths["demo_poster"]
    vid_w, vid_h = Inches(8.88), Inches(5.55)
    vid_x, vid_y = Inches((13.333 - 8.88) / 2), Inches(1.30)
    if demo_mp4 and demo_mp4.exists():
        s9.shapes.add_movie(
            str(demo_mp4), vid_x, vid_y, vid_w, vid_h,
            poster_frame_image=str(poster), mime_type="video/mp4",
        )
    else:
        s9.shapes.add_picture(str(poster), vid_x, vid_y, width=vid_w)
    dcap = s9.shapes.add_textbox(Inches(0.55), Inches(6.75), Inches(12.23), Inches(0.35))
    dcp = dcap.text_frame.paragraphs[0]; dcp.alignment = PP_ALIGN.CENTER
    dcr = dcp.add_run(); dcr.text = "Demo 3 nút giao: bbox 8 màu · vận tốc km/h · đường tracking · cảnh báo ConflictNet crop 1.75x"
    dcr.font.name = "Segoe UI"; dcr.font.size = Pt(12.5); dcr.font.italic = True; dcr.font.color.rgb = C_MUTED

    # Slide 10: Mục 7A - Khó khăn & Cách xử lý
    s10 = new_slide(
        prs,
        "5 nút thắt kỹ thuật & Cách xử lý",
        "7 · Khó khăn gặp phải & Cách xử lý", 10,
        "[6:25–6:45] Tóm tắt 5 vấn đề và giải pháp dứt điểm: finetune góc cao, tách output + W8A16, "
        "chuẩn hóa nhãn xoay & lọc nhiễu FIDRT, thay TTC bằng ConflictNet 4D, và giữ model bằng C-QNN worker."
    )
    add_table(s10, 0.55, 1.30, 12.23, 5.45,
              ["Khó khăn", "Nguyên nhân", "Cách xử lý"],
              [
                  ["1. Detector gốc mù xe", "Góc cao khác COCO (Recall 0.011)", "Finetune FLUID 50 epoch → Recall **0.864**"],
                  ["2. W8A8 rớt hết recall", "Chung scale; bước nhảy ~2.5 px", "Tách 2 output + **W8A16** (Recall 0.804, 3.2 MB)"],
                  ["3. Nhãn xoay & nhiễu GT", "Bbox (w,h,r); 61/147 nhãn cụt FIDRT", "Đổi bbox ngang; lọc test sạch; nút Show GT"],
                  ["4. Luật TTC báo giả nhiều", "Hàng chờ đèn đỏ & xe song song", "**ConflictNet** 4D tĩnh → Precision ~5x"],
                  ["5. Nạp model chậm mỗi frame", "Khởi chạy tiến trình riêng mỗi frame", "C-Worker mở model 1 lần trên NPU"],
              ],
              col_widths=[3.1, 4.1, 5.03], font_pt=14.5)

    # Slide 11: Mục 7B - Hướng làm tiếp
    s11 = new_slide(
        prs,
        "Hướng phát triển & Đóng góp chính",
        "7 (tiếp) · Hướng làm tiếp & Q&A", 11,
        "[6:45–7:00] Bốn hướng tiếp theo: hoàn tất benchmark toàn tuyến 14 video trên QDC & kiểm tra F1 bản lượng tử, "
        "cải thiện lớp hiếm & tốc độ head, nâng cấp Kalman/ByteTrack và mở rộng dữ liệu ngoài FLUID. Cảm ơn thầy cô và các bạn."
    )
    add_card(s11, 0.55, 1.35, 6.0, 4.30,
             "4 hướng làm tiếp", [
                 "Hoàn tất benchmark toàn tuyến 14 video trên QDC & F1 bản lượng tử",
                 "Thử input 960 px cho lớp hiếm; giữ head float nếu W8A8",
                 "Nâng tracker lên Kalman / ByteTrack giảm ID switch",
                 "Mở rộng ConflictNet với dữ liệu UIT-ADrone, inD, CitySim"
             ], fill=C_CARD, border=C_BORDER, head_color=C_NAVY, font_pt=15.5, head_pt=19.0)
    add_card(s11, 6.8, 1.35, 5.98, 4.30,
             "Kết quả cốt lõi", [
                 "Đã chạy NPU (QAIRT 2.49) trên VENTUNO Q qua QDC",
                 "YOLO26n W8A16: Recall 0.804 · 3.2 MB · 2.95 ms NPU",
                 "ConflictNet W8A16: F1 ~2.8x TTC+DGT · 0.091 ms NPU",
                 "Streaming PC↔Board + Traffic Engineering UI"
             ], fill=C_GREEN_BG, border=RGBColor(0x86, 0xEF, 0xAC), head_color=C_GREEN, font_pt=15.5, head_pt=19.0)

    qbox = s11.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.95), Inches(12.23), Inches(0.92))
    qbox.adjustments[0] = 0.08
    qbox.fill.solid(); qbox.fill.fore_color.rgb = C_NAVY; qbox.line.fill.background()
    qp = qbox.text_frame.paragraphs[0]; qp.alignment = PP_ALIGN.CENTER
    qr = qp.add_run(); qr.text = "Cảm ơn thầy cô và các bạn!  —  Q&A  |  github.com/tothanhdat2006/TrafficIntersect-EdgeAI"
    qr.font.name = "Segoe UI"; qr.font.size = Pt(17.5); qr.font.bold = True; qr.font.color.rgb = C_WHITE

    out_pptx = SLIDES_DIR / "TrafficIntersect_EdgeAI.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# 3. Generate Concise Beamer XeLaTeX source (slides/slides.tex) & Talk Script
# ---------------------------------------------------------------------------

BEAMER_TEX = r"""\documentclass[aspectratio=169,11pt]{beamer}
\usetheme{default}
\usecolortheme{default}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}[frame number]

\usepackage{fontspec}
\setsansfont{Segoe UI}
\setmonofont{Consolas}
\usepackage{booktabs}
\usepackage{array}
\usepackage{graphicx}
\usepackage{xcolor}
\renewcommand{\arraystretch}{1.3}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}

\definecolor{Navy}{HTML}{1D4ED8}
\definecolor{Teal}{HTML}{0284C7}
\definecolor{Sky}{HTML}{BAE6FD}
\definecolor{BgLight}{HTML}{F8FAFC}
\definecolor{Coral}{HTML}{DC2626}
\definecolor{GreenOK}{HTML}{16A34A}

\setbeamercolor{background canvas}{bg=BgLight}
\setbeamercolor{frametitle}{bg=Navy,fg=white}
\setbeamercolor{itemize item}{fg=Teal}
\setbeamerfont{frametitle}{series=\bfseries,size=\large}
\addtobeamertemplate{frametitle}{\vspace*{0.22em}}{\vspace*{0.18em}}

\graphicspath{{figures/}}

\begin{document}

{
\setbeamercolor{background canvas}{bg=Navy}
\begin{frame}[plain]
  \vspace{1.05cm}
  {\color{Sky}\rule{2.8cm}{2.5pt}}\\[0.45cm]
  {\Huge\bfseries\color{white} TrafficIntersect-EdgeAI}\\[0.38cm]
  {\Large\color{Sky!40!white} Phát hiện sớm xung đột giao thông thời gian thực trên Arduino VENTUNO Q}\\[0.75cm]
  {\normalsize\bfseries\color{Sky} Bộ dữ liệu FLUID · YOLO26n + ConflictNet (W8A16)}\\[0.35cm]
  {\normalsize\bfseries\color{white} Thành viên: Tô Thành Đạt · Lê Gia Phúc}
\end{frame}
}

\begin{frame}{1A · Bài toán: Giám sát nút giao góc cao \& cảnh báo sớm va chạm}
  \begin{columns}[T]
    \begin{column}{0.56\textwidth}
      \includegraphics[width=\textwidth]{fig0_problem_static.png}\\[0.15em]
      \centering\scriptsize\textit{\color{gray}Video thực tế FLUID (0:33--0:38): quỹ đạo, hướng di chuyển \& vận tốc phương tiện}
    \end{column}
    \begin{column}{0.41\textwidth}
      \footnotesize
      \textbf{\color{Teal}Đầu vào}
      \begin{itemize}\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}
        \item Camera nút giao góc cao (4K @ 10 FPS)
        \item 8 lớp: ô tô, xe máy, buýt, tải, người đi bộ...
      \end{itemize}
      \vspace{0.15em}
      \textbf{\color{Navy}Nhiệm vụ cốt lõi}
      \begin{itemize}\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}
        \item Nhận diện xe \& theo dõi quỹ đạo
        \item Cảnh báo sớm va chạm ($TTC \le 2\text{ s}$)
      \end{itemize}
      \vspace{0.15em}
      \textbf{\color{GreenOK}Đầu ra mong muốn}
      \begin{itemize}\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}
        \item Khoanh vùng xe xung đột realtime
        \item Chạy trực tiếp trên Arduino VENTUNO Q
      \end{itemize}
    \end{column}
  \end{columns}
\end{frame}

\begin{frame}{1B · Thách thức góc cao 4K \& Lý do xử lý tại biên thay vì Đám mây}
  \begin{columns}[T]
    \begin{column}{0.47\textwidth}
      \textbf{\color{Navy}\large Khó khăn từ góc nhìn nút giao}
      \vspace{0.4em}
      \begin{itemize}
        \item Xe song song (3.5--4 m) \& hàng chờ đèn đỏ dễ báo nhầm
        \item Xe tải/buýt dài (8--14 m): tâm xa nhưng đầu/đuôi sát
        \item Camera giữa các video lệch \texttt{70--273 px}
        \item Xe máy chỉ $\sim$\texttt{8x4 px} ở đầu vào \texttt{384x640}
      \end{itemize}
    \end{column}
    \begin{column}{0.51\textwidth}
      \colorbox{Coral!8}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{
        \textbf{\color{Coral}Nếu gửi lên Đám mây (Cloud)}\\[0.2em]
        \footnotesize
        $\bullet$ Stream 4K liên tục tốn băng thông \& chi phí server\\
        $\bullet$ Độ trễ mạng dễ lỡ cửa sổ cảnh báo $TTC \le 2.0\text{ s}$\\
        $\bullet$ Mất tác dụng khi rớt mạng, lộ ảnh đường phố
      }}\\[0.55em]
      \colorbox{GreenOK!10}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{
        \textbf{\color{GreenOK!70!black}Chạy tại biên (VENTUNO Q NPU)}\\[0.2em]
        \footnotesize
        $\bullet$ Suy luận 2 model NPU chỉ $\sim$\textbf{3.04 ms/frame} --- chạy offline\\
        $\bullet$ Chỉ gửi cảnh báo \& ảnh crop \texttt{1.75x} khi có xung đột\\
        $\bullet$ Nhanh hơn CPU $\approx$64x (Detect) \& $\approx$881x (ConflictNet)
      }}
    \end{column}
  \end{columns}
\end{frame}

\begin{frame}{2 · Mức 3: Tự huấn luyện 2 model NPU + Homography \& Streaming PC$\leftrightarrow$Board}
  \centering
  \colorbox{Navy!6}{\parbox{0.96\textwidth}{\centering\bfseries\color{Navy} Mức 3: Finetune YOLO26n \quad+\quad ConflictNet \quad+\quad C-QNN Worker \& PC$\leftrightarrow$Board Streaming}}\\[0.5em]
  \includegraphics[width=0.98\textwidth]{fig1_pipeline.png}
\end{frame}

\begin{frame}{3 · 3 rào cản kỹ thuật khi đưa 2 model lên NPU \& Cách khắc phục}
  \centering
  \includegraphics[width=0.96\textwidth]{fig2_split_outputs.png}
\end{frame}

\begin{frame}{4 · Lượng tử W8A16: Giữ nguyên Recall, giảm File Size >3x, trễ +0.09 ms}
  \centering
  \includegraphics[width=0.98\textwidth]{fig3_quantization.png}\\[0.45em]
  \small
  \colorbox{GreenOK!10}{\parbox{0.96\textwidth}{\centering\bfseries\color{GreenOK!70!black} Kết luận: Chọn W8A16 --- Recall 0.804 (Prec 0.712, -0.010) \quad|\quad Size 3.2 MB (-68\%) \quad|\quad Latency 2.95 ms (+0.09 ms)}}
\end{frame}

\begin{frame}{5 · NPU tăng tốc Detect $\approx$64x và ConflictNet $\approx$881x, vượt ngưỡng 10 FPS}
  \centering
  \includegraphics[width=0.90\textwidth]{fig4_latency_and_quality.png}\\[0.35em]
  \scriptsize
  \setlength{\tabcolsep}{5pt}
  \begin{tabular}{L{3.7cm}cccc}
    \toprule
    \textbf{Môi trường} & \textbf{Detect} & \textbf{NMS + Track (CPU)} & \textbf{ConflictNet} & \textbf{Tổng / Tốc độ} \\
    \midrule
    ONNX CPU (PC Fallback) & 190.08 ms & 23.94 ms & 80.23 ms & 294.25 ms (\textbf{3.40 FPS}) \\
    \textbf{NPU VENTUNO Q (W8A16)} & \textbf{2.95 ms} & \textit{(CPU)} & \textbf{0.091 ms} & \textbf{$\sim$3.04 ms NPU (>10 FPS)} \\
    \bottomrule
  \end{tabular}
\end{frame}

\begin{frame}{5 (tiếp) · Độ chính xác toàn pipeline: Finetune \& ConflictNet}
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \begin{center}
  \begin{tabular}{L{2.85cm}L{2.85cm}L{3.35cm}L{3.05cm}}
    \toprule
    \textbf{Thành phần} & \textbf{Baseline} & \textbf{Đề xuất} & \textbf{Kết quả nổi bật} \\
    \midrule
    Detector YOLO26n (24.501 nhãn test) & COCO Pretrained Recall 0.011 & \textbf{YOLO26n Finetuned Recall 0.864 / Prec 0.823} & Tâm bbox 4K: 8.7 px $\rightarrow$ 2.3 px \\
    Tracker (1.200 frame) & Mặc định 2.5m/30/5 144/198 (72.7\%) & Grid best 3.5m/30/5 145/198 (73.2\%) & ID switch chủ yếu do xe máy nhỏ 4K \\
    Conflict Detection (3 video · 3 nút giao) & TTC+DGT P=0.052 · F1=0.085 & \textbf{ConflictNet (th=0.5) P=0.255 · F1=0.239} & Precision $\approx$5x · F1 $\approx$2.8x · NPU 0.091 ms \\
    \bottomrule
  \end{tabular}
  \end{center}
  \vspace{0.3em}
  \begin{columns}[T]
    \begin{column}{0.48\textwidth}
      \colorbox{Navy!5}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{
        \textbf{\color{Navy}Chi tiết Detector (Test 4 video)}\\[0.15em]
        \footnotesize
        $\bullet$ \texttt{car} (13.705 nhãn): Recall \textbf{0.965} | Prec 0.911\\
        $\bullet$ \texttt{moped} (8.871 nhãn): Recall \textbf{0.828} | Prec 0.754
      }}
    \end{column}
    \begin{column}{0.48\textwidth}
      \colorbox{Teal!8}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{
        \textbf{\color{Teal}Triển khai thực tế \& Kiểm chứng}\\[0.15em]
        \footnotesize
        $\bullet$ Đã chạy cả 2 model trên VENTUNO Q thật (QDC · QAIRT 2.49)\\
        $\bullet$ Latency trên do AI Hub; đang đo batch 14 video qua streaming
      }}
    \end{column}
  \end{columns}
\end{frame}

\begin{frame}{6 · Demo hệ thống trên 3 nút giao}
  \centering
  \includegraphics[height=0.76\textheight]{fig_demo_poster.png}\\[0.3em]
  \scriptsize\textit{\color{gray}Demo 3 nút giao: bbox 8 màu · vận tốc km/h · đường tracking · cảnh báo ConflictNet crop 1.75x (video phát trong PowerPoint)}
\end{frame}

\begin{frame}{7 · Khó khăn gặp phải \& Cách xử lý}
  \small
  \begin{center}
  \begin{tabular}{L{3.2cm}L{3.9cm}L{5.1cm}}
    \toprule
    \textbf{Khó khăn} & \textbf{Nguyên nhân} & \textbf{Cách xử lý} \\
    \midrule
    1. Detector gốc mù xe & Góc cao khác COCO (Recall 0.011) & Finetune FLUID 50 epoch $\rightarrow$ Recall \textbf{0.864} \\
    2. W8A8 rớt hết recall & Chung scale; bước nhảy $\sim$2.5 px & Tách 2 output + \textbf{W8A16} (Recall 0.804, 3.2 MB) \\
    3. Nhãn xoay \& nhiễu GT & Bbox (w,h,r); 61/147 nhãn cụt FIDRT & Đổi bbox ngang; lọc test sạch; nút Show GT \\
    4. Luật TTC báo giả nhiều & Hàng chờ đèn đỏ \& xe song song & \textbf{ConflictNet} 4D tĩnh $\rightarrow$ Precision $\approx$5x \\
    5. Nạp model chậm mỗi frame & Khởi chạy tiến trình riêng mỗi frame & C-Worker mở model 1 lần trên NPU \\
    \bottomrule
  \end{tabular}
  \end{center}
\end{frame}

\begin{frame}{7 (tiếp) · Hướng làm tiếp \& Đóng góp chính}
  \begin{columns}[T]
    \begin{column}{0.48\textwidth}
      \textbf{\color{Navy}\large 4 hướng làm tiếp}
      \vspace{0.35em}
      \small
      \begin{itemize}
        \item Hoàn tất benchmark toàn tuyến 14 video trên QDC \& F1 bản lượng tử
        \item Thử input \texttt{960 px} cho lớp hiếm; giữ head float nếu W8A8
        \item Nâng tracker lên Kalman / ByteTrack giảm ID switch
        \item Mở rộng ConflictNet với dữ liệu \texttt{UIT-ADrone}, \texttt{inD}, \texttt{CitySim}
      \end{itemize}
    \end{column}
    \begin{column}{0.49\textwidth}
      \colorbox{GreenOK!10}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{
        \textbf{\color{GreenOK!70!black}\large Kết quả cốt lõi}\\[0.35em]
        \small
        $\bullet$ Đã chạy NPU (QAIRT 2.49) trên VENTUNO Q qua QDC\\
        $\bullet$ YOLO26n W8A16: Recall 0.804 · 3.2 MB · 2.95 ms NPU\\
        $\bullet$ ConflictNet W8A16: F1 $\approx$2.8x TTC+DGT · 0.091 ms NPU\\
        $\bullet$ Streaming PC$\leftrightarrow$Board + Traffic Engineering UI
      }}
    \end{column}
  \end{columns}
  \vspace{0.8em}
  \centering
  \colorbox{Navy}{\parbox{0.96\textwidth}{\centering\bfseries\color{white} Cảm ơn thầy cô và các bạn! \quad---\quad Q\&A \quad|\quad github.com/tothanhdat2006/TrafficIntersect-EdgeAI}}
\end{frame}

\end{document}
"""

TALK_SCRIPT = """# Kịch bản thuyết trình 7 phút — TrafficIntersect-EdgeAI (11 Slides)

Tổng thời lượng: **~7 phút** (5:30 trình bày slide + 1:30 chạy/chiếu Video Demo ở Slide 9).

---

### Slide 1 · Mở đầu (0:00 – 0:20)
- Chào thầy cô và các bạn. Nhóm trình bày **TrafficIntersect-EdgeAI**: hệ thống phát hiện sớm xung đột giao thông thời gian thực chạy trên NPU của **Arduino VENTUNO Q**.

### Slide 2 · Bài toán & Dữ liệu thực tế (0:20 – 0:55)
- *(GIF đoạn 0:33–0:38 tự chạy bên trái)*: Đây là góc quay thực tế của bài toán từ camera trên cao 4K (10 FPS) với đủ loại phương tiện: ô tô, xe buýt, xe máy, người đi bộ.
- Hệ thống nhận diện từng xe, theo dõi hướng và vận tốc để cảnh báo sớm nguy cơ va chạm (`TTC <= 2 s`) ngay trên thiết bị biên Arduino VENTUNO Q.

### Slide 3 · Khó khăn của bài toán & Vì sao chạy Edge (0:55 – 1:30)
- Từ góc quay trên cao đó nảy sinh 4 cái khó: xe chạy song song làn kề hay hàng chờ đèn đỏ đứng sát dễ báo nhầm, xe tải dài tới 14m, lệch camera `70–273 px` giữa các video, và xe máy chỉ rộng `~8×4 px`.
- Và không thể gửi video lên Cloud vì đẩy luồng 4K tốn băng thông, độ trễ mạng dễ lỡ cửa sổ `TTC 2 giây`, còn chạy Edge trên NPU chỉ mất `3.04 ms/frame` và chạy độc lập kể cả khi rớt mạng.

### Slide 4 · Mức độ đã chọn & Sơ đồ hệ thống (1:30 – 2:15)
- Nhóm chọn **Mức 3 (bài toán riêng, model riêng)**: tự finetune **YOLO26n** trên FLUID, tự thiết kế & huấn luyện **ConflictNet**, và tự viết C-Worker + luồng streaming PC↔Board.

### Slide 5 · Chuẩn bị & Biên dịch model lên NPU (2:15 – 3:00)
- Để 2 model chạy được trên NPU (đã kiểm tra trên VENTUNO Q QDC với Ubuntu 24.04 ARM64, QAIRT 2.49), nhóm xử lý 3 rào cản: (1) Tách riêng 2 đầu ra của YOLO26n để nén 8-bit không làm tròn độ tin cậy về `0`; (2) Đóng gói ConflictNet vào khung cố định 32 cặp × 5 frame bằng Conv2d 2D; (3) Viết C-Worker giữ sẵn 2 model trong RAM NPU, kết hợp PC gửi frame `384×640` nhận kết quả nhẹ.

### Slide 6 · Lượng tử hóa: Recall · File Size · Latency (3:00 – 3:45)
- Nhìn trên 3 biểu đồ độc lập: `W8A8` nhanh (`1.69 ms`) nhưng làm xe máy `8×4 px` mất dấu, Recall rớt từ `0.804` xuống `0.186`. Chọn **`W8A16`** giữ nguyên Recall **`0.804`**, giảm file từ `10 MB` còn **`3.2 MB`** (>3x), và Latency chỉ chậm hơn Float `0.09 ms` (`2.95 ms`).

### Slide 7 & 8 · Số đo thiết bị & Chất lượng toàn pipeline (3:45 – 5:00)
- Trên ONNX CPU: `294.25 ms` (`3.40 FPS`), không kịp camera 10 FPS; trên NPU: Detect `2.95 ms` (~64x nhanh hơn) + ConflictNet `0.091 ms` (~881x nhanh hơn).
- Finetune tăng Recall YOLO từ `0.011` → `0.864`; ConflictNet tăng Precision ~5x (`0.255`) và F1 ~2.8x (`0.239`) so với luật `TTC + DGT`. Hiện cả 2 model đã chạy trên VENTUNO Q thật qua QDC và đang gom benchmark 14 video bằng streaming.

### Slide 9 · Demo (5:00 – 6:25)
- *(Phát video demo nhúng sẵn trên Slide 9)*: Minh họa giao diện giám sát trên 3 nút giao (`FI`, `FIDRT`, `TI`) với bbox 8 màu, vận tốc `km/h`, đường tracking, vùng xung đột `1.75x` và ảnh cắt cảnh báo `ConflictNet`.

### Slide 10 & 11 · Khó khăn, cách xử lý & Hướng làm tiếp (6:25 – 7:00)
- Tóm tắt 5 khó khăn đã giải quyết và 4 hướng tiếp theo (hoàn tất benchmark 14 video QDC & F1 bản lượng tử, cải thiện lớp hiếm, ByteTrack, dữ liệu `UIT-ADrone` / đa nút giao). Cảm ơn thầy cô và các bạn.
"""


def main() -> None:
    figs = {
        "fig0_mp4": FIG_DIR / "fig0_problem_demo.mp4",
        "fig0_static": FIG_DIR / "fig0_problem_static.png",
        "demo_mp4": Path(r"C:\Users\PC\Downloads\Video\demo_web_3intersections_merged.mp4"),
        "demo_poster": FIG_DIR / "fig_demo_poster.png",
        "fig1": make_fig1_pipeline(),
        "fig2": make_fig2_npu_compile(),
        "fig3": make_fig3_quantization(),
        "fig4": make_fig4_cpu_vs_npu_and_quality(),
    }
    pptx_path = build_pptx(figs)
    tex_path = SLIDES_DIR / "slides.tex"
    tex_path.write_text(BEAMER_TEX, encoding="utf-8")
    script_path = SLIDES_DIR / "talk_script.md"
    if not script_path.exists():
        script_path.write_text(TALK_SCRIPT, encoding="utf-8")
    print("[OK] Figures:", [str(p) for p in figs.values()])
    print("[OK] PPTX:", pptx_path)
    print("[OK] Beamer TeX:", tex_path)
    print("[OK] Talk script:", script_path)


if __name__ == "__main__":
    main()
