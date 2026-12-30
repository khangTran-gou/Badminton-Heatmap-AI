"""Generate a clean 300 DPI Vietnamese System Architecture Diagram for the final report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def generate_architecture_diagram(out_path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(12.5, 3.85), layout="constrained")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.85)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        6.25, 3.58,
        "KIẾN TRÚC HỆ THỐNG TẠO HEATMAP HOẠT ĐỘNG TOÀN THÂN VĐV CẦU LÔNG",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#14213d",
    )
    ax.text(
        6.25, 3.24,
        "Mạng PyTorch nhẹ MobileV3Small-UNet (0.98M tham số) + OpenCV Homography — 100% FULL CPU ≥ 24 FPS • KHÔNG YOLO / KHÔNG MediaPipe",
        ha="center", va="center", fontsize=8.6, color="#4a5568", style="italic",
    )

    stages = [
        (
            0.25, 1.15, 2.05, 1.72, "#e8f4fd", "#1d6fa5",
            "1. Chuẩn bị Data (SAM)",
            "• Roboflow (1.229 ảnh)\n• AM Singles (147 ảnh)\n• Self Match (13 ảnh)\n→ Nâng cấp BBox thành\n   Mask toàn thân (2.748)",
        ),
        (
            2.68, 1.15, 2.05, 1.72, "#eaf7ee", "#1e7e4f",
            "2. Train MobileV3-UNet",
            "• PyTorch thuần (0.98M)\n• Input 16:9 (320×192)\n• BCE + Soft Dice Loss\n• Trọng số gọn (~4 MB)\n• Train & Chạy Full CPU",
        ),
        (
            5.11, 1.15, 2.05, 1.72, "#fff7e6", "#c27803",
            "3. Hiệu chuẩn & Lọc cảnh",
            "• Ảnh nền sân tĩnh (Median)\n• Tách 4 góc sân BWF\n  (6.10 m × 13.40 m)\n• Tính ma trận H (3×3)\n• Lọc bỏ góc quay cận/replay",
        ),
        (
            7.54, 1.15, 2.15, 1.72, "#f5eefc", "#6b3fa0",
            "4. Suy luận FULL CPU",
            "• Chạy TorchScript CPU\n• Đạt ≥ 24 FPS toàn tuyến\n• OpenCV lọc VĐV sân gần\n• Chiếu bóng đứng toàn thân\n  xuống mặt phẳng sàn z=0",
        ),
        (
            10.07, 1.15, 2.18, 1.72, "#fdeeee", "#b83227",
            "5. Heatmap nửa sân",
            "• Nửa sân gần 6.10×6.70m\n• Thống kê 10 phút @ 24FPS\n• Làm mịn Gaussian (σ=0.18m)\n• Video demo 24 FPS (<2p)\n• Báo cáo PDF ≤ 10 trang",
        ),
    ]

    for x, y, w, h, fc, ec, title, body in stages:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=2,
        )
        ax.add_patch(box)
        # Header band
        hdr = FancyBboxPatch(
            (x, y + h - 0.42), w, 0.42,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.21, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=4)
        ax.text(x + 0.08, y + h - 0.58, body, ha="left", va="top", fontsize=7.5, color="#1a202c", linespacing=1.35, zorder=4)

    # Arrows between stages
    for i in range(len(stages) - 1):
        x1 = stages[i][0] + stages[i][2] + 0.08
        x2 = stages[i + 1][0] - 0.08
        ym = stages[i][1] + stages[i][3] / 2.0
        arr = FancyArrowPatch((x1, ym), (x2, ym), arrowstyle="-|>", mutation_scale=16, linewidth=2.0, color="#334155", zorder=5)
        ax.add_patch(arr)

    # Bottom technical note bar
    note_box = FancyBboxPatch(
        (0.25, 0.22), 12.0, 0.72,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2, zorder=2,
    )
    ax.add_patch(note_box)
    ax.text(
        6.25, 0.58,
        "Điểm nhấn kỹ thuật: Chiếu bóng đứng toàn thân xuống mặt phẳng sàn z=0 giữ trọn bề rộng cơ thể, sải tay và bước xoạc khi qua Homography H,\n"
        "đồng thời triệt tiêu gần như tuyệt đối sai số kéo giãn phối cảnh (parallax error) ở vùng đầu/vai tràn qua đường lưới.",
        ha="center", va="center", fontsize=8.3, color="#1e293b", linespacing=1.35, zorder=3,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved architecture diagram -> {out_path}")


if __name__ == "__main__":
    generate_architecture_diagram(config.RESULTS_DIR / "figures" / "pipeline_architecture.png")
