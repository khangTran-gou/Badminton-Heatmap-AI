"""Badminton Court Analytics Studio — Luxury Full-CPU (>= 24 FPS) Desktop Application.

Features:
    - Modern dark-slate & BWF emerald sports-analytics desktop GUI (CustomTkinter).
    - Supports BOTH local video files (.mp4/.mkv/.avi/.mov) AND direct web/YouTube links (via yt-dlp).
    - Works on ANY unseen badminton broadcast video via Auto 4-Corner BWF Homography Calibration
      + Interactive 4-Click Manual Corner Refinement modal.
    - Runs 100% FULL CPU (>= 24 FPS) with Pure-PyTorch MobileV3Small-UNet + OpenCV
      (ZERO YOLO / ZERO MediaPipe at runtime).
    - Embedded live Near Half-Court (6.10 m x 6.70 m) whole-body tracking & cumulative heatmap
      (blue -> cyan -> green -> yellow -> orange -> red) + live KPI telemetry cards.
    - Automatically exports 300 DPI Final Near Half-Court Heatmap PNG & displays Final Report modal
      when playback finishes or when Stop & Export is clicked.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from importlib import import_module
from pathlib import Path

# Auto-fix Python 3.13+ Windows .venv Tcl/Tk path discovery before importing tkinter/customtkinter
_tcl_root = Path(sys.base_prefix) / "tcl"
if _tcl_root.is_dir():
    for _d in sorted(_tcl_root.glob("tcl8.*")):
        if (_d / "init.tcl").is_file():
            os.environ.setdefault("TCL_LIBRARY", str(_d))
            break
    for _d in sorted(_tcl_root.glob("tk8.*")):
        if (_d / "tk.tcl").is_file():
            os.environ.setdefault("TK_LIBRARY", str(_d))
            break

from tkinter import Canvas, filedialog, messagebox

import customtkinter as ctk
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageTk

# Add src/ to import path
APP_ROOT = Path(__file__).resolve().parent
SRC_DIR = APP_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import config
calib_mod = import_module("03_calibrate_court")
track_mod = import_module("04_track_and_project")
hm_mod = import_module("05_generate_heatmaps")
demo_mod = import_module("06_make_demo_video")


# ==================== LUXURY THEME PALETTE ====================
C_BG = "#0b1120"          # Deep obsidian navy canvas
C_CARD = "#111827"        # Elevated card surface
C_CARD_BORDER = "#1e293b" # Crisp subtle border
C_SUBCARD = "#162033"     # KPI / inner tile surface
C_SUB_BORDER = "#243249"
C_EMERALD = "#10b981"     # BWF emerald green primary CTA
C_EMERALD_HV = "#059669"
C_CYAN = "#38bdf8"        # Accent sky cyan
C_AMBER = "#f59e0b"       # Pause / warning accent
C_AMBER_HV = "#d97706"
C_CRIMSON = "#ef4444"     # Stop / export accent
C_CRIMSON_HV = "#dc2626"
C_SLATE_BTN = "#1e293b"
C_SLATE_HV = "#334155"
C_TEXT = "#f8fafc"
C_TEXT_SEC = "#94a3b8"
C_TEXT_MUTED = "#64748b"

FONT_FAM = "Segoe UI"


def safe_video_slug(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return clean[:48] or f"video_{hashlib.md5(text.encode()).hexdigest()[:8]}"


def build_welcome_banner(width: int, height: int) -> Image.Image:
    """Create a sleek dark-emerald court graphic with a clean dark badge backdrop for crisp text legibility."""
    img = Image.new("RGB", (width, height), (11, 18, 32))
    draw = ImageDraw.Draw(img)

    # Subtle stylized badminton court perspective lines in background
    cx = width // 2
    top_y, bot_y = int(height * 0.14), int(height * 0.90)
    tw, bw = int(width * 0.23), int(width * 0.43)
    poly = [(cx - tw, top_y), (cx + tw, top_y), (cx + bw, bot_y), (cx - bw, bot_y)]
    draw.polygon(poly, fill=(16, 44, 35), outline=(30, 102, 76))
    # Net line & center line (muted so they never compete with foreground text)
    mid_y = int(top_y + (bot_y - top_y) * 0.36)
    mw = int(tw + (bw - tw) * 0.36)
    draw.line([(cx - mw, mid_y), (cx + mw, mid_y)], fill=(180, 138, 16), width=2)
    draw.line([(cx, mid_y), (cx, bot_y)], fill=(38, 112, 84), width=2)
    # Concentric glow rings in lower court
    gy = int(mid_y + (bot_y - mid_y) * 0.56)
    for r, col in [(88, (20, 66, 58)), (58, (24, 94, 78)), (32, (32, 132, 98))]:
        draw.ellipse((cx - r, gy - r // 2, cx + r, gy + r // 2), outline=col, width=2)

    # Crisp dark pill backdrop centered where the welcome text renders (100% zero overlap with net line!)
    box_w, box_h = int(width * 0.86), 54
    bx1, by1 = cx - box_w // 2, height // 2 - box_h // 2
    bx2, by2 = cx + box_w // 2, height // 2 + box_h // 2
    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=14, fill=(10, 16, 28), outline=(16, 185, 129), width=2)
    return img


# ==================== INTERACTIVE 4-CORNER CALIBRATION MODAL ====================
class CourtCalibratorModal(ctk.CTkToplevel):
    """Interactive 4-click BWF court corner calibrator for ANY unseen badminton video."""

    CORNER_NAMES = [
        ("1. Trên - Trái (TL)", "Góc ngoài sân đôi phía XA, bên TRÁI"),
        ("2. Trên - Phải (TR)", "Góc ngoài sân đôi phía XA, bên PHẢI"),
        ("3. Dưới - Phải (BR)", "Góc ngoài sân đôi phía GẦN, bên PHẢI"),
        ("4. Dưới - Trái (BL)", "Góc ngoài sân đôi phía GẦN, bên TRÁI"),
    ]

    def __init__(self, parent: ctk.CTk, video_path: Path, frame_bgr: np.ndarray, existing_corners: list | None, on_save):
        super().__init__(parent)
        self.title("Hiệu chuẩn 4 góc sân chuẩn BWF (6.10 m × 13.40 m)")
        self.geometry("1040x700")
        self.configure(fg_color=C_BG)
        self.transient(parent)
        self.grab_set()

        self.video_path = video_path
        self.frame_bgr = frame_bgr
        self.orig_h, self.orig_w = frame_bgr.shape[:2]
        self.on_save = on_save
        self.points: list[tuple[float, float]] = [tuple(p) for p in existing_corners] if existing_corners else []

        # Canvas display sizing
        self.disp_w, self.disp_h = 960, 540
        scale = min(self.disp_w / self.orig_w, self.disp_h / self.orig_h)
        self.disp_w = int(self.orig_w * scale)
        self.disp_h = int(self.orig_h * scale)
        self.scale_x = self.orig_w / self.disp_w
        self.scale_y = self.orig_h / self.disp_h

        # Header instruction bar
        hdr = ctk.CTkFrame(self, fg_color=C_CARD, corner_radius=10, border_width=1, border_color=C_CARD_BORDER)
        hdr.pack(fill="x", padx=20, pady=(14, 8))
        self.lbl_step = ctk.CTkLabel(
            hdr, text="", font=(FONT_FAM, 14, "bold"), text_color=C_CYAN, anchor="w"
        )
        self.lbl_step.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(
            hdr,
            text="Click tuần tự 4 góc ngoài cùng của sân đôi theo chiều kim đồng hồ: TL → TR → BR → BL",
            font=(FONT_FAM, 12), text_color=C_TEXT_SEC,
        ).pack(side="right", padx=16)

        # Interactive image canvas
        canvas_wrap = ctk.CTkFrame(self, fg_color="#050911", corner_radius=10, border_width=1, border_color=C_CARD_BORDER)
        canvas_wrap.pack(padx=20, pady=6)
        self.canvas = Canvas(canvas_wrap, width=self.disp_w, height=self.disp_h, bg="#050911", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>", self._on_click)
        self._tk_img = None

        # Bottom action buttons
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=20, pady=(8, 14))
        ctk.CTkButton(
            bar, text="↺ Chọn lại từ đầu", width=150, height=38,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 12, "bold"),
            command=self._reset,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            bar, text="↶ Xóa điểm cuối", width=140, height=38,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 12),
            command=self._undo,
        ).pack(side="left")

        self.btn_save = ctk.CTkButton(
            bar, text="✓ Lưu & Áp dụng Homography", width=230, height=38,
            fg_color=C_EMERALD, hover_color=C_EMERALD_HV, font=(FONT_FAM, 13, "bold"),
            command=self._save,
        )
        self.btn_save.pack(side="right")
        ctk.CTkButton(
            bar, text="Hủy", width=90, height=38,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 12),
            command=self.destroy,
        ).pack(side="right", padx=(0, 10))

        self._redraw()

    def _on_click(self, event) -> None:
        if len(self.points) >= 4:
            return
        ox = float(np.clip(event.x * self.scale_x, 0, self.orig_w - 1))
        oy = float(np.clip(event.y * self.scale_y, 0, self.orig_h - 1))
        self.points.append((ox, oy))
        self._redraw()

    def _undo(self) -> None:
        if self.points:
            self.points.pop()
            self._redraw()

    def _reset(self) -> None:
        self.points.clear()
        self._redraw()

    def _redraw(self) -> None:
        vis = self.frame_bgr.copy()
        if len(self.points) == 4:
            corners = np.array(self.points, dtype=np.float32)
            world_pts = np.array(config.COURT_CORNERS_WORLD_M, dtype=np.float32)
            H, _ = cv2.findHomography(corners, world_pts, method=0)
            if H is not None:
                H_inv = np.linalg.inv(H)
                for p1_w, p2_w, kind in calib_mod.get_bwf_court_lines_world():
                    pts = np.array([[p1_w], [p2_w]], dtype=np.float32)
                    proj = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
                    col = (0, 235, 255) if kind == "net" else ((0, 255, 130) if kind == "outer" else (255, 220, 60))
                    cv2.line(vis, tuple(np.round(proj[0]).astype(int)), tuple(np.round(proj[1]).astype(int)), col, 2, cv2.LINE_AA)

        labels = ["TL", "TR", "BR", "BL"]
        for i, (px, py) in enumerate(self.points):
            cv2.circle(vis, (int(round(px)), int(round(py))), 10, (0, 255, 180), -1)
            cv2.circle(vis, (int(round(px)), int(round(py))), 13, (255, 255, 255), 2)
            cv2.putText(vis, f"{i+1}:{labels[i]}", (int(px) + 14, int(py) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2, cv2.LINE_AA)

        disp = cv2.resize(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA)
        self._tk_img = ImageTk.PhotoImage(Image.fromarray(disp))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)

        if len(self.points) < 4:
            title, desc = self.CORNER_NAMES[len(self.points)]
            self.lbl_step.configure(text=f"Đang chọn {title}: {desc}", text_color=C_CYAN)
            self.btn_save.configure(state="disabled")
        else:
            self.lbl_step.configure(text="✓ Đã đủ 4 góc! Kiểm tra các đường kẻ xanh khớp vạch sân rồi bấm Lưu.", text_color=C_EMERALD)
            self.btn_save.configure(state="normal")

    def _save(self) -> None:
        if len(self.points) != 4:
            return
        corners_str = ";".join(f"{x:.2f},{y:.2f}" for x, y in self.points)
        self.destroy()
        self.on_save(corners_str)


# ==================== FINAL HEATMAP RESULT MODAL ====================
class FinalHeatmapModal(ctk.CTkToplevel):
    """Luxury post-run modal displaying the exported 300 DPI Final Heatmap PNG + recorded process MP4."""

    def __init__(self, parent: ctk.CTk, png_path: Path, video_out_path: Path | None, summary: dict):
        super().__init__(parent)
        self.title("Kết quả Heatmap cuối cùng — Nửa sân gần camera (300 DPI)")
        self.geometry("1040x710")
        self.configure(fg_color=C_BG)
        self.transient(parent)
        self.png_path = png_path
        self.video_out_path = video_out_path

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=22, pady=18)
        main.grid_columnconfigure(0, weight=5)
        main.grid_columnconfigure(1, weight=4)
        main.grid_rowconfigure(0, weight=1)

        # Left: 300 DPI Heatmap Preview
        left_card = ctk.CTkFrame(main, fg_color=C_CARD, corner_radius=14, border_width=1, border_color=C_CARD_BORDER)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        with Image.open(png_path) as im:
            im.thumbnail((540, 620), Image.Resampling.LANCZOS)
            self._hm_ctk = ctk.CTkImage(light_image=im.copy(), dark_image=im.copy(), size=im.size)
        ctk.CTkLabel(left_card, text="", image=self._hm_ctk).pack(expand=True, padx=14, pady=14)

        # Right: Summary stats & export buttons
        right_card = ctk.CTkFrame(main, fg_color=C_CARD, corner_radius=14, border_width=1, border_color=C_CARD_BORDER)
        right_card.grid(row=0, column=1, sticky="nsew")

        ctk.CTkLabel(
            right_card, text="✓  PHÂN TÍCH HOÀN TẤT", font=(FONT_FAM, 12, "bold"),
            text_color=C_EMERALD, anchor="w",
        ).pack(fill="x", padx=22, pady=(20, 2))
        ctk.CTkLabel(
            right_card, text="Heatmap nửa sân gần camera", font=(FONT_FAM, 19, "bold"),
            text_color=C_TEXT, anchor="w",
        ).pack(fill="x", padx=22, pady=(0, 12))

        rows = [
            ("Video phân tích", summary.get("video_name", "-")),
            ("Thời lượng đã xử lý", summary.get("duration_str", "-")),
            ("Số khung hình góc sân chính", f"{summary.get('frames_used', 0):,} khung"),
            ("Tốc độ thực / Năng lực CPU", f"{summary.get('paced_fps', 24.0):.1f} FPS (Max {summary.get('avg_fps', 0):.0f} FPS)"),
            ("Quãng đường di chuyển", f"{summary.get('total_dist_m', 0):.1f} m"),
            ("Tốc độ di chuyển TB", f"{summary.get('avg_speed_ms', 0):.2f} m/s"),
            ("Phân bố Trên lưới / Giữa / Cuối", summary.get("depth_str", "-")),
            ("Phân bố Trái / Trung tâm / Phải", summary.get("lat_str", "-")),
        ]
        for k, v in rows:
            row = ctk.CTkFrame(right_card, fg_color=C_SUBCARD, corner_radius=8)
            row.pack(fill="x", padx=20, pady=3)
            ctk.CTkLabel(row, text=k, font=(FONT_FAM, 11), text_color=C_TEXT_SEC).pack(side="left", padx=11, pady=6)
            ctk.CTkLabel(row, text=v, font=(FONT_FAM, 11, "bold"), text_color=C_TEXT).pack(side="right", padx=11, pady=6)

        saved_info = f"Ảnh Heatmap 300 DPI:\n• {png_path.name}"
        if video_out_path and video_out_path.is_file():
            v_mb = video_out_path.stat().st_size / (1024 * 1024)
            saved_info += f"\nVideo quá trình chạy (24 FPS • {v_mb:.1f} MB):\n• {video_out_path.name}"
        ctk.CTkLabel(
            right_card, text=saved_info,
            font=(FONT_FAM, 11), text_color=C_CYAN, justify="left", wraplength=365, anchor="w",
        ).pack(fill="x", padx=22, pady=(12, 10))

        btn_row1 = ctk.CTkFrame(right_card, fg_color="transparent")
        btn_row1.pack(fill="x", padx=20, pady=(2, 6))
        ctk.CTkButton(
            btn_row1, text="🖼  Mở ảnh PNG", height=38, fg_color=C_EMERALD, hover_color=C_EMERALD_HV,
            font=(FONT_FAM, 12, "bold"), command=lambda: os.startfile(str(self.png_path)),
        ).pack(side="left", expand=True, fill="x", padx=(0, 5))

        if video_out_path and video_out_path.is_file():
            ctk.CTkButton(
                btn_row1, text="🎬  Mở video MP4", height=38, fg_color="#0284c7", hover_color="#0369a1",
                font=(FONT_FAM, 12, "bold"), command=lambda: os.startfile(str(self.video_out_path)),
            ).pack(side="left", expand=True, fill="x", padx=(5, 0))

        ctk.CTkButton(
            right_card, text="📂  Mở thư mục lưu kết quả (results/app_exports)", height=34,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11, "bold"),
            command=lambda: os.startfile(str(self.png_path.parent)),
        ).pack(fill="x", padx=20, pady=(2, 16))


# ==================== MAIN APPLICATION ====================
class BadmintonAnalyticsApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("Badminton Court Analytics Studio — Full CPU (>= 24 FPS)")
        self.geometry("1280x740")
        self.minsize(1100, 660)
        self.configure(fg_color=C_BG)

        # Runtime state
        self.video_path: Path | None = None
        self.weights_path: Path = config.BEST_UNET_WEIGHTS
        self.calib_data: dict | None = None
        self.model = None
        self.work_w = config.SEG_INPUT_W
        self.work_h = config.SEG_INPUT_H

        self.is_running = False
        self.is_paused = False
        self.stop_event = threading.Event()
        self.ui_queue: queue.Queue = queue.Queue(maxsize=4)
        self.last_exported_png: Path | None = None
        self.last_exported_mp4: Path | None = None
        self.latest_acc_grid: np.ndarray | None = None
        self.latest_meta: dict = {}

        # Preset sample videos available locally
        self.presets: dict[str, Path] = {}
        for label, rel in [
            ("Mẫu nhanh 30s: Lee Zii Jia vs J. Christie (Test ngay)", "videos/sample_match_30s.mp4"),
            ("Mẫu đầy đủ 10p: Lee Zii Jia vs J. Christie (Denmark Open)", "videos/validation/self_match_003.mp4"),
            ("Mẫu đầy đủ 10p: V. Axelsen vs Lee Zii Jia (Chengdu 2024)", "videos/train/self_match_002.mp4"),
        ]:
            p = APP_ROOT / rel
            if p.is_file():
                self.presets[label] = p

        self._build_ui()
        self._preload_model_async()
        self.after(20, self._poll_ui_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -------------------- UI LAYOUT --------------------
    def _build_ui(self) -> None:
        # 1) TOP HEADER BAR
        header = ctk.CTkFrame(self, height=66, fg_color=C_CARD, corner_radius=0, border_width=1, border_color=C_CARD_BORDER)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        brand_box = ctk.CTkFrame(header, fg_color="transparent")
        brand_box.pack(side="left", padx=22)

        badge = ctk.CTkFrame(brand_box, width=40, height=40, fg_color=C_EMERALD, corner_radius=10)
        badge.pack(side="left", padx=(0, 12), pady=12)
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text="🏸", font=(FONT_FAM, 20)).pack(expand=True)

        title_col = ctk.CTkFrame(brand_box, fg_color="transparent")
        title_col.pack(side="left")
        ctk.CTkLabel(
            title_col, text="BADMINTON COURT ANALYTICS STUDIO",
            font=(FONT_FAM, 17, "bold"), text_color=C_TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="MobileV3Small-UNet (Pure PyTorch)  •  Nửa sân gần camera (6.10 × 6.70 m)  •  100% Full CPU ≥ 24 FPS",
            font=(FONT_FAM, 11), text_color=C_TEXT_SEC,
        ).pack(anchor="w")

        # Right status pill & compliance tag
        right_hdr = ctk.CTkFrame(header, fg_color="transparent")
        right_hdr.pack(side="right", padx=22)

        self.status_pill = ctk.CTkLabel(
            right_hdr, text="●  SẴN SÀNG", font=(FONT_FAM, 12, "bold"),
            fg_color="#064e3b", text_color="#6ee7b7", corner_radius=16, padx=14, pady=5,
        )
        self.status_pill.pack(side="right", padx=(10, 0))
        ctk.CTkLabel(
            right_hdr, text="ZERO YOLO  •  ZERO MEDIAPIPE  •  0% GPU",
            font=(FONT_FAM, 11, "bold"), fg_color=C_SUBCARD, text_color=C_CYAN,
            corner_radius=16, padx=12, pady=5,
        ).pack(side="right")

        # 2) BODY CONTAINER (Left Sidebar + Right Live Workspace)
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=14)
        body.grid_columnconfigure(0, weight=0, minsize=380)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # LEFT SIDEBAR (All 4 cards fit cleanly without needing to scroll!)
        sidebar = ctk.CTkFrame(body, width=358, fg_color="transparent")
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        sidebar.grid_propagate(False)
        self._build_sidebar(sidebar)

        # RIGHT LIVE WORKSPACE
        self.after(50, lambda: self.lift())
        workspace = ctk.CTkFrame(body, fg_color="transparent")
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_rowconfigure(0, weight=1)
        workspace.grid_rowconfigure(1, weight=0)
        workspace.grid_rowconfigure(2, weight=0)
        self._build_workspace(workspace)

    def _card(self, parent, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=11, border_width=1, border_color=C_CARD_BORDER)
        card.pack(fill="x", pady=(0, 7))
        ctk.CTkLabel(
            card, text=title, font=(FONT_FAM, 10, "bold"), text_color=C_CYAN, anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 4))
        return card

    def _build_sidebar(self, parent) -> None:
        # ---- CARD 1: VIDEO INPUT (Local File OR Any URL / YouTube Link) ----
        c1 = self._card(parent, "1. NGUỒN VIDEO (FILE HOẶC LINK BẤT KỲ)")

        self.input_mode = ctk.CTkSegmentedButton(
            c1, values=["📁 File máy tính", "🔗 Link YouTube / URL"],
            height=28, font=(FONT_FAM, 11, "bold"),
            selected_color=C_EMERALD, selected_hover_color=C_EMERALD_HV,
            unselected_color=C_SUBCARD, unselected_hover_color=C_SLATE_HV,
            command=self._on_input_mode_change,
        )
        self.input_mode.set("📁 File máy tính")
        self.input_mode.pack(fill="x", padx=12, pady=(0, 6))

        # File frame
        self.file_frame = ctk.CTkFrame(c1, fg_color="transparent")
        self.file_frame.pack(fill="x", padx=12, pady=(0, 8))

        row_f = ctk.CTkFrame(self.file_frame, fg_color="transparent")
        row_f.pack(fill="x")
        self.entry_file = ctk.CTkEntry(
            row_f, placeholder_text="Chọn file video (.mp4, .mkv, .avi)...",
            height=30, fg_color=C_SUBCARD, border_color=C_SUB_BORDER, font=(FONT_FAM, 11),
        )
        self.entry_file.pack(side="left", fill="x", expand=True, padx=(0, 5))
        ctk.CTkButton(
            row_f, text="Browse", width=70, height=30,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11, "bold"),
            command=self._browse_video,
        ).pack(side="right")

        if self.presets:
            self.preset_menu = ctk.CTkOptionMenu(
                self.file_frame, values=["Chọn nhanh video mẫu có sẵn..."] + list(self.presets.keys()),
                height=28, fg_color=C_SUBCARD, button_color=C_SLATE_BTN, button_hover_color=C_SLATE_HV,
                font=(FONT_FAM, 11), command=self._on_preset_selected,
            )
            self.preset_menu.pack(fill="x", pady=(5, 0))

        # URL frame (hidden initially)
        self.url_frame = ctk.CTkFrame(c1, fg_color="transparent")
        self.entry_url = ctk.CTkEntry(
            self.url_frame, placeholder_text="Dán link YouTube / BWF / link .mp4 trực tiếp...",
            height=30, fg_color=C_SUBCARD, border_color=C_SUB_BORDER, font=(FONT_FAM, 11),
        )
        self.entry_url.pack(fill="x", pady=(0, 5))
        self.btn_download = ctk.CTkButton(
            self.url_frame, text="⬇  Tải video từ Link & Nạp vào sân", height=30,
            fg_color="#0284c7", hover_color="#0369a1", font=(FONT_FAM, 11, "bold"),
            command=self._start_url_download,
        )
        self.btn_download.pack(fill="x")

        # ---- CARD 2: COURT CALIBRATION ----
        c2 = self._card(parent, "2. HIỆU CHUẨN 4 GÓC SÂN CHUẨN BWF")
        self.lbl_calib_status = ctk.CTkLabel(
            c2, text="Tự động nhận 4 góc sân khi nạp video bất kỳ",
            font=(FONT_FAM, 11), text_color=C_TEXT_SEC, anchor="w", wraplength=325, justify="left",
        )
        self.lbl_calib_status.pack(fill="x", padx=12, pady=(0, 6))

        cal_btns = ctk.CTkFrame(c2, fg_color="transparent")
        cal_btns.pack(fill="x", padx=12, pady=(0, 8))
        self.btn_auto_cal = ctk.CTkButton(
            cal_btns, text="⚡ Tự nhận 4 góc", height=30,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11, "bold"),
            command=self._run_auto_calibration_async,
        )
        self.btn_auto_cal.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_man_cal = ctk.CTkButton(
            cal_btns, text="🎯 Chấm 4 góc sân", height=30,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11, "bold"),
            command=self._open_manual_calibrator,
        )
        self.btn_man_cal.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # ---- CARD 3: MODEL & SETTINGS ----
        c3 = self._card(parent, "3. MÔ HÌNH AI & CẤU HÌNH FULL CPU")
        mod_row = ctk.CTkFrame(c3, fg_color=C_SUBCARD, corner_radius=7)
        mod_row.pack(fill="x", padx=12, pady=(0, 6))
        self.lbl_model_name = ctk.CTkLabel(
            mod_row, text=f"{self.weights_path.name} (4.09 MB)",
            font=(FONT_FAM, 11, "bold"), text_color="#6ee7b7", anchor="w",
        )
        self.lbl_model_name.pack(side="left", padx=9, pady=5, fill="x", expand=True)
        ctk.CTkButton(
            mod_row, text="Đổi", width=44, height=24, fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV,
            font=(FONT_FAM, 10), command=self._browse_model,
        ).pack(side="right", padx=5, pady=3)

        opt_grid = ctk.CTkFrame(c3, fg_color="transparent")
        opt_grid.pack(fill="x", padx=12, pady=(0, 6))
        opt_grid.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(opt_grid, text="Thời lượng:", font=(FONT_FAM, 10), text_color=C_TEXT_SEC, anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(opt_grid, text="Tốc độ FPS:", font=(FONT_FAM, 10), text_color=C_TEXT_SEC, anchor="w").grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.opt_duration = ctk.CTkOptionMenu(
            opt_grid, values=["10 phút (Chuẩn đề)", "Toàn bộ video", "2 phút (Demo nhanh)", "5 phút"],
            height=28, fg_color=C_SUBCARD, button_color=C_SLATE_BTN, font=(FONT_FAM, 11),
        )
        self.opt_duration.set("10 phút (Chuẩn đề)")
        self.opt_duration.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(1, 0))

        self.opt_fps = ctk.CTkOptionMenu(
            opt_grid, values=["24 FPS (Chuẩn)", "30 FPS", "15 FPS"],
            height=28, fg_color=C_SUBCARD, button_color=C_SLATE_BTN, font=(FONT_FAM, 11),
        )
        self.opt_fps.set("24 FPS (Chuẩn)")
        self.opt_fps.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(1, 0))

        self.sw_record_video = ctk.CTkSwitch(
            c3, text="Ghi lại video quá trình chạy (.mp4)", font=(FONT_FAM, 11, "bold"),
            text_color="#e2e8f0", progress_color=C_CYAN, switch_height=17, switch_width=34,
        )
        self.sw_record_video.select()
        self.sw_record_video.pack(anchor="w", padx=12, pady=(1, 2))

        self.sw_court_box = ctk.CTkSwitch(
            c3, text="Hiện khung vàng sân hiệu chuẩn", font=(FONT_FAM, 10),
            text_color=C_TEXT_SEC, progress_color=C_EMERALD, switch_height=16, switch_width=34,
        )
        self.sw_court_box.deselect()
        self.sw_court_box.pack(anchor="w", padx=12, pady=(0, 2))

        self.sw_auto_popup = ctk.CTkSwitch(
            c3, text="Tự mở kết quả cuối khi xong", font=(FONT_FAM, 10),
            text_color=C_TEXT_SEC, progress_color=C_EMERALD, switch_height=16, switch_width=34,
        )
        self.sw_auto_popup.select()
        self.sw_auto_popup.pack(anchor="w", padx=12, pady=(0, 6))

        # ---- CARD 4: MAIN CONTROLS ----
        c4 = self._card(parent, "4. ĐIỀU KHIỂN PHÂN TÍCH")

        self.btn_start = ctk.CTkButton(
            c4, text="▶   BẮT ĐẦU PHÂN TÍCH (FULL CPU)", height=36,
            fg_color=C_EMERALD, hover_color=C_EMERALD_HV,
            font=(FONT_FAM, 12, "bold"), corner_radius=9,
            command=self._start_analysis,
        )
        self.btn_start.pack(fill="x", padx=12, pady=(0, 5))

        mid_btns = ctk.CTkFrame(c4, fg_color="transparent")
        mid_btns.pack(fill="x", padx=12, pady=(0, 5))
        self.btn_pause = ctk.CTkButton(
            mid_btns, text="⏸  TẠM DỪNG", height=30,
            fg_color=C_AMBER, hover_color=C_AMBER_HV, text_color="#0f172a",
            font=(FONT_FAM, 11, "bold"), state="disabled",
            command=self._toggle_pause,
        )
        self.btn_pause.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_stop = ctk.CTkButton(
            mid_btns, text="■  DỪNG & XUẤT", height=30,
            fg_color=C_CRIMSON, hover_color=C_CRIMSON_HV,
            font=(FONT_FAM, 11, "bold"), state="disabled",
            command=self._stop_analysis,
        )
        self.btn_stop.pack(side="left", expand=True, fill="x", padx=(4, 0))

        util_btns = ctk.CTkFrame(c4, fg_color="transparent")
        util_btns.pack(fill="x", padx=12, pady=(0, 7))
        self.btn_save_now = ctk.CTkButton(
            util_btns, text="💾 Lưu Heatmap PNG", height=27,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11),
            state="disabled", command=self._export_heatmap_manual,
        )
        self.btn_save_now.pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(
            util_btns, text="📂 Thư mục kết quả", height=27,
            fg_color=C_SLATE_BTN, hover_color=C_SLATE_HV, font=(FONT_FAM, 11),
            command=self._open_export_folder,
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

    def _build_workspace(self, parent) -> None:
        # 1) LIVE VIDEO + LIVE 2D HEATMAP STAGE
        stage = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=14, border_width=1, border_color=C_CARD_BORDER)
        stage.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        stage.grid_columnconfigure(0, weight=64)
        stage.grid_columnconfigure(1, weight=36)
        stage.grid_rowconfigure(1, weight=1)

        # Stage headers
        ctk.CTkLabel(
            stage, text="VIDEO PHÂN ĐOẠN TOÀN THÂN (VĐV GẦN CAMERA)",
            font=(FONT_FAM, 10, "bold"), text_color=C_TEXT_SEC, anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(9, 4))
        ctk.CTkLabel(
            stage, text="HEATMAP CỘNG DỒN 2D (6.10 × 6.70 m)",
            font=(FONT_FAM, 10, "bold"), text_color=C_EMERALD, anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=10, pady=(9, 4))

        # Left Video Display Box
        self.video_box = ctk.CTkFrame(stage, fg_color="#070d19", corner_radius=10, border_width=1, border_color="#1e293b")
        self.video_box.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        welcome_pil = build_welcome_banner(540, 320)
        self._welcome_img = ctk.CTkImage(light_image=welcome_pil, dark_image=welcome_pil, size=(520, 310))
        self.lbl_video = ctk.CTkLabel(
            self.video_box, text="Chọn video hoặc dán link YouTube bên trái rồi bấm BẮT ĐẦU",
            image=self._welcome_img, compound="center",
            font=(FONT_FAM, 13, "bold"), text_color="#f8fafc",
        )
        self.lbl_video.pack(fill="both", expand=True, padx=4, pady=4)

        # Right Live 2D Near Half-Court Heatmap Box (cropped cleanly to court only, zero duplicate text!)
        self.hm_box = ctk.CTkFrame(stage, fg_color="#1e3d26", corner_radius=10, border_width=1, border_color="#285234")
        self.hm_box.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        self.court_bg_bgr, self.court_geom = demo_mod.build_near_half_court_canvas(360, 520)
        self.hm_crop_y1 = 44
        self.hm_crop_y2 = self.court_geom["card_y0"] - 8
        empty_court_rgb = cv2.cvtColor(self.court_bg_bgr[self.hm_crop_y1:self.hm_crop_y2, :], cv2.COLOR_BGR2RGB)
        empty_pil = Image.fromarray(empty_court_rgb)
        empty_pil.thumbnail((270, 290), Image.Resampling.LANCZOS)
        self._empty_hm_img = ctk.CTkImage(light_image=empty_pil, dark_image=empty_pil, size=empty_pil.size)
        self.lbl_heatmap = ctk.CTkLabel(self.hm_box, text="", image=self._empty_hm_img)
        self.lbl_heatmap.pack(fill="both", expand=True, padx=4, pady=4)

        # 2) KPI TELEMETRY CARDS ROW
        kpi_row = ctk.CTkFrame(parent, fg_color="transparent")
        kpi_row.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        kpi_row.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.kpi_fps_val, self.kpi_fps_sub = self._make_kpi(kpi_row, 0, "TỐC ĐỘ FULL CPU", "-- FPS", "Mục tiêu: ≥ 24 FPS (0% GPU)", C_EMERALD)
        self.kpi_pos_val, self.kpi_pos_sub = self._make_kpi(kpi_row, 1, "TỌA ĐỘ VĐV (X, Y)", "-- m, -- m", "Vùng hoạt động: --", C_CYAN)
        self.kpi_dist_val, self.kpi_dist_sub = self._make_kpi(kpi_row, 2, "QUÃNG ĐƯỜNG DI CHUYỂN", "0.0 m", "Tốc độ TB: 0.00 m/s", C_AMBER)
        self.kpi_frm_val, self.kpi_frm_sub = self._make_kpi(kpi_row, 3, "TIẾN ĐỘ PHÂN TÍCH", "0 khung", "Thời gian: 00:00 / 10:00", "#c084fc")

        # 3) BOTTOM STATUS & PROGRESS BAR CARD
        prog_card = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=12, border_width=1, border_color=C_CARD_BORDER)
        prog_card.grid(row=2, column=0, sticky="ew")

        top_p = ctk.CTkFrame(prog_card, fg_color="transparent")
        top_p.pack(fill="x", padx=16, pady=(10, 6))
        self.lbl_status_msg = ctk.CTkLabel(
            top_p, text="Đang nạp mô hình MobileV3Small-UNet trên CPU...",
            font=(FONT_FAM, 12), text_color=C_TEXT, anchor="w",
        )
        self.lbl_status_msg.pack(side="left", fill="x", expand=True)
        self.lbl_pct = ctk.CTkLabel(top_p, text="0%", font=(FONT_FAM, 12, "bold"), text_color=C_EMERALD)
        self.lbl_pct.pack(side="right")

        self.progress_bar = ctk.CTkProgressBar(
            prog_card, height=10, corner_radius=6,
            fg_color=C_SUBCARD, progress_color=C_EMERALD,
        )
        self.progress_bar.set(0.0)
        self.progress_bar.pack(fill="x", padx=16, pady=(0, 12))

    def _make_kpi(self, parent, col: int, title: str, val: str, sub: str, accent: str):
        card = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=12, border_width=1, border_color=C_CARD_BORDER)
        card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0 if col == 3 else 6))
        ctk.CTkLabel(card, text=title, font=(FONT_FAM, 10, "bold"), text_color=C_TEXT_MUTED, anchor="w").pack(fill="x", padx=14, pady=(10, 2))
        v_lbl = ctk.CTkLabel(card, text=val, font=(FONT_FAM, 19, "bold"), text_color=accent, anchor="w")
        v_lbl.pack(fill="x", padx=14)
        s_lbl = ctk.CTkLabel(card, text=sub, font=(FONT_FAM, 11), text_color=C_TEXT_SEC, anchor="w")
        s_lbl.pack(fill="x", padx=14, pady=(1, 10))
        return v_lbl, s_lbl

    # -------------------- STATUS HELPERS --------------------
    def _set_pill(self, text: str, bg: str, fg: str) -> None:
        self.status_pill.configure(text=text, fg_color=bg, text_color=fg)

    def _set_status(self, msg: str, pct: float | None = None) -> None:
        self.lbl_status_msg.configure(text=msg)
        if pct is not None:
            pct = float(np.clip(pct, 0.0, 1.0))
            self.progress_bar.set(pct)
            self.lbl_pct.configure(text=f"{int(round(pct * 100))}%")

    # -------------------- MODEL PRELOAD --------------------
    def _preload_model_async(self) -> None:
        def worker():
            try:
                model, ww, wh = track_mod.load_cpu_model(self.weights_path)
                self.model, self.work_w, self.work_h = model, ww, wh
                self.after(0, lambda: self._set_status("Sẵn sàng — Chọn video máy tính hoặc dán link YouTube/URL để bắt đầu!", 0.0))
            except Exception as e:
                self.after(0, lambda err=e: self._set_status(f"Lỗi nạp mô hình: {err}", 0.0))
        threading.Thread(target=worker, daemon=True).start()

    # -------------------- INPUT SELECTION & URL DOWNLOAD --------------------
    def _on_input_mode_change(self, val: str) -> None:
        if "Link" in val:
            self.file_frame.pack_forget()
            self.url_frame.pack(fill="x", padx=14, pady=(0, 10))
        else:
            self.url_frame.pack_forget()
            self.file_frame.pack(fill="x", padx=14, pady=(0, 10))

    def _browse_video(self) -> None:
        init_dir = config.VIDEOS_DIR if config.VIDEOS_DIR.is_dir() else APP_ROOT
        path = filedialog.askopenfilename(
            title="Chọn video trận cầu lông",
            initialdir=str(init_dir),
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All files", "*.*")],
        )
        if path:
            self._load_video_path(Path(path))

    def _on_preset_selected(self, label: str) -> None:
        if label in self.presets:
            self._load_video_path(self.presets[label])

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file trọng số PyTorch (.pth)",
            initialdir=str(config.MODELS_DIR),
            filetypes=[("PyTorch Checkpoint", "*.pth"), ("All files", "*.*")],
        )
        if path:
            self.weights_path = Path(path)
            mb = self.weights_path.stat().st_size / 1e6
            self.lbl_model_name.configure(text=f"{self.weights_path.name}  ({mb:.2f} MB)")
            self._set_status("Đang nạp lại mô hình trên CPU...", 0.0)
            self._preload_model_async()

    def _load_video_path(self, vp: Path) -> None:
        if not vp.is_file():
            messagebox.showerror("Không tìm thấy video", f"File không tồn tại:\n{vp}")
            return
        self.video_path = vp
        self.entry_file.delete(0, "end")
        self.entry_file.insert(0, str(vp))

        # Check if calibration JSON already exists for this video
        cand_json = config.RESULTS_DIR / "calibration" / f"{vp.stem}_calibration.json"
        if cand_json.is_file():
            self.calib_data = json.loads(cand_json.read_text(encoding="utf-8"))
            self.lbl_calib_status.configure(
                text=f"✓ Đã tải hiệu chuẩn sân ({vp.stem}) — Sẵn sàng!",
                text_color=C_EMERALD,
            )
            self._show_video_first_frame(vp)
            self._set_status(f"Đã nạp video: {vp.name} (đã có hiệu chuẩn 4 góc sân BWF).", 0.0)
        else:
            self.calib_data = None
            self.lbl_calib_status.configure(
                text=f"Video mới — Tự nhận sân khi bấm Bắt đầu.",
                text_color=C_AMBER,
            )
            self._show_video_first_frame(vp)
            self._set_status(f"Đã nạp video mới: {vp.name}. Hệ thống sẽ tự hiệu chuẩn sân trước khi chạy.", 0.0)

    def _show_video_first_frame(self, vp: Path) -> None:
        cap = cv2.VideoCapture(str(vp))
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(30, max(0, total // 20)))
            ok, frame = cap.read()
            cap.release()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                pil.thumbnail((640, 390), Image.Resampling.LANCZOS)
                ctk_im = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
                self._preview_img = ctk_im
                self.lbl_video.configure(image=ctk_im, text="")

    def _start_url_download(self) -> None:
        url = self.entry_url.get().strip()
        if not url or not url.startswith(("http://", "https://")):
            messagebox.showwarning("Link không hợp lệ", "Vui lòng dán đường dẫn bắt đầu bằng http:// hoặc https:// (ví dụ link YouTube).")
            return
        if self.is_running:
            messagebox.showwarning("Đang phân tích", "Hãy dừng quá trình phân tích hiện tại trước khi tải video mới.")
            return

        self.btn_download.configure(state="disabled", text="⏳ Đang tải video...")
        self.btn_start.configure(state="disabled")
        self._set_pill("●  ĐANG TẢI LINK", "#1e3a8a", "#93c5fd")
        self._set_status(f"Đang kết nối & tải video từ link...", 0.05)

        def worker():
            try:
                dl_dir = config.VIDEOS_DIR / "downloads"
                dl_dir.mkdir(parents=True, exist_ok=True)
                slug = safe_video_slug(url.split("?v=")[-1] if "?v=" in url else url.split("/")[-1])
                out_mp4 = dl_dir / f"url_{slug}.mp4"

                # Direct .mp4 link vs YouTube/platform link via yt-dlp
                if url.lower().split("?")[0].endswith(".mp4"):
                    def reporthook(bnum, bsize, tsize):
                        if tsize > 0:
                            frac = min(1.0, (bnum * bsize) / tsize)
                            self.after(0, lambda f=frac: self._set_status(f"Đang tải trực tiếp MP4... ({f*100:.0f}%)", f))
                    urllib.request.urlretrieve(url, str(out_mp4), reporthook=reporthook)
                else:
                    import yt_dlp

                    def hook(d):
                        if d.get("status") == "downloading":
                            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                            dl = d.get("downloaded_bytes") or 0
                            if tot > 0:
                                frac = min(0.95, dl / tot)
                                spd = d.get("_speed_str", "").strip()
                                self.after(0, lambda f=frac, s=spd: self._set_status(f"Đang tải video YouTube... {f*100:.0f}% ({s})", f))
                        elif d.get("status") == "finished":
                            self.after(0, lambda: self._set_status("Đang đóng gói MP4 chuẩn H.264...", 0.96))

                    has_ffmpeg = shutil.which("ffmpeg") is not None
                    fmt = (
                        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[height<=1080]/best"
                        if has_ffmpeg
                        else "best[height<=1080][ext=mp4]/best[ext=mp4]/best"
                    )
                    ydl_opts = {
                        "format": fmt,
                        "outtmpl": str(dl_dir / f"url_{slug}.%(ext)s"),
                        "noplaylist": True,
                        "quiet": True,
                        "no_warnings": True,
                        "progress_hooks": [hook],
                    }
                    if has_ffmpeg:
                        ydl_opts["merge_output_format"] = "mp4"
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(url, download=True)
                        actual = Path(ydl.prepare_filename(info))
                        if actual.suffix.lower() != ".mp4" and actual.with_suffix(".mp4").is_file():
                            actual = actual.with_suffix(".mp4")
                        out_mp4 = actual

                def on_done():
                    self.btn_download.configure(state="normal", text="⬇  Tải video từ Link & Nạp vào sân")
                    self.btn_start.configure(state="normal")
                    self._set_pill("●  SẴN SÀNG", "#064e3b", "#6ee7b7")
                    self._load_video_path(out_mp4)
                    self._set_status(f"✓ Tải thành công: {out_mp4.name} — Đang tự nhận 4 góc sân...", 1.0)
                    self._run_auto_calibration_async()

                self.after(0, on_done)
            except Exception as e:
                def on_err(err=e):
                    self.btn_download.configure(state="normal", text="⬇  Tải video từ Link & Nạp vào sân")
                    self.btn_start.configure(state="normal")
                    self._set_pill("●  LỖI TẢI LINK", "#7f1d1d", "#fca5a5")
                    self._set_status(f"Không tải được video từ link: {err}", 0.0)
                    messagebox.showerror("Lỗi tải video từ URL", f"Không thể tải video:\n{err}\n\nHãy kiểm tra đường dẫn hoặc tải về máy rồi dùng nút Browse.")
                self.after(0, on_err)

        threading.Thread(target=worker, daemon=True).start()

    # -------------------- COURT CALIBRATION (AUTO & MANUAL 4-CLICK) --------------------
    def _run_auto_calibration_async(self, on_success=None) -> None:
        if self.video_path is None:
            messagebox.showwarning("Chưa có video", "Vui lòng chọn file video hoặc tải link YouTube trước.")
            return

        self._set_pill("●  HIỆU CHUẨN SÂN", "#78350f", "#fde68a")
        self._set_status("Đang tách ảnh nền sân trống (25 khung trung vị) & tìm 4 góc sân BWF...", 0.15)
        self.btn_auto_cal.configure(state="disabled")
        self.btn_man_cal.configure(state="disabled")

        vp = self.video_path

        def worker():
            try:
                cal = calib_mod.calibrate_video(vp, config.RESULTS_DIR / "calibration")
                def ok_cb():
                    self.calib_data = cal
                    self.btn_auto_cal.configure(state="normal")
                    self.btn_man_cal.configure(state="normal")
                    self._set_pill("●  SẴN SÀNG", "#064e3b", "#6ee7b7")
                    self.lbl_calib_status.configure(
                        text="✓ Đã tự nhận 4 góc sân chuẩn BWF — Sẵn sàng!",
                        text_color=C_EMERALD,
                    )
                    self._set_status("✓ Hiệu chuẩn Homography thành công — Sẵn sàng chạy phân tích!", 0.0)
                    # Show calibration overlay preview right in the video box!
                    ov_p = config.resolve_asset_path(cal.get("overlay_path"), config.RESULTS_DIR / "calibration")
                    if ov_p and ov_p.is_file():
                        with Image.open(ov_p) as im:
                            im.thumbnail((640, 390), Image.Resampling.LANCZOS)
                            ctk_im = ctk.CTkImage(light_image=im.copy(), dark_image=im.copy(), size=im.size)
                            self._preview_img = ctk_im
                            self.lbl_video.configure(image=ctk_im, text="")
                    if on_success:
                        on_success()
                self.after(0, ok_cb)
            except Exception as e:
                def err_cb(err=e):
                    self.btn_auto_cal.configure(state="normal")
                    self.btn_man_cal.configure(state="normal")
                    self._set_pill("●  CẦN CHẤM 4 GÓC", "#78350f", "#fde68a")
                    self.lbl_calib_status.configure(
                        text="Góc quay lạ — Hãy bấm 'Chấm 4 góc sân' để click 4 góc sân đôi (mất 5 giây)!",
                        text_color=C_AMBER,
                    )
                    self._set_status(f"Tự nhận sân chưa khớp ({err}) — Mở công cụ chấm 4 góc thủ công.", 0.0)
                    self._open_manual_calibrator()
                self.after(0, err_cb)

        threading.Thread(target=worker, daemon=True).start()

    def _open_manual_calibrator(self) -> None:
        if self.video_path is None:
            messagebox.showwarning("Chưa có video", "Vui lòng chọn video hoặc tải link trước.")
            return

        # Prefer clean median court image if already computed, else grab a clear frame from video
        med_p = config.RESULTS_DIR / "calibration" / f"{self.video_path.stem}_median_court.jpg"
        frame_bgr = cv2.imread(str(med_p)) if med_p.is_file() else None
        if frame_bgr is None:
            cap = cv2.VideoCapture(str(self.video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(45, max(0, total // 15)))
            ok, frame_bgr = cap.read()
            cap.release()
            if not ok or frame_bgr is None:
                messagebox.showerror("Lỗi đọc video", "Không đọc được khung hình từ video này.")
                return

        existing = self.calib_data.get("corners_px") if self.calib_data else None

        def on_save(corners_str: str):
            self._set_status("Đang tính ma trận Homography từ 4 góc vừa chấm...", 0.5)
            def worker():
                cal = calib_mod.calibrate_video(self.video_path, config.RESULTS_DIR / "calibration", manual_corners=corners_str)
                def done():
                    self.calib_data = cal
                    self.lbl_calib_status.configure(
                        text="✓ Đã lưu 4 góc sân thủ công — Khớp chuẩn BWF 6.10 × 13.40 m!",
                        text_color=C_EMERALD,
                    )
                    self._set_status("✓ Hiệu chuẩn thủ công thành công — Bấm BẮT ĐẦU PHÂN TÍCH!", 0.0)
                    ov_p = config.resolve_asset_path(cal.get("overlay_path"), config.RESULTS_DIR / "calibration")
                    if ov_p and ov_p.is_file():
                        with Image.open(ov_p) as im:
                            im.thumbnail((640, 390), Image.Resampling.LANCZOS)
                            ctk_im = ctk.CTkImage(light_image=im.copy(), dark_image=im.copy(), size=im.size)
                            self._preview_img = ctk_im
                            self.lbl_video.configure(image=ctk_im, text="")
                self.after(0, done)
            threading.Thread(target=worker, daemon=True).start()

        CourtCalibratorModal(self, self.video_path, frame_bgr, existing, on_save)

    # -------------------- ANALYSIS EXECUTION (100% FULL CPU) --------------------
    def _parse_settings(self) -> tuple[float, float]:
        d_txt = self.opt_duration.get()
        if "2 phút" in d_txt:
            max_min = 2.0
        elif "5 phút" in d_txt:
            max_min = 5.0
        elif "Toàn bộ" in d_txt:
            max_min = 180.0
        else:
            max_min = 10.0

        f_txt = self.opt_fps.get()
        if "30" in f_txt:
            fps = 30.0
        elif "15" in f_txt:
            fps = 15.0
        else:
            fps = 24.0
        return max_min, fps

    def _start_analysis(self) -> None:
        if self.is_running:
            return
        if self.video_path is None:
            messagebox.showwarning("Chưa chọn video", "Vui lòng chọn file video hoặc dán link YouTube trước khi bắt đầu.")
            return
        if self.model is None:
            messagebox.showinfo("Đang nạp mô hình", "Mô hình MobileV3Small-UNet đang nạp trên CPU, vui lòng đợi 2 giây.")
            return
        if self.calib_data is None:
            # Automatically calibrate first, then start seamlessly!
            self._run_auto_calibration_async(on_success=self._start_analysis)
            return

        self.is_running = True
        self.is_paused = False
        self.stop_event.clear()

        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="⏸  TẠM DỪNG")
        self.btn_stop.configure(state="normal")
        self.btn_save_now.configure(state="normal")
        self.btn_auto_cal.configure(state="disabled")
        self.btn_man_cal.configure(state="disabled")
        self._set_pill("●  ĐANG PHÂN TÍCH (CPU)", "#065f46", "#34d399")

        max_min, target_fps = self._parse_settings()
        record_mp4 = bool(self.sw_record_video.get())
        self.sw_record_video.configure(state="disabled")
        threading.Thread(target=self._analysis_worker, args=(max_min, target_fps, record_mp4), daemon=True).start()

    def _toggle_pause(self) -> None:
        if not self.is_running:
            return
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.btn_pause.configure(text="▶  TIẾP TỤC")
            self._set_pill("●  TẠM DỪNG", "#78350f", "#fde68a")
            self._set_status("Đã tạm dừng — Bấm TIẾP TỤC hoặc DỪNG & XUẤT HEATMAP.")
        else:
            self.btn_pause.configure(text="⏸  TẠM DỪNG")
            self._set_pill("●  ĐANG PHÂN TÍCH (CPU)", "#065f46", "#34d399")

    def _stop_analysis(self) -> None:
        if self.is_running:
            self.stop_event.set()
            self.is_paused = False
            self._set_status("Đang hoàn tất & xuất Heatmap cuối cùng (300 DPI)...")

    def _analysis_worker(self, max_minutes: float, target_fps: float, record_mp4: bool = True) -> None:
        vp = self.video_path
        calib = self.calib_data
        H = np.array(calib["H_img_to_world"], dtype=np.float64)
        H_inv = np.array(calib["H_world_to_img"], dtype=np.float64)
        ref_p = config.resolve_asset_path(calib.get("ref_thumb_path"), config.RESULTS_DIR / "calibration")
        ref_thumb = cv2.imread(str(ref_p)) if (ref_p and ref_p.is_file()) else None
        ref_green = float(calib["video_meta"]["green_score_median"])

        near_corners_px = track_mod.project_points(
            np.array([[0.0, config.NET_Y_M], [config.COURT_WIDTH_M, config.NET_Y_M],
                      [config.COURT_WIDTH_M, config.COURT_LENGTH_M], [0.0, config.COURT_LENGTH_M]], dtype=np.float32),
            H_inv,
        )

        cap = cv2.VideoCapture(str(vp))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        max_frame_idx = min(total_frames, int(round(max_minutes * 60.0 * src_fps)))
        duration_sec = max_frame_idx / max(1e-6, src_fps)

        eff_fps = min(target_fps, src_fps)
        n_target = max(1, int(round(duration_sec * eff_fps)))
        target_indices = set(np.round(np.linspace(0, max(0, max_frame_idx - 1), n_target)).astype(int).tolist())

        scale_x, scale_y = full_w / float(self.work_w), full_h / float(self.work_h)
        roi_work = track_mod.build_court_roi_mask_work(H_inv, full_w, full_h, self.work_w, self.work_h)
        court_y_pts = track_mod.project_points(
            np.array([[config.CENTER_X_M, 0.0], [config.CENTER_X_M, config.NET_Y_M], [config.CENTER_X_M, config.COURT_LENGTH_M]], dtype=np.float32),
            H_inv,
        )
        y_far_base_work = int(round(court_y_pts[0, 1] / scale_y))
        net_y_work = int(round(court_y_pts[1, 1] / scale_y))
        near_base_y_work = int(round(court_y_pts[2, 1] / scale_y))

        # Display panel heatmap grid + 300 DPI export grid
        # When recording MP4, reuse rec_acc/rec_court_bg for GUI too (eliminates duplicate GaussianBlur!)
        export_dir = config.RESULTS_DIR / "app_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        ts_tag = datetime.now().strftime("%H%M%S")
        rec_writer = None
        rec_queue: queue.Queue | None = None
        rec_thread: threading.Thread | None = None
        raw_rec_mp4: Path | None = None
        final_rec_mp4: Path | None = None

        if record_mp4:
            final_rec_mp4 = export_dir / f"{vp.stem}_process_{ts_tag}.mp4"
            raw_rec_mp4 = export_dir / f"{vp.stem}_process_{ts_tag}_raw.mp4"
            rec_writer = cv2.VideoWriter(str(raw_rec_mp4), cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (1280, 720))
            rec_queue = queue.Queue(maxsize=48)

            def _rec_writer_loop(writer=rec_writer, q=rec_queue):
                while True:
                    frm = q.get()
                    if frm is None:
                        break
                    writer.write(frm)

            rec_thread = threading.Thread(target=_rec_writer_loop, daemon=True)
            rec_thread.start()
            hm_bg, hm_geom = demo_mod.build_near_half_court_canvas(400, 720)
            hm_crop_y1, hm_crop_y2 = 46, hm_geom["card_y0"] - 8
        else:
            hm_bg, hm_geom = demo_mod.build_near_half_court_canvas(360, 520)
            hm_crop_y1, hm_crop_y2 = self.hm_crop_y1, self.hm_crop_y2

        hm_acc = np.zeros((hm_geom["court_px_h"], hm_geom["court_px_w"]), dtype=np.float64)

        ppm = config.HEATMAP_PPM
        pad_x, pad_y = config.COURT_MARGIN_X_M, config.COURT_MARGIN_Y_M
        grid_w = int(round((config.COURT_WIDTH_M + 2 * pad_x) * ppm))
        grid_h = int(round((config.COURT_LENGTH_M + 2 * pad_y) * ppm))
        full_acc = np.zeros((grid_h, grid_w), dtype=np.float64)
        self.latest_acc_grid = full_acc

        foot_xs, foot_ys, foot_ts = [], [], []
        compute_time_sec = 0.0
        ema_algo_fps = 55.0
        ema_paced_fps = eff_fps + 0.3
        sampled_cnt = 0
        court_cnt = 0
        running_dist_m = 0.0
        last_smooth_pt: tuple[float, float, float] | None = None
        last_hm_panel = hm_bg.copy()
        last_hm_rgb = cv2.cvtColor(hm_bg[hm_crop_y1:hm_crop_y2, :], cv2.COLOR_BGR2RGB)
        fidx = 0

        # Exact 1.0x real-time deadline pacer (targets eff_fps + 0.3 -> ~24.3 FPS, exact natural speed!)
        pace_fps = eff_fps + 0.3
        frame_budget = 1.0 / max(1.0, pace_fps)
        winmm = None
        if sys.platform == "win32":
            try:
                import ctypes
                winmm = ctypes.windll.winmm
                winmm.timeBeginPeriod(1)
            except Exception:
                winmm = None
        wall_t_start = time.perf_counter()
        paused_total = 0.0
        next_deadline = wall_t_start
        fps_window: list[float] = []

        sx_880 = 880.0 / float(full_w)
        sy_720 = 720.0 / float(full_h)
        near_poly_880 = np.round(near_corners_px * np.array([sx_880, sy_720], dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)

        while fidx < max_frame_idx and not self.stop_event.is_set():
            if self.is_paused:
                p0 = time.perf_counter()
                while self.is_paused and not self.stop_event.is_set():
                    time.sleep(0.05)
                paused_total += time.perf_counter() - p0
                next_deadline = time.perf_counter()
                fps_window.clear()
                if self.stop_event.is_set():
                    break

            if fidx not in target_indices:
                if not cap.grab():
                    break
                fidx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break

            sampled_cnt += 1
            t0 = time.perf_counter()
            is_court, _, _ = track_mod.is_main_court_frame(frame, ref_thumb, ref_green)
            near_det = None
            if is_court:
                court_cnt += 1
                prob_work = track_mod.predict_whole_body_prob_cpu(self.model, frame, self.work_w, self.work_h)
                near_det = track_mod.extract_near_player_from_prob(
                    prob_work, roi_work, H, net_y_work, scale_x, scale_y,
                    prob_thresh=0.50, alpha=3.0, extract_contours=True,
                    y_far_base_work=y_far_base_work, near_base_y_work=near_base_y_work,
                )
                dt_c = time.perf_counter() - t0
                compute_time_sec += dt_c
                ema_algo_fps = 0.88 * ema_algo_fps + 0.12 * (1.0 / max(1e-4, dt_c))

            time_sec = fidx / max(1e-6, src_fps)
            foot_w = None
            if near_det is not None:
                foot_w = near_det["foot_world"]
                wx, wy = foot_w
                foot_xs.append(wx)
                foot_ys.append(wy)
                foot_ts.append(time_sec)

                if len(foot_xs) >= 5:
                    sm_x = float(np.mean(foot_xs[-5:]))
                    sm_y = float(np.mean(foot_ys[-5:]))
                    if last_smooth_pt is not None:
                        dt = time_sec - last_smooth_pt[2]
                        step = float(np.hypot(sm_x - last_smooth_pt[0], sm_y - last_smooth_pt[1]))
                        if 0 < dt <= 0.35 and (step / dt) <= 9.0:
                            running_dist_m += step
                    last_smooth_pt = (sm_x, sm_y, time_sec)

                pts_w = near_det["body_shadow_pts_w"]
                wts = near_det["weighted_body_weights"]
                gx = np.floor((pts_w[:, 0] + hm_geom["pad_x_m"]) * hm_geom["ppm"]).astype(np.int32)
                gy = np.floor((pts_w[:, 1] - hm_geom["y_world_origin"]) * hm_geom["ppm"]).astype(np.int32)
                valid = (gx >= 0) & (gx < hm_geom["court_px_w"]) & (gy >= 0) & (gy < hm_geom["court_px_h"])
                np.add.at(hm_acc, (gy[valid], gx[valid]), wts[valid])

                fgx, fgy, fvalid = track_mod.world_to_grid(pts_w, ppm, pad_x, pad_y, grid_w, grid_h)
                np.add.at(full_acc, (fgy, fgx), wts[fvalid])

            show_box = bool(self.sw_court_box.get())
            need_gui = (sampled_cnt % 2 == 0 or sampled_cnt == 1)
            need_rec = (rec_queue is not None)

            # Single-pass heatmap panel update (every 6 frames = 4 Hz smooth updates, 0 duplicate blur!)
            if sampled_cnt % 6 == 0 or sampled_cnt <= 2:
                last_hm_panel = demo_mod.render_live_heatmap_panel(
                    hm_bg, hm_geom, hm_acc, foot_w, ema_paced_fps, court_cnt
                )
                last_hm_rgb = cv2.cvtColor(last_hm_panel[hm_crop_y1:hm_crop_y2, :], cv2.COLOR_BGR2RGB)

            # Draw full-body broadcast overlay directly at 880x720 (4x faster than 1080p)
            vis_880 = None
            if need_rec or need_gui:
                vis_880 = cv2.resize(frame, (880, 720), interpolation=cv2.INTER_LINEAR)
                mask_layer = vis_880.copy()
                if show_box:
                    cv2.polylines(vis_880, [near_poly_880], True, (0, 255, 255), 2, cv2.LINE_AA)
                if near_det is not None:
                    col = (255, 195, 35)
                    for poly in near_det["contours_full"]:
                        p_s = np.round(poly.astype(np.float32) * np.array([sx_880, sy_720], dtype=np.float32)).astype(np.int32)
                        cv2.fillPoly(mask_layer, [p_s], col)
                        cv2.polylines(vis_880, [p_s], True, col, 2, cv2.LINE_AA)
                    x1, y1, x2, y2 = near_det["bbox_xyxy"]
                    sx1, sy1, sx2, sy2 = int(x1 * sx_880), int(y1 * sy_720), int(x2 * sx_880), int(y2 * sy_720)
                    cv2.rectangle(vis_880, (sx1, sy1), (sx2, sy2), col, 2)
                    fx, fy = near_det["foot_img"]
                    sfx, sfy = int(fx * sx_880), int(fy * sy_720)
                    cv2.circle(vis_880, (sfx, sfy), 5, (0, 255, 0), -1)
                    cv2.circle(vis_880, (sfx, sfy), 7, (255, 255, 255), 1)
                    wx, wy = near_det["foot_world"]
                    cv2.putText(vis_880, f"Near ({wx:.2f}m, {wy:.2f}m)", (sx1, max(24, sy1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)
                vis_880 = cv2.addWeighted(mask_layer, 0.36, vis_880, 0.64, 0)

            # Enqueue side-by-side MP4 frame asynchronously (never stalls main CPU loop!)
            if need_rec and vis_880 is not None and rec_queue is not None:
                rec_left = vis_880.copy()
                cv2.rectangle(rec_left, (0, 0), (880, 40), (18, 22, 26), -1)
                rm, rs = divmod(int(time_sec), 60)
                hud = f"FULL CPU ({ema_paced_fps:.1f} FPS) | Near Half-Court | MobileV3-UNet | {rm:02d}:{rs:02d}"
                cv2.putText(rec_left, hud, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 250, 240), 2, cv2.LINE_AA)
                rec_queue.put(np.hstack([rec_left, last_hm_panel]))

            # Smooth live GUI update (every 2 frames -> crisp ~12.5 Hz UI with minimal overhead)
            if need_gui and vis_880 is not None:
                vid_rgb = cv2.cvtColor(cv2.resize(vis_880, (640, 360), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                payload = {
                    "type": "frame",
                    "vid_rgb": vid_rgb,
                    "hm_rgb": last_hm_rgb,
                    "paced_fps": ema_paced_fps,
                    "algo_fps": ema_algo_fps,
                    "recording": record_mp4,
                    "foot_w": foot_w,
                    "dist_m": running_dist_m,
                    "time_sec": time_sec,
                    "duration_sec": duration_sec,
                    "court_cnt": court_cnt,
                    "progress": sampled_cnt / max(1, n_target),
                }
                if self.ui_queue.full():
                    try:
                        self.ui_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.ui_queue.put_nowait(payload)

            # Exact 1.0x real-time deadline pacer (1 ms Windows timer precision -> dead-on natural playback speed!)
            next_deadline += frame_budget
            while True:
                rem = next_deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                if rem > 0.002:
                    time.sleep(rem - 0.001)
                else:
                    time.sleep(0)
            if time.perf_counter() - next_deadline > 0.25:
                next_deadline = time.perf_counter()
            now_end = time.perf_counter()
            fps_window.append(now_end)
            if len(fps_window) > 25:
                fps_window.pop(0)
            if len(fps_window) >= 5:
                ema_paced_fps = (len(fps_window) - 1) / max(1e-4, fps_window[-1] - fps_window[0])

            fidx += 1

        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass

        # Capture wall-clock end BEFORE post-run MP4 H.264 packaging so runtime FPS is exact!
        loop_wall_end = time.perf_counter()
        cap.release()

        # Finalize recorded process video (flush async writer + fast H.264 encode via FFmpeg!)
        saved_mp4: Path | None = None
        if rec_queue is not None and rec_thread is not None and rec_writer is not None:
            rec_queue.put(None)
            rec_thread.join(timeout=15.0)
            rec_writer.release()
            if sampled_cnt >= 5 and raw_rec_mp4 is not None and final_rec_mp4 is not None and raw_rec_mp4.is_file():
                self.after(0, lambda: self._set_status("Đang đóng gói video quá trình chạy (.mp4 H.264)...", 0.98))
                try:
                    cmd = [
                        "ffmpeg", "-y", "-i", str(raw_rec_mp4),
                        "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                        str(final_rec_mp4),
                    ]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    raw_rec_mp4.unlink(missing_ok=True)
                    saved_mp4 = final_rec_mp4
                except Exception:
                    raw_rec_mp4.rename(final_rec_mp4)
                    saved_mp4 = final_rec_mp4
            elif raw_rec_mp4 is not None:
                raw_rec_mp4.unlink(missing_ok=True)
        self.last_exported_mp4 = saved_mp4

        # Final summary computation
        elapsed_vid = fidx / max(1e-6, src_fps)
        total_active_wall = max(1e-4, (loop_wall_end - wall_t_start) - paused_total)
        avg_algo_fps = (court_cnt / compute_time_sec) if compute_time_sec > 1e-4 else ema_algo_fps
        avg_paced_fps = sampled_cnt / total_active_wall
        xs_arr = np.array(foot_xs, dtype=np.float64)
        ys_arr = np.array(foot_ys, dtype=np.float64)
        if len(xs_arr) >= 5:
            d_net = ys_arr - config.NET_Y_M
            front = float(np.mean(d_net < 2.23) * 100.0)
            mid = float(np.mean((d_net >= 2.23) & (d_net < 4.47)) * 100.0)
            back = float(np.mean(d_net >= 4.47) * 100.0)
            left = float(np.mean(xs_arr < 2.18) * 100.0)
            center = float(np.mean((xs_arr >= 2.18) & (xs_arr <= 3.92)) * 100.0)
            right = float(np.mean(xs_arr > 3.92) * 100.0)
            depth_str = f"{front:.1f}% / {mid:.1f}% / {back:.1f}%"
            lat_str = f"{left:.1f}% / {center:.1f}% / {right:.1f}%"
        else:
            depth_str = lat_str = "--"

        mins, secs = divmod(int(elapsed_vid), 60)
        summary = {
            "video_name": vp.name,
            "match_name": vp.stem,
            "elapsed_vid_sec": elapsed_vid,
            "duration_str": f"{mins:02d}:{secs:02d}",
            "frames_used": court_cnt,
            "avg_fps": avg_algo_fps,
            "paced_fps": avg_paced_fps,
            "total_dist_m": running_dist_m,
            "avg_speed_ms": running_dist_m / max(1.0, elapsed_vid),
            "depth_str": depth_str,
            "lat_str": lat_str,
        }
        self.latest_meta = summary

        # Export crisp 300 DPI Final Heatmap PNG automatically
        out_png = export_dir / f"{vp.stem}_heatmap_{ts_tag}.png"
        if full_acc.max() > 0:
            self._save_300dpi_heatmap(full_acc, summary, out_png)
            self.last_exported_png = out_png
        else:
            out_png = None

        self.ui_queue.put({"type": "done", "png": out_png, "mp4": saved_mp4, "summary": summary})

    def _save_300dpi_heatmap(self, full_acc: np.ndarray, summary: dict, out_png: Path) -> Path:
        ppm = config.HEATMAP_PPM
        pad_x, pad_y = config.COURT_MARGIN_X_M, config.COURT_MARGIN_Y_M
        W, L = config.COURT_WIDTH_M, config.COURT_LENGTH_M
        extent = [-pad_x, W + pad_x, L + pad_y, -pad_y]

        plt.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["axes.edgecolor"] = "#333333"
        norm_hm = hm_mod.smooth_and_normalize(full_acc, sigma_m=0.18, ppm=ppm)

        fig, ax = plt.subplots(figsize=(7.2, 7.6), layout="constrained")
        hm_mod.draw_bwf_near_half_court(ax, show_net_label=True)
        im = ax.imshow(norm_hm, extent=extent, cmap=hm_mod.HEAT_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=2)
        cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
        cbar.set_label("Mật độ hoạt động tích lũy chuẩn hóa (0 – 1)", fontsize=10)
        ax.set_title(
            f"Heatmap nửa sân VĐV gần camera ({summary['duration_str']})\n{summary['match_name']} ({summary['frames_used']:,} khung • Full CPU)",
            fontsize=11.5, fontweight="bold", pad=10,
        )
        ax.text(
            W / 2, L + 0.42,
            "Biên cuối sân gần camera (Y = 13.40 m) • Nửa sân chuẩn BWF 6.10 × 6.70 m",
            color="white", ha="center", va="center", fontsize=8.6, fontweight="bold", zorder=6,
        )
        fig.savefig(out_png, dpi=300, facecolor="white")
        plt.close(fig)
        return out_png

    # -------------------- UI QUEUE POLLING --------------------
    def _poll_ui_queue(self) -> None:
        try:
            while True:
                item = self.ui_queue.get_nowait()
                if item["type"] == "frame":
                    self._render_frame_update(item)
                elif item["type"] == "done":
                    self._on_analysis_done(item["png"], item.get("mp4"), item["summary"])
        except queue.Empty:
            pass
        self.after(18, self._poll_ui_queue)

    def _render_frame_update(self, item: dict) -> None:
        # Convert physical winfo pixels to logical CTk pixels using exact DPI scaling factor!
        dpi_scale = float(self._get_window_scaling() or 1.0)
        vw = max(320, int((self.video_box.winfo_width() / dpi_scale) - 14))
        vh = max(200, int((self.video_box.winfo_height() / dpi_scale) - 14))
        v_pil = Image.fromarray(item["vid_rgb"])
        v_pil.thumbnail((vw, vh), Image.Resampling.BILINEAR)
        v_ctk = ctk.CTkImage(light_image=v_pil, dark_image=v_pil, size=v_pil.size)
        self._cur_vid_img = v_ctk
        self.lbl_video.configure(image=v_ctk, text="")

        hw = max(200, int((self.hm_box.winfo_width() / dpi_scale) - 14))
        hh = max(200, int((self.hm_box.winfo_height() / dpi_scale) - 14))
        h_pil = Image.fromarray(item["hm_rgb"])
        h_pil.thumbnail((hw, hh), Image.Resampling.BILINEAR)
        h_ctk = ctk.CTkImage(light_image=h_pil, dark_image=h_pil, size=h_pil.size)
        self._cur_hm_img = h_ctk
        self.lbl_heatmap.configure(image=h_ctk, text="")

        # Update KPI cards (steady paced FPS + underlying Full-CPU headroom)
        paced_fps = item["paced_fps"]
        algo_fps = item["algo_fps"]
        self.kpi_fps_val.configure(text=f"{paced_fps:.1f} FPS", text_color=C_EMERALD if paced_fps >= 24.0 else C_AMBER)
        self.kpi_fps_sub.configure(text=f"✓ Ổn định Full CPU (Max {algo_fps:.0f} FPS)")

        fw = item["foot_w"]
        if fw is not None:
            wx, wy = fw
            d_net = wy - config.NET_Y_M
            zd = "Trên lưới" if d_net < 2.23 else ("Giữa sân" if d_net < 4.47 else "Cuối sân")
            zl = "Cánh trái" if wx < 2.18 else ("Trung tâm" if wx <= 3.92 else "Cánh phải")
            self.kpi_pos_val.configure(text=f"({wx:.2f}m, {wy:.2f}m)")
            self.kpi_pos_sub.configure(text=f"{zd} • {zl} ({d_net:.2f}m lưới)")

        t_cur = item["time_sec"]
        t_tot = item["duration_sec"]
        dist = item["dist_m"]
        spd = dist / max(1.0, t_cur)
        self.kpi_dist_val.configure(text=f"{dist:.1f} m")
        self.kpi_dist_sub.configure(text=f"Tốc độ di chuyển TB: {spd:.2f} m/s")

        cm, cs = divmod(int(t_cur), 60)
        tm, ts = divmod(int(t_tot), 60)
        self.kpi_frm_val.configure(text=f"{item['court_cnt']:,} khung")
        self.kpi_frm_sub.configure(text=f"Thời gian: {cm:02d}:{cs:02d} / {tm:02d}:{ts:02d}")

        rec_tag = " | REC MP4" if item.get("recording") else ""
        self._set_status(f"Đang phân tích ổn định Full CPU{rec_tag} ({cm:02d}:{cs:02d} / {tm:02d}:{ts:02d})", item["progress"])

    def _on_analysis_done(self, png_path: Path | None, mp4_path: Path | None, summary: dict) -> None:
        self.is_running = False
        self.is_paused = False
        self.btn_start.configure(state="normal")
        self.btn_pause.configure(state="disabled", text="⏸  TẠM DỪNG")
        self.btn_stop.configure(state="disabled")
        self.btn_auto_cal.configure(state="normal")
        self.btn_man_cal.configure(state="normal")
        self.sw_record_video.configure(state="normal")

        if png_path is not None and png_path.is_file():
            self._set_pill("✓  HOÀN TẤT — ĐÃ XUẤT KẾT QUẢ", "#064e3b", "#6ee7b7")
            msg = f"✓ Hoàn tất! Đã lưu Heatmap → {png_path.name}"
            if mp4_path and mp4_path.is_file():
                msg += f" & Video → {mp4_path.name}"
            self._set_status(msg, 1.0)
            if self.sw_auto_popup.get():
                FinalHeatmapModal(self, png_path, mp4_path, summary)
        else:
            self._set_pill("●  ĐÃ DỪNG", "#334155", "#cbd5e1")
            self._set_status("Đã dừng phân tích (chưa đủ dữ liệu khung hình sân chính).", 0.0)

    def _export_heatmap_manual(self) -> None:
        if self.latest_acc_grid is None or self.latest_acc_grid.max() <= 0:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy chạy phân tích trước để có dữ liệu xuất heatmap.")
            return
        save_p = filedialog.asksaveasfilename(
            title="Lưu ảnh Heatmap 300 DPI",
            defaultextension=".png",
            initialdir=str(config.RESULTS_DIR / "app_exports"),
            initialfile=f"{self.video_path.stem if self.video_path else 'badminton'}_heatmap.png",
            filetypes=[("PNG Image", "*.png")],
        )
        if save_p:
            meta = self.latest_meta or {
                "match_name": self.video_path.stem if self.video_path else "Badminton",
                "duration_str": "Live",
                "frames_used": 0,
            }
            self._save_300dpi_heatmap(self.latest_acc_grid, meta, Path(save_p))
            messagebox.showinfo("Đã lưu thành công", f"Đã xuất ảnh Heatmap 300 DPI tại:\n{save_p}")

    def _open_export_folder(self) -> None:
        out_dir = config.RESULTS_DIR / "app_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out_dir))

    def _on_close(self) -> None:
        self.stop_event.set()
        self.destroy()


def main() -> None:
    app = BadmintonAnalyticsApp()
    app.mainloop()


if __name__ == "__main__":
    main()
