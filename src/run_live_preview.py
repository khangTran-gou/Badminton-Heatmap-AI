"""Interactive Live Preview (100% FULL CPU >= 24 FPS) — Near Half-Court Whole-Body Heatmap.

Designed for direct 1-click execution in VS Code (F5 or Run button):
    - Opens a live 1280x720 window displaying the Near Player whole-body segmentation mask
      on the left and the real-time growing 2D BWF Near Half-Court Heatmap (6.10m x 6.70m) on the right.
    - Uses 3D orthographic vertical shadow projection onto z=0 so the heatmap accurately tracks
      the player's full body footprint without z>0 forward parallax distortion toward the net.
    - When the video finishes (or when you press F to finish early), automatically saves a
      high-resolution 300 DPI final heatmap PNG AND displays the Final Heatmap screen!
    - Controls:
        * SPACE : Pause / Resume
        * R     : Reset heatmap accumulation
        * F     : Finish now & export final 300 DPI heatmap immediately
        * Q/ESC : Quit & export final 300 DPI heatmap
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

track_mod = import_module("04_track_and_project")
hm_mod = import_module("05_generate_heatmaps")
demo_mod = import_module("06_make_demo_video")


def export_final_heatmap_png(
    full_acc_grid: np.ndarray,
    ppm: int,
    pad_x: float,
    pad_y: float,
    match_label: str,
    elapsed_video_sec: float,
    frames_used: int,
    out_png: Path,
) -> Path:
    """Render and save a clean 300 DPI final Near Half-Court Heatmap PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    W = config.COURT_WIDTH_M
    L = config.COURT_LENGTH_M
    extent = [-pad_x, W + pad_x, L + pad_y, -pad_y]

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"
    norm_hm = hm_mod.smooth_and_normalize(full_acc_grid, sigma_m=0.18, ppm=ppm)

    fig, ax = plt.subplots(figsize=(7.2, 7.6), layout="constrained")
    hm_mod.draw_bwf_near_half_court(ax, show_net_label=True)
    im = ax.imshow(norm_hm, extent=extent, cmap=hm_mod.HEAT_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Mật độ hoạt động chuẩn hóa (0 – 1)", fontsize=10)
    mins, secs = divmod(int(elapsed_video_sec), 60)
    ax.set_title(
        f"Heatmap cuối cùng — Nửa sân VĐV gần camera ({mins:02d}:{secs:02d})\n{match_label} ({frames_used:,} khung)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        W / 2, L + 0.42,
        "Biên cuối sân gần camera (Y = 13.40 m) • Nửa sân chuẩn BWF 6.10 × 6.70 m",
        color="white", ha="center", va="center", fontsize=8.6, fontweight="bold", zorder=6,
    )
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    return out_png


def show_final_heatmap_window(final_png: Path, elapsed_video_sec: float, frames_used: int, avg_cpu_fps: float) -> None:
    """Display the exported final heatmap inside the OpenCV window until the user presses any key."""
    out_w, out_h = 1280, 720
    canvas = np.full((out_h, out_w, 3), (24, 30, 34), dtype=np.uint8)
    hm_img = cv2.imread(str(final_png))
    if hm_img is not None:
        scale = min((out_h - 60) / hm_img.shape[0], (out_w // 2 + 40) / hm_img.shape[1])
        nw, nh = int(hm_img.shape[1] * scale), int(hm_img.shape[0] * scale)
        hm_res = cv2.resize(hm_img, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = 36
        y0 = (out_h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = hm_res

    mins, secs = divmod(int(elapsed_video_sec), 60)
    tx = out_w // 2 + 55
    lines = [
        ("FINAL NEAR HALF-COURT HEATMAP", 0.85, (80, 235, 255), 2),
        ("Completed - Exported 300 DPI PNG", 0.62, (140, 235, 140), 2),
        ("", 0.5, (255, 255, 255), 1),
        (f"Duration analyzed : {mins:02d}:{secs:02d}", 0.58, (235, 240, 235), 1),
        (f"Main-court frames : {frames_used:,}", 0.58, (235, 240, 235), 1),
        (f"Average CPU speed : {avg_cpu_fps:.1f} FPS (100% CPU)", 0.58, (235, 240, 235), 1),
        ("Court mode        : Near Half (6.10 x 6.70 m)", 0.58, (235, 240, 235), 1),
        ("Projection        : Whole-Body Shadow (z = 0)", 0.58, (235, 240, 235), 1),
        ("", 0.5, (255, 255, 255), 1),
        (f"Saved to:", 0.54, (180, 220, 255), 1),
        (str(final_png.name), 0.52, (255, 230, 120), 1),
        ("", 0.5, (255, 255, 255), 1),
        ("Press ANY KEY to close window...", 0.60, (120, 240, 180), 2),
    ]
    cy = 115
    for text, fscale, col, thick in lines:
        if text:
            cv2.putText(canvas, text, (tx, cy), cv2.FONT_HERSHEY_SIMPLEX, fscale, col, thick, cv2.LINE_AA)
        cy += 42

    win = "Final Near Half-Court Heatmap (Press any key to close)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, out_w, out_h)
    cv2.imshow(win, canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_live_preview(
    video_path: Path,
    calib_path: Path,
    weights_path: Path,
    target_fps: float = 24.0,
    max_minutes: float = 10.0,
    out_heatmap: Path | None = None,
) -> None:
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    match_name = calib["match_name"]
    H = np.array(calib["H_img_to_world"], dtype=np.float64)
    H_inv = np.array(calib["H_world_to_img"], dtype=np.float64)
    ref_p = config.resolve_asset_path(calib.get("ref_thumb_path"), calib_path.parent)
    ref_thumb = cv2.imread(str(ref_p)) if (ref_p and ref_p.is_file()) else None
    ref_green = float(calib["video_meta"]["green_score_median"])

    if out_heatmap is None:
        out_heatmap = config.RESULTS_DIR / "heatmaps" / f"{match_name}_live_final_heatmap.png"

    near_corners_w = np.array([
        [0.0, config.NET_Y_M],
        [config.COURT_WIDTH_M, config.NET_Y_M],
        [config.COURT_WIDTH_M, config.COURT_LENGTH_M],
        [0.0, config.COURT_LENGTH_M],
    ], dtype=np.float32)
    near_corners_px = track_mod.project_points(near_corners_w, H_inv)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frame_idx = min(total_frames, int(round(max_minutes * 60.0 * src_fps)))

    print("[Live Preview] Loading Pure-PyTorch MobileV3Small-UNet on 100% FULL CPU...")
    model, work_w, work_h = track_mod.load_cpu_model(weights_path)
    scale_x, scale_y = full_w / float(work_w), full_h / float(work_h)
    roi_work = track_mod.build_court_roi_mask_work(H_inv, full_w, full_h, work_w, work_h)
    court_y_pts = track_mod.project_points(
        np.array(
            [[config.CENTER_X_M, 0.0], [config.CENTER_X_M, config.NET_Y_M], [config.CENTER_X_M, config.COURT_LENGTH_M]],
            dtype=np.float32,
        ),
        H_inv,
    )
    y_far_base_work = int(round(court_y_pts[0, 1] / scale_y))
    net_y_work = int(round(court_y_pts[1, 1] / scale_y))
    near_base_y_work = int(round(court_y_pts[2, 1] / scale_y))

    left_w, right_w, out_h = 880, 400, 720
    court_bg, geom = demo_mod.build_near_half_court_canvas(right_w, out_h)
    acc_grid_panel = np.zeros((geom["court_px_h"], geom["court_px_w"]), dtype=np.float64)

    # High-res 50 px/m grid for exporting crisp 300 DPI final heatmap at end of video
    ppm = config.HEATMAP_PPM
    pad_x, pad_y = config.COURT_MARGIN_X_M, config.COURT_MARGIN_Y_M
    grid_w = int(round((config.COURT_WIDTH_M + 2 * pad_x) * ppm))
    grid_h = int(round((config.COURT_LENGTH_M + 2 * pad_y) * ppm))
    full_acc_grid = np.zeros((grid_h, grid_w), dtype=np.float64)

    # Use pure ASCII in OpenCV Windows window title to avoid ANSI garbling
    win_name = "Badminton Near Half-Court Heatmap - 100% FULL CPU (>= 24 FPS) [SPACE: Pause | F: Final Heatmap | R: Reset | Q: Quit]"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, left_w + right_w, out_h)

    paused = False
    show_court_box = False
    fidx = 0
    frames_used = 0
    ema_fps = 65.0
    fps_samples: list[float] = []
    frame_interval = 1.0 / max(1.0, target_fps)

    print("[Live Preview] Running! Controls: SPACE=Pause, F=Export Final Heatmap now, R=Reset, Q/ESC=Quit & Export.")
    while fidx < max_frame_idx:
        if not paused:
            loop_t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break  # Reached end of video -> export final heatmap!

            is_court, _, _ = track_mod.is_main_court_frame(frame, ref_thumb, ref_green)
            near_det = None
            if is_court:
                t0 = time.perf_counter()
                prob_work = track_mod.predict_whole_body_prob_cpu(model, frame, work_w, work_h)
                near_det = track_mod.extract_near_player_from_prob(
                    prob_work, roi_work, H, net_y_work, scale_x, scale_y,
                    prob_thresh=0.50, alpha=3.0, extract_contours=True,
                    y_far_base_work=y_far_base_work, near_base_y_work=near_base_y_work,
                )
                cur_fps = 1.0 / max(1e-4, time.perf_counter() - t0)
                ema_fps = 0.85 * ema_fps + 0.15 * cur_fps
                fps_samples.append(cur_fps)
                frames_used += 1

                if near_det is not None:
                    pts_w = near_det["body_shadow_pts_w"]
                    wts = near_det["weighted_body_weights"]
                    # Update live display panel grid
                    gx = np.floor((pts_w[:, 0] + geom["pad_x_m"]) * geom["ppm"]).astype(np.int32)
                    gy = np.floor((pts_w[:, 1] - geom["y_world_origin"]) * geom["ppm"]).astype(np.int32)
                    valid = (gx >= 0) & (gx < geom["court_px_w"]) & (gy >= 0) & (gy < geom["court_px_h"])
                    np.add.at(acc_grid_panel, (gy[valid], gx[valid]), wts[valid])

                    # Update high-res 300 DPI export grid
                    fgx, fgy, fvalid = track_mod.world_to_grid(pts_w, ppm, pad_x, pad_y, grid_w, grid_h)
                    np.add.at(full_acc_grid, (fgy, fgx), wts[fvalid])

            left = demo_mod.draw_broadcast_overlay(
                frame, near_corners_px, near_det, fidx / src_fps, "Live Full-CPU", ema_fps, left_w, out_h,
                show_court_box=show_court_box,
            )
            foot_w = near_det["foot_world"] if near_det is not None else None
            right = demo_mod.render_live_heatmap_panel(court_bg, geom, acc_grid_panel, foot_w, ema_fps, frames_used)
            cv2.imshow(win_name, np.hstack([left, right]))
            fidx += 1

            elapsed = time.perf_counter() - loop_t0
            wait_ms = max(1, int((frame_interval - elapsed) * 1000))
        else:
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), ord("Q"), ord("f"), ord("F"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if key in (ord("c"), ord("C")):
            show_court_box = not show_court_box
        if key in (ord("r"), ord("R")):
            acc_grid_panel.fill(0.0)
            full_acc_grid.fill(0.0)
            frames_used = 0

    cap.release()
    cv2.destroyAllWindows()

    # Always export & show the crisp 300 DPI Final Heatmap when video ends (or user finishes)
    if frames_used > 0 and full_acc_grid.max() > 0:
        elapsed_video_sec = fidx / src_fps
        avg_fps = float(np.mean(fps_samples)) if fps_samples else ema_fps
        saved_png = export_final_heatmap_png(
            full_acc_grid, ppm, pad_x, pad_y,
            match_label=match_name,
            elapsed_video_sec=elapsed_video_sec,
            frames_used=frames_used,
            out_png=out_heatmap,
        )
        print(f"\n[Live Preview] Exported final 300 DPI Near Half-Court Heatmap -> {saved_png}")
        show_final_heatmap_window(saved_png, elapsed_video_sec, frames_used, avg_fps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 24 FPS Full-CPU Near Half-Court Heatmap Viewer + Final Export")
    parser.add_argument("--video", type=Path, default=config.VIDEOS_DIR / "validation" / "self_match_003.mp4")
    parser.add_argument("--calib", type=Path, default=config.RESULTS_DIR / "calibration" / "self_match_003_calibration.json")
    parser.add_argument("--weights", type=Path, default=config.BEST_UNET_WEIGHTS)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    parser.add_argument("--output-heatmap", type=Path, default=None)
    args = parser.parse_args()
    run_live_preview(args.video, args.calib, args.weights, args.fps, args.max_minutes, args.output_heatmap)


if __name__ == "__main__":
    main()
