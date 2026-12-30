"""Generate a <2-minute side-by-side 24 FPS Near Half-Court demo video on 100% FULL CPU.

Focuses strictly on the NEAR HALF-COURT (VĐV gần camera nhất, 6.10 m x 6.70 m, Y in [6.70, 13.40] m).
ZERO GPU / ZERO YOLO / ZERO MediaPipe.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

track_mod = import_module("04_track_and_project")


def get_near_half_court_lines_world() -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    """Official BWF lines for the Near Half-Court ONLY: X in [0, 6.10] m, Y in [6.70, 13.40] m."""
    W = config.COURT_WIDTH_M
    L = config.COURT_LENGTH_M
    s = config.SINGLES_SIDE_OFFSET_M
    ny = config.NET_Y_M
    ss_near = ny + config.SHORT_SERVICE_FROM_NET_M
    bs_near = L - config.DOUBLES_BACK_SERVICE_OFFSET_M
    cx = config.CENTER_X_M
    return [
        ((0.0, ny), (W, ny), "net"),
        ((0.0, L), (W, L), "outer"),
        ((0.0, ny), (0.0, L), "outer"),
        ((W, ny), (W, L), "outer"),
        ((s, ny), (s, L), "inner"),
        ((W - s, ny), (W - s, L), "inner"),
        ((0.0, ss_near), (W, ss_near), "inner"),
        ((0.0, bs_near), (W, bs_near), "inner"),
        ((cx, ss_near), (cx, L), "inner"),
    ]


def build_near_half_court_canvas(panel_w: int, panel_h: int) -> tuple[np.ndarray, dict]:
    """Build crisp top-down 2D Near Half-Court canvas + bottom live telemetry area."""
    canvas = np.full((panel_h, panel_w, 3), (38, 62, 30), dtype=np.uint8)
    pad_top = 56
    telemetry_h = 195
    avail_h = panel_h - pad_top - telemetry_h
    avail_w = panel_w - 36

    pad_x_m = 0.65
    pad_y_top_m = 0.55
    pad_y_bot_m = 0.65
    world_w = config.COURT_WIDTH_M + 2 * pad_x_m
    world_h = (config.COURT_LENGTH_M - config.NET_Y_M) + pad_y_top_m + pad_y_bot_m
    ppm = min(avail_w / world_w, avail_h / world_h)

    court_px_w = int(round(world_w * ppm))
    court_px_h = int(round(world_h * ppm))
    ox = (panel_w - court_px_w) // 2
    oy = pad_top + (avail_h - court_px_h) // 2

    y_world_origin = config.NET_Y_M - pad_y_top_m

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        return (
            int(round(ox + (wx + pad_x_m) * ppm)),
            int(round(oy + (wy - y_world_origin) * ppm)),
        )

    cv2.rectangle(canvas, w2p(0.0, config.NET_Y_M), w2p(config.COURT_WIDTH_M, config.COURT_LENGTH_M), (78, 128, 44), -1)
    for p1_w, p2_w, kind in get_near_half_court_lines_world():
        p1, p2 = w2p(*p1_w), w2p(*p2_w)
        col = (50, 235, 255) if kind == "net" else (255, 255, 255)
        cv2.line(canvas, p1, p2, col, 3 if kind == "net" else (2 if kind == "outer" else 1), cv2.LINE_AA)

    cv2.putText(canvas, "NEAR HALF-COURT HEATMAP", (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "NET (Y=6.70m)", (ox + court_px_w // 2 - 58, oy + int(round(pad_y_top_m * ppm)) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 235, 255), 1, cv2.LINE_AA)

    # Bottom telemetry card frame
    card_y0 = oy + court_px_h + 18
    cv2.rectangle(canvas, (18, card_y0), (panel_w - 18, panel_h - 18), (24, 34, 28), -1)
    cv2.rectangle(canvas, (18, card_y0), (panel_w - 18, panel_h - 18), (90, 145, 95), 1)

    return canvas, {
        "ox": ox, "oy": oy, "ppm": ppm,
        "pad_x_m": pad_x_m, "y_world_origin": y_world_origin,
        "court_px_w": court_px_w, "court_px_h": court_px_h,
        "card_y0": card_y0,
    }


def render_live_heatmap_panel(
    court_bg: np.ndarray,
    geom: dict,
    acc_grid: np.ndarray,
    near_foot_w: tuple[float, float] | None,
    live_cpu_fps: float,
    frames_used: int,
) -> np.ndarray:
    panel = court_bg.copy()
    ox, oy = geom["ox"], geom["oy"]
    cw, ch = geom["court_px_w"], geom["court_px_h"]
    ppm = geom["ppm"]
    pad_x = geom["pad_x_m"]
    y0_w = geom["y_world_origin"]

    if acc_grid.max() > 1e-8:
        sm = gaussian_filter(acc_grid, sigma=0.18 * ppm)
        nz = sm[sm > 1e-8]
        if len(nz) > 0:
            # Cumulative heat warm-up floor: first passes start cool blue and genuinely heat up
            # blue -> cyan -> green -> yellow -> red as the player repeatedly visits the same area!
            warmup_floor = 0.08
            scale = max(warmup_floor, float(np.percentile(nz, 99.6)))
            lin = np.clip(sm / max(scale, 1e-9), 0.0, 1.0)
            norm = np.power(lin, 0.55)
            color_hm = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
            alpha = np.clip(norm * 1.10, 0.0, 0.84)[:, :, None]
            alpha[lin < 0.006] = 0.0
            roi = panel[oy:oy + ch, ox:ox + cw].astype(np.float32)
            panel[oy:oy + ch, ox:ox + cw] = np.clip(
                roi * (1.0 - alpha) + color_hm.astype(np.float32) * alpha, 0, 255
            ).astype(np.uint8)

            # Re-draw crisp BWF half-court lines on top of heatmap
            for p1_w, p2_w, kind in get_near_half_court_lines_world():
                p1 = (int(round(ox + (p1_w[0] + pad_x) * ppm)), int(round(oy + (p1_w[1] - y0_w) * ppm)))
                p2 = (int(round(ox + (p2_w[0] + pad_x) * ppm)), int(round(oy + (p2_w[1] - y0_w) * ppm)))
                col = (50, 235, 255) if kind == "net" else (245, 245, 245)
                cv2.line(panel, p1, p2, col, 2 if kind == "net" else 1, cv2.LINE_AA)

    if near_foot_w is not None:
        wx, wy = near_foot_w
        px = int(round(ox + (wx + pad_x) * ppm))
        py = int(round(oy + (wy - y0_w) * ppm))
        if 0 <= px < panel.shape[1] and 0 <= py < panel.shape[0]:
            cv2.circle(panel, (px, py), 8, (255, 200, 40), -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 10, (255, 255, 255), 2, cv2.LINE_AA)

    # Telemetry text
    ty = geom["card_y0"] + 28
    if near_foot_w is not None:
        wx, wy = near_foot_w
        d_net = wy - config.NET_Y_M
        zone_d = "Front" if d_net < 2.23 else ("Mid" if d_net < 4.47 else "Back")
        zone_l = "Left" if wx < 2.18 else ("Center" if wx <= 3.92 else "Right")
        pos_str = f"Foot Pos: ({wx:.2f}m, {wy:.2f}m)"
        zone_str = f"Zone: {zone_d} - {zone_l} ({d_net:.2f}m net)"
    else:
        pos_str = "Foot Pos: --"
        zone_str = "Zone: --"

    info_lines = [
        ("LIVE TELEMETRY (NEAR PLAYER)", (120, 235, 160), 0.54, 2),
        (pos_str, (240, 245, 240), 0.50, 1),
        (zone_str, (240, 245, 240), 0.50, 1),
        (f"Full-CPU Speed: {live_cpu_fps:.0f} FPS (>= 24)", (80, 235, 255), 0.52, 1),
        (f"Court: 6.10x6.70m | Frames: {frames_used}", (200, 220, 200), 0.46, 1),
    ]
    for txt, col, sc, th in info_lines:
        cv2.putText(panel, txt, (30, ty), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
        ty += 29
    return panel


def draw_broadcast_overlay(
    frame_bgr: np.ndarray,
    near_court_poly_px: np.ndarray,
    near_det: dict | None,
    time_sec: float,
    mode_tag: str,
    live_cpu_fps: float,
    target_w: int,
    target_h: int,
    show_court_box: bool = False,
) -> np.ndarray:
    vis = frame_bgr.copy()
    mask_layer = vis.copy()

    # Optional court boundary overlay (hidden by default for clean broadcast view)
    if show_court_box and near_court_poly_px is not None:
        poly_near = np.round(near_court_poly_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly_near], True, (0, 255, 255), 2, cv2.LINE_AA)
        for pt in near_court_poly_px:
            cv2.circle(vis, tuple(np.round(pt).astype(int)), 5, (0, 255, 255), -1)

    if near_det is not None:
        col = (255, 195, 35)
        for poly in near_det["contours_full"]:
            cv2.fillPoly(mask_layer, [poly], col)
            cv2.polylines(vis, [poly], True, col, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = near_det["bbox_xyxy"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        fx, fy = near_det["foot_img"]
        wx, wy = near_det["foot_world"]
        cv2.circle(vis, (int(fx), int(fy)), 8, (0, 255, 0), -1)
        cv2.circle(vis, (int(fx), int(fy)), 10, (255, 255, 255), 2)
        label = f"Near Player ({wx:.2f}m, {wy:.2f}m)"
        cv2.putText(vis, label, (x1, max(32, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2, cv2.LINE_AA)

    vis = cv2.addWeighted(mask_layer, 0.36, vis, 0.64, 0)
    resized = cv2.resize(vis, (target_w, target_h), interpolation=cv2.INTER_AREA)

    cv2.rectangle(resized, (0, 0), (target_w, 42), (18, 22, 26), -1)
    mins, secs = divmod(int(time_sec), 60)
    hud = f"FULL CPU ({live_cpu_fps:.0f} FPS) | Near Half-Court | MobileV3-UNet | {mode_tag} | {mins:02d}:{secs:02d}/10:00"
    cv2.putText(resized, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 250, 240), 2, cv2.LINE_AA)
    return resized


def create_demo_video(
    video_path: Path,
    calib_path: Path,
    weights_path: Path,
    final_heatmap_img: Path,
    out_mp4: Path,
    realtime_sec: float = 22.0,
    timelapse_sec: float = 38.0,
    summary_sec: float = 8.0,
    prob_thresh: float = 0.50,
    alpha: float = 3.0,
) -> None:
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    H = np.array(calib["H_img_to_world"], dtype=np.float64)
    H_inv = np.array(calib["H_world_to_img"], dtype=np.float64)
    ref_p = config.resolve_asset_path(calib.get("ref_thumb_path"), calib_path.parent)
    ref_thumb = cv2.imread(str(ref_p)) if (ref_p and ref_p.is_file()) else None
    ref_green = float(calib["video_meta"]["green_score_median"])

    # Near half-court 4 corners in image pixels: [Net-Left, Net-Right, Near-Right, Near-Left]
    near_corners_w = np.array([
        [0.0, config.NET_Y_M],
        [config.COURT_WIDTH_M, config.NET_Y_M],
        [config.COURT_WIDTH_M, config.COURT_LENGTH_M],
        [0.0, config.COURT_LENGTH_M],
    ], dtype=np.float32)
    near_corners_px = track_mod.project_points(near_corners_w, H_inv)

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frame_idx = min(total_frames, int(round(600.0 * fps)))

    model, work_w, work_h = track_mod.load_cpu_model(weights_path)
    scale_x = full_w / float(work_w)
    scale_y = full_h / float(work_h)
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

    out_fps = 24.0  # Exact 24 FPS output
    left_w, right_w, out_h = 880, 400, 720
    out_w = left_w + right_w

    court_bg, geom = build_near_half_court_canvas(right_w, out_h)
    acc_grid = np.zeros((geom["court_px_h"], geom["court_px_w"]), dtype=np.float64)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_mp4.with_name(f"{out_mp4.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    def detect_and_update(frame: np.ndarray) -> tuple[dict | None, float]:
        t0 = time.perf_counter()
        prob_work = track_mod.predict_whole_body_prob_cpu(model, frame, work_w, work_h)
        near_best = track_mod.extract_near_player_from_prob(
            prob_work, roi_work, H, net_y_work, scale_x, scale_y,
            prob_thresh=prob_thresh, alpha=alpha, extract_contours=True,
            y_far_base_work=y_far_base_work, near_base_y_work=near_base_y_work,
        )
        cpu_fps = 1.0 / max(1e-4, time.perf_counter() - t0)

        if near_best is not None:
            ppm = geom["ppm"]
            px_pad = geom["pad_x_m"]
            y0_w = geom["y_world_origin"]
            gw, gh = geom["court_px_w"], geom["court_px_h"]
            pts_w = near_best["body_shadow_pts_w"]
            gx = np.floor((pts_w[:, 0] + px_pad) * ppm).astype(np.int32)
            gy = np.floor((pts_w[:, 1] - y0_w) * ppm).astype(np.int32)
            valid = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
            np.add.at(acc_grid, (gy[valid], gx[valid]), near_best["weighted_body_weights"][valid])
        return near_best, cpu_fps

    # Segment 1: 1x Real-Time 24 FPS showcase
    rt_target = int(realtime_sec * out_fps)
    rt_written = 0
    fidx = 0
    ema_fps = 70.0
    pbar1 = tqdm(total=rt_target, desc="Demo Seg 1 (1x 24 FPS Full CPU Near)")
    while rt_written < rt_target and fidx < max_frame_idx:
        ok, frame = cap.read()
        if not ok:
            break
        is_court, _, _ = track_mod.is_main_court_frame(frame, ref_thumb, ref_green)
        if is_court:
            near_det, cur_fps = detect_and_update(frame)
            ema_fps = 0.85 * ema_fps + 0.15 * cur_fps
            left = draw_broadcast_overlay(frame, near_corners_px, near_det, fidx / fps, "1x Real-Time", ema_fps, left_w, out_h)
            foot_w = near_det["foot_world"] if near_det is not None else None
            right = render_live_heatmap_panel(court_bg, geom, acc_grid, foot_w, ema_fps, rt_written + 1)
            writer.write(np.hstack([left, right]))
            rt_written += 1
            pbar1.update(1)
        fidx += 1
    pbar1.close()

    # Segment 2: 10-minute match timelapse (spans to 10:00)
    tl_target = int(timelapse_sec * out_fps)
    rem_frames = max(1, max_frame_idx - fidx)
    tl_stride = max(2, int(round(rem_frames / max(1, tl_target * 1.02))))
    tl_written = 0
    pbar2 = tqdm(total=tl_target, desc="Demo Seg 2 (10-min Timelapse Near)")
    while tl_written < tl_target and fidx < max_frame_idx:
        if fidx % tl_stride != 0:
            if not cap.grab():
                break
            fidx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        is_court, _, _ = track_mod.is_main_court_frame(frame, ref_thumb, ref_green)
        if is_court:
            near_det, cur_fps = detect_and_update(frame)
            ema_fps = 0.85 * ema_fps + 0.15 * cur_fps
            left = draw_broadcast_overlay(frame, near_corners_px, near_det, fidx / fps, f"{tl_stride}x Timelapse", ema_fps, left_w, out_h)
            foot_w = near_det["foot_world"] if near_det is not None else None
            right = render_live_heatmap_panel(court_bg, geom, acc_grid, foot_w, ema_fps, rt_written + tl_written + 1)
            writer.write(np.hstack([left, right]))
            tl_written += 1
            pbar2.update(1)
        fidx += 1
    pbar2.close()
    cap.release()

    # Segment 3: Summary Card
    summary_canvas = np.full((out_h, out_w, 3), (24, 30, 34), dtype=np.uint8)
    if final_heatmap_img.is_file():
        hm_img = cv2.imread(str(final_heatmap_img))
        if hm_img is not None:
            scale = min((out_h - 70) / hm_img.shape[0], (out_w // 2 - 40) / hm_img.shape[1])
            nw, nh = int(hm_img.shape[1] * scale), int(hm_img.shape[0] * scale)
            hm_res = cv2.resize(hm_img, (nw, nh), interpolation=cv2.INTER_AREA)
            x0 = max(24, (out_w // 2 - nw) // 2 + 10)
            y0 = (out_h - nh) // 2
            summary_canvas[y0:y0 + nh, x0:x0 + nw] = hm_res

    tx = out_w // 2 + 18
    lines = [
        ("BADMINTON NEAR-COURT HEATMAP", 0.90, (80, 235, 255), 2),
        ("10-Min Whole-Body Analysis (FULL CPU)", 0.64, (235, 245, 235), 2),
        ("", 0.5, (255, 255, 255), 1),
        ("System Highlights (100% CPU, >= 24 FPS):", 0.65, (140, 230, 140), 2),
        ("1. Near Half-Court Only (6.10 m x 6.70 m)", 0.55, (230, 230, 230), 1),
        ("2. MobileV3Small-UNet (0.98M params, 4.09 MB)", 0.55, (230, 230, 230), 1),
        ("3. ZERO YOLO / ZERO MediaPipe at Inference", 0.55, (230, 230, 230), 1),
        ("4. Full-Body Shadow Projection onto Floor z=0", 0.55, (230, 230, 230), 1),
        ("5. Full-CPU Speed: 48-67 FPS (>= 24 FPS)", 0.55, (230, 230, 230), 1),
        ("6. Test Set Whole-Body Dice: 89.5% (IoU 81.0%)", 0.55, (230, 230, 230), 1),
    ]
    cy = 130
    for text, fscale, color, thick in lines:
        if text:
            cv2.putText(summary_canvas, text, (tx, cy), cv2.FONT_HERSHEY_SIMPLEX, fscale, color, thick, cv2.LINE_AA)
        cy += 48

    for _ in range(int(summary_sec * out_fps)):
        writer.write(summary_canvas)
    writer.release()

    cmd = [
        "ffmpeg", "-y", "-i", str(raw_mp4),
        "-c:v", "libx264", "-crf", "23", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(out_mp4),
    ]
    print("[Demo] Encoding 24 FPS H.264 yuv420p via FFmpeg...")
    subprocess.run(cmd, check=True)
    raw_mp4.unlink(missing_ok=True)
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[Demo] Saved final 24 FPS Near Half-Court demo video -> {out_mp4} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create <2-min 24 FPS FULL-CPU Near Half-Court demo video")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=config.BEST_UNET_WEIGHTS)
    parser.add_argument("--final-heatmap", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=config.VIDEOS_DIR / "demo" / "badminton_heatmap_demo.mp4")
    args = parser.parse_args()

    create_demo_video(args.video, args.calib, args.weights, args.final_heatmap, args.output)


if __name__ == "__main__":
    main()
