"""Calibrate badminton court 4-corner Homography and build a clean static court template.

Key features:
    1. Samples candidate frames across a 10-minute broadcast video, automatically selects
       main-court camera frames (rejecting close-ups/replays via green-court HSV coverage
       + structural clustering), and computes a clean median empty-court frame (players vanish!).
    2. Detects the 4 outer doubles court corners [TL, TR, BR, BL] automatically from the
       white court lines / green court trapezoid (or accepts exact manual --corners override).
    3. Computes homography H (image px -> real BWF court meters) and H_inv (meters -> px).
    4. Renders full 16-line BWF wireframe reprojection overlay + warped top-down court image
       for visual verification of sub-pixel alignment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def green_court_score(frame_bgr: np.ndarray) -> float:
    """Estimate fraction of central-lower frame covered by green badminton court surface."""
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(0.32 * h):int(0.95 * h), int(0.10 * w):int(0.90 * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Green/teal badminton mats typically sit in H in [45, 98], S >= 45, V >= 50
    mask = cv2.inRange(hsv, (45, 45, 50), (98, 255, 255))
    return float(np.count_nonzero(mask)) / float(mask.size)


def compute_median_court_frame(video_path: Path, n_samples: int = 80) -> tuple[np.ndarray, dict]:
    """Sample frames evenly across video, keep main broadcast court shots, return median frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    indices = np.linspace(int(0.01 * total_frames), int(0.99 * total_frames), n_samples, dtype=int)
    candidates: list[tuple[float, int, np.ndarray]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        score = green_court_score(frame)
        candidates.append((score, int(idx), frame))
    cap.release()

    if not candidates:
        raise RuntimeError(f"No frames could be read from {video_path}")

    # Main court broadcast shots have the highest stable green court fraction (~0.45 - 0.78)
    scores = np.array([c[0] for c in candidates])
    top_p = float(np.percentile(scores, 80))
    keep = [c for c in candidates if c[0] >= max(0.30, top_p - 0.08)]
    if len(keep) < 5:
        keep = sorted(candidates, key=lambda x: x[0], reverse=True)[:15]

    # Secondary consistency filter: compare resized frames against initial median to drop replays
    thumbs = np.stack([cv2.resize(c[2], (160, 90)) for c in keep], axis=0).astype(np.float32)
    ref_thumb = np.median(thumbs, axis=0)
    diffs = np.mean(np.abs(thumbs - ref_thumb), axis=(1, 2, 3))
    consistent = [c[2] for c, d in zip(keep, diffs) if d < max(18.0, float(np.percentile(diffs, 70)) + 4.0)]
    if len(consistent) < 5:
        consistent = [c[2] for c in keep[:15]]

    # Use up to 25 frames for memory-friendly exact pixelwise median
    chosen = consistent[:25]
    median_frame = np.median(np.stack(chosen, axis=0), axis=0).astype(np.uint8)
    meta = {
        "video": str(video_path),
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": total_frames / fps if fps > 0 else 0.0,
        "median_frames_used": len(chosen),
        "green_score_median": green_court_score(median_frame),
    }
    return median_frame, meta


def line_intersection(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> tuple[float, float] | None:
    """Intersect two lines given by (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def fit_line_pts(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Fit an infinite line (x1, y1, x2, y2) through Nx2 points using robust L1 cv2.fitLine."""
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L1, 0, 0.01, 0.01).flatten()
    return (float(x0 - vx * 1000), float(y0 - vy * 1000), float(x0 + vx * 1000), float(y0 + vy * 1000))


def detect_court_corners_auto(median_bgr: np.ndarray) -> np.ndarray:
    """Automatically locate the 4 outer doubles court corners [TL, TR, BR, BL] on an empty court frame.

    Method:
        1. Segment the green court surface in HSV + largest connected component -> court ROI.
        2. Inside the court ROI, detect bright white line pixels via top-hat / high-V low-S threshold.
        3. Extract the outermost white line pixels along the 4 trapezoid boundaries (top, bottom,
           left, right) by scanning inward from the court hull, then fit 4 robust L1 lines and
           intersect them to obtain sub-pixel corners.
    """
    h, w = median_bgr.shape[:2]
    hsv = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2HSV)

    # 1. Green court mat mask
    green = cv2.inRange(hsv, (45, 40, 45), (98, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    green_closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    green_closed = cv2.morphologyEx(green_closed, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(green_closed)
    if num_labels <= 1:
        raise RuntimeError("Could not find green court region")
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    court_region = (labels == largest_idx).astype(np.uint8) * 255

    # Convex hull of green court gives an approximate outer boundary
    contours, _ = cv2.findContours(court_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    court_filled = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(court_filled, hull, 255)

    # 2. White court lines inside court_filled (bright + low saturation, or local white contrast)
    gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    white_hsv = cv2.inRange(hsv, (0, 0, 155), (180, 95, 255))
    white_tophat = (tophat > 22).astype(np.uint8) * 255
    white_lines = cv2.bitwise_and(cv2.bitwise_or(white_hsv, white_tophat), court_filled)
    # Remove tiny noise speckles
    white_lines = cv2.morphologyEx(white_lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Find bounding box of white line mask (with small inward margin from mat edge)
    ys, xs = np.where(white_lines > 0)
    if len(xs) < 500:
        raise RuntimeError("Not enough white court line pixels detected")

    # 3. Extract outer boundary points along rows (left/right sidelines) and columns (top/bottom baselines)
    y_min_w, y_max_w = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
    # Avoid net region (middle ~35%-55% of court height) where white net tape crosses sidelines
    left_pts, right_pts = [], []
    for y in range(int(y_min_w + 0.08 * (y_max_w - y_min_w)), int(y_max_w - 0.05 * (y_max_w - y_min_w)), 3):
        row_xs = np.where(white_lines[y] > 0)[0]
        if len(row_xs) < 10:
            continue
        # Filter out net posts sticking outside the court width by checking green court around the pixel
        lx = int(row_xs[0])
        rx = int(row_xs[-1])
        # Verify point is not far outside expected trapezoid width
        if (rx - lx) > 0.25 * w:
            left_pts.append([lx, y])
            right_pts.append([rx, y])

    # Remove outliers from left_pts and right_pts via iterative linear regression (RANSAC-like)
    def refine_side_line(pts_list: list[list[int]]) -> tuple[float, float, float, float]:
        pts = np.array(pts_list, dtype=np.float32)
        for _ in range(3):
            line = fit_line_pts(pts)
            x1, y1, x2, y2 = line
            # horizontal distance |x - x_line(y)|
            denom = (y2 - y1) if abs(y2 - y1) > 1e-6 else 1e-6
            x_pred = x1 + (pts[:, 1] - y1) * (x2 - x1) / denom
            err = np.abs(pts[:, 0] - x_pred)
            thr = max(4.0, float(np.percentile(err, 65)))
            inliers = pts[err <= thr]
            if len(inliers) >= 15:
                pts = inliers
        return fit_line_pts(pts)

    left_line = refine_side_line(left_pts)
    right_line = refine_side_line(right_pts)

    # Now scan columns strictly BETWEEN the fitted left and right sidelines to find top & bottom baselines
    def x_on_line(line: tuple[float, float, float, float], y: float) -> float:
        x1, y1, x2, y2 = line
        return x1 + (y - y1) * (x2 - x1) / ((y2 - y1) if abs(y2 - y1) > 1e-6 else 1e-6)

    top_pts, bot_pts = [], []
    x_top_l = int(x_on_line(left_line, y_min_w)) + 25
    x_top_r = int(x_on_line(right_line, y_min_w)) - 25
    for x in range(max(0, x_top_l), min(w, x_top_r), 4):
        col_ys = np.where(white_lines[:, x] > 0)[0]
        if len(col_ys) < 4:
            continue
        top_pts.append([x, int(col_ys[0])])
        bot_pts.append([x, int(col_ys[-1])])

    def refine_horiz_line(pts_list: list[list[int]], take_min: bool) -> tuple[float, float, float, float]:
        pts = np.array(pts_list, dtype=np.float32)
        # Keep cluster near the true outer baseline (ignore center-court logo or net dropouts)
        ref_y = float(np.percentile(pts[:, 1], 15 if take_min else 85))
        pts = pts[np.abs(pts[:, 1] - ref_y) < 35]
        for _ in range(3):
            line = fit_line_pts(pts)
            x1, y1, x2, y2 = line
            denom = (x2 - x1) if abs(x2 - x1) > 1e-6 else 1e-6
            y_pred = y1 + (pts[:, 0] - x1) * (y2 - y1) / denom
            err = np.abs(pts[:, 1] - y_pred)
            thr = max(3.0, float(np.percentile(err, 65)))
            inliers = pts[err <= thr]
            if len(inliers) >= 15:
                pts = inliers
        return fit_line_pts(pts)

    top_line = refine_horiz_line(top_pts, take_min=True)
    bot_line = refine_horiz_line(bot_pts, take_min=False)

    tl = line_intersection(top_line, left_line)
    tr = line_intersection(top_line, right_line)
    br = line_intersection(bot_line, right_line)
    bl = line_intersection(bot_line, left_line)
    if None in (tl, tr, br, bl):
        raise RuntimeError("Failed to intersect detected court lines")

    return np.array([tl, tr, br, bl], dtype=np.float32)


def get_bwf_court_lines_world() -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    """Return all official BWF badminton court line segments in world meters."""
    W = config.COURT_WIDTH_M
    L = config.COURT_LENGTH_M
    s = config.SINGLES_SIDE_OFFSET_M
    ny = config.NET_Y_M
    ss_far = ny - config.SHORT_SERVICE_FROM_NET_M
    ss_near = ny + config.SHORT_SERVICE_FROM_NET_M
    bs_far = config.DOUBLES_BACK_SERVICE_OFFSET_M
    bs_near = L - config.DOUBLES_BACK_SERVICE_OFFSET_M
    cx = config.CENTER_X_M

    return [
        # Outer doubles boundary
        ((0, 0), (W, 0), "outer"),
        ((0, L), (W, L), "outer"),
        ((0, 0), (0, L), "outer"),
        ((W, 0), (W, L), "outer"),
        # Singles sidelines
        ((s, 0), (s, L), "inner"),
        ((W - s, 0), (W - s, L), "inner"),
        # Doubles long service lines
        ((0, bs_far), (W, bs_far), "inner"),
        ((0, bs_near), (W, bs_near), "inner"),
        # Short service lines
        ((0, ss_far), (W, ss_far), "inner"),
        ((0, ss_near), (W, ss_near), "inner"),
        # Center service lines
        ((cx, 0), (cx, ss_far), "inner"),
        ((cx, ss_near), (cx, L), "inner"),
        # Net ground projection line
        ((0, ny), (W, ny), "net"),
    ]


def draw_reprojection_verification(
    frame_bgr: np.ndarray, corners_px: np.ndarray, H_inv: np.ndarray, out_path: Path
) -> None:
    """Reproject all official BWF lines onto the image frame to verify homography accuracy."""
    vis = frame_bgr.copy()
    for p1_w, p2_w, kind in get_bwf_court_lines_world():
        pts_w = np.array([[p1_w, p2_w]], dtype=np.float32)
        pts_img = cv2.perspectiveTransform(pts_w, H_inv)[0]
        p1 = tuple(np.round(pts_img[0]).astype(int))
        p2 = tuple(np.round(pts_img[1]).astype(int))
        color = (0, 255, 255) if kind == "outer" else ((255, 0, 255) if kind == "net" else (0, 220, 0))
        thick = 3 if kind == "outer" else 2
        cv2.line(vis, p1, p2, color, thick, cv2.LINE_AA)

    labels = ["TL (0,0)", "TR (6.1,0)", "BR (6.1,13.4)", "BL (0,13.4)"]
    for pt, lbl in zip(corners_px, labels):
        c = tuple(np.round(pt).astype(int))
        cv2.circle(vis, c, 9, (0, 0, 255), -1)
        cv2.circle(vis, c, 11, (255, 255, 255), 2)
        cv2.putText(vis, lbl, (c[0] + 12, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 94])


def draw_warped_topdown(frame_bgr: np.ndarray, H_world: np.ndarray, out_path: Path, ppm: int = 60, pad_m: float = 1.0) -> None:
    """Warp the broadcast court frame to a metric top-down view (meters -> pixels) for sanity check."""
    out_w = int((config.COURT_WIDTH_M + 2 * pad_m) * ppm)
    out_h = int((config.COURT_LENGTH_M + 2 * pad_m) * ppm)
    S = np.array([
        [ppm, 0, pad_m * ppm],
        [0, ppm, pad_m * ppm],
        [0, 0, 1.0],
    ], dtype=np.float64)
    H_px = S @ H_world
    warped = cv2.warpPerspective(frame_bgr, H_px, (out_w, out_h))
    # Draw expected BWF lines in thin cyan for pixel-level error inspection
    for p1_w, p2_w, kind in get_bwf_court_lines_world():
        p1 = (int((p1_w[0] + pad_m) * ppm), int((p1_w[1] + pad_m) * ppm))
        p2 = (int((p2_w[0] + pad_m) * ppm), int((p2_w[1] + pad_m) * ppm))
        col = (255, 255, 0) if kind != "net" else (255, 0, 255)
        cv2.line(warped, p1, p2, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), warped, [cv2.IMWRITE_JPEG_QUALITY, 94])


def parse_corners_arg(corners_str: str) -> np.ndarray:
    pairs = corners_str.strip().split(";")
    if len(pairs) != 4:
        raise ValueError("Expected 4 corners as 'x1,y1;x2,y2;x3,y3;x4,y4' (TL;TR;BR;BL)")
    pts = []
    for p in pairs:
        x, y = map(float, p.split(","))
        pts.append([x, y])
    return np.array(pts, dtype=np.float32)


def calibrate_video(video_path: Path, out_dir: Path, manual_corners: str | None = None) -> dict:
    match_name = video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    median_path = out_dir / f"{match_name}_median_court.jpg"

    if median_path.is_file() and manual_corners is not None:
        median_bgr = cv2.imread(str(median_path))
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        meta = {
            "video": str(video_path),
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": fc,
            "duration_sec": fc / fps if fps > 0 else 0.0,
            "green_score_median": green_court_score(median_bgr),
        }
    else:
        print(f"[Calib] Computing clean median court frame for {match_name}...")
        median_bgr, meta = compute_median_court_frame(video_path)
        cv2.imwrite(str(median_path), median_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

    if manual_corners:
        corners_px = parse_corners_arg(manual_corners)
        method = "manual_refined"
    else:
        corners_px = detect_court_corners_auto(median_bgr)
        method = "auto_line_intersection"

    world_pts = np.array(config.COURT_CORNERS_WORLD_M, dtype=np.float32)
    H, _ = cv2.findHomography(corners_px, world_pts, method=0)
    H_inv = np.linalg.inv(H)

    overlay_path = out_dir / f"{match_name}_corners_overlay.jpg"
    warped_path = out_dir / f"{match_name}_warped_topdown.jpg"
    draw_reprojection_verification(median_bgr, corners_px, H_inv, overlay_path)
    draw_warped_topdown(median_bgr, H, warped_path)

    # Save small grayscale reference thumbnail for fast main-camera shot filtering during 10-min tracking
    ref_small = cv2.resize(median_bgr, (160, 90))
    ref_small_path = out_dir / f"{match_name}_ref_thumb.png"
    cv2.imwrite(str(ref_small_path), ref_small)

    calib = {
        "match_name": match_name,
        "method": method,
        "video_meta": meta,
        "corners_px": corners_px.tolist(),
        "corners_world_m": config.COURT_CORNERS_WORLD_M,
        "H_img_to_world": H.tolist(),
        "H_world_to_img": H_inv.tolist(),
        "median_court_path": str(median_path),
        "ref_thumb_path": str(ref_small_path),
        "overlay_path": str(overlay_path),
        "warped_path": str(warped_path),
    }
    json_path = out_dir / f"{match_name}_calibration.json"
    json_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(f"[Calib] {match_name} corners ({method}): {np.round(corners_px, 1).tolist()}")
    print(f"[Calib] Saved overlay -> {overlay_path}")
    print(f"[Calib] Saved warped  -> {warped_path}")
    return calib


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate badminton court 4-corner Homography")
    parser.add_argument("--video", type=Path, help="Single video to calibrate (omit for all self_match videos)")
    parser.add_argument("--corners", type=str, default=None, help="Manual corners 'x1,y1;x2,y2;x3,y3;x4,y4' (TL;TR;BR;BL)")
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "calibration")
    args = parser.parse_args()

    if args.video:
        calibrate_video(args.video, args.out_dir, args.corners)
    else:
        videos = [
            config.VIDEOS_DIR / "train" / "self_match_001.mp4",
            config.VIDEOS_DIR / "train" / "self_match_002.mp4",
            config.VIDEOS_DIR / "validation" / "self_match_003.mp4",
        ]
        for vp in videos:
            if vp.is_file():
                calibrate_video(vp, args.out_dir)


if __name__ == "__main__":
    main()
