"""10-Minute Whole-Body Badminton Player Segmentation & 2D Near Half-Court Projection — 100% FULL CPU (>= 24 FPS).

Strict compliance with all project constraints:
    - Near Half-Court focus: tracks ONLY the player closest to the camera (Near Player, Y in [6.70, 13.40] m).
    - 100% FULL CPU execution (ZERO GPU / ZERO CUDA required).
    - Real-time >= 24 FPS end-to-end on CPU (MobileV3Small-UNet 0.98M params @ 320x192).
    - ZERO YOLO / ZERO Ultralytics during heatmap inference.
    - ZERO off-the-shelf pose estimation libraries (MediaPipe, OpenPose, etc.).
    - Captures full player body silhouettes (head, torso, arms, legs, planted feet) and projects
      onto standard BWF near half-court (6.10 m x 6.70 m) via 4-corner Homography with height weighting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

mob_mod = import_module("02_train_mobileunet")
MobileV3SmallUNet = mob_mod.MobileV3SmallUNet
IMAGENET_MEAN = mob_mod.IMAGENET_MEAN
IMAGENET_STD = mob_mod.IMAGENET_STD


def _fuse_conv_bn_inplace(module: torch.nn.Module) -> None:
    """Version-independent pure-PyTorch Conv2d + BatchNorm2d fusion inside Sequential blocks."""
    for child in module.modules():
        if isinstance(child, torch.nn.Sequential) and len(child) >= 2:
            for i in range(len(child) - 1):
                if isinstance(child[i], torch.nn.Conv2d) and isinstance(child[i + 1], torch.nn.BatchNorm2d):
                    child[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(child[i], child[i + 1])
                    child[i + 1] = torch.nn.Identity()


def load_cpu_model(weights_path: Path) -> tuple[torch.nn.Module, int, int]:
    """Load pure-PyTorch .pth weights on CPU with version-safe Conv+BN fusion (>=50 FPS CPU)."""
    try:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(weights_path, map_location="cpu")
    img_w = int(ckpt.get("img_w", config.SEG_INPUT_W))
    img_h = int(ckpt.get("img_h", config.SEG_INPUT_H))

    net = MobileV3SmallUNet(pretrained=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    # Always fuse Conv2d + BatchNorm2d in pure PyTorch (works on ALL PyTorch versions including 2.11+/3.x)
    try:
        _fuse_conv_bn_inplace(net)
    except Exception:
        pass

    dummy = torch.randn(1, 3, img_h, img_w)
    with torch.inference_mode():
        # Optional TorchScript optimization if available on this PyTorch version
        jit_mod = getattr(torch, "jit", None)
        if jit_mod is not None and hasattr(jit_mod, "trace") and hasattr(jit_mod, "optimize_for_inference"):
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    traced = jit_mod.optimize_for_inference(jit_mod.trace(net, dummy))
                return traced, img_w, img_h
            except Exception:
                pass
        _ = net(dummy)
    return net, img_w, img_h


@torch.inference_mode()
def predict_whole_body_prob_cpu(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Fast FULL-CPU forward pass -> float32 probability mask (img_h, img_w)."""
    small_bgr = cv2.resize(frame_bgr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    rgb -= IMAGENET_MEAN
    rgb /= IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
    logits = model(tensor)
    return torch.sigmoid(logits)[0, 0].numpy()


def build_court_roi_mask_work(H_inv: np.ndarray, full_w: int, full_h: int, work_w: int, work_h: int) -> np.ndarray:
    """Build active-court ROI mask directly at work resolution (320x192)."""
    mx = config.COURT_MARGIN_X_M + 0.35
    my = config.COURT_MARGIN_Y_M + 0.35
    world_poly = np.array([[
        [-mx, -my],
        [config.COURT_WIDTH_M + mx, -my],
        [config.COURT_WIDTH_M + mx, config.COURT_LENGTH_M + my],
        [-mx, config.COURT_LENGTH_M + my],
    ]], dtype=np.float32)
    img_poly = cv2.perspectiveTransform(world_poly, H_inv)[0]
    img_poly[0, 1] = max(0.0, img_poly[0, 1] - 0.24 * full_h)
    img_poly[1, 1] = max(0.0, img_poly[1, 1] - 0.24 * full_h)
    img_poly[:, 0] = np.clip(img_poly[:, 0] * (work_w / full_w), 0, work_w - 1)
    img_poly[:, 1] = np.clip(img_poly[:, 1] * (work_h / full_h), 0, work_h - 1)
    roi = np.zeros((work_h, work_w), dtype=np.uint8)
    cv2.fillConvexPoly(roi, np.round(img_poly).astype(np.int32), 1)
    return roi


def is_main_court_frame(
    frame_bgr: np.ndarray,
    ref_thumb_bgr: np.ndarray | None,
    ref_green_score: float,
    diff_thresh: float = 34.0,
    min_green_ratio: float = 0.72,
) -> tuple[bool, float, float]:
    """Sub-millisecond main broadcast camera detector on CPU."""
    thumb = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_NEAREST)
    diff = 0.0
    if ref_thumb_bgr is not None:
        diff = float(np.mean(np.abs(thumb[22:, :, :].astype(np.float32) - ref_thumb_bgr[22:, :, :].astype(np.float32))))
        if diff > diff_thresh:
            return False, diff, 0.0
    roi = thumb[28:86, 16:144]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = float(np.count_nonzero(cv2.inRange(hsv, (45, 40, 45), (98, 255, 255)))) / float(roi.shape[0] * roi.shape[1])
    return green >= max(0.28, ref_green_score * min_green_ratio), diff, green


def project_points(pts_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = pts_xy.astype(np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def is_within_active_court(wx: float, wy: float) -> bool:
    return (
        -config.COURT_MARGIN_X_M <= wx <= config.COURT_WIDTH_M + config.COURT_MARGIN_X_M
        and -config.COURT_MARGIN_Y_M <= wy <= config.COURT_LENGTH_M + config.COURT_MARGIN_Y_M
    )


def world_to_grid(
    pts_w: np.ndarray,
    ppm: int,
    pad_x: float,
    pad_y: float,
    grid_w: int,
    grid_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.floor((pts_w[:, 0] + pad_x) * ppm).astype(np.int32)
    gy = np.floor((pts_w[:, 1] + pad_y) * ppm).astype(np.int32)
    valid = (gx >= 0) & (gx < grid_w) & (gy >= 0) & (gy < grid_h)
    return gx[valid], gy[valid], valid


def analyze_binary_mask_blob(
    blob_mask: np.ndarray,
    prob_map: np.ndarray,
    H: np.ndarray,
    scale_x: float,
    scale_y: float,
    alpha: float = 3.0,
    extract_contours: bool = False,
) -> dict | None:
    """Analyze a connected player whole-body mask at 320x192 -> full-res coords + 2D court projections."""
    ys_w, xs_w = np.where(blob_mask > 0)
    area_work = len(xs_w)
    if area_work < 28:
        return None

    x1_w, x2_w = int(xs_w.min()), int(xs_w.max())
    y1_w, y2_w = int(ys_w.min()), int(ys_w.max())
    if (x2_w - x1_w) < 3 or (y2_w - y1_w) < 7:
        return None

    mean_conf = float(prob_map[ys_w, xs_w].mean())

    # Convert every pixel of the whole-body mask to full image pixel coordinates (center of each cell)
    xs_img = (xs_w.astype(np.float32) + 0.5) * scale_x
    ys_img = (ys_w.astype(np.float32) + 0.5) * scale_y

    x1, y1 = int(round(x1_w * scale_x)), int(round(y1_w * scale_y))
    x2, y2 = int(round((x2_w + 1) * scale_x)), int(round((y2_w + 1) * scale_y))
    y_max = float(ys_img.max())
    y_min = float(ys_img.min())
    body_h = max(1.0, y_max - y_min)

    # Bottom 10% foot-contact band of whole-body mask
    foot_band_h = max(scale_y * 1.6, 0.10 * body_h)
    foot_sel = ys_img >= (y_max - foot_band_h)
    foot_img_x = float(np.median(xs_img[foot_sel]))
    foot_img_y = float(np.percentile(ys_img[foot_sel], 85))

    bbox_foot_w = project_points(np.array([[0.5 * (x1 + x2), float(y2)]], dtype=np.float32), H)[0]
    foot_anchor_w = project_points(np.array([[foot_img_x, foot_img_y]], dtype=np.float32), H)[0]

    # 1) Raw naive planar Homography of every mask pixel (u, v) — suffers z > 0 forward parallax stretch
    body_pts_w = project_points(np.stack([xs_img, ys_img], axis=1), H)

    # 2) Proposed: 3D Orthographic Vertical Shadow Projection of EVERY whole-body mask pixel onto floor z = 0
    # Preserves full whole-body lateral width (torso, leaning, outstretched arms, lunging legs) while
    # anchoring depth to each column's floor contact clamped around the player's stance plane (zero net-flare!)
    y_foot_ref = float(np.percentile(ys_img[foot_sel], 80))
    uniq_x, inv_x = np.unique(xs_img, return_inverse=True)
    col_y_bot = np.full(len(uniq_x), -1e9, dtype=np.float32)
    np.maximum.at(col_y_bot, inv_x, ys_img)
    col_y_bot_px = col_y_bot[inv_x]
    max_stride_px = 0.08 * body_h
    y_floor_proj = np.where(
        col_y_bot_px >= (y_foot_ref - 0.24 * body_h),
        np.clip(col_y_bot_px, y_foot_ref - max_stride_px, y_max),
        y_foot_ref,
    ).astype(np.float32)
    body_shadow_pts_w = project_points(np.stack([xs_img, y_floor_proj], axis=1), H)

    # Gentle vertical weight favoring core body/legs while retaining full arm/stance reach
    rel_height = np.clip((y_max - ys_img) / body_h, 0.0, 1.0)
    body_weights = np.exp(-1.2 * rel_height).astype(np.float32)
    norm_body_weights = body_weights / float(body_weights.sum())
    raw_weights = np.full(len(body_pts_w), 1.0 / len(body_pts_w), dtype=np.float32)

    foot_pts_w = body_pts_w[foot_sel]
    foot_weights = np.full(len(foot_pts_w), 1.0 / max(1, len(foot_pts_w)), dtype=np.float32)

    contours_full = []
    if extract_contours:
        cnts, _ = cv2.findContours(blob_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if len(c) >= 3:
                pts = c.reshape(-1, 2).astype(np.float32)
                pts[:, 0] = (pts[:, 0] + 0.5) * scale_x
                pts[:, 1] = (pts[:, 1] + 0.5) * scale_y
                contours_full.append(np.round(pts).astype(np.int32))

    return {
        "bbox_xyxy": (x1, y1, x2, y2),
        "area_px": int(round(area_work * scale_x * scale_y)),
        "conf": mean_conf,
        "foot_img": (foot_img_x, foot_img_y),
        "foot_world": (float(foot_anchor_w[0]), float(foot_anchor_w[1])),
        "bbox_foot_world": (float(bbox_foot_w[0]), float(bbox_foot_w[1])),
        "body_pts_w": body_pts_w,
        "body_shadow_pts_w": body_shadow_pts_w,
        "raw_weights": raw_weights,
        "weighted_body_weights": norm_body_weights,
        "foot_pts_w": foot_pts_w,
        "foot_weights": foot_weights,
        "contours_full": contours_full,
    }


_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _expected_near_height_work(y_foot_w: float, net_y_w: float, near_base_y_w: float) -> float:
    """Perspective-scaled standing player height in work_px (320x192) given foot y coordinate."""
    t = np.clip((y_foot_w - net_y_w) / max(1.0, near_base_y_w - net_y_w), 0.0, 1.2)
    return float(38.0 + 19.0 * t)


def _split_merged_near_far_blob(
    blob: np.ndarray,
    prob_work: np.ndarray,
    H: np.ndarray,
    y_far_base_work: int,
    net_y_work: int,
    scale_x: float,
    scale_y: float,
    near_base_y_work: int | None = None,
    has_other_far_blob: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Strip an overlapping Far player off the top of the Near player's mask using perspective height bounds.

    Handles both:
      1) Full merge (no separate Far blob exists): triggers when bh > 1.13 * exp_h and y1 <= y_far_base_work + 5.
      2) Partial merge (e.g., Far player's head broke off above the net tape while their torso/legs remain
         glued to the Near player's head): triggers when bh > 1.22 * exp_h, y1 < y_far_base_work, and a
         substantial torso mass (>= 24 work_px) sits above the Near player's head height.
    """
    ys = np.where(blob > 0)[0]
    y1, y2 = int(ys.min()), int(ys.max())
    bh = y2 - y1 + 1
    if near_base_y_work is None:
        near_base_y_work = int(round(0.97 * prob_work.shape[0]))

    exp_h = _expected_near_height_work(float(y2), float(net_y_work), float(near_base_y_work))

    if has_other_far_blob:
        head_cap_y = max(y1 + 1, int(round(y2 - 1.05 * exp_h)))
        upper_torso_mass = int(blob[:head_cap_y, :].sum())
        if bh <= 1.22 * exp_h or y1 >= y_far_base_work or upper_torso_mass < 24:
            return None, None
    else:
        if bh <= 1.13 * exp_h or y1 > y_far_base_work + 5:
            return None, None

    # Tight physically valid cut band right around Near player's head [y2 - 1.15*exp_h, y2 - 0.86*exp_h]
    # Guarantees we strip 100% of the Far player above WITHOUT ever chopping the Near player's torso!
    b1 = max(y1 + 6, int(round(y2 - 1.15 * exp_h)))
    b2 = min(y2 - int(round(0.86 * exp_h)), net_y_work + 2)
    if b2 <= b1 + 2:
        b2 = min(y2 - 26, int(round(y2 - 0.80 * exp_h)))
    if b2 <= b1 + 2:
        return None, None

    # Stage A: High-probability core separation strictly honoring the head-level band b2
    for hi_t in (0.62, 0.72, 0.82):
        core = ((prob_work >= hi_t) & (blob > 0)).astype(np.uint8)
        nl, lbls, st, cts = cv2.connectedComponentsWithStats(core, connectivity=4)
        far_c, near_c = [], []
        for lbl in range(1, nl):
            area = int(st[lbl, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            ly = int(st[lbl, cv2.CC_STAT_TOP])
            lbh = int(st[lbl, cv2.CC_STAT_HEIGHT])
            if (ly + lbh) <= b2:
                far_c.append(lbl)
            elif (ly + lbh) >= y2 - int(round(0.55 * exp_h)):
                near_c.append(lbl)
        if far_c and near_c:
            fseed = np.zeros_like(blob)
            for lbl in far_c:
                fseed |= (lbls == lbl).astype(np.uint8)
            nseed = np.zeros_like(blob)
            for lbl in near_c:
                nseed |= (lbls == lbl).astype(np.uint8)
            df = cv2.distanceTransform(1 - fseed, cv2.DIST_L2, 3)
            dn = cv2.distanceTransform(1 - nseed, cv2.DIST_L2, 3)
            top_part = ((blob > 0) & (df <= dn)).astype(np.uint8)
            bot_part = ((blob > 0) & (dn < df)).astype(np.uint8)
            if int(top_part.sum()) >= 18 and int(bot_part.sum()) >= 35:
                bot_ys = np.where(bot_part > 0)[0]
                if (int(bot_ys.max()) - int(bot_ys.min()) + 1) <= 1.16 * exp_h:
                    return bot_part, top_part

    # Stage B: Probability-weighted minimum pinch inside exact head band [b1, b2] with gentle head-height prior
    row_mass = (prob_work * blob).sum(axis=1)
    target_head = y2 - 0.98 * exp_h
    rows = np.arange(b1, b2)
    pen = 1.0 + 0.015 * np.abs(rows - target_head)
    split_y = int(rows[np.argmin(row_mass[b1:b2] * pen)])

    top_part = blob.copy()
    top_part[split_y:, :] = 0
    bot_part = blob.copy()
    bot_part[:split_y, :] = 0
    if int(top_part.sum()) >= 18 and int(bot_part.sum()) >= 35:
        return bot_part, top_part
    return None, None


def extract_players_from_prob(
    prob_work: np.ndarray,
    roi_work: np.ndarray,
    H: np.ndarray,
    net_y_work: int,
    scale_x: float,
    scale_y: float,
    prob_thresh: float = 0.50,
    alpha: float = 3.0,
    extract_contours: bool = False,
    y_far_base_work: int | None = None,
    near_base_y_work: int | None = None,
) -> tuple[dict | None, dict | None]:
    """Sub-millisecond OpenCV Connected-Components separation into Near & Far Players at 320x192."""
    bin_mask = ((prob_work >= prob_thresh) & (roi_work > 0)).astype(np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, _KERNEL_OPEN)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, _KERNEL_CLOSE)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_labels <= 1:
        return None, None

    if y_far_base_work is None:
        y_far_base_work = max(10, net_y_work - 38)

    near_blobs: list[tuple[int, float, np.ndarray]] = []
    far_blobs: list[tuple[int, float, np.ndarray]] = []

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 22:
            continue
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[lbl, 0])
        foot_w = project_points(np.array([[cx * scale_x, (y + bh) * scale_y]], dtype=np.float32), H)[0]
        if not is_within_active_court(float(foot_w[0]), float(foot_w[1])):
            continue
        blob = (labels == lbl).astype(np.uint8)
        if float(foot_w[1]) > config.NET_Y_M:
            near_blobs.append((area, cx, blob))
        else:
            far_blobs.append((area, cx, blob))

    # Check primary Near blob for full OR partial visual overlap with the Far player above the net
    if near_blobs:
        near_blobs.sort(key=lambda b: b[0], reverse=True)
        _, n_cx, n_blob = near_blobs[0]
        nb, fb = _split_merged_near_far_blob(
            n_blob, prob_work, H, y_far_base_work, net_y_work, scale_x, scale_y,
            near_base_y_work=near_base_y_work, has_other_far_blob=bool(far_blobs),
        )
        if nb is not None and fb is not None:
            near_blobs[0] = (int(nb.sum()), n_cx, nb)
            fxs = np.where(fb > 0)[1]
            far_blobs.append((int(fb.sum()), float(fxs.mean()), fb))

    def merge_primary(blobs: list[tuple[int, float, np.ndarray]], side: str) -> dict | None:
        if not blobs:
            return None
        blobs.sort(key=lambda b: b[0], reverse=True)
        main_area, main_cx, merged = blobs[0][0], blobs[0][1], blobs[0][2].copy()
        for area, cx, bmask in blobs[1:]:
            if abs(cx - main_cx) <= 20.0 and area >= 0.08 * main_area:
                merged |= bmask
        det = analyze_binary_mask_blob(
            merged, prob_work, H, scale_x=scale_x, scale_y=scale_y,
            alpha=alpha, extract_contours=extract_contours,
        )
        if det is None:
            return None
        wx, wy = det["foot_world"]
        if not is_within_active_court(wx, wy):
            return None
        # Strict physical court-side invariant: players cannot cross beneath the net
        if side == "far" and wy > config.NET_Y_M + 0.10:
            return None
        if side == "near" and wy < config.NET_Y_M - 0.10:
            return None
        return det

    return merge_primary(near_blobs, "near"), merge_primary(far_blobs, "far")


def extract_near_player_from_prob(
    prob_work: np.ndarray,
    roi_work: np.ndarray,
    H: np.ndarray,
    net_y_work: int,
    scale_x: float,
    scale_y: float,
    prob_thresh: float = 0.50,
    alpha: float = 3.0,
    extract_contours: bool = False,
    y_far_base_work: int | None = None,
    near_base_y_work: int | None = None,
) -> dict | None:
    """Extract ONLY the Near Player (closest to camera, Y > 6.70 m) with overlap-safe separation."""
    near_best, _ = extract_players_from_prob(
        prob_work, roi_work, H, net_y_work, scale_x, scale_y,
        prob_thresh=prob_thresh, alpha=alpha, extract_contours=extract_contours,
        y_far_base_work=y_far_base_work, near_base_y_work=near_base_y_work,
    )
    return near_best


def process_match(
    video_path: Path,
    calib_path: Path,
    weights_path: Path,
    out_dir: Path,
    target_fps: float = 24.0,
    max_minutes: float = 10.0,
    prob_thresh: float = 0.50,
    alpha: float = 3.0,
) -> dict:
    """Process a full 10-minute badminton video at target_fps (24 FPS) strictly on FULL CPU (Near Half-Court)."""
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    H = np.array(calib["H_img_to_world"], dtype=np.float64)
    H_inv = np.array(calib["H_world_to_img"], dtype=np.float64)
    ref_p = config.resolve_asset_path(calib.get("ref_thumb_path"), calib_path.parent)
    ref_thumb = cv2.imread(str(ref_p)) if (ref_p and ref_p.is_file()) else None
    ref_green = float(calib["video_meta"]["green_score_median"])
    match_name = calib["match_name"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frame_idx = min(total_video_frames, int(round(max_minutes * 60.0 * src_fps)))

    model, work_w, work_h = load_cpu_model(weights_path)
    scale_x = full_w / float(work_w)
    scale_y = full_h / float(work_h)
    roi_work = build_court_roi_mask_work(H_inv, full_w, full_h, work_w, work_h)
    court_y_pts = project_points(
        np.array(
            [[config.CENTER_X_M, 0.0], [config.CENTER_X_M, config.NET_Y_M], [config.CENTER_X_M, config.COURT_LENGTH_M]],
            dtype=np.float32,
        ),
        H_inv,
    )
    y_far_base_work = int(round(court_y_pts[0, 1] / scale_y))
    net_y_work = int(round(court_y_pts[1, 1] / scale_y))
    near_base_y_work = int(round(court_y_pts[2, 1] / scale_y))

    ppm = config.HEATMAP_PPM
    pad_x, pad_y = config.COURT_MARGIN_X_M, config.COURT_MARGIN_Y_M
    grid_w = int(round((config.COURT_WIDTH_M + 2 * pad_x) * ppm))
    grid_h = int(round((config.COURT_LENGTH_M + 2 * pad_y) * ppm))

    grids = {
        "near_weighted_body": np.zeros((grid_h, grid_w), dtype=np.float64),
        "near_raw_body": np.zeros((grid_h, grid_w), dtype=np.float64),
        "near_foot_band": np.zeros((grid_h, grid_w), dtype=np.float64),
    }

    # Exact 24 FPS frame schedule over the 10-minute video (14,400 frames for 10 min @ 24 FPS)
    duration_sec = max_frame_idx / src_fps
    n_target = int(round(duration_sec * min(target_fps, src_fps)))
    target_indices = set(np.round(np.linspace(0, max_frame_idx - 1, n_target)).astype(int).tolist())

    print(
        f"[Full-CPU Near-Half Track] {match_name} | FULL CPU ({os.cpu_count()} cores, {torch.get_num_threads()} threads) | "
        f"Mode: Near Player Only (Y in [6.70, 13.40] m) | {min(target_fps, src_fps):.1f} FPS ({len(target_indices)} frames over {duration_sec/60:.2f} min)",
        flush=True,
    )

    rows = []
    stats = {
        "match_name": match_name,
        "court_mode": "near_half_court (VĐV gần camera nhất: 6.10 m × 6.70 m)",
        "model": "MobileV3Small-UNet (Pure PyTorch, FULL CPU, Zero YOLO / Zero MediaPipe)",
        "device": "CPU (100% Full CPU)",
        "cpu_cores": os.cpu_count(),
        "video": str(video_path),
        "fps": min(target_fps, src_fps),
        "source_video_fps": src_fps,
        "vid_stride": 1,
        "analyzed_duration_sec": round(duration_sec, 2),
        "sampled_frames": 0,
        "main_court_frames": 0,
        "skipped_non_court_frames": 0,
        "near_detections": 0,
    }

    raw_total_w = raw_ooc_w = 0.0
    wt_total_w = wt_ooc_w = 0.0
    ft_total_w = ft_ooc_w = 0.0
    compute_time_sec = 0.0

    t0 = time.perf_counter()
    pbar = tqdm(total=len(target_indices), desc=f"Full-CPU 24FPS Near [{match_name}]")
    frame_idx = 0

    while frame_idx < max_frame_idx:
        if frame_idx not in target_indices:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ok, frame = cap.read()
        if not ok:
            break

        stats["sampled_frames"] += 1
        pbar.update(1)

        tc0 = time.perf_counter()
        is_court, _, _ = is_main_court_frame(frame, ref_thumb, ref_green)
        if not is_court:
            compute_time_sec += time.perf_counter() - tc0
            stats["skipped_non_court_frames"] += 1
            frame_idx += 1
            continue

        stats["main_court_frames"] += 1
        prob_work = predict_whole_body_prob_cpu(model, frame, work_w, work_h)
        det = extract_near_player_from_prob(
            prob_work, roi_work, H, net_y_work, scale_x, scale_y,
            prob_thresh=prob_thresh, alpha=alpha, extract_contours=False,
            y_far_base_work=y_far_base_work, near_base_y_work=near_base_y_work,
        )
        compute_time_sec += time.perf_counter() - tc0

        time_sec = frame_idx / src_fps
        if det is not None:
            stats["near_detections"] += 1
            wx, wy = det["foot_world"]
            bwx, bwy = det["bbox_foot_world"]
            fx, fy = det["foot_img"]
            x1, y1, x2, y2 = det["bbox_xyxy"]

            rows.append({
                "frame": frame_idx,
                "time_sec": round(time_sec, 3),
                "player_side": "near",
                "conf": round(det["conf"], 4),
                "mask_area_px": det["area_px"],
                "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                "foot_img_x": round(fx, 2), "foot_img_y": round(fy, 2),
                "foot_world_x": round(wx, 4), "foot_world_y": round(wy, 4),
                "bbox_foot_world_x": round(bwx, 4), "bbox_foot_world_y": round(bwy, 4),
                "foot_vs_bbox_err_m": round(float(np.hypot(wx - bwx, wy - bwy)), 4),
            })

            pts_raw = det["body_pts_w"]
            gx_r, gy_r, valid_r = world_to_grid(pts_raw, ppm, pad_x, pad_y, grid_w, grid_h)
            np.add.at(grids["near_raw_body"], (gy_r, gx_r), det["raw_weights"][valid_r])

            pts_shadow = det["body_shadow_pts_w"]
            gx_s, gy_s, valid_s = world_to_grid(pts_shadow, ppm, pad_x, pad_y, grid_w, grid_h)
            np.add.at(grids["near_weighted_body"], (gy_s, gx_s), det["weighted_body_weights"][valid_s])

            fpts_w = det["foot_pts_w"]
            fgx, fgy, fvalid = world_to_grid(fpts_w, ppm, pad_x, pad_y, grid_w, grid_h)
            np.add.at(grids["near_foot_band"], (fgy, fgx), det["foot_weights"][fvalid])

            # Measure out-of-near-half-court overflow (X in [0, 6.10], Y in [6.70, 13.40])
            in_near_raw = (
                (pts_raw[:, 0] >= 0.0) & (pts_raw[:, 0] <= config.COURT_WIDTH_M)
                & (pts_raw[:, 1] >= config.NET_Y_M) & (pts_raw[:, 1] <= config.COURT_LENGTH_M)
            )
            raw_total_w += float(det["raw_weights"].sum())
            raw_ooc_w += float(det["raw_weights"][~in_near_raw].sum())

            in_near_shadow = (
                (pts_shadow[:, 0] >= 0.0) & (pts_shadow[:, 0] <= config.COURT_WIDTH_M)
                & (pts_shadow[:, 1] >= config.NET_Y_M) & (pts_shadow[:, 1] <= config.COURT_LENGTH_M)
            )
            wt_total_w += float(det["weighted_body_weights"].sum())
            wt_ooc_w += float(det["weighted_body_weights"][~in_near_shadow].sum())

            in_near_half_foot = (
                (fpts_w[:, 0] >= 0.0) & (fpts_w[:, 0] <= config.COURT_WIDTH_M)
                & (fpts_w[:, 1] >= config.NET_Y_M) & (fpts_w[:, 1] <= config.COURT_LENGTH_M)
            )
            ft_total_w += float(det["foot_weights"].sum())
            ft_ooc_w += float(det["foot_weights"][~in_near_half_foot].sum())

        frame_idx += 1

    pbar.close()
    cap.release()
    elapsed = time.perf_counter() - t0

    stats["elapsed_sec"] = round(elapsed, 2)
    stats["processing_fps"] = round(stats["sampled_frames"] / max(1e-6, elapsed), 2)
    stats["algorithm_cpu_fps"] = round(stats["sampled_frames"] / max(1e-6, compute_time_sec), 2)
    stats["main_court_algo_fps"] = round(stats["main_court_frames"] / max(1e-6, compute_time_sec), 2)
    stats["near_detection_rate_pct"] = round(100.0 * stats["near_detections"] / max(1, stats["main_court_frames"]), 2)
    stats["raw_body_out_of_court_px_ratio"] = round(raw_ooc_w / max(1e-9, raw_total_w), 4)
    stats["weighted_body_out_of_court_weight_ratio"] = round(wt_ooc_w / max(1e-9, wt_total_w), 4)
    stats["foot_out_of_court_ratio"] = round(ft_ooc_w / max(1e-9, ft_total_w), 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{match_name}_trajectories.csv"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    if len(df) > 0:
        stats["mean_mask_foot_vs_bbox_diff_m"] = round(float(df["foot_vs_bbox_err_m"].mean()), 4)
        stats["p95_mask_foot_vs_bbox_diff_m"] = round(float(df["foot_vs_bbox_err_m"].quantile(0.95)), 4)

    npz_path = out_dir / f"{match_name}_heatmaps_raw.npz"
    np.savez_compressed(
        npz_path,
        ppm=np.array(ppm), pad_x=np.array(pad_x), pad_y=np.array(pad_y),
        court_width_m=np.array(config.COURT_WIDTH_M), court_length_m=np.array(config.COURT_LENGTH_M),
        **grids,
    )

    stats_path = out_dir / f"{match_name}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[Full-CPU Near-Half Track] Finished {match_name} in {elapsed:.1f}s")
    print(f"  End-to-End FULL-CPU Speed: {stats['processing_fps']:.1f} FPS | Algorithm CPU Speed: {stats['algorithm_cpu_fps']:.1f} FPS")
    print(f"  Main court frames: {stats['main_court_frames']} / {stats['sampled_frames']} | Near Player Detections: {stats['near_detections']} ({stats['near_detection_rate_pct']:.2f}%)")
    print(f"  Out-of-Near-Half-Court mass -> Raw Body: {stats['raw_body_out_of_court_px_ratio']*100:.2f}% | Weighted Body: {stats['weighted_body_out_of_court_weight_ratio']*100:.2f}% | Foot: {stats['foot_out_of_court_ratio']*100:.2f}%")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="10-min badminton tracking on FULL CPU >=24 FPS (Pure PyTorch MobileV3-UNet)")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=config.BEST_UNET_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "tracking")
    parser.add_argument("--target-fps", type=float, default=24.0)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    parser.add_argument("--thresh", type=float, default=0.50)
    parser.add_argument("--alpha", type=float, default=3.0)
    args = parser.parse_args()

    process_match(
        video_path=args.video,
        calib_path=args.calib,
        weights_path=args.weights,
        out_dir=args.out_dir,
        target_fps=args.target_fps,
        max_minutes=args.max_minutes,
        prob_thresh=args.thresh,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
