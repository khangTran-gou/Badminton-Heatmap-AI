"""Generate publication-grade 300 DPI Near Half-Court Badminton Heatmaps & tactical zone analytics.

Focuses strictly on the NEAR HALF-COURT (VĐV gần camera nhất, 6.10 m x 6.70 m, Y in [6.70, 13.40] m),
matching the standard broadcast half-court reference layout:
    1. Main 10-minute Near-Player Whole-Body Activity Heatmap (6.10 m x 6.70 m BWF half-court).
    2. Scientific Ablation Figure comparing on the Near Half-Court:
         (a) Foot-Contact Band Projection (bottom 10% of whole-body mask)
         (b) Height-Weighted Whole-Body Projection (Proposed Method, alpha = 3.0)
         (c) Raw Whole-Body Projection (demonstrating forward z>0 perspective stretch across the net)
    3. Tactical 6-Zone Distribution Bar Chart (Depth: Front/Mid/Back & Lateral: Left/Center/Right).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


# Transparent-to-hot colormap over emerald court (blue -> cyan -> green-yellow -> orange -> red)
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "badminton_heat",
    [
        (0.00, (0.04, 0.22, 0.68, 0.00)),
        (0.04, (0.06, 0.36, 0.84, 0.45)),
        (0.22, (0.04, 0.72, 0.80, 0.68)),
        (0.46, (0.38, 0.88, 0.28, 0.78)),
        (0.72, (0.98, 0.74, 0.06, 0.88)),
        (0.90, (0.95, 0.32, 0.05, 0.94)),
        (1.00, (0.86, 0.06, 0.06, 0.97)),
    ],
)


def draw_bwf_near_half_court(ax: plt.Axes, show_net_label: bool = True) -> None:
    """Draw ONLY the Near Half-Court (VĐV gần camera nhất): X in [0, 6.10] m, Y in [6.70, 13.40] m.

    Orientation matches broadcast camera & reference figure:
        - Top edge:    Net line (Y = 6.70 m)
        - Upper line:  Near Short Service Line (Y = 8.68 m)
        - Vertical:    Center Line (X = 3.05 m) & Singles Sidelines (0.46 m, 5.64 m)
        - Lower line:  Doubles Long Service Line (Y = 12.64 m)
        - Bottom edge: Near Back Baseline (Y = 13.40 m)
    """
    W = config.COURT_WIDTH_M
    L = config.COURT_LENGTH_M
    s = config.SINGLES_SIDE_OFFSET_M
    ny = config.NET_Y_M
    ss_near = ny + config.SHORT_SERVICE_FROM_NET_M   # 8.68 m
    bs_near = L - config.DOUBLES_BACK_SERVICE_OFFSET_M  # 12.64 m
    cx = config.CENTER_X_M

    # Outer dark emerald surround & bright half-court surface
    ax.set_facecolor("#24593e")
    ax.add_patch(Rectangle((0.0, ny), W, L - ny, facecolor="#2e7d52", edgecolor="none", zorder=0))

    lw = 1.9
    lc = "white"
    # Outer doubles boundaries of the Near Half-Court
    ax.plot([0, W, W, 0, 0], [ny, ny, L, L, ny], color=lc, linewidth=lw + 0.4, zorder=4)
    # Singles sidelines
    ax.plot([s, s], [ny, L], color=lc, linewidth=lw, zorder=4)
    ax.plot([W - s, W - s], [ny, L], color=lc, linewidth=lw, zorder=4)
    # Near short service line (1.98 m from net)
    ax.plot([0, W], [ss_near, ss_near], color=lc, linewidth=lw, zorder=4)
    # Near doubles back service line (0.76 m from baseline)
    ax.plot([0, W], [bs_near, bs_near], color=lc, linewidth=lw, zorder=4)
    # Center service line (between short service line and back baseline)
    ax.plot([cx, cx], [ss_near, L], color=lc, linewidth=lw, zorder=4)
    # Net line (top boundary, bright gold dashed)
    ax.plot([-0.28, W + 0.28], [ny, ny], color="#ffeb3b", linewidth=2.6, linestyle="--", zorder=5)

    if show_net_label:
        ax.text(
            W / 2, ny - 0.30,
            "Đường lưới (Net — Y = 6.70 m)",
            color="#ffeb3b", ha="center", va="center", fontsize=9.2, fontweight="bold", zorder=6,
        )

    ax.set_xlim(-0.72, W + 0.72)
    ax.set_ylim(L + 0.78, ny - 0.65)  # Inverted Y: Net at top, Near back baseline at bottom
    ax.set_aspect("equal")
    ax.set_xlabel("Chiều rộng sân X (m)", fontsize=10)
    ax.set_ylabel("Tọa độ dọc sân Y (m)", fontsize=10)


def smooth_and_normalize(
    grid: np.ndarray,
    sigma_m: float,
    ppm: int,
    mask_below_y_px: int | None = None,
    gamma: float = 0.55,
) -> np.ndarray:
    """Apply Gaussian smoothing + sub-linear cumulative tone-mapping so ALL visited court regions remain visible.

    Without gamma compression (gamma < 1), repeated center-base visits dominate linearly and wash out
    legitimate corner lunges/net approaches. Power-law compression (gamma=0.55) preserves every visited
    location in blue/cyan while high-dwell hotspots glow yellow/orange/red.
    """
    sigma_px = sigma_m * ppm
    sm = gaussian_filter(grid.astype(np.float64), sigma=sigma_px)
    if mask_below_y_px is not None:
        sm[:mask_below_y_px, :] = 0.0
    nz = sm[sm > 1e-9]
    if len(nz) == 0:
        return np.zeros_like(sm)
    scale = float(np.percentile(nz, 99.6))
    if scale <= 0:
        scale = float(sm.max())
    lin = np.clip(sm / max(scale, 1e-9), 0.0, 1.0)
    mapped = np.power(lin, gamma)
    mapped[lin < 0.006] = 0.0
    return mapped


def compute_near_tactical_metrics(df: pd.DataFrame, fps: float, vid_stride: int) -> dict:
    """Compute quantitative movement & tactical zone occupancy statistics for the Near Player."""
    dt_expected = vid_stride / fps
    sub = df[df["player_side"] == "near"].sort_values("frame").copy()
    if len(sub) < 5:
        return {"near": {}}

    xs = sub["foot_world_x"].to_numpy()
    ys = sub["foot_world_y"].to_numpy()
    ts = sub["time_sec"].to_numpy()

    # Contiguous segments + lightweight temporal smoothing (median-5 + mean-7) to remove 24 FPS quantization jitter
    dts = np.diff(ts)
    raw_dists = np.hypot(np.diff(xs), np.diff(ys))
    max_gap = max(0.35, 4 * dt_expected)
    cuts = np.where((dts > max_gap) | (raw_dists > 1.8))[0] + 1
    segs = np.split(np.arange(len(ts)), cuts)
    total_dist_m = 0.0
    active_time_s = 0.0
    for idx in segs:
        if len(idx) < 7:
            continue
        sx = (
            pd.Series(xs[idx])
            .rolling(5, center=True, min_periods=1)
            .median()
            .rolling(7, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        sy = (
            pd.Series(ys[idx])
            .rolling(5, center=True, min_periods=1)
            .median()
            .rolling(7, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        seg_t = ts[idx]
        sd = np.hypot(np.diff(sx), np.diff(sy))
        st = np.diff(seg_t)
        ok = (st > 0) & ((sd / np.maximum(st, 1e-6)) <= 9.0)
        total_dist_m += float(sd[ok].sum())
        active_time_s += float(st[ok].sum())
    avg_speed_ms = total_dist_m / max(1e-6, active_time_s)

    # Depth from net (0 m = right at net, 6.70 m = near back baseline)
    dist_from_net = ys - config.NET_Y_M
    front_pct = float(np.mean(dist_from_net < 2.23) * 100.0)
    mid_pct = float(np.mean((dist_from_net >= 2.23) & (dist_from_net < 4.47)) * 100.0)
    back_pct = float(np.mean(dist_from_net >= 4.47) * 100.0)

    # Lateral zones (Left / Center / Right within singles width [0.46, 5.64])
    left_pct = float(np.mean(xs < 2.18) * 100.0)
    center_pct = float(np.mean((xs >= 2.18) & (xs <= 3.92)) * 100.0)
    right_pct = float(np.mean(xs > 3.92) * 100.0)

    # Active half-court area covered (0.25m x 0.25m cells visited >= 3 times)
    bx = np.floor(xs / 0.25).astype(int)
    by = np.floor(ys / 0.25).astype(int)
    _, counts = np.unique(np.stack([bx, by], axis=1), axis=0, return_counts=True)
    covered_m2 = float(np.sum(counts >= 3) * (0.25 * 0.25))
    half_singles_area = 5.18 * 6.70  # 34.71 m^2
    coverage_pct = min(100.0, covered_m2 / half_singles_area * 100.0)

    return {
        "near": {
            "detections": int(len(sub)),
            "active_play_sec": round(active_time_s, 1),
            "total_distance_m": round(total_dist_m, 1),
            "avg_speed_ms": round(avg_speed_ms, 2),
            "mean_x_m": round(float(np.mean(xs)), 2),
            "mean_y_m": round(float(np.mean(ys)), 2),
            "mean_dist_from_net_m": round(float(np.mean(dist_from_net)), 2),
            "covered_area_m2": round(covered_m2, 2),
            "singles_half_coverage_pct": round(coverage_pct, 1),
            "zone_front_pct": round(front_pct, 1),
            "zone_mid_pct": round(mid_pct, 1),
            "zone_back_pct": round(back_pct, 1),
            "zone_left_pct": round(left_pct, 1),
            "zone_center_pct": round(center_pct, 1),
            "zone_right_pct": round(right_pct, 1),
        }
    }


def generate_all_figures(
    npz_path: Path,
    csv_path: Path,
    stats_path: Path,
    out_dir: Path,
    match_label: str | None = None,
    sigma_m: float = 0.18,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path)
    df = pd.read_csv(csv_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    match_name = stats["match_name"]
    title_label = match_label or match_name
    ppm = int(data["ppm"])
    pad_x = float(data["pad_x"])
    pad_y = float(data["pad_y"])
    W = float(data["court_width_m"])
    L = float(data["court_length_m"])
    extent = [-pad_x, W + pad_x, L + pad_y, -pad_y]

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"

    # Compute smoothed normalized maps strictly for the Near Player
    near_wt = smooth_and_normalize(data["near_weighted_body"], sigma_m, ppm)
    near_raw = smooth_and_normalize(data["near_raw_body"], sigma_m, ppm)
    near_ft = smooth_and_normalize(data["near_foot_band"], sigma_m, ppm)

    tactical = compute_near_tactical_metrics(df, float(stats["fps"]), int(stats["vid_stride"]))
    tm = tactical["near"]

    # --- Figure 1: Main Near Half-Court 10-Minute Whole-Body Activity Heatmap (Hero Figure) ---
    fig, ax = plt.subplots(figsize=(7.2, 7.6), layout="constrained")
    draw_bwf_near_half_court(ax, show_net_label=True)
    im = ax.imshow(near_wt, extent=extent, cmap=HEAT_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Mật độ hoạt động chuẩn hóa (0 – 1)", fontsize=10)
    ax.set_title(
        f"Heatmap nửa sân VĐV gần camera (10 phút • Toàn thân)\n{title_label}",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        W / 2, L + 0.42,
        "Biên cuối sân gần camera (Y = 13.40 m) • Nửa sân chuẩn BWF 6.10 × 6.70 m",
        color="white", ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=6,
    )
    fig1_path = out_dir / f"{match_name}_heatmap_main.png"
    fig.savefig(fig1_path, dpi=300, facecolor="white")
    plt.close(fig)

    # --- Figure 2: Scientific Ablation on Near Half-Court ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.8), layout="constrained")
    panels = [
        (near_ft, "(a) Vùng bàn chân (Foot Band)\nĐáy 10% mask cơ thể", stats["foot_out_of_court_ratio"] * 100),
        (near_wt, "(b) Toàn thân chiếu đứng xuống z=0\n(Đề xuất — khử méo phối cảnh)", stats["weighted_body_out_of_court_weight_ratio"] * 100),
        (near_raw, "(c) Toàn thân chiếu thẳng qua H\nĐầu/vai bị kéo giãn tràn qua lưới", stats["raw_body_out_of_court_px_ratio"] * 100),
    ]
    for ax, (hm, subtitle, ooc_pct) in zip(axes, panels):
        draw_bwf_near_half_court(ax, show_net_label=False)
        im = ax.imshow(hm, extent=extent, cmap=HEAT_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=2)
        ax.set_title(subtitle, fontsize=10.2, fontweight="bold", pad=8)
        ax.text(
            W / 2, L + 0.45,
            f"Tràn ngoài nửa sân: {ooc_pct:.1f}%",
            color="#ffeb3b", ha="center", va="center", fontsize=9.2, fontweight="bold", zorder=6,
        )
    cbar = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cbar.set_label("Mật độ hoạt động chuẩn hóa", fontsize=10)
    fig.suptitle(
        f"Đối chứng 3 chế độ chiếu tọa độ nửa sân gần camera từ Mask toàn thân MobileV3Small-UNet ({title_label})",
        fontsize=12.4,
        fontweight="bold",
    )
    fig2_path = out_dir / f"{match_name}_heatmap_ablation.png"
    fig.savefig(fig2_path, dpi=300, facecolor="white")
    plt.close(fig)

    # --- Figure 3: Tactical Zone Distribution Bar Chart (Near Player) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), layout="constrained")
    x_idx = np.arange(3)
    bw = 0.50

    depth_labels = ["Trên lưới\n(< 2.23 m)", "Giữa sân\n(2.23–4.47 m)", "Cuối sân\n(> 4.47 m)"]
    near_depth = [tm.get("zone_front_pct", 0), tm.get("zone_mid_pct", 0), tm.get("zone_back_pct", 0)]
    b1 = ax1.bar(x_idx, near_depth, bw, color=["#0ea5e9", "#1d4ed8", "#1e3a8a"], edgecolor="black", linewidth=0.7)
    ax1.set_xticks(x_idx, depth_labels)
    ax1.set_ylabel("Tỉ lệ thời gian hoạt động (%)")
    ax1.set_title("Phân bố theo chiều sâu nửa sân (tính từ lưới)", fontweight="bold")
    ax1.set_ylim(0, max(near_depth + [60]) * 1.20)
    ax1.grid(axis="y", alpha=0.3)
    for bar in b1:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    lat_labels = ["Cánh trái\n(X < 2.18 m)", "Trung tâm\n(2.18–3.92 m)", "Cánh phải\n(X > 3.92 m)"]
    near_lat = [tm.get("zone_left_pct", 0), tm.get("zone_center_pct", 0), tm.get("zone_right_pct", 0)]
    b2 = ax2.bar(x_idx, near_lat, bw, color=["#10b981", "#047857", "#065f46"], edgecolor="black", linewidth=0.7)
    ax2.set_xticks(x_idx, lat_labels)
    ax2.set_ylabel("Tỉ lệ thời gian hoạt động (%)")
    ax2.set_title("Phân bố theo chiều ngang nửa sân", fontweight="bold")
    ax2.set_ylim(0, max(near_lat + [60]) * 1.20)
    ax2.grid(axis="y", alpha=0.3)
    for bar in b2:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle(f"Thống kê vùng hoạt động chiến thuật (10 phút • VĐV gần camera) — {title_label}", fontsize=12.0, fontweight="bold")
    fig3_path = out_dir / f"{match_name}_zone_stats.png"
    fig.savefig(fig3_path, dpi=300, facecolor="white")
    plt.close(fig)

    out_summary = {
        "match_name": match_name,
        "title_label": title_label,
        "court_mode": "near_half_court",
        "tracking_stats": stats,
        "tactical_metrics": tactical,
        "figures": {
            "main_heatmap": str(fig1_path),
            "ablation_heatmap": str(fig2_path),
            "zone_stats": str(fig3_path),
        },
    }
    json_out = out_dir / f"{match_name}_analytics.json"
    json_out.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Near-Half Heatmap] Saved figures for {match_name}:")
    print(f"  Main:     {fig1_path}")
    print(f"  Ablation: {fig2_path}")
    print(f"  Zones:    {fig3_path}")
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI Near Half-Court badminton heatmaps & zone analytics")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "heatmaps")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--sigma", type=float, default=0.18, help="Gaussian smoothing sigma in meters")
    args = parser.parse_args()

    generate_all_figures(args.npz, args.csv, args.stats, args.out_dir, args.label, args.sigma)


if __name__ == "__main__":
    main()
