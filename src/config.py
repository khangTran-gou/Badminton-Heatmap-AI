"""Central configuration for the Badminton Player Activity Heatmap project.

Standard BWF badminton court dimensions (meters):
    - Total length: 13.40 m (net at y = 6.70 m)
    - Doubles width: 6.10 m (x in [0.0, 6.10])
    - Singles width: 5.18 m (sidelines at x = 0.46 m and x = 5.64 m)
    - Short service lines: 1.98 m from net -> y = 4.72 m (far) and y = 8.68 m (near)
    - Doubles long service lines: 0.76 m from back boundary -> y = 0.76 m and y = 12.64 m
    - Center line: x = 3.05 m (between short service line and back boundary)
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
VIDEOS_DIR = PROJECT_ROOT / "videos"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = PROJECT_ROOT / "runs"

# Source datasets
ROBOFLOW_DIR = DATASETS_DIR / "public" / "roboflow_player_v3"
AM_SINGLES_DIR = DATASETS_DIR / "public" / "am_singles"
SELF_PROCESSED_CSV = DATASETS_DIR / "processed" / "self_match_001_clean.csv"
SELF_PROCESSED_IMAGES = DATASETS_DIR / "processed" / "images" / "self_match_001"

# Target whole-body segmentation dataset
SEG_DATASET_DIR = DATASETS_DIR / "badminton_player_seg"
SEG_DATA_YAML = SEG_DATASET_DIR / "data.yaml"

# Trained pure-PyTorch Full-CPU whole-body segmentation model (Zero YOLO / Zero MediaPipe)
SEG_INPUT_W = 320
SEG_INPUT_H = 192
BEST_UNET_WEIGHTS = MODELS_DIR / "badminton_mobileunet_best.pth"
BEST_SEG_WEIGHTS = BEST_UNET_WEIGHTS

# Standard BWF court geometry (meters), origin (0, 0) at far-left outer doubles corner
# x increases left -> right [0, 6.10]
# y increases far baseline -> near baseline [0, 13.40]
COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
SINGLES_SIDE_OFFSET_M = 0.46
NET_Y_M = 6.70
SHORT_SERVICE_FROM_NET_M = 1.98
DOUBLES_BACK_SERVICE_OFFSET_M = 0.76
CENTER_X_M = COURT_WIDTH_M / 2.0

# 4 outer doubles corners in real-world meters: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
COURT_CORNERS_WORLD_M = [
    (0.0, 0.0),                   # Far-Left (TL)
    (COURT_WIDTH_M, 0.0),         # Far-Right (TR)
    (COURT_WIDTH_M, COURT_LENGTH_M),  # Near-Right (BR)
    (0.0, COURT_LENGTH_M),        # Near-Left (BL)
]

# Valid player court margin (meters outside outer lines still counted as active play)
COURT_MARGIN_X_M = 1.2
COURT_MARGIN_Y_M = 1.5

# Heatmap grid resolution (pixels per meter)
HEATMAP_PPM = 50  # 1 meter = 50 px -> 305 x 670 court area (+ margin)


def resolve_asset_path(raw_path: str | Path | None, fallback_dir: Path | None = None) -> Path | None:
    """Resolve an asset path portably across machines/drives (prefers local project folder first)."""
    if not raw_path:
        return None
    p = Path(raw_path)
    if fallback_dir is not None:
        cand = fallback_dir / p.name
        if cand.is_file():
            return cand
    if p.is_file():
        return p
    return p
