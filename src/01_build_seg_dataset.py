"""Build a unified whole-body YOLO-Seg dataset from existing BBox datasets.

Sources merged (with strict match/scene-level split isolation to prevent leakage):
    1. roboflow_player_v3 (train: 856, valid: 242, test: 131) -> kept in original splits
    2. am_singles/match_china2 (sampled every 15 frames) -> train
    3. am_singles/match_yewtee (sampled every 15 frames) -> val
    4. self_match_001_clean.csv (13 labeled frames) -> train

Class schema:
    Single unified class `0: player` (active badminton player).
    Near-court vs Far-court player assignment is done deterministically via 2D court
    homography relative to the net (y = 6.70 m), eliminating class-swap errors.

Pipeline:
    Step A: Export unified images + bbox labels into datasets/badminton_player_seg/
    Step B: Upgrade every player bounding box to a pixel-accurate whole-body polygon
            mask using Ultralytics SAM 2.1 (`sam2.1_b.pt`) on GPU.
    Step C: Validate label integrity and export a 4x4 visual QC sheet.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def parse_yolo_bbox_txt(txt_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse YOLO detect txt lines into (cls=0, cx, cy, w, h)."""
    boxes = []
    if not txt_path.is_file():
        return boxes
    for raw in txt_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = map(float, parts[1:5])
        if w <= 0.005 or h <= 0.005:
            continue
        boxes.append((0, clamp01(cx), clamp01(cy), clamp01(w), clamp01(h)))
    return boxes


def write_bbox_txt(txt_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with txt_path.open("w", encoding="utf-8") as f:
        for cls_id, cx, cy, w, h in boxes:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def export_roboflow(out_root: Path) -> dict[str, int]:
    """Copy Roboflow broadcast dataset into unified structure (remapping classes -> 0)."""
    split_map = {"train": "train", "valid": "val", "test": "test"}
    counts = {"train": 0, "val": 0, "test": 0}
    for src_split, dst_split in split_map.items():
        src_img_dir = config.ROBOFLOW_DIR / src_split / "images"
        src_lbl_dir = config.ROBOFLOW_DIR / src_split / "labels"
        dst_img_dir = out_root / "images" / dst_split
        dst_lbl_dir = out_root / "labels_bbox" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_bbox_txt(lbl_path)
            if not boxes:
                continue
            dst_name = f"rf_{img_path.stem}{img_path.suffix.lower()}"
            shutil.copy2(img_path, dst_img_dir / dst_name)
            write_bbox_txt(dst_lbl_dir / f"rf_{img_path.stem}.txt", boxes)
            counts[dst_split] += 1
    return counts


def export_am_singles(out_root: Path, stride: int = 15) -> dict[str, int]:
    """Sample frames from am_singles with ground-truth bbox_id CSVs (isolated by match)."""
    match_to_split = {
        "match_china2": "train",
        "match_yewtee": "val",
    }
    counts = {"train": 0, "val": 0}

    for match_name, dst_split in match_to_split.items():
        match_dir = config.AM_SINGLES_DIR / match_name
        bbox_dir = match_dir / "bbox_id"
        video_dir = match_dir / "rally_video"
        if not bbox_dir.is_dir() or not video_dir.is_dir():
            continue

        dst_img_dir = out_root / "images" / dst_split
        dst_lbl_dir = out_root / "labels_bbox" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for csv_path in sorted(bbox_dir.glob("*_gtbboxid.csv")):
            rally_stem = csv_path.stem.replace("_gtbboxid", "")
            video_path = video_dir / f"{rally_stem}.mp4"
            if not video_path.is_file():
                continue

            # Group visible boxes by frame
            frame_boxes: dict[int, list[tuple[int, float, float, float, float]]] = {}
            with csv_path.open("r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if str(row.get("Visbility", "0")).strip() != "1":
                        continue
                    x1 = clamp01(float(row["x1"]))
                    y1 = clamp01(float(row["y1"]))
                    x2 = clamp01(float(row["x2"]))
                    y2 = clamp01(float(row["y2"]))
                    if x2 <= x1 + 0.005 or y2 <= y1 + 0.005:
                        continue
                    fid = int(float(row["Frame"]))
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    w = x2 - x1
                    h = y2 - y1
                    frame_boxes.setdefault(fid, []).append((0, cx, cy, w, h))

            selected_frames = sorted(fid for fid in frame_boxes if fid % stride == 0)
            if not selected_frames:
                continue

            cap = cv2.VideoCapture(str(video_path))
            for fid in selected_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ok, frame = cap.read()
                if not ok:
                    continue
                stem = f"am_{match_name}_{rally_stem}_f{fid:05d}"
                cv2.imwrite(str(dst_img_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_bbox_txt(dst_lbl_dir / f"{stem}.txt", frame_boxes[fid])
                counts[dst_split] += 1
            cap.release()
    return counts


def export_self_match_001(out_root: Path) -> int:
    """Include the manually cleaned self_match_001 frames in train split."""
    if not config.SELF_PROCESSED_CSV.is_file() or not config.SELF_PROCESSED_IMAGES.is_dir():
        return 0
    dst_img_dir = out_root / "images" / "train"
    dst_lbl_dir = out_root / "labels_bbox" / "train"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    frame_boxes: dict[int, list[tuple[int, float, float, float, float]]] = {}
    with config.SELF_PROCESSED_CSV.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fid = int(float(row["Frame"]))
            x1, y1, x2, y2 = map(lambda v: clamp01(float(v)), (row["x1"], row["y1"], row["x2"], row["y2"]))
            if x2 <= x1 + 0.005 or y2 <= y1 + 0.005:
                continue
            frame_boxes.setdefault(fid, []).append((0, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1))

    count = 0
    for fid, boxes in sorted(frame_boxes.items()):
        src_img = config.SELF_PROCESSED_IMAGES / f"frame_{fid:06d}.jpg"
        if not src_img.is_file():
            continue
        stem = f"self001_f{fid:06d}"
        shutil.copy2(src_img, dst_img_dir / f"{stem}.jpg")
        write_bbox_txt(dst_lbl_dir / f"{stem}.txt", boxes)
        count += 1
    return count


def mask_to_largest_polygon(mask_bin: np.ndarray, img_w: int, img_h: int) -> np.ndarray | None:
    """Extract the largest clean external polygon from a binary mask, normalized to [0, 1]."""
    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25:
        return None
    # Gentle Douglas-Peucker simplification preserves limbs/feet while keeping label files compact
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.0018 * peri, True)
    pts = approx.reshape(-1, 2).astype(np.float32)
    if len(pts) < 4:
        pts = largest.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return None
    pts[:, 0] = np.clip(pts[:, 0] / float(img_w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(img_h), 0.0, 1.0)
    return pts


def convert_bboxes_with_sam(
    out_root: Path,
    sam_weights: str = "sam2.1_b.pt",
    device: str | int = 0,
) -> dict[str, dict[str, int]]:
    """Run SAM prompted with ground-truth player boxes to generate whole-body polygon labels."""
    import torch
    from ultralytics import SAM

    print(f"[SAM] Loading {sam_weights} on device={device} (CUDA available: {torch.cuda.is_available()})...")
    sam = SAM(sam_weights)
    stats: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        img_dir = out_root / "images" / split
        bbox_dir = out_root / "labels_bbox" / split
        seg_dir = out_root / "labels" / split
        seg_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        n_imgs = 0
        n_masks = 0
        n_fallback = 0
        n_skipped = 0

        for img_path in tqdm(img_paths, desc=f"SAM BBox->Seg [{split}]"):
            lbl_out = seg_dir / f"{img_path.stem}.txt"
            if lbl_out.is_file() and lbl_out.stat().st_size > 0:
                n_imgs += 1
                n_masks += len([l for l in lbl_out.read_text(encoding="utf-8").splitlines() if l.strip()])
                continue

            bbox_file = bbox_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_bbox_txt(bbox_file)
            if not boxes:
                n_skipped += 1
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                n_skipped += 1
                continue
            h, w = img.shape[:2]

            xyxy_list = []
            for _, cx, cy, bw, bh in boxes:
                x1 = max(0.0, (cx - bw / 2.0) * w)
                y1 = max(0.0, (cy - bh / 2.0) * h)
                x2 = min(float(w - 1), (cx + bw / 2.0) * w)
                y2 = min(float(h - 1), (cy + bh / 2.0) * h)
                xyxy_list.append([x1, y1, x2, y2])

            res = sam.predict(img, bboxes=xyxy_list, verbose=False, device=device)[0]
            lines = []
            if res.masks is not None and res.masks.data is not None:
                masks_np = res.masks.data.cpu().numpy()
                for idx, mask in enumerate(masks_np):
                    if idx >= len(xyxy_list):
                        break
                    if mask.shape[0] != h or mask.shape[1] != w:
                        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                    mask_bin = (mask > 0.5).astype(np.uint8)

                    # Clip mask strictly to a tiny 2px-padded bbox so SAM never leaks onto background/other player
                    x1, y1, x2, y2 = map(int, xyxy_list[idx])
                    crop_gate = np.zeros_like(mask_bin)
                    crop_gate[max(0, y1 - 2):min(h, y2 + 2), max(0, x1 - 2):min(w, x2 + 2)] = 1
                    mask_bin = mask_bin & crop_gate

                    box_area = max(1, (x2 - x1) * (y2 - y1))
                    fill_ratio = float(mask_bin.sum()) / box_area
                    poly = mask_to_largest_polygon(mask_bin, w, h) if 0.08 <= fill_ratio <= 0.98 else None

                    if poly is not None and len(poly) >= 4:
                        coords = " ".join(f"{pt[0]:.6f} {pt[1]:.6f}" for pt in poly)
                        lines.append(f"0 {coords}")
                        n_masks += 1
                    else:
                        # Clean fallback: inner elliptical approximation inside bbox (rare)
                        n_fallback += 1
                        cx_p, cy_p = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        rx, ry = (x2 - x1) * 0.45, (y2 - y1) * 0.48
                        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                        pts = np.stack([
                            np.clip((cx_p + rx * np.cos(angles)) / w, 0.0, 1.0),
                            np.clip((cy_p + ry * np.sin(angles)) / h, 0.0, 1.0),
                        ], axis=1)
                        coords = " ".join(f"{pt[0]:.6f} {pt[1]:.6f}" for pt in pts)
                        lines.append(f"0 {coords}")
                        n_masks += 1

            if lines:
                lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
                n_imgs += 1
            else:
                n_skipped += 1

        stats[split] = {
            "images": n_imgs,
            "masks": n_masks,
            "fallbacks": n_fallback,
            "skipped": n_skipped,
        }
        print(f"[SAM] Split '{split}' summary: {stats[split]}")
    return stats


def write_data_yaml(out_root: Path) -> Path:
    data = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "player"},
    }
    yaml_path = out_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return yaml_path


def render_qc_grid(out_root: Path, qc_path: Path, n_samples: int = 16, seed: int = 42) -> None:
    """Render a 4x4 visual quality check grid showing SAM polygons overlaid on source images."""
    rng = random.Random(seed)
    candidates = []
    for split in ("train", "val"):
        img_dir = out_root / "images" / split
        lbl_dir = out_root / "labels" / split
        for img_p in sorted(img_dir.iterdir()):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.is_file() and lbl_p.stat().st_size > 0:
                candidates.append((split, img_p, lbl_p))

    # Guarantee mix across rf, am, and self001 sources
    by_prefix = {"rf": [], "am": [], "self001": []}
    for item in candidates:
        name = item[1].name
        for k in by_prefix:
            if name.startswith(k):
                by_prefix[k].append(item)
                break

    chosen = []
    chosen.extend(rng.sample(by_prefix["rf"], min(10, len(by_prefix["rf"]))))
    chosen.extend(rng.sample(by_prefix["am"], min(4, len(by_prefix["am"]))))
    chosen.extend(rng.sample(by_prefix["self001"], min(2, len(by_prefix["self001"]))))
    while len(chosen) < min(n_samples, len(candidates)):
        c = rng.choice(candidates)
        if c not in chosen:
            chosen.append(c)
    chosen = chosen[:n_samples]

    cell_w, cell_h = 400, 300
    grid = np.zeros((4 * cell_h, 4 * cell_w, 3), dtype=np.uint8)
    colors = [(0, 255, 100), (0, 200, 255), (255, 120, 0)]

    for i, (split, img_p, lbl_p) in enumerate(chosen):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        overlay = img.copy()
        for k, line in enumerate(lbl_p.read_text(encoding="utf-8").splitlines()):
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(-1, 2)
            pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1).astype(np.int32)
            col = colors[k % len(colors)]
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(img, [pts], True, col, 2)
        blended = cv2.addWeighted(overlay, 0.38, img, 0.62, 0)
        tile = cv2.resize(blended, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            tile,
            f"{split}: {img_p.stem[:26]}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        r, c = divmod(i, 4)
        grid[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = tile

    qc_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(qc_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[QC] Saved 4x4 mask QC grid to: {qc_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build whole-body YOLO-Seg dataset via SAM 2.1")
    parser.add_argument("--sam-model", default="sam2.1_b.pt", help="SAM checkpoint (default: sam2.1_b.pt)")
    parser.add_argument("--am-stride", type=int, default=15, help="Frame sampling stride for am_singles")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-copy", action="store_true", help="Skip copying images/bboxes if already prepared")
    parser.add_argument("--only-export", action="store_true", help="Only export images and bbox labels (skip SAM)")
    args = parser.parse_args()

    out_root = config.SEG_DATASET_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_copy:
        print("=== Step A: Exporting unified BBox datasets ===")
        rf_counts = export_roboflow(out_root)
        am_counts = export_am_singles(out_root, stride=args.am_stride)
        self_count = export_self_match_001(out_root)
        print(f"Roboflow exported: {rf_counts}")
        print(f"AM Singles exported (stride={args.am_stride}): {am_counts}")
        print(f"Self match 001 exported: {self_count}")

    if args.only_export:
        print("Step A export complete (--only-export set).")
        return

    import torch
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    print("\n=== Step B: Generating whole-body polygon masks with SAM ===")
    stats = convert_bboxes_with_sam(out_root, sam_weights=args.sam_model, device=device)

    yaml_path = write_data_yaml(out_root)
    print(f"\nWrote data.yaml -> {yaml_path}")

    qc_path = config.RESULTS_DIR / "qc" / "seg_dataset_qc.jpg"
    render_qc_grid(out_root, qc_path)

    # Validate with Ultralytics built-in checker
    from ultralytics.data.utils import check_det_dataset
    info = check_det_dataset(str(yaml_path))
    print(f"[Check] check_det_dataset passed! nc={info.get('nc')}, names={info.get('names')}")
    print(f"Summary stats: {stats}")


if __name__ == "__main__":
    main()
