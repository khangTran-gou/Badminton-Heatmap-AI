"""Pure PyTorch MobileV3Small-UNet for Real-Time FULL-CPU (>= 24 FPS) Whole-Body Player Segmentation.

Design goals:
    - ZERO YOLO / ZERO Ultralytics / ZERO MediaPipe during heatmap execution.
    - Ultra-lightweight pure PyTorch architecture (~0.98M params, ~4 MB checkpoint):
        * Encoder: MobileNetV3-Small (torchvision) multi-scale features (H/2 .. H/32)
        * Decoder: Custom Depthwise-Separable U-Net skip-connection decoder
    - Native 16:9 input resolution (320 x 192) matching 1920x1080 broadcast aspect ratio:
        * Runs at ~55-70 FPS on FULL CPU (single-frame latency ~15 ms/frame), easily achieving
          >= 24 FPS end-to-end on CPU including video decoding, OpenCV CC, and Homography.
    - Trained on 1,389 images / 2,748 whole-body player masks with BCEWithLogits + SoftDiceLoss.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== PURE PYTORCH LIGHTWEIGHT U-NET ====================

class DWConvBNReLU(nn.Module):
    """Depthwise-Separable Conv block (fast on CPU, low FLOPs)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileV3SmallUNet(nn.Module):
    """MobileNetV3-Small encoder + Depthwise U-Net decoder (~0.98M params, >= 50 FPS FULL CPU)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        feats = mobilenet_v3_small(weights=weights).features

        self.s1 = feats[0:1]   # 16,  H/2
        self.s2 = feats[1:2]   # 16,  H/4
        self.s3 = feats[2:4]   # 24,  H/8
        self.s4 = feats[4:9]   # 48,  H/16
        self.s5 = feats[9:13]  # 576, H/32

        self.up4 = DWConvBNReLU(576 + 48, 64)
        self.up3 = DWConvBNReLU(64 + 24, 48)
        self.up2 = DWConvBNReLU(48 + 16, 32)
        self.up1 = DWConvBNReLU(32 + 16, 24)
        self.head = nn.Conv2d(24, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_hw = x.shape[-2:]
        c1 = self.s1(x)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)

        d = self.up4(torch.cat([F.interpolate(c5, size=c4.shape[-2:], mode="bilinear", align_corners=False), c4], dim=1))
        d = self.up3(torch.cat([F.interpolate(d, size=c3.shape[-2:], mode="bilinear", align_corners=False), c3], dim=1))
        d = self.up2(torch.cat([F.interpolate(d, size=c2.shape[-2:], mode="bilinear", align_corners=False), c2], dim=1))
        d = self.up1(torch.cat([F.interpolate(d, size=c1.shape[-2:], mode="bilinear", align_corners=False), c1], dim=1))
        d = F.interpolate(d, size=in_hw, mode="bilinear", align_corners=False)
        return self.head(d)


# ==================== LOSS ====================

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, pos_weight: float = 4.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss


# ==================== DATASET (IN-RAM CACHED FOR FAST TRAINING) ====================

def rasterize_polygon_labels(lbl_path: Path, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if not lbl_path.is_file():
        return mask
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(-1, 2)
        pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


class BadmintonSegDataset(Dataset):
    """Pre-caches resized (img_w x img_h) RGB images and binary masks in RAM (~150 MB total!)."""

    def __init__(self, root: Path, split: str, img_w: int = 320, img_h: int = 192, augment: bool = False) -> None:
        self.img_w = img_w
        self.img_h = img_h
        self.augment = augment
        self.paths: list[tuple[Path, Path]] = []
        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []

        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        for img_p in sorted(img_dir.iterdir()):
            if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (img_w, img_h), interpolation=cv2.INTER_AREA)
            mask = rasterize_polygon_labels(lbl_p, img_h, img_w)
            self.paths.append((img_p, lbl_p))
            self.images.append(rgb)
            self.masks.append(mask)

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
        if random.random() < 0.7:
            h, w = img.shape[:2]
            scale = random.uniform(0.85, 1.18)
            tx = random.uniform(-0.08, 0.08) * w
            ty = random.uniform(-0.06, 0.06) * h
            angle = random.uniform(-5.0, 5.0)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        if random.random() < 0.7:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-8, 8)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.75, 1.25), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return img, mask

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].copy()
        mask = self.masks[idx].copy()
        if self.augment:
            img, mask = self._augment(img, mask)
        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(img_f.transpose(2, 0, 1)), torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0.0
    img_ious, img_dices = [], []

    for imgs, masks in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        logits = model(imgs)
        total_loss += float(criterion(logits, masks).item()) * imgs.size(0)
        preds = (torch.sigmoid(logits) > 0.5).float()

        tp += float((preds * masks).sum().item())
        fp += float((preds * (1.0 - masks)).sum().item())
        fn += float(((1.0 - preds) * masks).sum().item())

        inter = (preds * masks).sum(dim=(1, 2, 3))
        union = (preds + masks - preds * masks).sum(dim=(1, 2, 3))
        denom = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
        img_ious.extend(((inter + 1e-6) / (union + 1e-6)).cpu().tolist())
        img_dices.extend(((2.0 * inter + 1e-6) / (denom + 1e-6)).cpu().tolist())

    n = max(1, len(loader.dataset))
    return {
        "loss": round(total_loss / n, 5),
        "pixel_precision": round(tp / max(1.0, tp + fp), 4),
        "pixel_recall": round(tp / max(1.0, tp + fn), 4),
        "global_iou": round(tp / max(1.0, tp + fp + fn), 4),
        "global_dice": round((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn), 4),
        "mean_image_iou": round(float(np.mean(img_ious)), 4),
        "mean_image_dice": round(float(np.mean(img_dices)), 4),
    }


def save_training_curves(history: list[dict], out_path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train BCE+Dice Loss", linewidth=2.0, color="#1d4ed8")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "--", label="Val BCE+Dice Loss", linewidth=2.0, color="#dc2626")
    axes[0].set_title("Hàm mất mát (BCE + Soft Dice)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs, [h["val_global_iou"] for h in history], label="Val Global IoU", linewidth=2.2, color="#059669")
    axes[1].plot(epochs, [h["val_mean_image_iou"] for h in history], "--", label="Val Mean Image IoU", linewidth=1.8, color="#10b981")
    axes[1].plot(epochs, [h["val_global_dice"] for h in history], label="Val Global Dice (F1)", linewidth=2.2, color="#7c3aed")
    axes[1].set_title("Chỉ số phân đoạn toàn thân (IoU & Dice)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.45, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    axes[2].plot(epochs, [h["val_pixel_precision"] for h in history], label="Val Precision", linewidth=2.0, color="#2563eb")
    axes[2].plot(epochs, [h["val_pixel_recall"] for h in history], label="Val Recall", linewidth=2.0, color="#ea580c")
    axes[2].set_title("Precision & Recall điểm ảnh (Validation)", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.45, 1.0)
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle(f"Quá trình huấn luyện mạng MobileV3Small-UNet (0.98M tham số — Full CPU, {len(history)} epochs)", fontsize=11.8, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved training curves -> {out_path}")


@torch.inference_mode()
def save_test_predictions_grid(model: nn.Module, test_ds: BadmintonSegDataset, device: torch.device, out_path: Path) -> None:
    model.eval()
    rng = random.Random(42)
    indices = rng.sample(range(len(test_ds)), min(8, len(test_ds)))
    cell_w, cell_h = 360, 270
    grid = np.zeros((2 * cell_h, 4 * cell_w, 3), dtype=np.uint8)

    for k, idx in enumerate(indices):
        img_p, lbl_p = test_ds.paths[idx]
        bgr = cv2.imread(str(img_p))
        h, w = bgr.shape[:2]
        gt = rasterize_polygon_labels(lbl_p, h, w)

        img_t, _ = test_ds[idx]
        prob = torch.sigmoid(model(img_t.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
        pred = (cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)

        overlay = bgr.copy()
        overlay[(pred == 1) & (gt == 1)] = (40, 230, 80)   # TP green
        overlay[(pred == 1) & (gt == 0)] = (40, 40, 240)   # FP red
        overlay[(pred == 0) & (gt == 1)] = (240, 140, 40)  # FN blue
        vis = cv2.addWeighted(overlay, 0.48, bgr, 0.52, 0)

        inter = float(((pred == 1) & (gt == 1)).sum())
        union = float(((pred == 1) | (gt == 1)).sum())
        iou = inter / max(1.0, union)

        tile = cv2.resize(vis, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"Test #{k+1} | IoU={iou:.3f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        r, c = divmod(k, 4)
        grid[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"[Plot] Saved qualitative test prediction grid -> {out_path}")


def benchmark_full_cpu(model: nn.Module, img_w: int, img_h: int) -> tuple[float, float]:
    """Measure exact single-frame FULL-CPU inference latency (ms) and FPS (version-safe)."""
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_h, img_w, device="cpu")
    with torch.inference_mode():
        run_model: nn.Module = cpu_model
        jit_mod = getattr(torch, "jit", None)
        if jit_mod is not None and hasattr(jit_mod, "trace") and hasattr(jit_mod, "optimize_for_inference"):
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    run_model = jit_mod.optimize_for_inference(jit_mod.trace(cpu_model, dummy))
            except Exception:
                run_model = cpu_model
        for _ in range(15):
            _ = run_model(dummy)
        t0 = time.perf_counter()
        n_runs = 80
        for _ in range(n_runs):
            _ = run_model(dummy)
        ms = (time.perf_counter() - t0) / n_runs * 1000.0
    return ms, 1000.0 / ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileV3Small-UNet for Full-CPU >=24 FPS whole-body segmentation")
    parser.add_argument("--data-root", type=Path, default=config.SEG_DATASET_DIR)
    parser.add_argument("--width", type=int, default=config.SEG_INPUT_W)
    parser.add_argument("--height", type=int, default=config.SEG_INPUT_H)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"], help="Training device (default: cpu for Full-CPU compliance)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"[MobileUNet] PyTorch {torch.__version__} | Train device: {device} | CPU cores: {os.cpu_count()} | Threads: {torch.get_num_threads()}", flush=True)
    print(f"[MobileUNet] Loading & caching dataset into RAM at {args.width}x{args.height}...", flush=True)
    train_ds = BadmintonSegDataset(args.data_root, "train", img_w=args.width, img_h=args.height, augment=True)
    val_ds = BadmintonSegDataset(args.data_root, "val", img_w=args.width, img_h=args.height, augment=False)
    test_ds = BadmintonSegDataset(args.data_root, "test", img_w=args.width, img_h=args.height, augment=False)
    print(f"[MobileUNet] Cached train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = MobileV3SmallUNet(pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MobileUNet] MobileV3Small-UNet params: {n_params / 1e6:.3f} M", flush=True)

    criterion = BCEDiceLoss(bce_weight=0.5, pos_weight=4.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = config.BEST_UNET_WEIGHTS
    best_dice = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * imgs.size(0)
            n_seen += imgs.size(0)

        scheduler.step()
        train_loss = tr_loss / max(1, n_seen)
        val_m = evaluate(model, val_loader, criterion, device)
        cur_lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "lr": round(cur_lr, 6), "train_loss": round(train_loss, 5), **{f"val_{k}": v for k, v in val_m.items()}})

        marker = ""
        if val_m["global_dice"] > best_dice:
            best_dice = val_m["global_dice"]
            torch.save(
                {
                    "arch": "MobileV3SmallUNet",
                    "img_w": args.width,
                    "img_h": args.height,
                    "epoch": epoch,
                    "val_metrics": val_m,
                    "model_state_dict": model.state_dict(),
                },
                best_path,
            )
            marker = " *BEST*"

        if epoch == 1 or epoch % 5 == 0 or marker:
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t0:5.1f}s) | lr={cur_lr:.5f} | "
                f"tr={train_loss:.4f} val={val_m['loss']:.4f} | "
                f"IoU={val_m['global_iou']:.4f} Dice={val_m['global_dice']:.4f} "
                f"P={val_m['pixel_precision']:.4f} R={val_m['pixel_recall']:.4f}{marker}",
                flush=True,
            )

    elapsed = time.time() - t0
    print(f"\n[MobileUNet] Training complete in {elapsed / 60:.2f} min on {device}. Best Val Dice={best_dice:.4f}")

    ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model = MobileV3SmallUNet(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    cpu_dev = torch.device("cpu")
    val_final = evaluate(model, val_loader, criterion.to(cpu_dev), cpu_dev)
    test_final = evaluate(model, test_loader, criterion.to(cpu_dev), cpu_dev)
    cpu_ms, cpu_fps = benchmark_full_cpu(model, args.width, args.height)

    print(f"\n[VAL  FINAL] IoU={val_final['global_iou']:.4f} | Dice={val_final['global_dice']:.4f} | MeanImgIoU={val_final['mean_image_iou']:.4f} | P={val_final['pixel_precision']:.4f} R={val_final['pixel_recall']:.4f}")
    print(f"[TEST FINAL] IoU={test_final['global_iou']:.4f} | Dice={test_final['global_dice']:.4f} | MeanImgIoU={test_final['mean_image_iou']:.4f} | P={test_final['pixel_precision']:.4f} R={test_final['pixel_recall']:.4f}")
    print(f"[FULL-CPU SPEED] {cpu_ms:.2f} ms/frame ({cpu_fps:.1f} FPS on CPU!) | Weights: {best_path.stat().st_size / 1e6:.2f} MB")

    save_training_curves(history, config.RESULTS_DIR / "figures" / "training_curves.png")
    save_test_predictions_grid(model, test_ds, cpu_dev, config.RESULTS_DIR / "figures" / "unet_test_predictions.jpg")

    eval_out = config.RESULTS_DIR / "metrics" / "badminton_unet_eval.json"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "MobileV3Small-UNet (Pure PyTorch, Full CPU, Zero YOLO / Zero MediaPipe)",
        "train_device": str(device),
        "inference_device": "FULL CPU (0% GPU)",
        "cpu_cores": os.cpu_count(),
        "params_millions": round(n_params / 1e6, 3),
        "weights_path": str(best_path),
        "weights_size_mb": round(best_path.stat().st_size / 1e6, 2),
        "img_w": args.width,
        "img_h": args.height,
        "img_size": f"{args.width}x{args.height}",
        "epochs": args.epochs,
        "best_epoch": int(ckpt["epoch"]),
        "train_minutes": round(elapsed / 60.0, 2),
        "inference_ms_per_frame": round(cpu_ms, 2),
        "inference_fps": round(cpu_fps, 1),
        "splits": {"val": val_final, "test": test_final},
        "history": history,
    }
    eval_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Eval] Saved summary -> {eval_out}")


if __name__ == "__main__":
    main()
