#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
train_seg_synthetic_to_real_v2.py

Train binary segmentation models on SYNTHETIC images only,
validate on REAL images, optionally test on REAL images,
and save a few visual test predictions.

Supported models (segmentation_models_pytorch):
- unet
- unetplusplus
- deeplabv3plus
- linknet
- pspnet
"""

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    import segmentation_models_pytorch as smp
except Exception as e:
    raise RuntimeError(
        "segmentation_models_pytorch is required. Install it with:\n"
        "pip install segmentation-models-pytorch timm"
    ) from e

try:
    import wandb
except Exception:
    wandb = None


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def list_image_files(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])


def resize_pair(img: np.ndarray, mask: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    img_pil = Image.fromarray(img.astype(np.uint8), mode="L")
    msk_pil = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    img_pil = img_pil.resize((size, size), resample=Image.BILINEAR)
    msk_pil = msk_pil.resize((size, size), resample=Image.NEAREST)
    img = np.array(img_pil).astype(np.uint8)
    mask = (np.array(msk_pil) > 0).astype(np.uint8)
    return img, mask


def random_crop_and_resize(img: np.ndarray, mask: np.ndarray, crop_scale_range: Tuple[float, float] = (0.75, 1.0)) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    scale = random.uniform(*crop_scale_range)
    crop_h = max(32, int(h * scale))
    crop_w = max(32, int(w * scale))
    if crop_h >= h or crop_w >= w:
        return img, mask
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    img_crop = img[top:top + crop_h, left:left + crop_w]
    mask_crop = mask[top:top + crop_h, left:left + crop_w]
    return resize_pair(img_crop, mask_crop, h)


def maybe_clip_intensity(img: np.ndarray, clip_limit: int = 8) -> np.ndarray:
    lo = random.randint(0, clip_limit)
    hi = random.randint(255 - clip_limit, 255)
    if hi <= lo:
        return img
    img = np.clip(img, lo, hi).astype(np.float32)
    img = (img - lo) / max(1.0, hi - lo) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def simple_augment(
    img: np.ndarray,
    mask: np.ndarray,
    do_hflip: bool = True,
    do_vflip: bool = True,
    do_rotate: bool = True,
    do_crop: bool = True,
    do_intensity: bool = True,
    do_noise: bool = True,
    do_clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    if do_hflip and random.random() < 0.5:
        img = np.fliplr(img).copy()
        mask = np.fliplr(mask).copy()
    if do_vflip and random.random() < 0.5:
        img = np.flipud(img).copy()
        mask = np.flipud(mask).copy()
    if do_rotate and random.random() < 0.4:
        k = random.choice([1, 2, 3])
        img = np.rot90(img, k).copy()
        mask = np.rot90(mask, k).copy()
    if do_crop and random.random() < 0.35:
        img, mask = random_crop_and_resize(img, mask, crop_scale_range=(0.75, 0.95))
    if do_intensity and random.random() < 0.4:
        alpha = random.uniform(0.9, 1.12)
        beta = random.uniform(-10, 10)
        img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)
    if do_clip and random.random() < 0.25:
        img = maybe_clip_intensity(img, clip_limit=10)
    if do_noise and random.random() < 0.25:
        std = random.uniform(1.0, 4.0)
        noise = np.random.normal(0, std, size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, mask


def to_tensor_image(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


def to_tensor_mask(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)


class BinarySegDataset(Dataset):
    def __init__(self, img_dir: str, mask_dir: str, image_size: int = 256, augment: bool = False, aug_cfg: Optional[Dict] = None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.augment = augment
        self.aug_cfg = aug_cfg or {}

        images = list_image_files(self.img_dir)
        if len(images) == 0:
            raise RuntimeError(f"No images found in {self.img_dir}")

        self.samples = []
        for ip in images:
            mp = self.mask_dir / ip.name
            if mp.exists():
                self.samples.append((ip, mp))

        if len(self.samples) == 0:
            raise RuntimeError(f"No matching image-mask pairs between {self.img_dir} and {self.mask_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        ip, mp = self.samples[idx]
        img = np.array(Image.open(ip).convert("L"))
        mask = (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)
        img, mask = resize_pair(img, mask, self.image_size)
        if self.augment:
            img, mask = simple_augment(img, mask, **self.aug_cfg)
        return {
            "image": to_tensor_image(img),
            "mask": to_tensor_mask(mask),
            "image_path": str(ip),
            "mask_path": str(mp),
        }


def build_model(model_name: str, encoder_name: str, encoder_weights: Optional[str], in_channels: int = 1, classes: int = 1):
    common = dict(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
    name = model_name.lower()
    if name == "unet":
        return smp.Unet(**common)
    if name == "unetplusplus":
        return smp.UnetPlusPlus(**common)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(**common)
    if name == "linknet":
        return smp.Linknet(**common)
    if name == "pspnet":
        return smp.PSPNet(**common)
    raise ValueError(f"Unsupported model: {model_name}")


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(1, 2, 3))
        den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + self.eps
        return 1.0 - (num / den).mean()


@torch.no_grad()
def evaluate(model, loader, device, criterion_bce, criterion_dice, threshold: float = 0.5) -> Dict[str, float]:
    model.eval()
    losses = []
    all_tp = all_fp = all_fn = 0.0

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        loss = 0.5 * criterion_bce(logits, y) + 0.5 * criterion_dice(logits, y)
        losses.append(float(loss.item()))

        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

        all_tp += (preds * y).sum().item()
        all_fp += (preds * (1 - y)).sum().item()
        all_fn += ((1 - preds) * y).sum().item()

    precision = all_tp / (all_tp + all_fp + 1e-8)
    recall = all_tp / (all_tp + all_fn + 1e-8)
    dice = (2 * all_tp) / (2 * all_tp + all_fp + all_fn + 1e-8)
    iou = all_tp / (all_tp + all_fp + all_fn + 1e-8)

    return {
        "loss": float(np.mean(losses)) if losses else math.nan,
        "precision": float(precision),
        "recall": float(recall),
        "dice": float(dice),
        "iou": float(iou),
    }


@torch.no_grad()
def evaluate_with_threshold_sweep(
    model,
    loader,
    device,
    criterion_bce,
    criterion_dice,
    thresholds: List[float],
) -> Dict[str, object]:
    best_iou = -1.0
    best_threshold = None
    best_stats = None
    all_results = []

    for threshold in thresholds:
        stats = evaluate(model, loader, device, criterion_bce, criterion_dice, threshold=float(threshold))
        row = {"threshold": float(threshold), **stats}
        all_results.append(row)
        if stats["iou"] > best_iou:
            best_iou = stats["iou"]
            best_threshold = float(threshold)
            best_stats = stats.copy()

    return {
        "best_threshold": best_threshold,
        "best_stats": best_stats,
        "all_results": all_results,
    }


def train_one_epoch(model, loader, optimizer, device, criterion_bce, criterion_dice) -> Dict[str, float]:
    model.train()
    losses = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        loss = 0.5 * criterion_bce(logits, y) + 0.5 * criterion_dice(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return {"loss": float(np.mean(losses)) if losses else math.nan}


@torch.no_grad()
def save_test_previews(model, loader, device, out_dir: Path, threshold: float = 0.5, max_images: int = 10):
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs >= threshold).astype(np.float32)
        imgs = x.detach().cpu().numpy()
        gts = y.detach().cpu().numpy()

        for i in range(imgs.shape[0]):
            if saved >= max_images:
                return

            img = imgs[i, 0]
            gt = gts[i, 0]
            prob = probs[i, 0]
            pred = preds[i, 0]

            fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
            axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[0].set_title("Image")
            axes[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("GT")
            axes[2].imshow(prob, cmap="viridis", vmin=0, vmax=1)
            axes[2].set_title("Prob")
            axes[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[3].set_title("Pred")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"test_preview_{saved:02d}.png", bbox_inches="tight")
            plt.close(fig)
            saved += 1


@dataclass
class Config:
    model: str
    encoder_name: str
    encoder_weights: Optional[str]
    train_img_dir: str
    train_mask_dir: str
    val_img_dir: str
    val_mask_dir: str
    test_img_dir: Optional[str]
    test_mask_dir: Optional[str]
    out_dir: str
    image_size: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    num_workers: int
    threshold: float
    early_stop_patience: int
    seed: int
    deterministic: bool
    wandb_project: str
    wandb_entity: Optional[str]
    wandb_run_name: Optional[str]
    wandb_mode: str
    train_from_scratch: bool
    use_augment: bool
    aug_hflip: bool
    aug_vflip: bool
    aug_rotate: bool
    aug_crop: bool
    aug_intensity: bool
    aug_noise: bool
    aug_clip: bool
    use_val_threshold_sweep: bool
    thresholds: str


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["unet", "unetplusplus", "deeplabv3plus", "linknet", "pspnet"])
    parser.add_argument("--encoder_name", type=str, default="resnet34")
    parser.add_argument("--encoder_weights", type=str, default="imagenet")
    parser.add_argument("--train_from_scratch", action="store_true")
    parser.add_argument("--train_img_dir", type=str, required=True)
    parser.add_argument("--train_mask_dir", type=str, required=True)
    parser.add_argument("--val_img_dir", type=str, required=True)
    parser.add_argument("--val_mask_dir", type=str, required=True)
    parser.add_argument("--test_img_dir", type=str, default="")
    parser.add_argument("--test_mask_dir", type=str, default="")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--use_val_threshold_sweep", action="store_true")
    parser.add_argument("--thresholds", type=str, default="0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--early_stop_patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_run_name", type=str, default="")
    parser.add_argument("--wandb_mode", type=str, default="disabled", choices=["online", "offline", "disabled"])
    parser.add_argument("--save_test_previews", action="store_true")
    parser.add_argument("--num_test_previews", type=int, default=10)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--aug_hflip", action="store_true")
    parser.add_argument("--aug_vflip", action="store_true")
    parser.add_argument("--aug_rotate", action="store_true")
    parser.add_argument("--aug_crop", action="store_true")
    parser.add_argument("--aug_intensity", action="store_true")
    parser.add_argument("--aug_noise", action="store_true")
    parser.add_argument("--aug_clip", action="store_true")
    args = parser.parse_args()
    threshold_list = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    encoder_weights = None if (args.train_from_scratch or str(args.encoder_weights).lower() == "none") else args.encoder_weights
    test_img_dir = args.test_img_dir if args.test_img_dir else None
    test_mask_dir = args.test_mask_dir if args.test_mask_dir else None

    cfg = Config(
        model=args.model,
        encoder_name=args.encoder_name,
        encoder_weights=encoder_weights,
        train_img_dir=args.train_img_dir,
        train_mask_dir=args.train_mask_dir,
        val_img_dir=args.val_img_dir,
        val_mask_dir=args.val_mask_dir,
        test_img_dir=test_img_dir,
        test_mask_dir=test_mask_dir,
        out_dir=args.out_dir,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        threshold=args.threshold,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
        deterministic=args.deterministic,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity if args.wandb_entity else None,
        wandb_run_name=args.wandb_run_name if args.wandb_run_name else None,
        wandb_mode=args.wandb_mode,
        train_from_scratch=args.train_from_scratch,
        use_augment=not args.no_augment,
        aug_hflip=args.aug_hflip,
        aug_vflip=args.aug_vflip,
        aug_rotate=args.aug_rotate,
        aug_crop=args.aug_crop,
        aug_intensity=args.aug_intensity,
        aug_noise=args.aug_noise,
        aug_clip=args.aug_clip,
        use_val_threshold_sweep=args.use_val_threshold_sweep,
        thresholds=args.thresholds,
    )

    out_dir = Path(cfg.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), out_dir / "config.json")

    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    aug_flags = {
        "do_hflip": args.aug_hflip,
        "do_vflip": args.aug_vflip,
        "do_rotate": args.aug_rotate,
        "do_crop": args.aug_crop,
        "do_intensity": args.aug_intensity,
        "do_noise": args.aug_noise,
        "do_clip": args.aug_clip,
    }
    any_explicit_aug = any(aug_flags.values())
    if not args.no_augment and not any_explicit_aug:
        aug_flags = {
            "do_hflip": True,
            "do_vflip": True,
            "do_rotate": True,
            "do_crop": True,
            "do_intensity": True,
            "do_noise": True,
            "do_clip": False,
        }
    use_augment = (not args.no_augment) and any(aug_flags.values())

    train_ds = BinarySegDataset(cfg.train_img_dir, cfg.train_mask_dir, image_size=cfg.image_size, augment=use_augment, aug_cfg=aug_flags)
    val_ds = BinarySegDataset(cfg.val_img_dir, cfg.val_mask_dir, image_size=cfg.image_size, augment=False)
    test_ds = BinarySegDataset(cfg.test_img_dir, cfg.test_mask_dir, image_size=cfg.image_size, augment=False) if (cfg.test_img_dir and cfg.test_mask_dir) else None

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True) if test_ds is not None else None

    model = build_model(cfg.model, cfg.encoder_name, cfg.encoder_weights, in_channels=1, classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_dice = DiceLoss()

    run = None
    if cfg.wandb_project and cfg.wandb_mode != "disabled" and wandb is not None:
        run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=cfg.wandb_run_name,
            mode=cfg.wandb_mode,
            config=asdict(cfg),
        )

    best_val_iou = -1.0
    best_epoch = -1
    best_val_threshold = float(cfg.threshold)
    patience_counter = 0
    history = []
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, criterion_bce, criterion_dice)
        if cfg.use_val_threshold_sweep:
            sweep_out = evaluate_with_threshold_sweep(
                model,
                val_loader,
                device,
                criterion_bce,
                criterion_dice,
                thresholds=threshold_list,
            )
            val_stats = sweep_out["best_stats"]
            val_threshold = float(sweep_out["best_threshold"])
            val_sweep_results = sweep_out["all_results"]
        else:
            val_stats = evaluate(model, val_loader, device, criterion_bce, criterion_dice, threshold=cfg.threshold)
            val_threshold = float(cfg.threshold)
            val_sweep_results = None

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "val_iou": val_stats["iou"],
            "val_dice": val_stats["dice"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
            "val_threshold": val_threshold,
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | train_loss={row['train_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | val_iou={row['val_iou']:.4f} | "
            f"val_dice={row['val_dice']:.4f} | val_thr={row['val_threshold']:.2f}"
        )

        if run is not None:
            wandb.log(row)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": asdict(cfg),
                "val_stats": val_stats,
                "best_threshold": val_threshold,
                "val_sweep_results": val_sweep_results,
            },
            ckpt_dir / "last.pt",
        )

        if row["val_iou"] > best_val_iou:
            best_val_iou = row["val_iou"]
            best_epoch = epoch
            best_val_threshold = val_threshold
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": asdict(cfg),
                    "val_stats": val_stats,
                    "best_threshold": val_threshold,
                    "val_sweep_results": val_sweep_results,
                },
                ckpt_dir / "best_iou.pt",
            )
        else:
            patience_counter += 1

        if patience_counter >= cfg.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best val IoU: {best_val_iou:.4f}")
            break

    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()) if history else ["epoch"])
        writer.writeheader()
        for r in history:
            writer.writerow(r)

    summary = {
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "best_val_threshold": best_val_threshold,
        "used_val_threshold_sweep": bool(cfg.use_val_threshold_sweep),
        "wall_time_min": (time.time() - t0) / 60.0,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds) if test_ds is not None else 0,
    }

    if test_loader is not None and (ckpt_dir / "best_iou.pt").exists():
        best_ckpt = torch.load(ckpt_dir / "best_iou.pt", map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_threshold = float(best_ckpt.get("best_threshold", cfg.threshold))
        test_stats = evaluate(model, test_loader, device, criterion_bce, criterion_dice, threshold=test_threshold)
        summary.update({
            "selected_threshold": test_threshold,
            "test_loss": test_stats["loss"],
            "test_iou": test_stats["iou"],
            "test_dice": test_stats["dice"],
            "test_precision": test_stats["precision"],
            "test_recall": test_stats["recall"],
        })
        print("Test stats:", test_stats)

        if args.save_test_previews:
            preview_dir = plots_dir / "test_previews"
            save_test_previews(model, test_loader, device, preview_dir, threshold=test_threshold, max_images=args.num_test_previews)
            print("Saved test previews to", preview_dir)

        if run is not None:
            wandb.log({
                "test/threshold": test_threshold,
                "test/loss": test_stats["loss"],
                "test/iou": test_stats["iou"],
                "test/dice": test_stats["dice"],
                "test/precision": test_stats["precision"],
                "test/recall": test_stats["recall"],
            })

    save_json(summary, out_dir / "summary.json")
    print("Saved summary to", out_dir / "summary.json")

    if run is not None:
        wandb.summary.update(summary)
        run.finish()


if __name__ == "__main__":
    main()
