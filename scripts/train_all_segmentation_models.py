#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
run_seg_all_models_all_banks.py

Launch segmentation training for all selected models across all synthetic banks,
aggregate metrics, and save paper-ready plots.

Expected structure
------------------
data/
  synthetic_banks/
    subset_001_from_subset_010_seed0/
      images/
      masks/
    ...
  real_eval/
    val/
      images/
      masks/
    test/
      images/
      masks/

Typical use
-----------
python run_seg_all_models_all_banks.py \
  --train_script train_seg_synthetic_to_real.py \
  --synthetic_root data/synthetic_banks \
  --val_img_dir data/real_eval/val/images \
  --val_mask_dir data/real_eval/val/masks \
  --test_img_dir data/real_eval/test/images \
  --test_mask_dir data/real_eval/test/masks \
  --out_root runs_seg/synthetic_only \
  --models "unetplusplus,deeplabv3plus,linknet,pspnet" \
  --encoder_name resnet34 \
  --encoder_weights imagenet \
  --epochs 100 \
  --batch_size 8 \
  --lr 1e-4 \
  --wandb_project oilspill-seg \
  --run_prefix synth_only
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def list_bank_dirs(root: Path):
    banks = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p / "images").exists() and (p / "masks").exists():
            banks.append(p)
    return banks


def parse_bank_name(name: str):
    m = re.match(r"subset_(\d+)_from_subset_(\d+)_seed(\d+)", name)
    if m:
        return {
            "target_subset": int(m.group(1)),
            "source_subset": int(m.group(2)),
            "seed": int(m.group(3)),
        }
    return {"target_subset": None, "source_subset": None, "seed": None}


def subset_label(num):
    if pd.isna(num) or num is None:
        return "NA"
    return f"S{int(num):02d}"


def run_cmd(cmd, dry_run=False):
    print("\n>>>", " ".join(cmd))
    if dry_run:
        return 0
    proc = subprocess.run(cmd)
    return proc.returncode


def read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def plot_line_by_subset(df_mean: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    models = sorted(df_mean["model"].unique())
    xvals = sorted(df_mean["target_subset"].dropna().unique())
    for model in models:
        g = df_mean[df_mean["model"] == model].sort_values("target_subset")
        ax.plot(g["target_subset"], g[metric], marker="o", label=model)
    ax.set_xticks(xvals)
    ax.set_xticklabels([subset_label(x) for x in xvals])
    ax.set_xlabel("Synthetic training bank")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bar_best_model(df_mean: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str):
    idx = df_mean.groupby("target_subset")[metric].idxmax()
    best = df_mean.loc[idx].sort_values("target_subset")
    labels = [subset_label(x) for x in best["target_subset"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(labels, best[metric].values)
    ax.set_xlabel("Synthetic training bank")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    for bar, model in zip(bars, best["model"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), model,
                ha="center", va="bottom", rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_seed_dispersion(df_runs: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    models = sorted(df_runs["model"].unique())
    for model in models:
        g = df_runs[df_runs["model"] == model].sort_values(["target_subset", "seed"])
        x = [f"{subset_label(s)}_{int(seed)}" for s, seed in zip(g["target_subset"], g["seed"])]
        ax.plot(x, g[metric].values, marker="o", linestyle="-", label=model)
    ax.set_xlabel("Bank / seed")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_script", type=str, default="src/train_seg_synthetic_to_real.py")
    parser.add_argument("--synthetic_root", type=str, default="data/synthetic_banks")
    parser.add_argument("--val_img_dir", type=str, required=True)
    parser.add_argument("--val_mask_dir", type=str, required=True)
    parser.add_argument("--test_img_dir", type=str, required=True)
    parser.add_argument("--test_mask_dir", type=str, required=True)
    parser.add_argument("--out_root", type=str, default="runs_seg/synthetic_only")

    parser.add_argument("--models", type=str, default="unetplusplus,deeplabv3plus,linknet,pspnet")
    parser.add_argument("--encoder_name", type=str, default="resnet34")
    parser.add_argument("--encoder_weights", type=str, default="imagenet")
    parser.add_argument("--train_from_scratch", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--use_val_threshold_sweep", action="store_true")
    parser.add_argument("--thresholds", type=str, default="0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--early_stop_patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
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

    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_mode", type=str, default="disabled", choices=["online", "offline", "disabled"])
    parser.add_argument("--run_prefix", type=str, default="synth_only")

    parser.add_argument("--only_banks", type=str, default="")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    train_script = Path(args.train_script)
    if not train_script.exists():
        alt = Path(__file__).parent / args.train_script
        if alt.exists():
            train_script = alt
        else:
            raise FileNotFoundError(f"Training script not found: {args.train_script}")

    synthetic_root = Path(args.synthetic_root)
    out_root = Path(args.out_root)
    plots_root = out_root / "_plots"
    plots_root.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    banks = list_bank_dirs(synthetic_root)

    if args.only_banks:
        keep = set([b.strip() for b in args.only_banks.split(",") if b.strip()])
        banks = [b for b in banks if b.name in keep]

    if len(banks) == 0:
        raise RuntimeError(f"No synthetic banks found in {synthetic_root}")

    py = sys.executable
    all_rows = []

    for model in models:
        for bank in banks:
            bank_name = bank.name
            run_dir = out_root / model / bank_name
            summary_path = run_dir / "summary.json"

            if args.skip_existing and summary_path.exists():
                print(f"Skipping existing run: {model} | {bank_name}")
            else:
                cmd = [
                    py, str(train_script),
                    "--model", model,
                    "--encoder_name", args.encoder_name,
                    "--encoder_weights", args.encoder_weights,
                    "--train_img_dir", str(bank / "images"),
                    "--train_mask_dir", str(bank / "masks"),
                    "--val_img_dir", args.val_img_dir,
                    "--val_mask_dir", args.val_mask_dir,
                    "--test_img_dir", args.test_img_dir,
                    "--test_mask_dir", args.test_mask_dir,
                    "--out_dir", str(run_dir),
                    "--image_size", str(args.image_size),
                    "--epochs", str(args.epochs),
                    "--batch_size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--weight_decay", str(args.weight_decay),
                    "--num_workers", str(args.num_workers),
                    "--threshold", str(args.threshold),
                    "--thresholds", args.thresholds,
                    "--early_stop_patience", str(args.early_stop_patience),
                    "--seed", str(args.seed),
                    "--wandb_mode", args.wandb_mode,
                ]
                if args.train_from_scratch:
                    cmd.append("--train_from_scratch")
                if args.use_val_threshold_sweep:
                    cmd.append("--use_val_threshold_sweep")
                if args.deterministic:
                    cmd.append("--deterministic")
                if args.save_test_previews:
                    cmd.append("--save_test_previews")
                    cmd += ["--num_test_previews", str(args.num_test_previews)]
                if args.no_augment:
                    cmd.append("--no_augment")
                if args.aug_hflip:
                    cmd.append("--aug_hflip")
                if args.aug_vflip:
                    cmd.append("--aug_vflip")
                if args.aug_rotate:
                    cmd.append("--aug_rotate")
                if args.aug_crop:
                    cmd.append("--aug_crop")
                if args.aug_intensity:
                    cmd.append("--aug_intensity")
                if args.aug_noise:
                    cmd.append("--aug_noise")
                if args.aug_clip:
                    cmd.append("--aug_clip")
                if args.wandb_project:
                    cmd += ["--wandb_project", args.wandb_project]
                if args.wandb_entity:
                    cmd += ["--wandb_entity", args.wandb_entity]
                if args.run_prefix:
                    wandb_name = f"{args.run_prefix}_{model}_{bank_name}"
                    cmd += ["--wandb_run_name", wandb_name]

                rc = run_cmd(cmd, dry_run=args.dry_run)
                if rc != 0:
                    raise RuntimeError(f"Run failed for model={model}, bank={bank_name}, return code={rc}")

            if not args.dry_run:
                summary = read_json(summary_path)
                if summary is None:
                    print(f"Warning: summary not found for {model} | {bank_name}")
                    continue

                row = {
                    "model": model,
                    "bank_name": bank_name,
                    "out_dir": str(run_dir),
                    **parse_bank_name(bank_name),
                    **summary,
                }
                all_rows.append(row)

    if args.dry_run:
        print("Dry run complete.")
        return

    if len(all_rows) == 0:
        raise RuntimeError("No results were collected.")

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["model", "target_subset", "seed"]).reset_index(drop=True)

    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "all_results.csv", index=False)
    save_json(df.to_dict(orient="records"), out_root / "all_results.json")

    metric_cols = [c for c in [
        "best_val_iou", "best_val_threshold", "selected_threshold", "test_iou", "test_dice", "test_precision", "test_recall",
        "n_train", "n_val", "n_test", "wall_time_min"
    ] if c in df.columns]

    df_mean = df.groupby(["model", "target_subset"], as_index=False)[metric_cols].mean()
    df_std = df.groupby(["model", "target_subset"], as_index=False)[metric_cols].std(numeric_only=True).fillna(0)

    df_mean.to_csv(out_root / "results_mean_by_model_subset.csv", index=False)
    df_std.to_csv(out_root / "results_std_by_model_subset.csv", index=False)

    merged = df_mean.copy()
    for metric in ["test_iou", "test_dice", "test_precision", "test_recall", "best_val_iou"]:
        if metric in df_std.columns:
            merged = merged.merge(
                df_std[["model", "target_subset", metric]].rename(columns={metric: f"{metric}_std"}),
                on=["model", "target_subset"],
                how="left"
            )
    merged.to_csv(out_root / "paper_table_mean_std.csv", index=False)

    if "test_iou" in df_mean.columns:
        plot_line_by_subset(
            df_mean, "test_iou",
            plots_root / "test_iou_by_subset.png",
            title="Real test IoU across synthetic training banks",
            ylabel="Test IoU"
        )

    if "test_dice" in df_mean.columns:
        plot_line_by_subset(
            df_mean, "test_dice",
            plots_root / "test_dice_by_subset.png",
            title="Real test Dice across synthetic training banks",
            ylabel="Test Dice"
        )

    if "best_val_iou" in df_mean.columns:
        plot_line_by_subset(
            df_mean, "best_val_iou",
            plots_root / "best_val_iou_by_subset.png",
            title="Best real validation IoU across synthetic training banks",
            ylabel="Best validation IoU"
        )

    if "test_iou" in df_mean.columns:
        plot_bar_best_model(
            df_mean, "test_iou",
            plots_root / "best_model_per_subset_test_iou.png",
            title="Best model per synthetic bank on real test IoU",
            ylabel="Test IoU"
        )

    if "test_iou" in df.columns:
        plot_seed_dispersion(
            df, "test_iou",
            plots_root / "seed_dispersion_test_iou.png",
            title="Seed-to-seed dispersion in real test IoU",
            ylabel="Test IoU"
        )

    rank_metrics = [m for m in ["test_iou", "test_dice", "test_precision", "test_recall", "best_val_iou"] if m in df.columns]
    model_rank = df.groupby("model", as_index=False)[rank_metrics].mean()
    if "test_iou" in model_rank.columns:
        model_rank = model_rank.sort_values("test_iou", ascending=False)
    model_rank.to_csv(out_root / "model_rank_summary.csv", index=False)

    print("\nSaved:")
    print(out_root / "all_results.csv")
    print(out_root / "results_mean_by_model_subset.csv")
    print(out_root / "results_std_by_model_subset.csv")
    print(out_root / "paper_table_mean_std.csv")
    print(out_root / "model_rank_summary.csv")
    print(plots_root)


if __name__ == "__main__":
    main()
