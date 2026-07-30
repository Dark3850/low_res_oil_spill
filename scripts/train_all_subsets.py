#!/usr/bin/env python
# coding: utf-8
"""
run_componentdiff_all_subsets_v12_7c.py

Runner to train the v12.7c component-diffusion mask generator on multiple
subset_* folders, with one or more seeds per subset.

Expected subset structure:
  subsets_root/
    subset_001/
      images/
      masks/
    subset_003/
      images/
      masks/
    ...

This runner launches:
  v12_7c_offcenter_scene_level_curved_component_diffusion_wandb.py
as a subprocess for each subset and seed.

Output structure:
  out_dir/
    subset_001/
      seed_0/
      seed_1/
      ...
    subset_003/
      seed_0/
      ...
"""

import os
import sys
import json
import csv
import argparse
import subprocess
from pathlib import Path


def find_subsets(root: Path):
    subs = []
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("subset_"):
            if (p / "images").exists() and (p / "masks").exists():
                subs.append(p)
    return sorted(subs, key=lambda x: x.name)


def run_cmd(cmd, dry_run=False, env=None):
    print("\n>>>", " ".join(cmd))
    if dry_run:
        return 0
    p = subprocess.run(cmd, env=env)
    return p.returncode


def read_train_summary(seed_out: Path):
    p = seed_out / "train_summary.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except Exception:
        return None
    return data


def read_components_metadata(seed_out: Path):
    p = seed_out / "components_metadata.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except Exception:
        return None
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets_root", type=str, required=True,
                    help="Folder that contains subset_001, subset_003, ... each with images/ and masks/")
    ap.add_argument("--train_script", type=str, default="src/v12_7c_offcenter_scene_level_curved_component_diffusion_wandb.py",
                    help="Path to the v12.7c training script")
    ap.add_argument("--out_dir", type=str, default="runs/v12_7c_componentdiff",
                    help="Base output dir. Per-subset and per-seed folders will be created inside this folder.")

    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--timesteps", type=int, default=64)
    ap.add_argument("--base_channels", type=int, default=64)
    ap.add_argument("--component_size", type=int, default=96)

    ap.add_argument("--sample_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=200)

    ap.add_argument("--compose_prob", type=float, default=0.60)
    ap.add_argument("--min_pca_elongation", type=float, default=2.5)
    ap.add_argument("--max_fill_ratio", type=float, default=0.35)
    ap.add_argument("--max_area", type=int, default=5000)
    ap.add_argument("--min_component_area", type=int, default=30)

    ap.add_argument("--seeds", type=str, default="0,1,2",
                    help="Comma-separated seeds, e.g. 0,1,2")
    ap.add_argument("--wandb_project", type=str, default="oilspill-cgan")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_mode", type=str, default="online",
                    choices=["online", "offline", "disabled"])
    ap.add_argument("--run_prefix", type=str, default="v12_7c",
                    help="Run name prefix; final name becomes <prefix>_<subset>_seed<seed>")

    ap.add_argument("--only", type=str, default="",
                    help="Comma-separated subset names to run, e.g. subset_017,subset_050")
    ap.add_argument("--skip_existing", action="store_true",
                    help="Skip subset/seed if train_summary.json already exists")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands without running")
    args = ap.parse_args()

    subsets_root = Path(args.subsets_root)
    train_script = Path(args.train_script)

    if not train_script.exists():
        maybe = Path(__file__).parent / train_script
        if maybe.exists():
            train_script = maybe
        else:
            raise FileNotFoundError(f"Training script not found: {args.train_script}")

    subsets = find_subsets(subsets_root)
    if len(subsets) == 0:
        raise RuntimeError(f"No valid subset_* folders found in {subsets_root}")

    only_set = set([s.strip() for s in args.only.split(",") if s.strip()]) if args.only else None
    if only_set is not None:
        subsets = [s for s in subsets if s.name in only_set]
        if len(subsets) == 0:
            raise RuntimeError(f"--only specified {only_set} but none were found under {subsets_root}")

    seed_list = [s.strip() for s in args.seeds.split(",") if s.strip() != ""]
    if len(seed_list) == 0:
        raise RuntimeError("No valid seeds were provided")

    print(f"Found {len(subsets)} subset(s): {[s.name for s in subsets]}")
    print(f"Seeds: {seed_list}")

    py = sys.executable
    all_stats = []

    for subset in subsets:
        subset_name = subset.name
        for seed in seed_list:
            seed_out = Path(args.out_dir) / subset_name / f"seed_{seed}"

            if args.skip_existing and (seed_out / "train_summary.json").exists():
                print(f"Skipping {subset_name} seed {seed} because train_summary.json exists")
                continue

            cmd = [
                py, str(train_script),
                "--mode", "train",
                "--data_root", str(subset),
                "--out_dir", str(seed_out),
                "--component_size", str(args.component_size),
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--lr", str(args.lr),
                "--timesteps", str(args.timesteps),
                "--base_channels", str(args.base_channels),
                "--sample_every", str(args.sample_every),
                "--save_every", str(args.save_every),
                "--compose_prob", str(args.compose_prob),
                "--min_pca_elongation", str(args.min_pca_elongation),
                "--max_fill_ratio", str(args.max_fill_ratio),
                "--max_area", str(args.max_area),
                "--min_component_area", str(args.min_component_area),
                "--seed", str(seed),
                "--wandb_project", args.wandb_project,
                "--wandb_run_name", f"{args.run_prefix}_{subset_name}_seed{seed}",
                "--wandb_mode", args.wandb_mode,
            ]
            if args.wandb_entity:
                cmd += ["--wandb_entity", args.wandb_entity]

            rc = run_cmd(cmd, dry_run=args.dry_run, env=os.environ.copy())
            if rc != 0:
                raise RuntimeError(f"Training failed for {subset_name} seed {seed} with return code {rc}")

            if not args.dry_run:
                row = {
                    "subset": subset_name,
                    "seed": seed,
                    "out_dir": str(seed_out),
                }
                ts = read_train_summary(seed_out)
                if ts is not None:
                    for k, v in ts.items():
                        if k != "morph_summary":
                            row[f"train_summary/{k}"] = v
                    ms = ts.get("morph_summary", {})
                    if isinstance(ms, dict):
                        for k, v in ms.items():
                            row[f"morph_summary/{k}"] = v

                md = read_components_metadata(seed_out)
                if isinstance(md, dict):
                    ms = md.get("morph_summary", {})
                    if isinstance(ms, dict):
                        for k, v in ms.items():
                            row.setdefault(f"components_metadata/{k}", v)

                all_stats.append(row)

    if len(all_stats) > 0:
        out_base = Path(args.out_dir)
        out_base.mkdir(parents=True, exist_ok=True)
        summary_json = out_base / "ALL_TRAIN_SUMMARY.json"
        summary_csv = out_base / "ALL_TRAIN_SUMMARY.csv"

        with open(summary_json, "w") as f:
            json.dump(all_stats, f, indent=2)

        keys = sorted({k for row in all_stats for k in row.keys()})
        with open(summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in all_stats:
                w.writerow(row)

        print(f"\nSaved aggregated summary: {summary_json}")
        print(f"Saved aggregated summary: {summary_csv}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
