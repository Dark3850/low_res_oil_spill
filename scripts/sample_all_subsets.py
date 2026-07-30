#!/usr/bin/env python
# coding: utf-8
"""
run_componentdiff_sampling_all_subsets_v12_7c.py

Sampling runner for v12.7c mask generation across all subset_* folders.

Behavior
--------
- subset_001, subset_003, subset_005:
    use the subset_010 generator checkpoint as fallback
- subset_010, subset_017, subset_025, subset_035, subset_050:
    use their own matching checkpoints

It can also iterate over multiple seeds.

Expected checkpoint structure
-----------------------------
runs/v12_7c_componentdiff/
  subset_010/
    seed_0/checkpoints/componentdiff_last.pt
    seed_1/checkpoints/componentdiff_last.pt
    ...
  subset_017/
    seed_0/checkpoints/componentdiff_last.pt
    ...

Output structure
----------------
out_dir/
  subset_001_from_subset_010_seed0/
  subset_003_from_subset_010_seed0/
  subset_010_from_subset_010_seed0/
  ...
"""

import os
import sys
import json
import csv
import argparse
import subprocess
from pathlib import Path


TINY_SUBSETS = {"subset_001", "subset_003", "subset_005"}
ALL_DEFAULT_SUBSETS = [
    "subset_001", "subset_003", "subset_005",
    "subset_010", "subset_017", "subset_025", "subset_035", "subset_050",
]


def run_cmd(cmd, dry_run=False, env=None):
    print("\n>>>", " ".join(cmd))
    if dry_run:
        return 0
    p = subprocess.run(cmd, env=env)
    return p.returncode


def read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def resolve_subset_list(available_root: Path, only: str):
    if only:
        requested = [s.strip() for s in only.split(",") if s.strip()]
        return requested
    if available_root.exists():
        subs = []
        for p in available_root.iterdir():
            if p.is_dir() and p.name.startswith("subset_"):
                subs.append(p.name)
        if subs:
            return sorted(subs)
    return list(ALL_DEFAULT_SUBSETS)


def source_subset_for_target(target_subset: str, tiny_source_subset: str):
    if target_subset in TINY_SUBSETS:
        return tiny_source_subset
    return target_subset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_script", type=str, default="src/v12_7c_offcenter_scene_level_curved_component_diffusion_wandb.py",
                    help="Path to the v12.7c script used in sample mode")
    ap.add_argument("--checkpoints_root", type=str, default="runs/v12_7c_componentdiff",
                    help="Root folder containing trained generator checkpoints")
    ap.add_argument("--out_dir", type=str, default="runs/v12_7c_generated_masks",
                    help="Base output dir for generated masks")

    ap.add_argument("--only", type=str, default="",
                    help="Comma-separated subset names to generate, e.g. subset_001,subset_010")
    ap.add_argument("--tiny_source_subset", type=str, default="subset_010",
                    help="Which trained subset to use as fallback source for tiny subsets")

    ap.add_argument("--seeds", type=str, default="0",
                    help="Comma-separated seeds to sample from, e.g. 0 or 0,1,2")
    ap.add_argument("--num_gen", type=int, default=1000)

    ap.add_argument("--component_size", type=int, default=96)
    ap.add_argument("--canvas_size", type=int, default=256)
    ap.add_argument("--timesteps", type=int, default=64)
    ap.add_argument("--base_channels", type=int, default=64)

    ap.add_argument("--threshold", type=float, default=0.48)
    ap.add_argument("--min_keep_area", type=int, default=30)
    ap.add_argument("--blur_before_threshold", type=float, default=0.5)
    ap.add_argument("--max_components_per_canvas", type=int, default=3)
    ap.add_argument("--bridge_prob", type=float, default=0.15)
    ap.add_argument("--bridge_iters", type=int, default=1)
    ap.add_argument("--curved_prob", type=float, default=0.55)
    ap.add_argument("--scene_warp_prob", type=float, default=0.20)

    ap.add_argument("--wandb_project", type=str, default="")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_mode", type=str, default="disabled",
                    choices=["online", "offline", "disabled"])
    ap.add_argument("--run_prefix", type=str, default="v12_7c_sample")

    ap.add_argument("--skip_existing", action="store_true",
                    help="Skip generation if sample_summary.json already exists")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    sample_script = Path(args.sample_script)
    if not sample_script.exists():
        maybe = Path(__file__).parent / sample_script
        if maybe.exists():
            sample_script = maybe
        else:
            raise FileNotFoundError(f"Sampling script not found: {args.sample_script}")

    ckpt_root = Path(args.checkpoints_root)
    out_root = Path(args.out_dir)
    subset_list = resolve_subset_list(ckpt_root, args.only)

    seed_list = [s.strip() for s in args.seeds.split(",") if s.strip()]
    if not seed_list:
        raise RuntimeError("No valid seeds were provided")

    print(f"Targets: {subset_list}")
    print(f"Seeds: {seed_list}")
    print(f"Tiny subsets will use source generator: {args.tiny_source_subset}")

    py = sys.executable
    all_rows = []

    for target_subset in subset_list:
        source_subset = source_subset_for_target(target_subset, args.tiny_source_subset)

        for seed in seed_list:
            ckpt = ckpt_root / source_subset / f"seed_{seed}" / "checkpoints" / "componentdiff_last.pt"
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found for target={target_subset}, source={source_subset}, seed={seed}: {ckpt}"
                )

            tag = f"{target_subset}_from_{source_subset}_seed{seed}"
            out_dir = out_root / tag

            if args.skip_existing and (out_dir / "sample_summary.json").exists():
                print(f"Skipping {tag} because sample_summary.json exists")
                continue

            cmd = [
                py, str(sample_script),
                "--mode", "sample",
                "--out_dir", str(out_dir),
                "--ckpt", str(ckpt),
                "--component_size", str(args.component_size),
                "--canvas_size", str(args.canvas_size),
                "--num_gen", str(args.num_gen),
                "--timesteps", str(args.timesteps),
                "--base_channels", str(args.base_channels),
                "--threshold", str(args.threshold),
                "--min_keep_area", str(args.min_keep_area),
                "--blur_before_threshold", str(args.blur_before_threshold),
                "--max_components_per_canvas", str(args.max_components_per_canvas),
                "--bridge_prob", str(args.bridge_prob),
                "--bridge_iters", str(args.bridge_iters),
                "--curved_prob", str(args.curved_prob),
                "--scene_warp_prob", str(args.scene_warp_prob),
            ]

            run_name = f"{args.run_prefix}_{target_subset}_from_{source_subset}_seed{seed}"
            if args.wandb_project:
                cmd += [
                    "--wandb_project", args.wandb_project,
                    "--wandb_run_name", run_name,
                    "--wandb_mode", args.wandb_mode
                ]
                if args.wandb_entity:
                    cmd += ["--wandb_entity", args.wandb_entity]

            rc = run_cmd(cmd, dry_run=args.dry_run, env=os.environ.copy())
            if rc != 0:
                raise RuntimeError(f"Sampling failed for {tag} with return code {rc}")

            if not args.dry_run:
                row = {
                    "target_subset": target_subset,
                    "source_subset": source_subset,
                    "seed": seed,
                    "checkpoint": str(ckpt),
                    "out_dir": str(out_dir),
                }
                sm = read_json(out_dir / "sample_summary.json")
                if isinstance(sm, dict):
                    for k, v in sm.items():
                        row[f"sample_summary/{k}"] = v
                all_rows.append(row)

    if all_rows:
        out_root.mkdir(parents=True, exist_ok=True)
        summary_json = out_root / "ALL_SAMPLE_SUMMARY.json"
        summary_csv = out_root / "ALL_SAMPLE_SUMMARY.csv"

        with open(summary_json, "w") as f:
            json.dump(all_rows, f, indent=2)

        keys = sorted({k for row in all_rows for k in row.keys()})
        with open(summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in all_rows:
                w.writerow(row)

        print(f"\nSaved aggregated summary: {summary_json}")
        print(f"Saved aggregated summary: {summary_csv}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
