"""
CLI entrypoint for VastCare Model Post-Training Research Lab.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PostTrainingExperimentConfig
from .data_curation import audit_and_curate_existing_splits
from .reporting import run_full_cpu_study
from .trainer import run_post_training


def main() -> None:
    parser = argparse.ArgumentParser(description="VastCare Post-Training Research Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_curate = sub.add_parser("curate-audit", help="Audit train/val/test JSONL datasets")
    p_curate.add_argument("--base-dir", default=".")
    p_curate.add_argument("--manifest-out", default="experiments/dataset_manifest.json")

    p_train = sub.add_parser("train", help="Run configured post-training experiment")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--resume", default=None)

    p_study = sub.add_parser("run-study", help="Run full reproducible CPU verification study")
    p_study.add_argument("--base-dir", default=".")
    p_study.add_argument("--model", default="sshleifer/tiny-gpt2")
    p_study.add_argument("--output-root", default="experiments/cpu_study")

    args = parser.parse_args()
    if args.command == "curate-audit":
        root = Path(args.base_dir)
        _, rep = audit_and_curate_existing_splits(
            root / "data/processed/train.jsonl",
            root / "data/processed/val.jsonl",
            root / "data/processed/test.jsonl",
            manifest_out=root / args.manifest_out,
        )
        print(rep.model_dump_json(indent=2))
    elif args.command == "train":
        cfg = PostTrainingExperimentConfig.from_yaml(args.config)
        splits, _ = audit_and_curate_existing_splits(
            cfg.data.train_file, cfg.data.val_file, cfg.data.test_file
        )
        res = run_post_training(
            cfg,
            splits["train"],
            splits["val"],
            resume_from_checkpoint=args.resume,
        )
        print(res.model_dump_json(indent=2))
    elif args.command == "run-study":
        summary = run_full_cpu_study(
            base_dir=args.base_dir,
            model_name_or_path=args.model,
            output_root=args.output_root,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
