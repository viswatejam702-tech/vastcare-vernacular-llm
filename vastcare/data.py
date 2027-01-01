"""
Executable CLI for VastCare Dataset Registry & Balancing:
  python -m vastcare.data discover
  python -m vastcare.data verify --commercial
  python -m vastcare.data balance --alpha 0.5
"""

from __future__ import annotations

import argparse
import json

from serving.dataset_registry import (
    compute_temperature_sampling,
    discover_datasets,
    load_registry,
    verify_source_and_licence,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="VastCare Dataset Registry CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_disc = sub.add_parser("discover", help="List datasets matching filters")
    p_disc.add_argument("--task", default=None)
    p_disc.add_argument("--language", default=None)
    p_disc.add_argument("--commercial", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify licence eligibility for every registered dataset")
    p_ver.add_argument("--commercial", action="store_true")

    p_bal = sub.add_parser("balance", help="Compute temperature-based language sampling probabilities")
    p_bal.add_argument("--alpha", type=float, default=0.5)

    args = parser.parse_args()
    if args.cmd == "discover":
        rows = discover_datasets(task=args.task, language=args.language, commercial_only=args.commercial)
        print(json.dumps([{"id": r["id"], "status": r["status"], "licence": r["licence"]} for r in rows], indent=2))
    elif args.cmd == "verify":
        results = [verify_source_and_licence(ds["id"], commercial_use=args.commercial) for ds in load_registry()]
        print(json.dumps(results, indent=2))
    elif args.cmd == "balance":
        sample_counts = {"en": 100000, "hi": 20000, "te": 5000, "ta": 4000, "kn": 3000, "ml": 2500}
        print(json.dumps({"alpha": args.alpha, "example_counts": sample_counts, "probabilities": compute_temperature_sampling(sample_counts, args.alpha)}, indent=2))


if __name__ == "__main__":
    main()
