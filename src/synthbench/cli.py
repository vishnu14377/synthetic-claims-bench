"""Command line: `synthbench run --models ctgan tvae diffusion --max-rows 40000`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from synthbench.benchmark import RunConfig, run
from synthbench.data import Schema, load_dataset, split
from synthbench.generators import REGISTRY


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synthbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="benchmark generators on the readmission table")
    r.add_argument("--models", nargs="+", default=sorted(REGISTRY), choices=sorted(REGISTRY))
    r.add_argument("--max-rows", type=int, default=None, help="subsample the cleaned table (speed)")
    r.add_argument("--epochs", type=int, default=None, help="override epochs for neural generators")
    r.add_argument("--params", type=str, default="{}", help='JSON per-model params, e.g. {"ctgan": {"batch_size": 1000}}')
    r.add_argument("--data-dir", type=Path, default=Path("data"))
    r.add_argument("--out", type=Path, default=Path("results"))
    r.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("sdv", "SingleTableSynthesizer", "rdt", "copulas"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    params: dict[str, dict] = json.loads(args.params)
    if args.epochs is not None:
        for name in ("ctgan", "tvae", "diffusion"):
            params.setdefault(name, {})["epochs"] = args.epochs
    table = load_dataset(args.data_dir, max_rows=args.max_rows, seed=args.seed)
    results = run(split(table, seed=args.seed), Schema(), RunConfig(args.models, params, seed=args.seed), args.out)
    print((args.out / "report.md").read_text())
    logging.getLogger(__name__).info("wrote %s", args.out / "metrics.json")
    _ = results


if __name__ == "__main__":
    main()
