"""Command-line entry point: `olist <command>`.

Every pipeline step is a CLI command so it can be run identically from a laptop,
from CI, or from an Airflow task. Imports are lazy to keep `--help` instant.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from olist.settings import get_settings


def _download(args: argparse.Namespace) -> None:
    from olist.ingestion.download import download_all

    download_all(args.data_dir)


def _load(args: argparse.Namespace) -> None:
    from olist.db import connect
    from olist.ingestion.load import load_all

    with connect(autocommit=True) as conn:
        results = load_all(conn, args.data_dir, force=args.force)
    width = max(len(r.table) for r in results)
    for r in results:
        rows = "" if r.loaded_rows is None else f"{r.loaded_rows:>10,}"
        print(f"{r.table:<{width}}  {r.status:<8} {rows}")


def _train(args: argparse.Namespace) -> None:
    from olist.ml.train import run_training

    run_training(quick=args.quick)


def _backtest(args: argparse.Namespace) -> None:
    from olist.ml.backtest import run_backtest

    run_backtest(n_months=args.months)


def _score(args: argparse.Namespace) -> None:
    from olist.ml.score import score_open_orders

    score_open_orders(start=args.start, end=args.end)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="olist", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download pinned source files and verify checksums")
    p.add_argument("--data-dir", type=Path, default=settings.data_dir)
    p.set_defaults(func=_download)

    p = sub.add_parser("load", help="load source files into the raw schema")
    p.add_argument("--data-dir", type=Path, default=settings.data_dir)
    p.add_argument("--force", action="store_true", help="reload even if checksum unchanged")
    p.set_defaults(func=_load)

    p = sub.add_parser("train", help="train candidates, log to MLflow, promote if better")
    p.add_argument("--quick", action="store_true", help="small search budget (CI smoke test)")
    p.set_defaults(func=_train)

    p = sub.add_parser("backtest", help="rolling-origin monthly backtest of the final recipe")
    p.add_argument("--months", type=int, default=12)
    p.set_defaults(func=_backtest)

    p = sub.add_parser(
        "score", help="score in-flight orders + a shadow-mode replay window with the champion"
    )
    p.add_argument("--start", default=None, help="replay window start (default: test start)")
    p.add_argument("--end", default=None, help="replay window end, exclusive (default: test end)")
    p.set_defaults(func=_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
