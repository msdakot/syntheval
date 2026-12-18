"""Command line: ``syntheval list | run | demo-data``."""
from __future__ import annotations

import argparse
import sys


def _cmd_list(_args) -> int:
    from . import generators as _g, metrics as _m  # noqa: F401
    from .registry import generators, metrics

    print("Generators")
    for name, cls in generators.items().items():
        ok, why = cls.check_available()
        dp = "  [DP]" if cls.supports_dp else ""
        print(f"  {name:<16}{'ready' if ok else 'unavailable: ' + why}{dp}")
    print("\nMetrics")
    for name, cls in metrics.items().items():
        print(f"  {name:<22}{cls.pillar:<9}stage {cls.stage}")
    return 0


def _cmd_run(args) -> int:
    from .config import run_config

    result = run_config(args.config)
    print()
    print(result.summary().round(3).to_string())
    return 0


def _cmd_demo(args) -> int:
    from .datasets import make_transactions

    df, meta = make_transactions(args.rows, seed=args.seed)
    df.to_csv(args.out, index=False)
    meta_path = args.out.rsplit(".", 1)[0] + ".metadata.json"
    meta.save(meta_path)
    print(f"wrote {args.out} and {meta_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="syntheval", description="Audit synthetic tabular data.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show registered generators and metrics").set_defaults(fn=_cmd_list)
    r = sub.add_parser("run", help="run a benchmark from a YAML config")
    r.add_argument("config")
    r.set_defaults(fn=_cmd_run)
    d = sub.add_parser("demo-data", help="write the simulated transactions dataset and its metadata")
    d.add_argument("--out", default="transactions.csv")
    d.add_argument("--rows", type=int, default=20000)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=_cmd_demo)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
