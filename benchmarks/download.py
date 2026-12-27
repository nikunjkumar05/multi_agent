"""Download Phase 6 benchmark datasets (Hugging Face datasets-server API).

Usage:
    python -m benchmarks.download            # all three, default sizes
    python -m benchmarks.download gsm8k     # just GSM8K
    python -m benchmarks.download --max-rows 200 all

Files land in ``artifacts/benchmarks/data/`` as JSONL.
"""
from __future__ import annotations

import argparse
import sys

from .loaders import (
    DEFAULT_DATA_DIR,
    download_gsm8k,
    download_math,
    download_mbpp,
)

ALL = ("gsm8k", "mbpp", "math")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="*",
        default=list(ALL),
        help=f"datasets to download: {', '.join(ALL)} (default: all)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap the number of rows per dataset (default: all)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="destination directory (default: artifacts/benchmarks/data)",
    )
    args = parser.parse_args(argv)

    data_dir = type(DEFAULT_DATA_DIR)(args.data_dir)
    names = [n for n in args.names if n in ALL]
    if not names:
        print(f"unknown dataset(s): {args.names}", file=sys.stderr)
        return 2

    for name in names:
        print(f"downloading {name} -> {data_dir} ...", flush=True)
        if name == "gsm8k":
            download_gsm8k(data_dir, max_rows=args.max_rows)
        elif name == "mbpp":
            download_mbpp(data_dir, max_rows=args.max_rows)
        else:
            download_math(data_dir, max_rows=args.max_rows)
    print("done.")
    return 0


if __name__ == "__main__":  # pragma: no cover - script entrypoint
    raise SystemExit(main())
