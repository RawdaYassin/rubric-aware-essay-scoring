#!/usr/bin/env python3
"""Generate descriptive EDA tables, figures and report for ELLIPSE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aes.config import get_paths
from aes.data.eda import generate_eda
from aes.data.loader import load_ellipse
from aes.logging_utils import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging()
    paths = get_paths(corpus_dir=args.corpus_dir, results_dir=args.results_dir)
    paths.ensure_output_dirs()
    logger.info("Loading validated ELLIPSE splits for descriptive EDA")
    dataset = load_ellipse(
        corpus_dir=args.corpus_dir,
        manifest_path=args.manifest,
        include_raw=False,
        validate_hashes=True,
    )
    outputs = generate_eda(dataset, paths.eda_output_dir)
    logger.info(
        "EDA written to %s: %d tables, %d figures",
        outputs["output_dir"],
        len(outputs["tables_written"]),
        len(outputs["figures_written"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
