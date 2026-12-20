#!/usr/bin/env python3
"""Validate ELLIPSE integrity/schema and run the quality/leakage audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aes.config import get_paths, load_audit_config
from aes.data.loader import load_ellipse
from aes.data.privacy import (
    private_output_path,
    public_output_path,
    write_public_json,
    write_public_text,
)
from aes.data.quality import audit_quality, format_audit_report
from aes.logging_utils import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--audit-config", type=Path, default=None)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Load and validate files only; do not write audit outputs.",
    )
    args = parser.parse_args(argv)

    logger = configure_logging()
    paths = get_paths(corpus_dir=args.corpus_dir, results_dir=args.results_dir)
    paths.ensure_output_dirs()

    logger.info("Loading and validating official ELLIPSE files")
    dataset = load_ellipse(
        corpus_dir=args.corpus_dir,
        manifest_path=args.manifest,
        include_raw=True,
        validate_hashes=True,
    )
    logger.info(
        "Validated development=%d test=%d raw=%d (hashes, schema, grids, split)",
        len(dataset.development),
        len(dataset.test),
        len(dataset.raw) if dataset.raw is not None else 0,
    )
    if args.validate_only:
        return 0

    audit_config = load_audit_config(args.audit_config) if args.audit_config else load_audit_config(
        paths.audit_config
    )
    private_dir = private_output_path(paths, "audit")
    summary = audit_quality(dataset, audit_config=audit_config, private_dir=private_dir)
    public_json = public_output_path(paths, "audit", "quality_audit_summary.json")
    public_report = public_output_path(paths, "audit", "audit_report.md")
    write_public_json(public_json, summary)
    write_public_text(public_report, format_audit_report(summary))
    logger.info("Wrote public audit summary: %s", public_json)
    logger.info("Wrote public audit report: %s", public_report)
    logger.info(
        "Near-duplicate candidate pairs flagged for review: %d",
        summary["near_duplicates"]["candidate_pairs_flagged"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
