#!/usr/bin/env python3
"""Run human-rater linkage, raw-rating validity and privacy eligibility audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aes.config import get_paths, load_audit_config
from aes.data.linkage import audit_linkage, format_linkage_report
from aes.data.loader import load_ellipse
from aes.data.privacy import (
    private_output_path,
    public_output_path,
    write_public_json,
    write_public_text,
)
from aes.logging_utils import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--audit-config", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging()
    paths = get_paths(corpus_dir=args.corpus_dir, results_dir=args.results_dir)
    paths.ensure_output_dirs()
    logger.info("Loading final splits and raw individual-rater file for linkage audit")
    dataset = load_ellipse(
        corpus_dir=args.corpus_dir,
        manifest_path=args.manifest,
        include_raw=True,
        validate_hashes=True,
    )
    audit_config = load_audit_config(args.audit_config) if args.audit_config else load_audit_config(
        paths.audit_config
    )
    private_dir = private_output_path(paths, "audit")
    summary = audit_linkage(dataset, audit_config=audit_config, private_dir=private_dir)
    public_json = public_output_path(paths, "linkage", "linkage_summary.json")
    public_report = public_output_path(paths, "linkage", "linkage_report.md")
    write_public_json(public_json, summary)
    write_public_text(public_report, format_linkage_report(summary))
    logger.info("Wrote public linkage summary: %s", public_json)
    logger.info("Wrote public linkage report: %s", public_report)
    logger.info(
        "Documentation linkage cross-check matched: %s",
        summary["documentation_crosscheck"]["all_checks_matched"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
