#!/usr/bin/env python3
"""Verify and extract the official ELLIPSE rubric DOCX into a private JSON file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aes.canonical_json import canonical_json_bytes, canonical_json_sha256
from aes.config import get_paths, load_rubric_config
from aes.data.privacy import (
    private_output_path,
    public_output_path,
    write_public_json,
)
from aes.logging_utils import configure_logging
from aes.rubrics.extraction import (
    extract_rubric_from_docx,
    extraction_provenance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--rubric-config", type=Path, default=None)
    parser.add_argument("--rubric-docx", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging()
    paths = get_paths(corpus_dir=args.corpus_dir, results_dir=args.results_dir)
    rubric_config_path = args.rubric_config or paths.rubric_config
    config = load_rubric_config(rubric_config_path)

    source_config = config["source"]
    source_path = (
        args.rubric_docx
        if args.rubric_docx is not None
        else paths.corpus_dir / source_config["filename"]
    )
    expected_sha256 = source_config["documented_sha256"]

    logger.info("Verifying and extracting rubric DOCX: %s", source_path.name)
    extraction = extract_rubric_from_docx(source_path, expected_sha256=expected_sha256)
    provenance = extraction_provenance(extraction)
    canonical_sha = canonical_json_sha256(extraction.rubric)
    if provenance["canonical_rubric_json_sha256"] != canonical_sha:
        raise RuntimeError("Canonical rubric hash changed during provenance construction")

    private_path = private_output_path(paths, "rubric", "canonical_rubric.json")
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_bytes(canonical_json_bytes(extraction.rubric))

    public_path = public_output_path(paths, "rubric", "extraction_provenance.json")
    write_public_json(public_path, provenance)

    logger.info(
        "Verified source SHA-256 and %d/%d descriptor cells",
        extraction.verified_descriptor_count,
        extraction.extracted_descriptor_count,
    )
    logger.info("Canonical rubric JSON SHA-256: %s", canonical_sha)
    logger.info("Wrote private canonical rubric: %s", private_path)
    logger.info("Wrote public extraction provenance: %s", public_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
