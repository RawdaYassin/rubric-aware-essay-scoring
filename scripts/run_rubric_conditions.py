#!/usr/bin/env python3
"""Generate the three controlled rubric payloads from the private canonical JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aes.canonical_json import canonical_json_bytes, canonical_json_sha256
from aes.config import get_paths, load_json, load_protocol
from aes.data.privacy import (
    private_output_path,
    public_output_path,
    write_public_json,
)
from aes.logging_utils import configure_logging
from aes.prompts.templates import prompt_contract_hashes
from aes.rubrics.canonical import validate_canonical_rubric
from aes.rubrics.conditions import (
    CONDITIONS,
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
)
from aes.rubrics.integrity import build_integrity_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--protocol-config", type=Path, default=None)
    parser.add_argument("--canonical-rubric", type=Path, default=None)
    parser.add_argument("--provenance", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging()
    paths = get_paths(results_dir=args.results_dir)
    canonical_path = (
        args.canonical_rubric
        if args.canonical_rubric is not None
        else private_output_path(paths, "rubric", "canonical_rubric.json")
    )
    if not canonical_path.is_file():
        raise FileNotFoundError(
            f"Canonical rubric JSON not found: {canonical_path}. "
            "Run scripts/run_rubric_extraction.py first."
        )
    canonical_rubric = json.loads(canonical_path.read_text(encoding="utf-8"))
    validate_canonical_rubric(canonical_rubric)

    protocol_path = (
        args.protocol_config
        if args.protocol_config is not None
        else paths.protocol_config
    )
    mapping = load_protocol_shuffle_mapping(protocol_path)
    protocol = load_protocol(protocol_path)
    if protocol.get("criteria_order") != canonical_rubric["criteria_order"]:
        raise ValueError("Protocol criteria_order does not match canonical rubric order")
    if protocol.get("score_grid") != canonical_rubric["allowed_scores"]:
        raise ValueError("Protocol score_grid does not match canonical rubric grid")

    payloads = generate_condition_payloads(canonical_rubric, mapping=mapping)

    private_paths: dict[str, Path] = {}
    for condition in CONDITIONS:
        target = private_output_path(paths, "rubric", "conditions", f"{condition}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(canonical_json_bytes(payloads[condition]))
        private_paths[condition] = target

    provenance = None
    provenance_path = (
        args.provenance
        if args.provenance is not None
        else public_output_path(paths, "rubric", "extraction_provenance.json")
    )
    if provenance_path.is_file():
        provenance = load_json(provenance_path)

    report = build_integrity_report(
        canonical_rubric,
        payloads,
        mapping=mapping,
        extraction_provenance=provenance,
        template_hashes=prompt_contract_hashes(),
    )
    public_report = public_output_path(paths, "rubric", "integrity_report.json")
    write_public_json(public_report, report)

    logger.info(
        "Generated deterministic conditions: %s",
        ", ".join(
            f"{condition}={canonical_json_sha256(payloads[condition])[:12]}"
            for condition in CONDITIONS
        ),
    )
    logger.info("Wrote private condition payloads: %s", private_paths["full"].parent)
    logger.info("Wrote public integrity report: %s", public_report)
    logger.info(
        "Descriptor counts full=%d names=%d shuffled=%d; all checks passed=%s",
        report["descriptor_counts"]["full"],
        report["descriptor_counts"]["names"],
        report["descriptor_counts"]["shuffled"],
        report["all_checks_passed"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
