"""Extract the official six-trait rubric and generate the three prompt conditions."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CRITERIA = ("Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions")
CONDITIONS = ("full", "names", "shuffled")
SCORE_GRID = tuple(i / 2 for i in range(2, 11))
RUBRIC_HASH = "889e17b7d8710d4b96f82169c719ef87bf7a12108656d780dafc9cd6c9cd977b"
PAYLOAD_HASHES = {
    "full": "9d5344bebdbd6a0caf3ed53a6a3e0f7e01680b885b554911d1b5f8eec432f2d1",
    "names": "55099b61ce9ad0236022e84d00e5efd0d661f02c3b9b79eff75c1af0602f46e8",
    "shuffled": "021a3241bcaba8c02cf0ec345c0b7285408cf6acd6fac29a6b548a5456ee26d9",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def extract_rubric(path):
    """Read the five rows and six analytic columns of ELL_Rubrics.docx.

    Only layout whitespace is normalized; source spelling and punctuation
    are preserved. The canonical hash checks all 30 cells and metadata.
    """
    path = Path(path)
    with ZipFile(path) as docx:
        root = ET.fromstring(docx.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def cell_text(cell):
        paragraphs = []
        for p in cell.findall(ns + "p"):
            chunks = []
            for node in p.iter():
                if node.tag == ns + "t":
                    chunks.append(node.text or "")
                elif node.tag in {ns + tag for tag in ("tab", "br", "cr")}:
                    chunks.append(" ")
            paragraphs.append("".join(chunks))
        return re.sub(r"\s+", " ", " ".join(paragraphs)).strip()

    tables = root.findall(".//" + ns + "tbl")
    if len(tables) != 1:
        raise ValueError("Expected the official single rubric table")
    rows = [[cell_text(c) for c in row.findall(ns + "tc")]
            for row in tables[0].findall(ns + "tr")]
    if len(rows) != 7 or rows[1][1:] != ["Overall", *CRITERIA]:
        raise ValueError("Unexpected rubric table layout")
    if [r[0] for r in rows[2:]] != list("54321") or any(len(r) != 8 for r in rows[2:]):
        raise ValueError("Unexpected rubric score levels")
    rubric = {
        "schema_version": "aes.canonical_rubric.v1",
        "source": {"filename": "ELL_Rubrics.docx", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "criteria_order": list(CRITERIA),
        "score_levels": list("12345"),
        "allowed_scores": list(SCORE_GRID),
        "descriptors": {c: {r[0]: r[j+2] for r in rows[2:]} for j, c in enumerate(CRITERIA)},
        "normalization": {
            "scope": "descriptor_cell_text_only",
            "paragraph_join": "single_ascii_space",
            "whitespace": "collapse_whitespace_runs_to_single_ascii_space_and_strip_ends",
            "content_edits": "none",
            "notes": "Source wording, typos, punctuation, capitalization and embedded criterion terms are preserved; no spelling or grammar corrections."
        },
    }
    if digest(rubric) != RUBRIC_HASH:
        raise ValueError("Rubric does not match the frozen official version")
    return rubric


def condition_payloads(rubric):
    """Full uses aligned blocks; Names omits blocks; Shuffled misassigns blocks."""
    if digest(rubric) != RUBRIC_HASH:
        raise ValueError("Rubric hash differs from the frozen source")
    mapping = json.loads((ROOT / "config/protocol.initial.json").read_text())["shuffle_mapping_display_to_source"]
    payloads = {}
    for condition in CONDITIONS:
        entries = []
        for name in CRITERIA:
            entry = {"name": name}
            if condition != "names":
                source = mapping[name] if condition == "shuffled" else name
                entry["descriptors"] = rubric["descriptors"][source]
            entries.append(entry)
        payloads[condition] = {"schema_version": "aes.rubric_condition_payload.v1",
                               "score_grid": list(SCORE_GRID), "criteria": entries}
        if digest(payloads[condition]) != PAYLOAD_HASHES[condition]:
            raise ValueError("Condition differs from the frozen prompt payload")
    return payloads


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path)
    args = parser.parse_args()
    rubric = extract_rubric(args.docx)
    condition_payloads(rubric)
    destination = ROOT / "results/private/rubric/canonical_rubric.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rubric, ensure_ascii=False, indent=2) + "\n")
    print("Verified all 30 descriptors and all three conditions:", destination)
