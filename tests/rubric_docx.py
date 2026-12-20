"""Synthetic DOCX builders for rubric extraction tests (no real rubric text)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET

from aes.data.schema import CRITERIA

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def _w(tag: str) -> str:
    return f"{{{_W_NS}}}{tag}"


def normalize_fixture_paragraphs(paragraphs: Sequence[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(paragraphs)).strip()


def default_fixture_paragraphs(criterion: str, level: str) -> list[str]:
    return [
        f"{criterion} source block level {level}:  preserve (punctuation), "
        f'"quotes" and em\u2014dash;',
        f"retains embedded criterion term {criterion} and casing!",
    ]


def fixture_descriptor_map(
    *,
    criteria: Sequence[str] = CRITERIA,
    levels: Sequence[str] = ("5", "4", "3", "2", "1"),
    overrides: Mapping[tuple[str, str], str | Sequence[str]] | None = None,
) -> dict[tuple[str, str], str]:
    """Return normalized expected descriptor text keyed by (criterion, level)."""
    overrides = overrides or {}
    result: dict[tuple[str, str], str] = {}
    for criterion in criteria:
        for level in levels:
            raw = overrides.get(
                (criterion, level),
                default_fixture_paragraphs(criterion, level),
            )
            paragraphs = [raw] if isinstance(raw, str) else list(raw)
            result[(criterion, level)] = normalize_fixture_paragraphs(paragraphs)
    return result


def _append_cell(row: ET.Element, paragraphs: Iterable[str]) -> None:
    tc = ET.SubElement(row, _w("tc"))
    values = list(paragraphs)
    if not values:
        values = [""]
    for value in values:
        paragraph = ET.SubElement(tc, _w("p"))
        run = ET.SubElement(paragraph, _w("r"))
        text = ET.SubElement(run, _w("t"))
        text.set(_XML_SPACE, "preserve")
        text.text = value


def build_synthetic_rubric_docx(
    path: Path,
    *,
    criteria: Sequence[str] = CRITERIA,
    level_labels: Sequence[str] = ("5", "4", "3", "2", "1"),
    overrides: Mapping[tuple[str, str], str | Sequence[str]] | None = None,
    group_labels: Sequence[str] = ("", "HOLISTIC", "ANALYTIC"),
    overall_header: str = "Overall",
    include_table: bool = True,
    extra_tables: int = 0,
    glossary_text: str = "Key Terms and Definitions GLOSSARY_SENTINEL",
) -> dict[tuple[str, str], str]:
    """Create a synthetic DOCX with the documented one-table layout."""
    ET.register_namespace("w", _W_NS)
    document = ET.Element(_w("document"))
    body = ET.SubElement(document, _w("body"))
    title = ET.SubElement(body, _w("p"))
    title_run = ET.SubElement(title, _w("r"))
    title_text = ET.SubElement(title_run, _w("t"))
    title_text.text = "Synthetic Rubric Title SENTINEL"

    if include_table:
        table = ET.SubElement(body, _w("tbl"))
        group_row = ET.SubElement(table, _w("tr"))
        for label in group_labels:
            _append_cell(group_row, [label])

        header_row = ET.SubElement(table, _w("tr"))
        _append_cell(header_row, [""])
        _append_cell(header_row, [overall_header])
        for criterion in criteria:
            _append_cell(header_row, [criterion])

        for level_index, level in enumerate(level_labels):
            row = ET.SubElement(table, _w("tr"))
            _append_cell(row, [level])
            _append_cell(
                row,
                [f"Overall holistic sentinel for row {level_index} MUST_NOT_APPEAR"],
            )
            for criterion in criteria:
                value = (overrides or {}).get((criterion, level))
                if value is None:
                    value = default_fixture_paragraphs(criterion, level)
                paragraphs = [value] if isinstance(value, str) else list(value)
                _append_cell(row, paragraphs)

    for extra_index in range(extra_tables):
        extra_table = ET.SubElement(body, _w("tbl"))
        extra_row = ET.SubElement(extra_table, _w("tr"))
        _append_cell(extra_row, [f"EXTRA_TABLE_SENTINEL_{extra_index}"])

    for line in glossary_text.split("\n"):
        paragraph = ET.SubElement(body, _w("p"))
        run = ET.SubElement(paragraph, _w("r"))
        text = ET.SubElement(run, _w("t"))
        text.text = line

    xml_bytes = ET.tostring(document, encoding="utf-8", xml_declaration=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml_bytes)
    return fixture_descriptor_map(
        criteria=criteria,
        levels=level_labels,
        overrides=overrides,
    )


def write_docx_with_document_xml(path: Path, xml_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml_text.encode("utf-8"))
