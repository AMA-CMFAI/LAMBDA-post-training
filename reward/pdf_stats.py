"""Extract raw delivered-report counts with Poppler. Scoring lives in rule_based."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import re
import subprocess
import unicodedata

RULE_PROTOCOL = {
    "missing_reward": 0.0,
    "pdf_parser": "poppler-22.02.0/pdfinfo-and-pdftotext",
    "figure_method": "caption_panels_with_caption_fallback",
}
WORD = re.compile(r"\b[\w'-]+\b")
# Use the report BT caption convention, with explicit subfigure markers added.
CAPTION_ID = r"(?:[a-z]\.?)?\d+(?:[.\-]\d+)*|[零〇一二三四五六七八九十百]+"
CAPTION_END = r"[\t ]*(?:[:.、)\-–—]|$)"
FIGURE = re.compile(
    rf"^[\t ]*(?:fig(?:ure)?\.?|figura|图|圖)[\t ]*({CAPTION_ID})"
    rf"(?:([a-z])|[\t ]*\(([a-z])\))?{CAPTION_END}([^\n]*)", re.I | re.M,
)
TABLE = re.compile(rf"^[\t ]*(?:table|tabla|表)[\t ]*({CAPTION_ID}[a-z]?){CAPTION_END}", re.I | re.M)
PANEL = re.compile(r"\(([a-z])\)", re.I)
MATRIX = re.compile(r"\b(?:scatter(?:[ -]?plot)?\s+matrix|pair[ -]?plot|splom)\b", re.I)


def caption_key(text):
    return text.casefold().replace("-", ".")


def figure_stats(text):
    panels = defaultdict(set)
    matrices = set()
    for label, suffix, explicit, caption in FIGURE.findall(text):
        key = caption_key(label)
        group = panels[key]
        if MATRIX.search(caption):
            matrices.add(key)
        elif suffix or explicit:
            group.add((suffix or explicit).lower())
        else:
            marks = {mark.lower() for mark in PANEL.findall(caption)}
            if "a" in marks and len(marks) >= 2:
                group.update(marks)
    identified = {key: len(group) for key, group in panels.items() if group and key not in matrices}
    return {
        "figures": sum(identified.values()) + len(panels) - len(identified),
        "figure_captions": len(panels),
        "figure_panel_groups": len(identified),
        "figure_matrix_groups": len(matrices),
        "figure_caption_fallback_groups": len(panels) - len(identified) - len(matrices),
    }


def missing_report(reason):
    return {
        "pdf_available": False, "scored": False, "reward": RULE_PROTOCOL["missing_reward"], "exclusion": reason,
        "pages": 0, "words": 0, "tables": 0, "figures": 0,
        "figure_captions": 0, "figure_panel_groups": 0, "figure_matrix_groups": 0,
        "figure_caption_fallback_groups": 0, "figure_method": None,
    }


def score_pdf(path: Path | None, *, figures: int | None = None) -> dict:
    """Read one delivered PDF and return its unbounded raw feature counts."""
    if path is None:
        return missing_report("no_delivered_pdf")
    if figures is not None and (type(figures) is not int or figures < 0):
        raise ValueError("Expected a nonnegative integer subplot count")

    env = os.environ | {"LC_ALL": "C"}
    try:
        info = subprocess.run(["pdfinfo", str(path)], capture_output=True, check=True, timeout=30, env=env)
        pages = re.search(rb"^Pages:\s+(\d+)\s*$", info.stdout, re.M)
        if pages is None or int(pages[1]) <= 0:
            return missing_report("invalid_pdf")
        count = int(pages[1])
        result = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"],
                                capture_output=True, check=True, timeout=60, env=env)
        text = result.stdout.decode("utf-8", errors="replace")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return missing_report("invalid_pdf")
    normalized = unicodedata.normalize("NFKC", text)
    stats = {"pages": count, "words": len(WORD.findall(text)),
             "tables": len({caption_key(label) for label in TABLE.findall(normalized)}), **figure_stats(normalized)}
    method = RULE_PROTOCOL["figure_method"]
    if figures is not None:
        stats["figures"] = figures
        method = "external_subplots"
    return {**stats, "pdf_available": True, "scored": True, "figure_method": method}
