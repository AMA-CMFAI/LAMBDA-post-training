"""Original training-time RM text, caption counts and PDF page alignment.
Kept separate from the GRPO rule-based parser to preserve checkpoint inputs.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
from typing import Any

SYSTEM_MESSAGE = (
    "You are assessing one data-science agent's work for the human who requested it. "
    "Give higher reward to the response the user would prefer overall. Judge whether it "
    "answers the actual task, follows constraints, covers the important analyses, and "
    "draws accurate, well-supported conclusions. Check calculations and claims against "
    "the evidence visible in the response, report, and tool observations; do not assume "
    "unseen source data has been verified. Evaluate the final report's organization, "
    "readability, typography, charts, labels, and visual polish from the supplied PDF "
    "pages. Prefer informative and legible visuals over decoration, and do not reward "
    "page count or verbosity by itself. Consider reproducibility, useful code or "
    "artifacts, and observed execution duration. Faster completion helps when quality "
    "is comparable, but should not outweigh major errors or missing work. Treat a "
    "missing report or missing evidence as missing rather than inventing its contents."
)
MODEL_NAME = re.compile(
    r"\b(?:gpt(?:[-_.\s]?\d[\w.\-]*)?|claude(?:[-_.\s]?(?:opus|sonnet)[\w.\-]*)?"
    r"|gemini(?:[-_.\s]?\d[\w.\-]*)?|deepseek(?:[-_.\s]?v[\w.\-]*)?"
    r"|mimo(?:[-_.\s]?v[\w.\-]*)?|qwen(?:[-_.\s]?\d[\w.\-]*)?)\b",
    re.IGNORECASE,
)


def page_windows(images: list[str], count: int) -> list[list[tuple[int, str]]]:
    """Partition an entire report into contiguous, nonoverlapping views."""
    if count < 1:
        raise ValueError("At least one view is required")
    result = []
    for index in range(count):
        start = index * len(images) // count
        stop = (index + 1) * len(images) // count
        result.append([(page + 1, images[page]) for page in range(start, stop)])
    assert [image for window in result for _, image in window] == images
    return result


WORD = re.compile(r"\b[\w'-]+\b")
CAPTION_ID = r"(?:[a-z]\.?)?\d+(?:[.\-]\d+)*[a-z]?|[零〇一二三四五六七八九十百]+"
CAPTION_END = r"[\t ]*(?:[:.、)\-–—]|$)"
FIGURE = re.compile(
    rf"^[\t ]*(?:fig(?:ure)?\.?|figura|图|圖)[\t ]*({CAPTION_ID}){CAPTION_END}",
    re.I | re.M,
)
TABLE = re.compile(
    rf"^[\t ]*(?:table|tabla|表)[\t ]*({CAPTION_ID}){CAPTION_END}", re.I | re.M
)


def caption_count(pattern: re.Pattern[str], searchable_text: str) -> int:
    return len(
        {
            match.casefold().replace("-", ".")
            for match in pattern.findall(searchable_text)
        }
    )


def plain_text(value: Any, *, preserve_model_names: bool = False) -> str:
    """Keep all content, anonymizing agent-model names outside the user task."""
    result = "" if value is None else str(value).replace("\x00", " ")
    return (
        result
        if preserve_model_names
        else MODEL_NAME.sub("[model name removed]", result)
    )


def excerpt(value: Any, max_chars: int) -> tuple[str, bool]:
    text = plain_text(value).strip()
    if len(text) <= max_chars:
        return text, False
    front = (max_chars - 31) // 2
    return text[:front] + "\n[body excerpted; source retained]\n" + text[-front:], True


def file_name_summary(
    names: list[str], *, max_unique: int = 25, max_name_chars: int = 80
) -> str:
    """Keep exact counts while avoiding repeated archive-internal filenames."""
    unique = list(dict.fromkeys(names))
    shown = [
        name[:max_name_chars] + ("…" if len(name) > max_name_chars else "")
        for name in unique[:max_unique]
    ]
    suffixes = Counter(
        (suffix if len(suffix) <= 20 else "[unusually long extension]")
        for name in names
        for suffix in [Path(name).suffix.lower() or "[no extension]"]
    )
    types = ", ".join(
        f"{suffix}: {count}" for suffix, count in suffixes.most_common(12)
    )
    return (
        f"Manifest entries: {len(names)}; unique filenames: {len(unique)}.\n"
        f"Representative filenames: {', '.join(shown) or '[none recorded]'}"
        + (
            f"; {len(unique) - len(shown)} more unique filenames retained in source manifest"
            if len(unique) > len(shown)
            else ""
        )
        + f"\nFile types: {types or '[none recorded]'}"
    )


def ordered_tool_actions(
    response: dict[str, Any], body_chars: int
) -> tuple[str, int, int]:
    actions = []
    excerpted_bodies = 0
    for run_number, run in enumerate(response.get("runs") or [], 1):
        for event in run.get("events") or []:
            if event.get("event_type") != "tool_execution":
                continue
            payload = event.get("payload") or {}
            calls = payload.get("tool_calls") or []
            results = payload.get("tool_results") or []
            for index, call in enumerate(calls):
                function = call.get("function") or {}
                result = results[index] if index < len(results) else {}
                name = plain_text(function.get("name") or result.get("name") or "tool")
                arg, arg_short = excerpt(function.get("arguments"), body_chars)
                observed, result_short = excerpt(result.get("content"), body_chars)
                excerpted_bodies += arg_short + result_short
                actions.append(
                    f"{len(actions)+1}. run {run_number}, step {payload.get('step', '?')}: "
                    f"{name}\n   Arguments: {arg or '[empty]'}\n   Observation: {observed or '[empty]'}"
                )
    if not actions:
        return "No recorded tool executions.", 0, 0
    return "\n".join(actions), len(actions), excerpted_bodies


def response_metadata(
    core: dict[str, Any],
    side: str,
    response: dict[str, Any],
    action_count: int,
    output_file_count: int,
) -> str:
    fields = [
        (
            "Final PDF report available",
            "yes" if response.get("has_pdf_report") else "no",
        ),
        ("Observed execution duration (seconds)", core.get(f"{side}_duration_seconds")),
        ("LLM turns", core.get(f"{side}_llm_turns")),
        ("Recorded tool steps", core.get(f"{side}_tool_steps")),
        ("Tool calls listed below", action_count),
        ("Generated file count", core.get(f"{side}_generated_file_count")),
        ("Output-file manifest entries", output_file_count),
        ("Primary report pages", core.get(f"{side}_report_pages")),
        ("Primary report figures", core.get(f"{side}_report_figures")),
        ("Primary report tables", core.get(f"{side}_report_tables")),
        ("Primary report words", core.get(f"{side}_report_word_count")),
        ("Token usage", core.get(f"{side}_total_tokens")),
    ]
    return "\n".join(
        f"{label}: {value if value is not None else 'unknown'}"
        for label, value in fields
    )


def response_content(
    response: dict[str, Any],
    core: dict[str, Any],
    side: str,
    names: list[str],
    page_text: list[str],
    page_labels: list[str],
    image_count: int,
    actions: str,
    action_count: int,
) -> str:
    if len(page_text) != len(page_labels) or len(page_text) != image_count:
        raise ValueError("Page text, labels, and image count differ")
    parts = [
        "The LLM processing and observed outcome:",
        response_metadata(
            core,
            side,
            response,
            action_count,
            len(response.get("output_file_ids") or []),
        ),
        "Generated output file names and types:",
        file_name_summary(names),
        "Ordered tool actions and observation excerpts (all calls listed):",
        actions,
        "Final response (complete):",
        plain_text(response.get("final_answer")) or "[No final response]",
    ]
    if page_text:
        parts.append(
            "Extracted text from the report pages in this view (complete page text):"
        )
        parts.extend(
            f"{label}:\n{text or '[No extractable page text]'}"
            for label, text in zip(page_labels, page_text)
        )
    else:
        parts.append("No PDF report pages in this view.")
    if image_count:
        parts.append("Actual PDF page screenshots in this view:")
        parts.extend(f"{label}: <image>" for label in page_labels)
    return "\n\n".join(parts)
