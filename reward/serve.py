#!/usr/bin/env python3
"""Score PDFs with the frozen DSArena model. Run python -m reward.serve --help.

Use the original ms-swift RM environment, a local adapter, its compatible
base, Poppler, Pillow, FastAPI, Pydantic and uvicorn. Supply the token file
outside Git. Whole-report scoring is the default for current checkpoints.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import ipaddress
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import subprocess
from . import evidence as evidence_template
from tempfile import TemporaryDirectory
from threading import Lock
import unicodedata

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError


# Match the dimensions and window sizes recorded by the original RM preparation.
PAGE_SIDE = 896
MAX_PAGE_ASPECT_RATIO = 200
MIN_PADDED_PAGE_SIDE = 32
PAGES_PER_VIEW = 10
ACTION_CHARS = 240
MAX_PDF_BYTES = 32 * 1024**2
MAX_BODY_BYTES = 256 * 1024**2


class ToolAction(BaseModel):
    name: str
    arguments: object = ""
    observation: object = ""
    step: int | str | None = None


class Report(BaseModel):
    prompt: str = Field(min_length=1)
    id: str | None = None
    group_id: str | None = None
    final_answer: str = ""
    pdf_b64: str | None = Field(default=None, max_length=4 * ((MAX_PDF_BYTES + 2) // 3))
    pdf_path: str | None = None
    input_file_names: list[str] = Field(default_factory=list)
    generated_file_names: list[str] = Field(default_factory=list)
    duration_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    llm_turns: int | None = Field(default=None, ge=0)
    tool_steps: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    tool_actions: list[ToolAction] = Field(default_factory=list)
    trajectory_events: list[dict] = Field(default_factory=list)


class ScoreRequest(BaseModel):
    items: list[Report] = Field(min_length=1, max_length=64)


@dataclass
class Evidence:
    report: Report
    page_texts: list[str]
    screenshots: list[str]
    metrics: dict[str, int]
    pdf_error: str | None


def report_payload(report: Report, folder: Path, report_dir: Path | None) -> Path | None:
    if report.pdf_b64 is not None and report.pdf_path is not None:
        raise ValueError("Specify only one PDF input")
    if report.pdf_path is not None:
        if report_dir is None:
            raise ValueError("Use pdf_b64 for reports on remote rollout workers")
        source = (report_dir / report.pdf_path).resolve(strict=True)
        if not source.is_relative_to(report_dir) or not source.is_file():
            raise ValueError("PDF path must be inside the configured report directory")
        if source.stat().st_size > MAX_PDF_BYTES:
            raise ValueError("PDF exceeds the input byte limit")
        return source
    if report.pdf_b64 is None:
        return None
    try:
        data = base64.b64decode(report.pdf_b64, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid base64 PDF payload") from error
    if len(data) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the input byte limit")
    source = folder / "report.pdf"
    source.write_bytes(data)
    return source


def pad_extreme_page(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as page:
        width, height = page.size
        if max(width, height) <= MAX_PAGE_ASPECT_RATIO * min(width, height):
            return
        size = (max(width, MIN_PADDED_PAGE_SIDE), max(height, MIN_PADDED_PAGE_SIDE))
        canvas = Image.new("RGB", size, "white")
        canvas.paste(page, ((size[0] - width) // 2, (size[1] - height) // 2))
    canvas.save(path)


def prepare_evidence(report: Report, folder: Path, report_dir: Path | None) -> Evidence:
    source = report_payload(report, folder, report_dir)
    return render_pdf(report, folder, source)


def render_pdf(report: Report, folder: Path, source: Path | None) -> Evidence:
    import pymupdf

    empty = {"pages": 0, "words": 0, "figures": 0, "tables": 0}
    if source is None:
        return Evidence(report, [], [], empty, None)

    try:
        with pymupdf.open(source, filetype="pdf") as document:
            page_count = document.page_count
            if document.needs_pass or page_count <= 0 or not document.is_pdf:
                return Evidence(report, [], [], empty, "unreadable_pdf")
            raw = [page.get_text("text") for page in document]
            if len(raw) != page_count:
                return Evidence(report, [], [], empty, "incomplete_pdf")
    except (pymupdf.FileDataError, RuntimeError):
        return Evidence(report, [], [], empty, "unreadable_pdf")

    # Calling poppler in a separate process gives it an explicit wall-clock budget.
    subprocess.run(
        ["pdftoppm", "-scale-to", str(PAGE_SIDE), "-png", str(source), str(folder / "page")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180,
    )
    screenshots = sorted(folder.glob("page-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    if len(screenshots) != len(raw):
        return Evidence(report, [], [], empty, "incomplete_pdf")
    for screenshot in screenshots:
        pad_extreme_page(screenshot)
    text = "\n".join(raw)
    normalized = unicodedata.normalize("NFKC", text)
    metrics = {
        "pages": len(raw),
        "words": len(evidence_template.WORD.findall(text)),
        "figures": evidence_template.caption_count(evidence_template.FIGURE, normalized),
        "tables": evidence_template.caption_count(evidence_template.TABLE, normalized),
    }
    return Evidence(
        report, [evidence_template.plain_text(page) for page in raw],
        [str(path) for path in screenshots], metrics, None,
    )


def action_events(report: Report) -> list[dict]:
    if report.trajectory_events:
        return report.trajectory_events
    return [{
        "event_type": "tool_execution",
        "payload": {
            "step": action.step if action.step is not None else index + 1,
            "tool_calls": [{"function": {"name": action.name, "arguments": action.arguments}}],
            "tool_results": [{"name": action.name, "content": action.observation}],
        },
    } for index, action in enumerate(report.tool_actions)]


def visible_final_answer(answer: str) -> str:
    """Remove LAMBDA's appended chat UI metadata, preserving the final reply."""
    answer = answer.rstrip()
    for kind in ("DISPLAY_FILES", "FILES"):
        prefix, marker, payload = answer.rpartition(f"\n\n<!--{kind}:")
        if not marker or not payload.endswith("-->"):
            continue
        try:
            files = json.loads(payload[:-3])
        except json.JSONDecodeError:
            continue
        if isinstance(files, list) and all(
            isinstance(file, dict) and {"name", "url", "type"} <= file.keys() for file in files
        ):
            answer = prefix.rstrip()
    if answer.endswith("\n<!--END_COLLAPSIBLE-->"):
        prefix, marker, _ = answer.rpartition("\n\n<!--COLLAPSIBLE:Analyze details-->\n")
        if marker:
            return prefix.rstrip()
    return answer


def candidate_views(evidence: Evidence, view_count: int) -> list[tuple[str, list[str]]]:
    report, metrics = evidence.report, evidence.metrics
    names = [Path(name).name for name in report.generated_file_names]
    response = {
        "runs": [{"events": action_events(report)}],
        "has_pdf_report": bool(metrics["pages"]),
        "output_file_ids": names,
        "final_answer": visible_final_answer(report.final_answer),
    }
    actions, count, _ = evidence_template.ordered_tool_actions(response, ACTION_CHARS)
    meta = {
        "a_duration_seconds": report.duration_seconds,
        "a_llm_turns": report.llm_turns,
        "a_tool_steps": report.tool_steps,
        "a_generated_file_count": len(names),
        "a_total_tokens": report.total_tokens,
        "a_report_pages": metrics["pages"],
        "a_report_word_count": metrics["words"],
        "a_report_figures": metrics["figures"],
        "a_report_tables": metrics["tables"],
    }
    views = []
    for window in evidence_template.page_windows(evidence.screenshots, view_count):
        images = [path for _, path in window]
        content = evidence_template.response_content(
            response, meta, "a", names,
            [evidence.page_texts[page - 1] for page, _ in window],
            [f"Report PDF 1, page {page}" for page, _ in window],
            len(images), actions, count,
        )
        views.append((content, images))
    return views


class RewardEngine:
    def __init__(self, adapter: Path, model: str | None, pairs_per_forward: int,
                 whole_report: bool = True, attn_impl: str | None = None):
        import torch
        from safetensors import safe_open
        from swift import BaseArguments, TransformersEngine, get_template
        from swift.utils import to_device

        args = json.loads((adapter / "args.json").read_text())
        if args.get("rlhf_type") != "rm":
            raise ValueError("Checkpoint was not trained as an ms-swift reward model")
        if args.get("truncation_strategy") != "delete":
            raise ValueError("Expected the audited full-evidence reward checkpoint")
        self.torch = torch
        self.to_device = to_device
        self.adapter = adapter
        self.max_length = args["max_length"]
        self.pairs_per_forward = pairs_per_forward
        self.whole_report = whole_report
        self.reward_mode = "whole_report" if whole_report else "windowed"
        os.environ["MAX_PIXELS"] = str(args["max_pixels"])

        with safe_open(adapter / "adapter_model.safetensors", framework="pt") as store:
            heads = [k for k in store.keys() if k.endswith(".score.weight")]
            if len(heads) != 1:
                raise ValueError("Checkpoint must contain its learned scalar head")
            expected_head = store.get_tensor(heads[0]).float()
        if expected_head.ndim != 2 or expected_head.shape[0] != 1:
            raise ValueError("Expected one output from the saved reward head")

        base_args = BaseArguments.from_pretrained(str(adapter))
        self.attn_impl = attn_impl or base_args.attn_impl
        engine = TransformersEngine(
            model or base_args.model, adapters=[str(adapter)], task_type="seq_cls",
            num_labels=1, problem_type="regression",
            attn_impl=self.attn_impl, max_batch_size=1,
        )
        self.model = engine.model
        if not any(
            ".score." in name and shape.shape == expected_head.shape
            and torch.equal(shape.detach().cpu().float(), expected_head)
            for name, shape in self.model.named_parameters()
        ):
            raise RuntimeError("The loaded model does not contain the saved learned head")
        self.model.eval().requires_grad_(False)
        template_args = base_args.get_template_kwargs()
        template_args.update(
            max_length=self.max_length, max_pixels=args["max_pixels"],
            # Reject oversized inputs before scoring so the template never truncates them.
            truncation_strategy="raise",
        )
        self.template = get_template(engine.processor, **template_args)
        self.template.set_mode("rlhf")
        self.template.model = self.model
        self.lock = Lock()

    def encode_pairs(self, items: list[Evidence], count: int):
        template = self.template
        uploaded = [Path(name).name for name in items[0].report.input_file_names]
        prompt = (
            "Task request (complete):\n"
            + evidence_template.plain_text(items[0].report.prompt, preserve_model_names=True)
            + "\n\nUser uploaded files:\n" + evidence_template.file_name_summary(uploaded)
        )
        data = [candidate_views(item, count) for item in items]
        for i in range(0, len(items), 2):
            j = min(i + 1, len(items) - 1)
            for chosen, rejected in zip(data[i], data[j], strict=True):
                prefix = [
                    {"role": "system", "content": evidence_template.SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ]
                sample = {
                    "messages": prefix + [{"role": "assistant", "content": chosen[0]}],
                    "images": chosen[1],
                    # Equal candidate text is valid during rollout, including when images differ.
                    "rejected_messages": prefix + [{"role": "assistant", "content": rejected[0]}],
                    "rejected_images": rejected[1],
                }
                yield i, j, template.encode(sample)

    def score_group(self, items: list[Evidence]) -> list[dict]:
        from swift.template import MaxLengthError

        max_pages = max(item.metrics["pages"] for item in items)
        view_count = 1 if self.whole_report else max(1, math.ceil(max_pages / PAGES_PER_VIEW))
        with self.lock, self.torch.inference_mode():
            while True:
                scores: list[list[float]] = [[] for _ in items]
                chunk = []
                try:
                    for encoded in self.encode_pairs(items, view_count):
                        chunk.append(encoded)
                        if len(chunk) == self.pairs_per_forward:
                            self.score_chunk(chunk, scores)
                            chunk = []
                    if chunk:
                        self.score_chunk(chunk, scores)
                except MaxLengthError:
                    if self.whole_report:
                        raise ValueError(f"Whole report input exceeded the {self.max_length}-token RM context")
                    if view_count >= max_pages:
                        raise ValueError("A single report page or unsplittable prompt/trace exceeded RM context")
                    view_count = min(max_pages, 2 * view_count)
                    continue
                break
        if any(len(values) != view_count for values in scores):
            raise RuntimeError("Reward output did not cover every report view")
        return [{
            "id": item.report.id,
            "reward": math.fsum(values) / view_count,
            "pdf_available": bool(item.metrics["pages"]),
            "pdf_error": item.pdf_error,
            "views": view_count,
            "reward_checkpoint": self.adapter.name,
            "reward_mode": self.reward_mode,
            **item.metrics,
        } for item, values in zip(items, scores, strict=True)]

    def score_chunk(self, chunk, scores):
        template = self.template
        batch = self.to_device(template.data_collator([encoded for _, _, encoded in chunk]), self.model.device)
        _, batch = template.pre_forward_hook(self.model, None, batch)
        logits = self.model(**batch).logits.float().flatten().tolist()
        count = len(chunk)
        if len(logits) != 2 * count or not all(math.isfinite(value) for value in logits):
            raise RuntimeError("Reward model returned non-finite values or the wrong number of scores")
        for k, (i, j, _) in enumerate(chunk):
            scores[i].append(logits[k])
            if i != j:
                scores[j].append(logits[k + count])


def app_for(engine: RewardEngine, allowed: set[str], token: str | None, report_dir: Path | None) -> FastAPI:
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    def authorize(request: Request) -> None:
        if not request.client or request.client.host not in allowed:
            raise HTTPException(status_code=403, detail="Client address is not allowed")
        received = request.headers.get("authorization", "")
        if token is not None and not hmac.compare_digest(received, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Authentication required")

    @app.get("/health")
    def health(request: Request):
        authorize(request)
        return {"status": "ready", "checkpoint": engine.adapter.name,
                "max_length": engine.max_length, "all_pages": True, "learned_head_verified": True,
                "whole_report": engine.whole_report, "reward_mode": engine.reward_mode,
                "attn_impl": engine.attn_impl}

    @app.post("/score")
    async def score(request: Request):
        from starlette.concurrency import run_in_threadpool

        authorize(request)
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail="Request exceeds scoring batch size")
            body.extend(part)
        try:
            rows = ScoreRequest.model_validate_json(body).items
        except ValidationError as error:
            raise HTTPException(status_code=422, detail="Invalid score item schema") from error
        del body
        try:
            return {"results": await run_in_threadpool(score_reports, engine, rows, report_dir)}
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


def score_reports(engine: RewardEngine, rows: list[Report], report_dir: Path | None) -> list[dict]:
    groups = defaultdict(list)
    with TemporaryDirectory(prefix="dsarena-rm-") as temp:
        for i, report in enumerate(rows):
            folder = Path(temp) / str(i)
            folder.mkdir()
            key = (report.group_id, report.prompt, tuple(report.input_file_names))
            groups[key].append((i, prepare_evidence(report, folder, report_dir)))
        output = [None] * len(rows)
        for group in groups.values():
            for (i, _), result in zip(group, engine.score_group([item for _, item in group]), strict=True):
                output[i] = result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18220)
    parser.add_argument("--allow-client", action="append", default=[])
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--pairs-per-forward", type=int, default=1)
    parser.add_argument("--whole-report", action=argparse.BooleanOptionalAction, default=True, help="All pages in one input (default). Only opt out for legacy windowed checkpoints.")
    parser.add_argument("--attn-impl", choices=("sdpa", "flash_attn"))
    args = parser.parse_args()
    host = ipaddress.ip_address(args.host)
    if args.pairs_per_forward <= 0:
        parser.error("Set --pairs-per-forward to a positive value")
    if not host.is_loopback and (not host.is_private or host.is_unspecified
                                 or not args.allow_client or args.token_file is None):
        parser.error("A private bind requires a token file and an explicit client allowlist")
    allowed = {str(ipaddress.ip_address(x)) for x in args.allow_client} | {"127.0.0.1", "::1", str(host)}
    token = args.token_file.read_text().strip() if args.token_file else None
    if args.token_file and (not token or not token.isascii()):
        parser.error("Token file must contain a nonempty ASCII token")
    report_dir = args.report_dir.resolve(strict=True) if args.report_dir else None
    engine = RewardEngine(args.adapter.resolve(strict=True), args.model, args.pairs_per_forward,
                          args.whole_report, args.attn_impl)
    import uvicorn
    uvicorn.run(app_for(engine, allowed, token, report_dir), host=args.host, port=args.port,
                workers=1, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
