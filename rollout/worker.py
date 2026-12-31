"""Serve native LAMBDA rollout groups through a JSONL standard I/O pipe."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

from . import DEFAULT_EPISODE_TIMEOUT_SECONDS, DEFAULT_MAX_AGENT_TURNS
from .capture import EpisodeCapture, active_episode, install_openai_capture
from .concise_exploration import REPORT_NAME, active_workspace, readable_workspace_report, requires_display_files


REPORT_EXECUTION_GUIDANCE = (
    "Complete the requested analysis and export a readable, data-backed report.pdf early. "
    "Budget your tool calls. Inspect the dataset once, then combine related analysis, chart, "
    "and table work in a reproducible analysis.py. Build the first complete PDF as soon as the "
    "computed results are ready, then check that it opens and that its numbers agree with "
    "the analysis. Write large scripts in short, complete sections so tool calls can finish. "
    "When the report meets the requested requirements, deliver it with the file tool and end "
    "with a concise summary and link."
)
PATH_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,127}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episodes-dir", type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-pending-groups", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_EPISODE_TIMEOUT_SECONDS)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_AGENT_TURNS)
    parser.add_argument("--max-tokens-per-turn", type=int, default=8192)
    parser.add_argument("--sandbox-backend", choices=("opensandbox", "bubblewrap"), default="opensandbox")
    parser.add_argument("--sandbox-port", type=int, default=18136)
    parser.add_argument("--sandbox-key-file", type=Path)
    parser.add_argument("--sandbox-image", default="dsarena-report-sweep:20261127")
    parser.add_argument("--sandbox-rootfs", type=Path)
    parser.add_argument("--autonomous-exploration", action="store_true")
    parser.add_argument("--autonomous-prompt-profile", choices=("native", "concise"), default="native")
    parser.add_argument("--embed-pdfs", action="store_true")
    parser.add_argument("--verify-policy", action="store_true")
    args = parser.parse_args()
    if args.autonomous_prompt_profile == "concise" and not args.autonomous_exploration:
        parser.error("The concise prompt requires autonomous exploration")
    if not requires_display_files() and not (
        args.autonomous_exploration and args.autonomous_prompt_profile == "concise" and args.sandbox_backend == "bubblewrap"
    ):
        parser.error("Automatic report collection requires concise autonomous Bubblewrap rollouts")
    if args.autonomous_exploration and args.sandbox_backend == "bubblewrap" and not args.sandbox_rootfs:
        parser.error("Autonomous Bubblewrap rollouts require the production sandbox filesystem")
    if args.episodes_dir and not (args.autonomous_exploration and args.sandbox_backend == "bubblewrap"):
        parser.error("--episodes-dir requires autonomous Bubblewrap rollouts")
    for field in ("parallel", "max_pending_groups", "timeout_seconds", "max_turns", "max_tokens_per_turn"):
        if getattr(args, field) < 1:
            parser.error(field.replace("_", "-") + " must be positive")
    endpoint = urlsplit(args.base_url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username:
        parser.error("--base-url must be a valid vLLM OpenAI API URL")
    return args


def configure(args, run_dir):
    if args.sandbox_backend == "opensandbox":
        key_file = args.sandbox_key_file or args.lambda_root / "sandbox.key"
        key = key_file.expanduser().read_text().strip()
        if not key:
            raise RuntimeError("The LAMBDA sandbox key file is empty")
    else:
        key = ""
    agent_tools = "execute_shell,read_file,write_file,edit_file,glob_files,grep_files,sync_files,display_files,load_skill"
    if args.autonomous_prompt_profile == "native" or args.autonomous_exploration:
        agent_tools += ",export_notebook,update_todo"
    if args.autonomous_exploration:
        agent_tools += ",search_skills"
    os.environ.update(
        DATABASE_URL=f"sqlite:///{run_dir / 'lambda.sqlite3'}",
        SECRET_KEY=secrets.token_urlsafe(32),
        OPENAI_API_KEY=os.getenv("DSARENA_ROLLOUT_API_KEY", "EMPTY"),
        OPENAI_BASE_URL=args.base_url,
        DEFAULT_MODEL=args.model,
        AVAILABLE_MODELS=json.dumps([args.model]),
        ADMIN_MODELS="[]",
        DSARENA_MODELS="[]",
        MULTIMODAL_MODELS="[]",
        MODEL_ROUTES=json.dumps({args.model: {"provider": "aiberm", "protocol": "openai"}}),
        FILE_STORAGE_MODE="local",
        LAMBDA_AGENT_DIRECT_LOCAL="true",
        TRAJECTORY_LOG_ENABLED="true",
        TRAJECTORY_LOG_DIR=str(run_dir / "trajectories"),
        CODE_EXECUTION_MODE="opensandbox",
        OPENSANDBOX_DOMAIN=f"127.0.0.1:{args.sandbox_port}",
        OPENSANDBOX_PROTOCOL="http",
        OPENSANDBOX_API_KEY=key,
        OPENSANDBOX_USE_SERVER_PROXY="false",
        SANDBOX_IMAGE=args.sandbox_image,
        SANDBOX_PREINSTALLED_PACKAGES="true",
        SANDBOX_CONTAINER_TIMEOUT_MINUTES=str(args.timeout_seconds // 60 + 10),
        SANDBOX_IDLE_TIMEOUT_MINUTES="10",
        CONTEXT_COMPACTION_ENABLED="false",
        MAX_AGENT_ITERATIONS=str(args.max_turns),
        LLM_MAX_COMPLETION_TOKENS=str(args.max_tokens_per_turn),
        LLM_REPETITION_PENALTY="1.0",
        LLM_FIRST_EVENT_TIMEOUT_SECONDS="600",
        CODE_EXECUTION_TIMEOUT=str(args.timeout_seconds),
        LLM_FIRST_EVENT_MAX_ATTEMPTS="1",
        DSARENA_AUTONOMOUS_PROMPT_PROFILE=args.autonomous_prompt_profile,
        AGENT_ENABLED_TOOLS=agent_tools,
        TURNSTILE_ENABLED="false",
        DSARENA_PDF_RENDERER="1",
    )
    sys.path.insert(0, str(args.lambda_root / "backend"))
    os.chdir(run_dir)


def bind_lambda(args, run_dir):
    # The standalone worker uses a fresh SQLite database and never shares
    # LAMBDA's production process or settings.
    from app.services import local_agent
    from app.services import opensandbox_service
    from lambda_agent import _ensure_local_schema

    if args.sandbox_backend == "bubblewrap":
        from .bubblewrap import BubblewrapService

        opensandbox_service._opensandbox_service = BubblewrapService(
            run_dir / "sandbox-workspaces", rootfs=args.sandbox_rootfs,
        )
    else:
        from opensandbox import Sandbox
        from opensandbox.models import NetworkPolicy

        sandbox_create = Sandbox.create

        async def create(cls, *create_args, **kwargs):
            kwargs["network_policy"] = NetworkPolicy(default_action="deny", egress=[])
            return await sandbox_create(*create_args, **kwargs)

        Sandbox.create = classmethod(create)
    native_run = local_agent.run_chat_task
    if "inline_uploaded_file_contents" not in inspect.signature(native_run).parameters:
        raise RuntimeError("The configured LAMBDA backend must support path-only uploaded files")
    sandbox = opensandbox_service.get_opensandbox_service()

    async def run_chat_task(task_id, **kwargs):
        if episode := active_episode.get():
            with local_agent.SessionLocal() as db:
                row = db.query(local_agent.ChatTask).filter_by(public_id=task_id).one()
                episode.sandbox_session_id = row.sandbox_id
            if workspace := active_workspace.get():
                sandbox.bind_workspace(episode.sandbox_session_id, workspace)
        kwargs["inline_uploaded_file_contents"] = False
        return await native_run(task_id, **kwargs)

    local_agent.run_chat_task = run_chat_task
    _ensure_local_schema()
    install_openai_capture()
    return local_agent.lambda_agent_async, sandbox


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def choose_report(result, artifacts, *, require_named_report=False):
    root = artifacts.resolve()
    files = [
        (record, path)
        for record in result.generated_files
        if record.local_path and (path := Path(record.local_path).resolve()).suffix.lower() == ".pdf"
        and path.is_relative_to(root) and path.is_file()
        and (not require_named_report or record.name == "report.pdf")
    ]
    linked = {path for record, path in files if record.url and record.url in result.final_response}
    exact = [path for record, path in files if record.name.lower() == "report.pdf"]
    if len(linked) == 1:
        path = linked.pop()
    elif exact:
        # LAMBDA returns files in creation order and suffixes repeated local names.
        path = exact[-1]
    elif len(files) == 1:
        path = files[0][1]
    else:
        return None
    checked = subprocess.run(
        ["pdfinfo", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
    )
    return path if checked.returncode == 0 else None


def read_events(references, trace_root):
    events = []
    trace_root = trace_root.resolve()
    for ref in references:
        if not ref.get("path") or ref.get("integrity_valid") is False:
            continue
        path = Path(ref["path"]).resolve(strict=True)
        if not path.is_relative_to(trace_root):
            raise ValueError("Native trajectory file falls outside this worker's trace directory")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("event_type") in {"tool_execution", "tool_result", "tool_results"}:
                    events.append(event)
    return events


def normalize_request(request, *, autonomous=False):
    if request.get("group_size", 4) != 4:
        raise ValueError("A rollout group must contain four independent episodes")
    request_id = request["id"]
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("id must be a nonempty string")
    prompt = request["prompt"]
    if autonomous and prompt is not None:
        raise ValueError("Autonomous exploration must not supply a user prompt")
    if not autonomous and (not isinstance(prompt, str) or not prompt.strip()):
        raise ValueError("prompt must be a nonempty string")
    data_paths = request["data_paths"]
    if not isinstance(data_paths, list) or not data_paths:
        raise ValueError("data_paths must be a nonempty list of local files")
    paths = [Path(path).expanduser().resolve(strict=True) for path in data_paths]
    if any(not path.is_file() for path in paths):
        raise ValueError("Each data path must be a file")
    return (
        request_id, prompt, paths, int(request.get("seed", 0)), request["policy_version"],
        str(request.get("sampling_id", request_id)),
    )


def sample_seed(seed, request_id, repeat):
    raw = json.dumps([seed, request_id, repeat]).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**63 - 1)


def trajectory_directory(root, version, dataset, repeat):
    if not PATH_COMPONENT.fullmatch(str(version)) or not PATH_COMPONENT.fullmatch(dataset):
        raise ValueError("Policy version and dataset name must be safe directory names")
    if type(repeat) is not int or not 0 <= repeat < 4:
        raise ValueError("Repeat must be an integer between 0 and 3")
    return root / str(version) / dataset / f"repeat-{repeat}" / uuid4().hex


async def run_episode(args, agent, sandbox, semaphore, episode_dir, request, repeat, policy_client,
                      *, trace_root=None, caller_id=None):
    import httpx

    request_id, prompt, paths, seed, version, sampling_id = request
    async with semaphore:
        start = time.monotonic()
        episode_dir.mkdir(mode=0o700, parents=True)
        artifacts = episode_dir / "artifacts"
        workspace = None
        if args.autonomous_exploration and args.sandbox_backend == "bubblewrap":
            workspace = episode_dir / "workspace"
            workspace.mkdir(mode=0o700)
        capture = EpisodeCapture(
            sample_seed(seed, sampling_id, repeat), args.model, max_completion_tokens=args.max_tokens_per_turn,
        )
        if args.verify_policy:
            async def verify_policy():
                actor = args.base_url.rstrip("/").removesuffix("/v1")
                for attempt in range(3):
                    try:
                        response = await policy_client.get(actor + "/policy")
                        response.raise_for_status()
                    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                        transient = isinstance(exc, httpx.TransportError) or exc.response.status_code in {
                            408, 429, 500, 502, 503, 504,
                        }
                        if not transient or attempt == 2:
                            raise
                        await asyncio.sleep(0.5 * 2**attempt)
                    else:
                        break
                actual = response.json()["version"]
                if str(actual) != str(version):
                    raise RuntimeError(f"Requested policy {version!r} but actor reports {actual!r}")
            capture.verify_policy = verify_policy
        record = {
            "trajectory_id": episode_dir.name,
            "task_id": caller_id or request_id,
            "repeat": repeat,
            "policy_version": version,
            "analysis_mode": "autonomous_exploration" if args.autonomous_exploration else "default",
            "autonomous_prompt_profile": args.autonomous_prompt_profile,
            "requires_display_files": requires_display_files(),
            "natural_stop": False,
            "seed": capture.seed,
            "status": "failed",
            "pdf_path": None,
            "final_response": "",
            "data_paths": [str(path) for path in paths],
            "trajectory_events": [],
            "tool_steps": 0,
        }
        result_file = episode_dir / "result.json"
        if workspace is not None:
            record.update(
                dataset=paths[0].stem, dispatch_id=request_id, sampling_id=sampling_id,
                workspace_path=str(workspace), artifacts_path=str(artifacts), record_path=str(result_file),
            )
            atomic_json(result_file, {**record, "status": "running"})
        token = active_episode.set(capture)
        workspace_token = active_workspace.set(workspace)
        try:
            result = await agent(
                data_path=paths, instruction="" if args.autonomous_exploration else f"{prompt}\n\n{REPORT_EXECUTION_GUIDANCE}",
                model=args.model, auto_mode=args.autonomous_exploration,
                output_dir=artifacts, timeout_seconds=args.timeout_seconds, allow_parallel=True,
            )
            record.update(status=result.status, final_response=result.final_response, error=result.error)
            record["lambda_task_id"] = result.task_id
            record["lambda_trajectories"] = result.trajectories
            record["usage"] = result.usage
            try:
                events = read_events(result.trajectories, trace_root or episode_dir.parent.parent / "trajectories")
                record["trajectory_events"] = events
                record["tool_steps"] = sum(event["event_type"] == "tool_execution" for event in events)
            except (ValueError, OSError) as exc:
                record["native_trace_error"] = str(exc)
            concise = args.autonomous_prompt_profile == "concise"
            if record["requires_display_files"]:
                path = await asyncio.to_thread(choose_report, result, artifacts, require_named_report=concise)
                if not path and concise and record["status"] == "completed":
                    record.update(status="failed", error="The run ended without a readable report.pdf")
            else:
                finish_reason = capture.turns[-1]["finish_reason"] if capture.turns else None
                record["natural_stop"] = record["status"] == "completed" and finish_reason == "stop"
                if record["status"] == "completed" and not record["natural_stop"]:
                    record.update(status="failed", error="The rollout ended before the model stopped.")
                path = await asyncio.to_thread(readable_workspace_report) if record["natural_stop"] else None
                if path:
                    artifacts.mkdir(mode=0o700, exist_ok=True)
                    collected = artifacts / REPORT_NAME
                    if path != collected.resolve():
                        await asyncio.to_thread(shutil.copyfile, path, collected)
                    path = collected
                elif record["natural_stop"]:
                    record["report_unavailable_reason"] = "No readable report.pdf after the model stopped"
            if path:
                record["pdf_path"] = str(path)
                if args.embed_pdfs and path.stat().st_size <= 16 * 1024**2:
                    record["pdf_base64"] = base64.b64encode(path.read_bytes()).decode("ascii")
                elif args.embed_pdfs:
                    record["pdf_transfer_error"] = "PDF exceeds the 16 MiB inline transfer limit"
        except TimeoutError:
            record.update(status="timeout", error="LAMBDA exceeded the episode time budget")
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            active_workspace.reset(workspace_token)
            active_episode.reset(token)
            record["wall_time_seconds"] = round(time.monotonic() - start, 3)
            if capture.sandbox_session_id:
                try:
                    if workspace is None:
                        await sandbox.cleanup_session(capture.sandbox_session_id)
                    else:
                        await sandbox.release_workspace(capture.sandbox_session_id, workspace)
                except Exception as exc:
                    record["cleanup_error"] = f"{type(exc).__name__}: {exc}"

        record.update(
            inline_uploaded_file_contents=False,
            turns=capture.turns,
            tool_calls=capture.tool_calls,
            capture_errors=capture.errors,
            trainable=bool(capture.turns) and not capture.errors and len(capture.turns) == capture.calls,
            total_tokens=sum(len(turn["prompt_ids"]) + len(turn["action_ids"]) for turn in capture.turns),
            length_limited_turns=sum(turn["finish_reason"] == "length" for turn in capture.turns),
        )
        record["record_path"] = str(result_file)
        atomic_json(result_file, {key: value for key, value in record.items() if key != "pdf_base64"})
        return record


async def serve(args, run_dir, output):
    import httpx

    agent, sandbox = bind_lambda(args, run_dir)
    retained = args.autonomous_exploration and args.sandbox_backend == "bubblewrap"
    episodes_dir = args.episodes_dir or run_dir / "episodes"
    if retained:
        episodes_dir = episodes_dir.expanduser().resolve()
        episodes_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    episodes = asyncio.Semaphore(args.parallel)
    groups = asyncio.Semaphore(args.max_pending_groups)
    policy_client = httpx.AsyncClient(
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        timeout=httpx.Timeout(connect=10, read=30, write=10, pool=10),
        trust_env=False,
    )

    def emit(data):
        output.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()

    async def handle(line):
        request_id = None
        try:
            raw = json.loads(line)
            request_id = raw.get("id")
            request = normalize_request(raw, autonomous=args.autonomous_exploration)
            repeats = raw.get("repeats", range(4))
            directories = [
                trajectory_directory(episodes_dir, request[4], request[2][0].stem, repeat)
                if retained else episodes_dir / uuid4().hex
                for repeat in repeats
            ]
            group = [run_episode(args, agent, sandbox, episodes, directory, request, repeat, policy_client,
                                 trace_root=run_dir / "trajectories", caller_id=raw.get("caller_id") if retained else None)
                     for repeat, directory in zip(repeats, directories)]
            records = await asyncio.gather(*group)
            emit({"id": request_id, "policy_version": request[4], "episodes": records})
        except Exception as exc:
            emit({"id": request_id, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            groups.release()

    async with policy_client:
        emit({"type": "ready", "run_dir": str(run_dir), "model": args.model})
        tasks = set()
        while line := await asyncio.to_thread(sys.stdin.readline):
            if not line.strip():
                continue
            await groups.acquire()
            task = asyncio.create_task(handle(line))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks)


def main():
    args = arguments()
    if not shutil.which("pdfinfo"):
        raise RuntimeError("pdfinfo is required to validate completed reports")
    args.lambda_root = args.lambda_root.expanduser().resolve(strict=True)
    run_dir = args.out_dir.expanduser().resolve() / uuid4().hex
    run_dir.mkdir(mode=0o700, parents=True)
    output = sys.stdout
    sys.stdout = sys.stderr
    configure(args, run_dir)
    asyncio.run(serve(args, run_dir, output))


if __name__ == "__main__":
    main()
