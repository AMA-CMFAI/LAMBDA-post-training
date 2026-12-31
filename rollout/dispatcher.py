"""Dispatch authenticated rollout groups to isolated native LAMBDA workers."""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

from . import DEFAULT_EPISODE_TIMEOUT_SECONDS, DEFAULT_MAX_AGENT_TURNS
from .auth import signature_payload
from .concise_exploration import requires_display_files


MAX_BODY = 42 * 1024**2
MAX_FILE = 30 * 1024**2
FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,127}")
JOB_ID = re.compile(r"[0-9a-f]{64}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--allow-source", required=True, action="append")
    parser.add_argument("--client-public-key", required=True, type=Path)
    parser.add_argument("--actor-key-file", required=True, type=Path)
    parser.add_argument("--actors", required=True, type=Path)
    parser.add_argument("--lambda-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sandbox-backend", choices=("opensandbox", "bubblewrap"), default="opensandbox")
    parser.add_argument("--sandbox-port", type=int, default=18136)
    parser.add_argument("--sandbox-key-file", type=Path)
    parser.add_argument("--sandbox-image", default="dsarena-report-sweep:20261127")
    parser.add_argument("--sandbox-rootfs", type=Path)
    parser.add_argument("--autonomous-exploration", action="store_true")
    parser.add_argument("--autonomous-prompt-profile", choices=("native", "concise"), default="native")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_AGENT_TURNS)
    parser.add_argument("--max-tokens-per-turn", type=int, default=8192)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_EPISODE_TIMEOUT_SECONDS)
    parser.add_argument("--one-trajectory-per-worker", action="store_true")
    args = parser.parse_args()
    if args.autonomous_prompt_profile == "concise" and not args.autonomous_exploration:
        parser.error("The concise prompt requires autonomous exploration")
    if not ip_address(args.host).is_private:
        parser.error("Bind the dispatcher to a private address")
    for source in args.allow_source:
        ip_address(source)
    return args


def request_id(raw):
    if not isinstance(raw, dict):
        raise ValueError("A JSON object is required")
    caller_id = raw["id"]
    if not isinstance(caller_id, str) or not caller_id.strip() or len(caller_id) > 128:
        raise ValueError("id must contain 1–128 characters")
    return caller_id


def stage_request(raw, inputs, trajectories_per_request=4, *, autonomous=False):
    caller_id = request_id(raw)
    sampling_id = raw.get("sampling_id", caller_id)
    if not isinstance(sampling_id, str) or not sampling_id.strip() or len(sampling_id) > 128:
        raise ValueError("sampling_id must contain 1–128 characters")
    prompt = raw.get("prompt")
    if autonomous and "prompt" in raw:
        raise ValueError("Autonomous exploration accepts uploaded files without a prompt")
    if not autonomous and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32_768):
        raise ValueError("prompt must contain 1–32,768 characters")
    if raw.get("group_size", 4) != 4:
        raise ValueError("Each training input requires four trajectories")
    repeats = raw.get("repeats", [0, 1, 2, 3])
    if (not isinstance(repeats, list) or len(repeats) != trajectories_per_request
        or any(type(i) is not int or not 0 <= i < 4 for i in repeats) or len(set(repeats)) != len(repeats)):
        raise ValueError(f"Provide {trajectories_per_request} distinct repeat indices between 0 and 3")
    version = raw["policy_version"]
    if isinstance(version, bool) or not isinstance(version, (str, int)) or not str(version) or len(str(version)) > 128:
        raise ValueError("policy_version must be an integer or nonempty string of up to 128 characters")
    seed = raw.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an unsigned 63-bit integer")
    raw_files = raw["files"]
    if not isinstance(raw_files, list) or not 1 <= len(raw_files) <= 4:
        raise ValueError("Provide between one and four tabular input files")
    files = {}
    for raw_file in raw_files:
        filename = raw_file["filename"]
        if not isinstance(filename, str) or not FILENAME.fullmatch(filename):
            raise ValueError("Invalid input filename")
        if Path(filename).suffix.lower() not in {".csv", ".tsv"} or filename in files:
            raise ValueError("Each upload must be a uniquely named CSV or TSV")
        content = base64.b64decode(raw_file["content_b64"], validate=True)
        if not content or len(content) > MAX_FILE:
            raise ValueError("Each file must have between one byte and 30 MiB")
        files[filename] = content
    if sum(map(len, files.values())) > MAX_FILE:
        raise ValueError("Combined datasets exceed 30 MiB")
    dispatch_id = uuid4().hex
    group_dir = inputs / dispatch_id
    group_dir.mkdir(mode=0o700)
    paths = []
    for name, content in files.items():
        path = group_dir / name
        path.write_bytes(content)
        paths.append(str(path))
    return {
        "id": dispatch_id, "caller_id": caller_id, "sampling_id": sampling_id,
        "prompt": prompt, "data_paths": paths,
        "group_size": 4, "repeats": repeats, "seed": seed, "policy_version": version,
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporary.replace(path)


class Worker:
    def __init__(self, actor, args, environment, root, available, episodes_dir=None):
        self.actor = actor
        self.args = args
        self.environment = environment
        self.root = root
        self.episodes_dir = episodes_dir
        self.available = available
        self.pending = {}
        self.process = None
        self.reader = None
        self.online = False
        self.capacity = int(actor.get("groups", 1))
        if self.capacity < 1:
            raise ValueError("Each configured worker needs positive group capacity")

    async def start(self):
        self.root.mkdir(mode=0o700)
        args = self.args
        cmd = [
            sys.executable, "-m", "rollout.worker", "--embed-pdfs", "--verify-policy",
            "--out-dir", str(self.root), "--lambda-root", str(args.lambda_root.expanduser().resolve()),
            "--base-url", self.actor["base_url"], "--model", self.actor["model"],
            "--parallel", str(self.actor.get("parallel", 4)), "--max-pending-groups", str(self.capacity),
            "--sandbox-backend", args.sandbox_backend, "--sandbox-port", str(args.sandbox_port),
            "--sandbox-image", args.sandbox_image,
            "--max-turns", str(args.max_turns), "--max-tokens-per-turn", str(args.max_tokens_per_turn),
            "--timeout-seconds", str(args.timeout_seconds),
        ]
        if args.sandbox_key_file:
            cmd += ["--sandbox-key-file", str(args.sandbox_key_file.expanduser().resolve())]
        if args.sandbox_rootfs:
            cmd += ["--sandbox-rootfs", str(args.sandbox_rootfs.expanduser().resolve())]
        if args.autonomous_exploration:
            cmd += ["--autonomous-exploration", "--autonomous-prompt-profile", args.autonomous_prompt_profile]
        if self.episodes_dir is not None:
            cmd += ["--episodes-dir", str(self.episodes_dir)]
        with (self.root / "worker.log").open("ab") as log:
            self.process = await asyncio.create_subprocess_exec(
                *cmd, env=self.environment, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=log, limit=256 * 1024**2,
            )
        ready = await asyncio.wait_for(self.process.stdout.readline(), timeout=90)
        if not ready or json.loads(ready).get("type") != "ready":
            raise RuntimeError(f"Rollout worker failed startup: {self.root.name}")
        self.online = True
        self.reader = asyncio.create_task(self.read())

    async def read(self):
        try:
            while line := await self.process.stdout.readline():
                reply = json.loads(line)
                async with self.available:
                    if reply.get("id") not in self.pending:
                        raise RuntimeError("Rollout worker returned an unknown group")
                    future = self.pending.pop(reply["id"])
                    if not future.done():
                        future.set_result(reply)
                    self.available.notify_all()
        finally:
            async with self.available:
                self.online = False
                for future in self.pending.values():
                    if not future.done():
                        future.set_exception(RuntimeError(f"Rollout worker exited: {self.root.name}"))
                self.pending.clear()
                self.available.notify_all()

    async def stop(self):
        if self.process is None:
            return
        if self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=30)
            except TimeoutError:
                self.process.terminate()
                await self.process.wait()
        if self.reader:
            await asyncio.gather(self.reader, return_exceptions=True)


def create_app(args):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import load_ssh_public_key
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse

    # FastAPI resolves postponed function annotations using module globals.
    globals()["Request"] = Request
    key = load_ssh_public_key(args.client_public_key.expanduser().read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("The rollout client public key must be Ed25519")
    actor_key = args.actor_key_file.expanduser().read_text().strip()
    if len(actor_key) < 24:
        raise ValueError("The scoped actor key must contain at least 24 characters")
    source_allowlist = {str(ip_address(x)) for x in args.allow_source}
    actors = json.loads(args.actors.expanduser().read_text())
    if not isinstance(actors, list) or not actors:
        raise ValueError("The actor configuration must be a nonempty list")
    trajectories_per_request = 1 if args.one_trajectory_per_worker else 4
    if args.one_trajectory_per_worker and any(a.get("parallel") != 1 or a.get("groups", 1) != 1 for a in actors):
        raise ValueError("Single-trajectory workers require one active request and no pending group on each GPU")
    spool = args.out_dir.expanduser().resolve()
    root = spool / uuid4().hex
    root.mkdir(mode=0o700, parents=True)
    jobs = spool / "jobs"
    jobs.mkdir(mode=0o700, exist_ok=True)
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700)
    episodes_dir = None
    if args.autonomous_exploration and args.sandbox_backend == "bubblewrap":
        episodes_dir = spool / "trajectories"
        episodes_dir.mkdir(mode=0o700, exist_ok=True)
    environment = {**os.environ, "DSARENA_ROLLOUT_API_KEY": actor_key}
    available = asyncio.Condition()
    submissions = asyncio.Lock()
    running = {}
    workers = [
        Worker(cfg, args, environment, root / f"worker-{index:02d}", available, episodes_dir)
        for index, cfg in enumerate(actors)
    ]

    @asynccontextmanager
    async def lifespan(app):
        try:
            await asyncio.gather(*(worker.start() for worker in workers))
            yield
        finally:
            await asyncio.gather(*(worker.stop() for worker in workers), return_exceptions=True)
            await asyncio.gather(*running.values(), return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    seen_nonces = {}

    def authorize_source(request):
        if request.client is None or request.client.host not in source_allowlist:
            raise HTTPException(status_code=403)

    def authorize(request, body=b""):
        timestamp = request.headers.get("x-dsarena-timestamp", "")
        nonce = request.headers.get("x-dsarena-nonce", "")
        signature = request.headers.get("x-dsarena-signature", "")
        now = time.time()
        if (not re.fullmatch(r"[0-9]{1,12}", timestamp) or abs(now-int(timestamp)) > 120
                or not re.fullmatch(r"[0-9a-f]{32}", nonce) or len(signature) != 88):
            raise HTTPException(status_code=401)
        try:
            key.verify(base64.b64decode(signature, validate=True),
                       signature_payload(request.method, request.url.path, timestamp, nonce, body))
        except (ValueError, InvalidSignature) as exc:
            raise HTTPException(status_code=401) from exc
        expired = [seen for seen, expiry in seen_nonces.items() if expiry < now]
        for seen in expired:
            del seen_nonces[seen]
        if nonce in seen_nonces:
            raise HTTPException(status_code=401)
        seen_nonces[nonce] = int(timestamp) + 120

    @app.get("/health")
    async def health(request: Request):
        authorize_source(request)
        authorize(request)
        active = sum(worker.online for worker in workers)
        return {
            "status": "ok" if active == len(workers) else "degraded",
            "workers": len(workers), "active_workers": active,
            "pending_groups": sum(len(worker.pending) for worker in workers),
            "maximum_groups": sum(worker.capacity for worker in workers if worker.online),
            "episode_timeout_seconds": args.timeout_seconds,
            "max_agent_turns": args.max_turns,
            "max_completion_tokens_per_turn": args.max_tokens_per_turn,
            "trajectories_per_request": trajectories_per_request,
            "autonomous_exploration": args.autonomous_exploration,
            "autonomous_prompt_profile": args.autonomous_prompt_profile,
            "requires_display_files": requires_display_files(),
        }

    async def signed_body(request):
        authorize_source(request)
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_BODY:
                raise HTTPException(status_code=413, detail="Request exceeds 42 MiB")
        authorize(request, data)
        try:
            return data, json.loads(data)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def reserve(staged):
        dispatch_id = staged["id"]
        future = asyncio.get_running_loop().create_future()
        async with available:
            waiting = [worker for worker in workers if worker.online and len(worker.pending) < worker.capacity]
            if not waiting:
                raise HTTPException(status_code=503, detail="All rollout workers are busy or unavailable")
            target = min(waiting, key=lambda worker: len(worker.pending) / worker.capacity)
            target.pending[dispatch_id] = future
        return target, future

    async def dispatch(staged, target, future):
        try:
            target.process.stdin.write(json.dumps(staged, ensure_ascii=False).encode() + b"\n")
            await target.process.stdin.drain()
        except (BrokenPipeError, ConnectionError) as exc:
            async with available:
                target.pending.pop(staged["id"], None)
                available.notify_all()
            raise HTTPException(status_code=503, detail="The selected rollout worker exited") from exc
        try:
            reply = await asyncio.shield(future)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if "error" in reply:
            raise HTTPException(status_code=502, detail=reply["error"])
        reply["id"] = staged["caller_id"]
        for episode in reply["episodes"]:
            episode["task_id"] = staged["caller_id"]
        return reply

    @app.post("/group")
    async def group(request: Request):
        _, raw = await signed_body(request)
        try:
            staged = await asyncio.to_thread(stage_request, raw, inputs, trajectories_per_request,
                                             autonomous=args.autonomous_exploration)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target, future = await reserve(staged)
        return await dispatch(staged, target, future)

    def status_for(job_id):
        if not JOB_ID.fullmatch(job_id):
            raise HTTPException(status_code=404)
        directory = jobs / job_id
        try:
            status = json.loads((directory / "state.json").read_bytes())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404) from exc
        if status["status"] == "running" and job_id not in running:
            if (directory / "result.json").is_file():
                status["status"] = "completed"
            else:
                status.update(status="failed", error="Dispatcher stopped during sampling")
            write_json(directory / "state.json", status)
        return directory, status

    def public_status(status):
        return {key: value for key, value in status.items() if key != "request_digest"}

    async def finish(staged, target, future, directory, state):
        try:
            reply = await dispatch(staged, target, future)
            await asyncio.to_thread(write_json, directory / "result.json", reply)
        except Exception as exc:
            error = exc.detail if isinstance(exc, HTTPException) else str(exc)
            state.update(status="failed", error=error)
        else:
            state["status"] = "completed"
        finally:
            write_json(directory / "state.json", state)
            running.pop(state["job_id"], None)

    @app.post("/submit", status_code=202)
    async def submit(request: Request):
        data, raw = await signed_body(request)
        try:
            caller_id = request_id(raw)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job_id = hashlib.sha256(caller_id.encode()).hexdigest()
        request_digest = hashlib.sha256(data).hexdigest()
        async with submissions:
            directory = jobs / job_id
            if (directory / "state.json").is_file():
                _, state = status_for(job_id)
                if state["request_digest"] != request_digest:
                    raise HTTPException(status_code=409, detail="Group id already has different input")
                return public_status(state)
            try:
                staged = await asyncio.to_thread(stage_request, raw, inputs, trajectories_per_request,
                                                 autonomous=args.autonomous_exploration)
            except (ValueError, TypeError, KeyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            target, future = await reserve(staged)
            state = {"id": caller_id, "job_id": job_id, "status": "running", "request_digest": request_digest}
            try:
                directory.mkdir(mode=0o700, exist_ok=True)
                write_json(directory / "state.json", state)
            except OSError:
                async with available:
                    target.pending.pop(staged["id"], None)
                    available.notify_all()
                raise
            running[job_id] = asyncio.create_task(finish(staged, target, future, directory, state))
            return public_status(state)

    @app.get("/jobs/{job_id}")
    async def job_status(job_id: str, request: Request):
        authorize_source(request)
        authorize(request)
        _, state = status_for(job_id)
        return public_status(state)

    @app.get("/jobs/{job_id}/result")
    async def job_result(job_id: str, request: Request):
        authorize_source(request)
        authorize(request)
        directory, state = status_for(job_id)
        if state["status"] != "completed":
            raise HTTPException(status_code=409, detail=state.get("error", "Group is still running"))
        return FileResponse(directory / "result.json", media_type="application/json")

    return app


def main():
    import uvicorn

    args = arguments()
    uvicorn.run(create_app(args), host=args.host, port=args.port, proxy_headers=False, access_log=False)


if __name__ == "__main__":
    main()
