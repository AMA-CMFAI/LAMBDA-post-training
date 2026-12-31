"""Private rollout endpoints and versioned, read-only policy snapshots."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import http.client
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3.5-9B"
HEAD_ADDRESS = os.environ.get("DSARENA_HEAD_HOST", "127.0.0.1")
HEAD = os.environ.get("DSARENA_POLICY_HEAD", f"http://{HEAD_ADDRESS}:18230")
ACTORS = json.loads(os.environ.get("DSARENA_ACTORS", '{"127.0.0.1":[0,1,2,3,4,5,6,7]}'))
KEY = Path("run/actor.key")
DESIRED = Path("run/policy.json")
VERSION = re.compile(r"base|step-[0-9]{6}|smoke-[0-9]{6}")
FILENAME = re.compile(r"[a-zA-Z0-9_.-]+")
CONTEXT = 262144
RELOAD_BATCH_SIZE = 4
REPLICA_STARTUP_TIMEOUT = 240
REPLICA_RETRY_DELAY = 15


def auth():
    return {"Authorization": "Bearer " + KEY.read_text().strip()}


def request(url, timeout=8):
    return urlopen(Request(url, headers=auth()), timeout=timeout)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(f)


def hash_stream(f):
    sha = hashlib.sha256()
    for block in iter(lambda: f.read(8 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def publish(version, directory=None, *, local_only=False):
    if not VERSION.fullmatch(version):
        raise ValueError(version)
    if local_only and directory is None:
        raise ValueError("Local policies require a snapshot directory")
    files = []
    if directory is not None:
        for file in sorted(directory.iterdir()):
            if file.is_file() and FILENAME.fullmatch(file.name) and file.suffix in {".safetensors", ".json", ".jinja", ".txt", ".model"}:
                files.append({"name": file.name, "size": file.stat().st_size, "sha256": sha256(file)})
        if not any(x["name"].endswith(".safetensors") for x in files):
            raise ValueError("Cannot publish a policy without model weights")
    state = {"version": version, "files": files}
    if local_only:
        state["local_only"] = True
    atomic_json(DESIRED, state)


def park_actors():
    state = json.loads(DESIRED.read_text())
    state["parked"] = True
    atomic_json(DESIRED, state)


class PrivateHandler(BaseHTTPRequestHandler):
    key = ""
    sources = set()
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args):
        return

    def accepted(self):
        valid = self.client_address[0] in self.sources and hmac.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + self.key
        )
        if not valid:
            self.send_error(403)
        return valid

    def send_json(self, value, code=200):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def head_server(port=18230, clients=None, *, serve_local_exports=False):
    class SnapshotHandler(PrivateHandler):
        def do_GET(self):
            if not self.accepted():
                return
            state = json.loads(DESIRED.read_text())
            if serve_local_exports:
                state.pop("local_only", None)
            if self.path == "/desired":
                self.send_json(state)
                return
            path = self.path.split("/")
            if (state.get("parked") or state.get("local_only") or len(path) != 4
                    or path[1] != "artifact" or path[2] != state["version"]):
                self.send_error(404)
                return
            name = path[3]
            if not any(row["name"] == name for row in state["files"]):
                self.send_error(404)
                return
            file = Path("checkpoints") / state["version"] / name
            with file.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Length", str(file.stat().st_size))
                self.end_headers()
                try:
                    for block in iter(lambda: stream.read(4 << 20), b""):
                        self.wfile.write(block)
                except (BrokenPipeError, ConnectionResetError):
                    return

    SnapshotHandler.key = KEY.read_text().strip()
    SnapshotHandler.sources = set(clients) if clients else set(ACTORS)
    if not DESIRED.exists():
        publish("base", Path("checkpoints/base"))
    ThreadingHTTPServer((HEAD_ADDRESS, port), SnapshotHandler).serve_forever()


def file_matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["size"] and sha256(path) == entry["sha256"]


def sync_snapshot(state, base):
    version = state["version"]
    if not VERSION.fullmatch(version):
        raise ValueError("Invalid policy version")
    files = state["files"]
    local_only = state.get("local_only", False)
    if version == "base" and not local_only:
        if all(file_matches(base / row["name"], row) for row in files
               if row["name"].endswith((".safetensors", ".jinja", "tokenizer.json"))):
            return base
    if local_only and not any(row["name"].endswith(".safetensors") for row in files):
        raise ValueError("Local policy manifest lacks model weights")
    if local_only:
        target = base if version == "base" else Path("checkpoints") / version
    else:
        target = Path("checkpoints") / (version if version != "base" else "base-verified")
        target.mkdir(parents=True, exist_ok=True)
    for row in files:
        name = row["name"]
        if not FILENAME.fullmatch(name) or name.startswith("."):
            raise ValueError("Invalid policy file name")
        file = target / name
        if file_matches(file, row):
            continue
        if local_only:
            raise RuntimeError(f"Local policy snapshot missing or incorrect: {file}")
        tmp = file.with_suffix(file.suffix + ".part")
        digest = hashlib.sha256()
        with request(f"{HEAD}/artifact/{version}/{name}", timeout=120) as resp, tmp.open("wb") as f:
            for block in iter(lambda: resp.read(4 << 20), b""):
                f.write(block)
                digest.update(block)
        if tmp.stat().st_size != row["size"] or digest.hexdigest() != row["sha256"]:
            raise RuntimeError(f"Snapshot integrity failure: {version}/{name}")
        tmp.replace(file)
    return target


def wait_for_vllm_exit(process, timeout):
    deadline = time.monotonic() + timeout
    process.wait(timeout=timeout)
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        # The frontend can exit before its children. Zombies have released their GPU memory.
        children = subprocess.check_output(
            ["ps", "-eo", "pgid=,stat="], text=True, timeout=5,
        )
        if not any(pgid == str(process.pid) and state[0] not in "ZX"
                   for pgid, state in map(str.split, children.splitlines())):
            return
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(0.2)


class Replica:
    def __init__(self, address, gpu, python, memory_fraction, max_sequences, *, vision=False,
                 local_port=None, proxy_port=None):
        self.gpu = gpu
        self.python = python
        self.memory_fraction = memory_fraction
        self.max_sequences = max_sequences
        self.vision = vision
        self.local_port = local_port if local_port is not None else 18340 + gpu
        self.version = None
        self.parked = False
        self.pending = None
        self.process = None
        self.started_at = 0.0
        self.retry_at = 0.0
        replica = self

        class ModelProxy(PrivateHandler):
            def do_GET(self):
                if not self.accepted():
                    return
                if self.path == "/policy":
                    parked = replica.parked
                    self.send_json({"version": None if parked else replica.ready_version(), "parked": parked})
                elif self.path == "/v1/models":
                    self.forward()
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.accepted():
                    if self.path == "/v1/chat/completions":
                        self.forward()
                    else:
                        self.send_error(404)

            def forward(self):
                if replica.ready_version() is None:
                    self.send_error(503, "Policy loading")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 24 << 20:
                    self.send_error(413)
                    return
                conn = http.client.HTTPConnection("127.0.0.1", replica.local_port, timeout=1500)
                try:
                    payload = self.rfile.read(length) if length else None
                    conn.request(self.command, self.path, payload, {"Content-Type": "application/json"})
                    resp = conn.getresponse()
                except (ConnectionError, TimeoutError):
                    self.send_error(503, "Policy unavailable")
                    conn.close()
                    return
                try:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                    self.end_headers()
                    while data := resp.read1(65536):
                        self.wfile.write(data)
                except (ConnectionError, TimeoutError):
                    return
                finally:
                    conn.close()

        ModelProxy.key = KEY.read_text().strip()
        ModelProxy.sources = {os.environ.get("DSARENA_ACTOR_CLIENT", "127.0.0.1"),
                              HEAD_ADDRESS, "127.0.0.1", address}
        server = ThreadingHTTPServer((address, proxy_port if proxy_port is not None else 18240 + gpu), ModelProxy)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def ready_version(self):
        process = self.process
        return self.version if process is not None and process.poll() is None else None

    def stop(self):
        self.version = None
        self.pending = None
        process = self.process
        if process is not None:
            try:
                # An exited frontend can still have a worker in its process group.
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                wait_for_vllm_exit(process, 45)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                wait_for_vllm_exit(process, 15)
            self.process = None

    def park(self):
        if not self.parked:
            self.stop()
            self.parked = True

    def launch(self, path, version):
        current = subprocess.check_output(
            ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=8,
        )
        free, total = [int(x) for x in current.split(",")]
        if free < total * self.memory_fraction + 1536:
            raise RuntimeError(f"GPU {self.gpu} has insufficient free memory for the inference replica")
        actor_bin = Path(self.python).parent
        environment = {
            **os.environ, "CUDA_VISIBLE_DEVICES": str(self.gpu),
            "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PATH": os.pathsep.join((str(actor_bin), os.environ.get("PATH", os.defpath))),
        }
        media = ["--limit-mm-per-prompt", '{"image":1,"video":0}'] if self.vision else ["--language-model-only"]
        with Path(f"logs/actor-gpu{self.gpu}.log").open("a") as log:
            self.process = subprocess.Popen([
                str(actor_bin / "vllm"), "serve", str(path.resolve()),
                "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(self.local_port),
                "--dtype", "bfloat16", "--max-model-len", str(CONTEXT), "--gpu-memory-utilization", str(self.memory_fraction),
                "--max-num-batched-tokens", "8192", "--max-num-seqs", str(self.max_sequences), *media,
                "--skip-mm-profiling", "--enforce-eager", "--enable-auto-tool-choice",
                "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
                "--default-chat-template-kwargs", '{"enable_thinking":false}',
            ], env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.pending = version
        self.started_at = time.monotonic()

    def refresh(self):
        if self.process is None or self.process.poll() is not None:
            self.version = None
            return False
        if self.version is None:
            try:
                with urlopen(f"http://127.0.0.1:{self.local_port}/v1/models", timeout=2) as r:
                    entries = json.load(r)["data"]
                if any(a["id"] == MODEL and a.get("max_model_len") == CONTEXT for a in entries):
                    self.version = self.pending
                    print("ready", self.gpu, self.version, flush=True)
            except (KeyError, OSError, TypeError, ValueError):
                pass
        return True

    def retry(self, reason):
        version = self.pending
        self.stop()
        self.retry_at = time.monotonic() + REPLICA_RETRY_DELAY
        print(f"GPU {self.gpu} {version or ''} will retry after {reason}", flush=True)

    def reconcile(self, path, version):
        self.parked = False
        if self.process is not None and self.pending != version:
            self.stop()
            self.retry_at = 0.0
        if self.process is not None:
            if not self.refresh():
                self.retry(f"process exited with code {self.process.returncode}")
            elif self.version is None and time.monotonic() - self.started_at > REPLICA_STARTUP_TIMEOUT:
                self.retry("startup timed out")
            return
        if time.monotonic() >= self.retry_at:
            try:
                self.launch(path, version)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                self.retry(f"{version} launch failed: {error}")


def actor_worker(address, base, python, memory_fraction, max_sequences, gpus=None):
    def terminate(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    local_head = address == HEAD_ADDRESS
    if gpus is None:
        gpus = ACTORS[address]
    replicas = [Replica(address, gpu, python, memory_fraction, max_sequences) for gpu in gpus]
    targets = {}
    desired = None
    manifest = None
    last = 0
    try:
        while True:
            if time.monotonic() - last > 5:
                last = time.monotonic()
                try:
                    if local_head:
                        state = json.loads(DESIRED.read_text())
                    else:
                        with request(f"{HEAD}/desired") as response:
                            state = json.load(response)
                    if state.get("parked"):
                        targets.clear()
                        desired = manifest = None
                        needs_stop = [replica for replica in replicas if not replica.parked]
                        if needs_stop:
                            with ThreadPoolExecutor(max_workers=len(needs_stop)) as workers:
                                list(workers.map(Replica.park, needs_stop))
                            print("parked", [replica.gpu for replica in needs_stop], flush=True)
                    elif state != manifest:
                        snapshot = {**state, "local_only": True} if local_head else state
                        desired = (sync_snapshot(snapshot, base), state["version"])
                        manifest = state
                        batch = replicas[:RELOAD_BATCH_SIZE] if targets else replicas
                        targets.update(dict.fromkeys(batch, desired))
                        print("switching", desired[1], [replica.gpu for replica in batch], flush=True)
                except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
                    print(type(e).__name__, str(e)[:330], flush=True)
            for replica, target in targets.items():
                replica.reconcile(*target)
            remaining = [replica for replica in targets if targets[replica] != desired]
            if remaining and all(replica.ready_version() == desired[1] for replica in targets if targets[replica] == desired):
                batch = remaining[:RELOAD_BATCH_SIZE]
                targets.update(dict.fromkeys(batch, desired))
                print("switching", desired[1], [replica.gpu for replica in batch], flush=True)
            time.sleep(2)
    finally:
        for replica in replicas:
            replica.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["head", "actor"])
    p.add_argument("--address", type=lambda value: str(ip_address(value)))
    p.add_argument("--base", type=Path)
    p.add_argument("--python")
    p.add_argument("--memory-fraction", type=float, default=0.68)
    p.add_argument("--max-sequences", type=int, default=1)
    p.add_argument("--gpus", nargs="+", type=int, metavar="INDEX")
    p.add_argument("--head-port", type=int, default=18230)
    p.add_argument("--snapshot-client", action="append", type=lambda value: str(ip_address(value)))
    p.add_argument("--serve-local-exports", action="store_true")
    p.add_argument("--static-vision", action="store_true",
                   help="Hold a single authenticated vision replica on the given base weights")
    args = p.parse_args()
    if args.mode == "head":
        head_server(args.head_port, args.snapshot_client, serve_local_exports=args.serve_local_exports)
    else:
        if args.address is None or args.base is None or args.python is None:
            p.error("Inference requires --address, --base and --python")
        if args.address not in ACTORS and args.gpus is None:
            p.error("--gpus is required for an inference host outside the default topology")
        if args.gpus and (len(set(args.gpus)) != len(args.gpus) or any(gpu not in range(8) for gpu in args.gpus)):
            p.error("--gpus must contain distinct indices from 0 to 7")
        if args.static_vision:
            if len(args.gpus or []) != 1:
                p.error("Static vision inference needs one GPU")
            CONTEXT = 8192
            replica = Replica(args.address, args.gpus[0], args.python, args.memory_fraction,
                              args.max_sequences, vision=True)
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            try:
                while True:
                    replica.reconcile(args.base, "base")
                    time.sleep(2)
            finally:
                replica.stop()
        else:
            actor_worker(args.address, args.base, args.python, args.memory_fraction, args.max_sequences, args.gpus)
