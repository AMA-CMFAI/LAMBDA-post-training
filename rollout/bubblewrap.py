"""Run the native LAMBDA sandbox service interface in a per-session namespace."""

from __future__ import annotations

import asyncio
import hashlib
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace


WORKSPACE = "/tmp/workspace"
ARTIFACT_OUTPUT_LIMIT = 32 * 1024**2
LATEX_DIAGNOSTICS = "/tmp/.lambda-tex-diagnostics"


async def bounded_output(stream, limit):
    result = bytearray()
    truncated = False
    while block := await stream.read(65536):
        remaining = limit - len(result)
        result.extend(block[:remaining])
        truncated |= len(block) > remaining
    return result.decode("utf-8", errors="replace"), truncated


def read_latex_diagnostics(directory):
    candidates = []
    with os.scandir(directory) as entries:
        for entry in islice(entries, 256):
            if not (entry.name.startswith("tex-") and entry.name.endswith(".result")):
                continue
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(metadata.st_mode):
                candidates.append((metadata.st_mtime_ns, metadata.st_ctime_ns, entry.path))

    records = []
    for _, _, path in sorted(candidates, reverse=True)[:8]:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    continue
                code, newline, diagnostic = stream.read(2048).partition(b"\n")
        except OSError:
            continue
        if newline and 0 < len(code) <= 3 and code.isdigit() and int(code) <= 255:
            records.append((int(code), diagnostic.decode("utf-8", errors="replace").strip()))
    return records


class SessionFiles:
    def __init__(self, service, session_id):
        self.service = service
        self.session_id = session_id

    async def write_files(self, entries):
        script = (
            "from pathlib import Path; import sys; path = Path(sys.argv[1]); "
            "path.parent.mkdir(parents=True, exist_ok=True); "
            "path.write_bytes(sys.stdin.buffer.read())"
        )
        for entry in entries:
            path = PurePosixPath(entry.path)
            if not path.is_absolute() or not path.is_relative_to(WORKSPACE) or ".." in path.parts:
                raise ValueError("Requested sandbox file is outside the workspace")
            data = entry.data.encode() if isinstance(entry.data, str) else bytes(entry.data)
            result = await self.service.run(
                self.session_id, (*self.service.python_command, "-c", script, str(path)), data=data, timeout=30,
            )
            if not result["success"]:
                raise OSError(result["stderr"] or "Could not write the sandbox file")

    async def read_file(self, path):
        result = await self.service.run(self.session_id, ("/usr/bin/cat", "--", str(path)))
        if not result["success"]:
            raise OSError(result["stderr"] or "Could not read the sandbox file")
        return result["stdout"]


class BubblewrapService:
    def __init__(self, root, *, rootfs=None):
        self.root = root.resolve()
        self.root.mkdir(mode=0o700, parents=True)
        self.python = Path(sys.base_prefix).resolve(strict=True)
        self.rootfs = rootfs.resolve(strict=True) if rootfs else None
        self.image_environment = {}
        self.python_command = ("/opt/python/bin/python3",)
        if self.rootfs:
            config = json.loads((self.rootfs.parent / "image-environment.json").read_text())
            self.image_environment = {name: str(value) for name, value in config.items()}
            self.python_command = ("/usr/bin/env", "python3")
        elif not (self.python / "bin/python3").is_file():
            raise RuntimeError("A self-contained Python runtime is required for Bubblewrap")
        self.bwrap = shutil.which("bwrap")
        if not self.bwrap or not Path("/usr/bin/prlimit").is_file():
            raise RuntimeError("Bubblewrap and prlimit are required for isolated execution")
        self.sessions = {}
        self.locks = {}
        self.generations = {}
        self.workspaces = {}

    def get_session_generation(self, session_id):
        return self.generations.get(session_id, 0)

    def bind_workspace(self, session_id, directory):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("A trajectory workspace requires a sandbox session ID")
        directory = directory.resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("The trajectory workspace must be an existing directory")
        previous = self.workspaces.get(session_id)
        session = self.sessions.get(session_id)
        if ((previous is not None and previous != directory)
                or (session is not None and session.directory != directory)
                or any(path == directory for key, path in self.workspaces.items() if key != session_id)):
            raise RuntimeError("The trajectory already has a different sandbox workspace")
        self.workspaces[session_id] = directory

    async def _get_or_create_session(self, session_id):
        if session_id not in self.sessions:
            directory = self.workspaces.get(session_id)
            if directory is None:
                directory = self.root / hashlib.sha256(session_id.encode()).hexdigest()
            directory.mkdir(mode=0o700, exist_ok=True)
            self.sessions[session_id] = SimpleNamespace(
                directory=directory,
                sandbox=SimpleNamespace(files=SessionFiles(self, session_id)),
            )
        return self.sessions[session_id]

    async def is_session_alive(self, session_id):
        return session_id in self.sessions

    def command(self, workspace, command, *, latex_diagnostics=None):
        if self.rootfs:
            return self.image_command(workspace, command, latex_diagnostics=latex_diagnostics)
        return [
            self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--ro-bind", "/bin", "/bin",
            "--ro-bind-try", "/etc/fonts", "/etc/fonts",
            "--ro-bind", str(self.python), "/opt/python", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--bind", str(workspace), WORKSPACE,
            "--chdir", WORKSPACE, "--setenv", "PATH", "/opt/python/bin:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8", "--setenv", "TZ", "UTC",
            "--setenv", "PYTHONNOUSERSITE", "1", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "MPLBACKEND", "Agg", "--setenv", "XDG_CACHE_HOME", "/tmp",
            "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
            "--", "/usr/bin/prlimit", "--as=8589934592", "--fsize=67108864", "--nofile=256",
            "--nproc=512", "--", *command,
        ]

    def image_command(self, workspace, command, *, latex_diagnostics=None):
        # Mount the installed production image as the shared, immutable system.
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", **self.image_environment}
        home = "/tmp/lambda-home"
        env.update(HOME=home, TEXMFVAR=f"{home}/texmf-var", TEXMFCONFIG=f"{home}/texmf-config")
        diagnostics_mount = []
        if latex_diagnostics is not None:
            env["LAMBDA_LATEX_DIAGNOSTICS"] = LATEX_DIAGNOSTICS
            diagnostics_mount = ["--bind", latex_diagnostics, LATEX_DIAGNOSTICS]
        return [
            self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--uid", "0", "--gid", "0", "--cap-drop", "ALL",
            "--ro-bind", str(self.rootfs), "/", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", home,
            "--dir", env["TEXMFVAR"], "--dir", env["TEXMFCONFIG"],
            *diagnostics_mount,
            "--bind", str(workspace), WORKSPACE, "--chdir", WORKSPACE,
            *(part for name, value in env.items() for part in ("--setenv", name, value)),
            "--", *command,
        ]

    async def run(self, session_id, command, *, data=None, timeout=None, max_output_length=None,
                  latex_diagnostics=None):
        limit = max(1, min(max_output_length or 20000, ARTIFACT_OUTPUT_LIMIT))
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        started = time.monotonic()
        async with lock:
            session = await self._get_or_create_session(session_id)
            process = await asyncio.create_subprocess_exec(
                *self.command(session.directory, command, latex_diagnostics=latex_diagnostics),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )

            async def send_input():
                try:
                    if data:
                        process.stdin.write(data)
                        await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    process.stdin.close()

            try:
                (_, (stdout, clipped), (stderr, stderr_clipped), code) = await asyncio.wait_for(
                    asyncio.gather(
                        send_input(), bounded_output(process.stdout, limit),
                        bounded_output(process.stderr, limit), process.wait(),
                    ),
                    timeout=timeout or int(os.environ.get("CODE_EXECUTION_TIMEOUT", "120")),
                )
            except TimeoutError:
                stdout, stderr, code, clipped, stderr_clipped = "", "Sandbox command timed out", -1, False, False
            finally:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.communicate()
        if clipped:
            stdout += "\n... (output truncated)"
            if max_output_length and max_output_length > ARTIFACT_OUTPUT_LIMIT:
                code, stderr = -1, "Sandbox artifact output exceeds 32 MiB"
        if stderr_clipped:
            stderr += "\n... (error output truncated)"
        return {
            "success": code == 0, "stdout": stdout, "stderr": stderr, "exit_code": code,
            "execution_time": round(time.monotonic() - started, 3), "images": [],
            "kernel_restarted": False, "session_generation": self.get_session_generation(session_id),
        }

    async def _run_tool(self, session_id, command, *, timeout=None, max_output_length=None):
        options = {"timeout": timeout, "max_output_length": max_output_length}
        if self.rootfs is None:
            return await self.run(session_id, command, **options)
        with TemporaryDirectory(prefix="lambda-tex-") as directory:
            result = await self.run(session_id, command, latex_diagnostics=directory, **options)
            records = read_latex_diagnostics(directory)
        failures = [f"LaTeX compiler exited with status {code}.\n{message}".rstrip()
                    for code, message in reversed(records) if code]
        if not failures:
            return result
        compiler_code = records[0][0]
        if result["success"] and compiler_code:
            result["success"] = False
            result["exit_code"] = compiler_code
        channel = "stdout" if result["success"] else "stderr"
        diagnostic = "\n\n".join(failures)
        output = result[channel].rstrip()
        result[channel] = f"{output}\n\n{diagnostic}" if output else diagnostic
        return result

    async def execute_shell(
        self, command, session_id="default", timeout=None, max_output_length=None, cleanup_on_failure=True,
    ):
        return await self._run_tool(
            session_id, ("/bin/bash", "--noprofile", "--norc", "-c", command),
            timeout=timeout, max_output_length=max_output_length,
        )

    async def execute_python(self, code, session_id="default", timeout=None):
        return await self._run_tool(session_id, (*self.python_command, "-c", code), timeout=timeout)

    async def write_file(self, path, content, session_id="default"):
        session = await self._get_or_create_session(session_id)
        await session.sandbox.files.write_files([SimpleNamespace(path=path, data=content)])
        return True

    async def read_file(self, path, session_id="default"):
        session = await self._get_or_create_session(session_id)
        return await session.sandbox.files.read_file(path)

    async def cleanup_session(self, session_id):
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            session = self.sessions.pop(session_id, None)
            if session is not None:
                await asyncio.to_thread(shutil.rmtree, session.directory)
                self.generations[session_id] = self.get_session_generation(session_id) + 1
        if session_id not in self.workspaces:
            self.locks.pop(session_id, None)

    async def release_workspace(self, session_id, directory):
        """Release a finished trajectory's sandbox state while keeping its files."""
        directory = directory.resolve()
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if self.workspaces.get(session_id) != directory:
                raise RuntimeError("This trajectory does not own the sandbox workspace")
            self.workspaces.pop(session_id)
            self.sessions.pop(session_id, None)
            self.generations.pop(session_id, None)
        self.locks.pop(session_id, None)
