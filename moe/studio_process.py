"""Process lifecycle for explicitly trusted, isolated *copies* of Work drafts.

This isolates files for review, not host execution. Starting an app or a terminal
is equivalent to running local code with the signed-in user's privileges.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import projects

BASE = Path(__file__).resolve().parent
PROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG_LIMIT = 64_000
IDLE_SECONDS = 30 * 60


def limited_env():
    # Keep user module paths via APPDATA but do not hand over server tokens/API keys.
    allowed = {
        "PATH",
        "WINDIR",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "COMSPEC",
        "PATHEXT",
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
        "LANG",
        "LC_ALL",
        "TERM",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        BROWSER="none",
        CI="1",
        NEXT_TELEMETRY_DISABLED="1",
        GRADIO_ANALYTICS_ENABLED="False",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        FORCE_COLOR="0",
    )
    return env


def pick_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def command_path(name):
    # Resolve tools via the server's own PATH, never the selected project.
    path = shutil.which(name)
    if not path:
        raise ValueError(f"Install {name} first.")
    return str(Path(path).resolve())


def trusted_dir(path):
    path = Path(path)
    if path.resolve() != path:
        raise ValueError("Managed path was redirected.")
    path.mkdir(parents=True, exist_ok=True)
    if path.resolve(strict=True) != path or projects.linked(path.lstat()):
        raise ValueError("Managed path was linked.")
    return path


def manifest(p):
    """Immutable selection for the approval dialog. No hooks, package scripts or code."""
    names, _ = projects.scan(p.draft, metadata_only=True)
    data = {}
    for name in names:
        raw = projects.read(p.draft, name)
        if raw is None:
            raise ValueError("Draft changed. Try again after the write finishes.")
        data[name] = raw
    return data


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(
            [(k, hashlib.sha256(v).hexdigest()) for k, v in sorted(data.items())], separators=(",", ":")
        ).encode()
    ).hexdigest()


def dependencies_key(files):
    return fingerprint(
        {
            k: v
            for k, v in files.items()
            if k.rsplit("/", 1)[-1]
            in (
                "package.json",
                "package-lock.json",
                "yarn.lock",
                "pnpm-lock.yaml",
                "requirements.txt",
                "pyproject.toml",
            )
        }
    )[:20]


def directory_for(p, files):
    return p.home / "studio" / "runs" / dependencies_key(files)


def write_files(root, files, previous=None):
    """Only touch mirrored source paths. Preserve generated files and node_modules."""
    trusted_dir(root)
    previous = previous or {}
    changed = 0
    for key in previous.keys() - files.keys():
        path = projects.safe(root, key)
        if path.exists():
            path.unlink()
            changed += 1
    for key, raw in files.items():
        if previous.get(key) == raw:
            continue
        path = projects.safe(root, key)
        trusted_dir(path.parent)
        projects.atomic(path, raw)
        changed += 1
    return changed


def catalog(p):
    names = projects.scan(p.draft, metadata_only=True)[0]

    def text(key):
        return (projects.read(p.draft, key) or b"")[:12000].decode("utf-8-sig", "replace")

    rows = []

    def offer(kind, label, entry, **extra):
        rows.append(dict(kind=kind, label=label, entry=entry, **extra))

    for key in names:
        leaf = Path(key).name
        if leaf == "package.json":
            package = {}
            try:
                package = json.loads((projects.read(p.draft, key) or b"{}").decode("utf-8-sig"))
                deps = {**package.get("dependencies", {}), **package.get("devDependencies", {})}
            except (AttributeError, TypeError, ValueError, RecursionError):
                deps = {}
            scripts = package.get("scripts") if isinstance(package, dict) else None
            scripts = scripts if isinstance(scripts, dict) else {}
            if "next" in deps:
                offer("next", "Next.js", key)
            if "vite" in deps or "vite" in str(scripts.get("dev", "")):
                framework = next((f for f in ("react", "vue", "svelte", "preact") if f in deps), "")
                offer("vite", "Vite" + (" · " + framework.title() if framework else ""), key)
            for script in ("dev", "start"):
                if isinstance(scripts.get(script), str) and scripts[script].strip():
                    offer("npm-" + script, "npm run " + script, key)
            offer("npm", "Install npm dependencies", key, setup=True)
        elif leaf in ("requirements.txt",):
            offer("pip", "Install Python dependencies", key, setup=True)
        elif key.endswith(".py"):
            src = text(key)
            for kind, title, pattern in (
                ("flask", "Flask", r"\b(?:flask|Flask)\b"),
                ("asgi", "FastAPI / ASGI", r"\b(?:FastAPI|Starlette|fastapi)\b"),
                ("streamlit", "Streamlit", r"\bstreamlit\b"),
                ("gradio", "Gradio", r"\bgradio\b"),
            ):
                if re.search(pattern, src):
                    offer(kind, title, key)
            if leaf in ("app.py", "main.py", "server.py") and not any(r["entry"] == key for r in rows):
                offer("asgi", "ASGI", key)
                offer("flask", "Flask", key)
        elif leaf in (
            "main.js",
            "app.js",
            "server.js",
            "server.mjs",
            "index.js",
            "app.mjs",
            "server.cjs",
        ):
            if re.search(r"\.listen\s*\(|\bexpress\b|\bcreateServer\b", text(key)):
                offer("node", "Node HTTP", key)
        elif key.lower().endswith(".ipynb"):
            offer("notebook", "Run notebook", key)
        if len(rows) >= 64:
            break
    offer("terminal", "Terminal", "")
    return rows


def launch_spec(kind, key, directory, port):
    """Return concrete, displayable argv. No user-supplied shell strings."""
    root = directory / "project"
    selected = root / key
    cwd = selected.parent if key else root
    host = "127.0.0.1"
    py = directory / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(py) if py.is_file() else sys.executable
    name = selected.name
    if kind == "terminal":
        if os.name == "nt":
            return [command_path("powershell.exe"), "-NoLogo", "-NoProfile"], cwd
        return ["/bin/sh", "-i"], cwd
    if kind in ("npm", "npm-dev", "npm-start"):
        npm = Path(command_path("npm.cmd" if os.name == "nt" else "npm"))
        cli = npm.parent / "node_modules/npm/bin/npm-cli.js" if os.name == "nt" else npm
        if kind != "npm":
            return [command_path("node"), str(cli), "run", kind.split("-")[1]], cwd
        return [
            command_path("node"),
            str(cli),
            "install",
            "--no-fund",
            "--no-audit",
            "--ignore-scripts",
            "--package-lock=false",
            "--prefer-offline",
        ], cwd
    if kind == "pip":
        return [
            sys.executable,
            "-I",
            str(BASE / "studio_python.py"),
            "install",
            str(directory / "venv"),
            name,
        ], cwd
    if kind == "notebook":
        return [python, "-P", str(BASE / "studio_python.py"), "notebook", name], cwd
    if kind == "vite":
        return [
            command_path("node"),
            str(cwd / "node_modules/vite/bin/vite.js"),
            "--host",
            host,
            "--port",
            str(port),
            "--strictPort",
        ], cwd
    if kind == "next":
        return [
            command_path("node"),
            str(cwd / "node_modules/next/dist/bin/next"),
            "dev",
            "-H",
            host,
            "-p",
            str(port),
        ], cwd
    if kind == "flask":
        return [
            python,
            "-m",
            "flask",
            "--app",
            name,
            "run",
            "--host",
            host,
            "--port",
            str(port),
            "--no-debugger",
            "--no-reload",
        ], cwd
    if kind == "asgi":
        if not selected.stem.isidentifier():
            raise ValueError("ASGI entry must be a Python module filename.")
        return [
            python,
            "-m",
            "uvicorn",
            selected.stem + ":app",
            "--host",
            host,
            "--port",
            str(port),
        ], cwd
    if kind == "streamlit":
        return [
            python,
            "-m",
            "streamlit",
            "run",
            name,
            "--server.address",
            host,
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ], cwd
    if kind == "gradio":
        return [python, str(selected)], cwd
    if kind == "node":
        return [command_path("node"), str(selected)], cwd
    raise ValueError("Unsupported run profile")


def windows_job(pid):
    if os.name != "nt":
        return None
    try:
        import win32api
        import win32con
        import win32job

        job = win32job.CreateJobObject(None, "WarpPreview-" + secrets.token_hex(16))
        cls = win32job.JobObjectExtendedLimitInformation
        info = win32job.QueryInformationJobObject(job, cls)
        info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, cls, info)
        proc = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
        try:
            win32job.AssignProcessToJobObject(job, proc)
        finally:
            proc.Close()
        return job
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError):
        return None


class Managed:
    """A single approved server, setup job, notebook or terminal."""

    def __init__(self, p, kind, key, files):
        self.kind, self.key, self.files = kind, key, files
        self.session = p.meta["id"]
        self.run_id = secrets.token_hex(16)
        self.directory = directory_for(p, files)
        self.home = self.directory / "project"
        self.port = pick_port() if kind not in ("terminal", "pip", "npm", "notebook") else 0
        self.argv, self.cwd = launch_spec(kind, key, self.directory, self.port)
        self.notes = ""
        if kind == "npm" and (Path(key).parent / "package-lock.json").as_posix() in files:
            self.argv[2] = "ci"
            self.argv.remove("--package-lock=false")
        if kind in ("npm-dev", "npm-start"):
            scripts = json.loads(files[key].decode("utf-8-sig"))["scripts"]
            name = kind.split("-")[1]
            phases = ["pre" + name, name, "post" + name]
            steps = {k: scripts[k] for k in phases if k in scripts}
            self.notes = "Package scripts (project code)\n" + json.dumps(
                steps, ensure_ascii=True, indent=2
            )
            if len(self.notes) > 10000:
                raise ValueError("Review this long script in the terminal before running it.")
        self.digest = fingerprint(files)
        self.started = self.seen = time.monotonic()
        self.log = ""
        self.offset = 0
        self.loglock = threading.Lock()
        self.lock = threading.RLock()
        self.proc = self.pty = self.job = self.browser = None
        self.ready = self.stopped = False
        self.exit_code = None
        self.failure = ""
        self.auto = False
        self.last_listener_check = 0
        self.dirty = False
        self.last_sync = None

    @property
    def pid(self):
        return getattr(self.proc or self.pty, "pid", 0)

    def append(self, text):
        with self.loglock:
            self.offset += len(text)
            self.log = (self.log + text)[-LOG_LIMIT:]

    def _reader(self):
        try:
            if self.pty:
                while not self.stopped:
                    chunk = self.pty.read(4096)
                    if not chunk:
                        break
                    self.append(chunk)
            else:
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                while True:
                    data = self.proc.stdout.read1(4096)
                    if not data:
                        break
                    self.append(decoder.decode(data))
                self.append(decoder.decode(b"", final=True))
                self.proc.stdout.close()
        except (OSError, EOFError, ValueError):
            pass

    def start(self):
        with self.lock:
            if self.stopped:
                raise ValueError("Launch cancelled.")
            if self.kind in ("vite", "next") and not Path(self.argv[1]).is_file():
                raise ValueError("Dependencies missing. Choose Install npm dependencies in Run first.")
            # Never reuse generated source files from a previous launch.
            trusted_dir(self.directory)
            trusted_dir(self.home)
            old = {name: None for name in projects.scan(self.home, metadata_only=True)[0]}
            write_files(self.home, self.files, old)
            trusted_dir(self.cwd)
            env = limited_env()
            if self.port:
                env.update(
                    PORT=str(self.port),
                    HOST="127.0.0.1",
                    GRADIO_SERVER_NAME="127.0.0.1",
                    GRADIO_SERVER_PORT=str(self.port),
                )
            if self.kind == "terminal":
                env.update(TERM="xterm-256color", FORCE_COLOR="1")
                if os.name == "nt":
                    from winpty import PtyProcess

                    self.pty = PtyProcess.spawn(
                        self.argv, cwd=str(self.cwd), env=env, dimensions=(24, 90)
                    )
                else:
                    import pexpect

                    self.pty = pexpect.spawn(
                        self.argv[0],
                        self.argv[1:],
                        cwd=str(self.cwd),
                        env=env,
                        encoding="utf-8",
                        dimensions=(24, 90),
                    )
                    self.pty.read = self.pty.read_nonblocking
            else:
                self.proc = subprocess.Popen(
                    self.argv,
                    cwd=self.cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=PROCESS_FLAGS,
                    start_new_session=os.name != "nt",
                )
            self.job = windows_job(self.pid)
            self.started = self.seen = time.monotonic()
            threading.Thread(target=self._reader, daemon=True).start()
            if self.port:
                threading.Thread(target=self._wait_port, daemon=True).start()
            else:
                self.ready = True

    def alive(self):
        if self.stopped:
            return False
        if self.pty:
            try:
                return self.pty.isalive()
            except (OSError, ValueError):
                return False
        if self.proc is None:
            return False
        self.exit_code = self.proc.poll()
        return self.exit_code is None

    def verify_listener(self, force=False):
        if not force and time.monotonic() - self.last_listener_check < 2:
            return
        import psutil

        try:
            children = psutil.Process(self.pid).children(recursive=True)
            pids = {self.pid, *(x.pid for x in children)}
            listeners = [
                s for s in psutil.net_connections(kind="tcp") if s.status == "LISTEN" and s.pid in pids
            ]
            if any(s.laddr.ip not in ("127.0.0.1", "::1") for s in listeners):
                self.failure = "This app tried to listen outside loopback. Bind to 127.0.0.1."
                self.stop()
                raise ValueError(self.failure)
            if self.alive() and any(
                s.laddr.ip == "127.0.0.1" and s.laddr.port == self.port for s in listeners
            ):
                self.last_listener_check = time.monotonic()
                return
        except psutil.Error as exc:
            raise ValueError("Could not verify the local app listener.") from exc
        raise ValueError("The app no longer owns this port. Stop and relaunch it.")

    def _wait_port(self):
        # Do not connect a browser or API client to an unrelated local service.
        try:
            import psutil

            owner = psutil.Process(self.pid)
            while self.alive() and time.monotonic() - self.started < 100:
                children = owner.children(recursive=True)
                pids = {self.pid, *(x.pid for x in children)}
                sockets = [
                    s
                    for s in psutil.net_connections(kind="tcp")
                    if s.pid in pids and s.status == "LISTEN"
                ]
                if any(s.laddr.ip not in ("127.0.0.1", "::1") for s in sockets):
                    self.failure = "This app tried to listen outside loopback. Bind to 127.0.0.1."
                    self.stop()
                    return
                if any(s.laddr.ip == "127.0.0.1" and s.laddr.port == self.port for s in sockets):
                    self.ready = True
                    return
                time.sleep(0.25)
            if self.alive():
                self.failure = "No loopback listener appeared on the assigned port. Check the startup log and PORT."
                self.stop()
        except Exception as e:
            if self.alive():
                self.failure = "Cannot verify server port ownership. " + str(e)[:140]
                self.stop()

    def sync(self, p, files):
        with self.lock:
            if not self.alive() or not self.port:
                raise ValueError("Start the server first.")
            if dependencies_key(files) != self.directory.name:
                raise ValueError("Dependency files changed. Stop and set up a fresh server.")
            if self.key not in files:
                raise ValueError("The launch file was removed. Choose a new profile.")
            changed = write_files(self.home, files, self.files)
            self.files = files
            self.dirty = False
            return changed

    def terminal(self, body):
        if self.kind != "terminal" or not self.alive():
            raise ValueError("No active terminal.")
        text = body.get("input", "")
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("Terminal input too large.")
        if text:
            self.pty.write(text)
        if "cols" in body:
            self.pty.setwinsize(
                max(5, min(90, int(body["rows"]))), max(20, min(240, int(body["cols"])))
            )

    def status(self, offset=0):
        self.seen = time.monotonic()
        live = self.alive()
        with self.loglock:
            end = self.offset
            text = self.log[max(0, int(offset) - end + len(self.log)) :]
        return dict(
            run=self.run_id,
            kind=self.kind,
            entry=self.key,
            running=live,
            exit=self.exit_code,
            ready=self.ready and live,
            port=self.port,
            log=text,
            offset=end,
            error=self.failure,
            seconds=int(self.seen - self.started),
            auto=self.auto,
        )

    def stop(self):
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            if self.browser:
                self.browser.close()
            if self.job:
                self.job.Close()
                self.job = None
            elif self.proc and self.proc.poll() is None:
                if os.name == "nt":
                    try:
                        import psutil

                        children = psutil.Process(self.pid).children(recursive=True)
                        for proc in reversed(children):
                            try:
                                proc.kill()
                            except psutil.Error:
                                pass
                    except Exception:
                        pass
                else:
                    try:
                        os.killpg(self.pid, signal.SIGKILL)
                    except OSError:
                        pass
                self.proc.kill()
            if self.proc:
                try:
                    self.exit_code = self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            if self.pty:
                try:
                    self.pty.close(force=True)
                except Exception:
                    pass
            self.files = {}
