"""On-demand CPU vision for the local Windows launcher. No network downloads."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import time


class VisionServer:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.proc = None
        self.model = Path(os.environ.get("WARP_VISION_DIR") or r"F:\AI Models\WarpDrive-Vision\Qwen3.5-2B")
        self.exe = Path(os.environ.get("WARP_VISION_EXE") or
                        Path.home()/".lmstudio/llamacpp-runtime/bin-cpu/llama-server.exe")
        self.port = 8790

    def prepare(self, env, cancel):
        # An explicitly configured operator service always wins.
        if env.get("WARP_VISION_MODEL"):
            return
        weights = self.model / "Qwen3.5-2B-Q4_K_M.gguf"
        projector = self.model / "mmproj-F16.gguf"
        if not all(p.is_file() for p in (weights, projector, self.exe)):
            raise ValueError("Vision files unavailable. See SERVER.md for WARP_VISION_DIR or WARP_VISION_MODEL.")
        self.port = int(env.get('WARP_VISION_PORT') or 8790)
        if not 1024 <= self.port <= 65535 or self.port == 8787:
            raise ValueError("Invalid vision port")
        if not self.proc or self.proc.poll() is not None:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                    raise ValueError("Vision port in use. Configure WARP_VISION_MODEL or choose another port.")
            self.log_dir.mkdir(exist_ok=True, parents=True)
            args = [self.exe, "-m", weights, "--mmproj", projector, "--host", "127.0.0.1",
                    "--port", str(self.port), "--alias", "warp-eye", "--ctx-size", "4096",
                    "-ngl", "0", "-t", "4", "--parallel", "1", "--image-max-tokens", "256",
                    "--reasoning", "off", "--no-webui"]
            with (self.log_dir/"vision.log").open("wb") as log:
                self.proc = subprocess.Popen(args, cwd=self.exe.parent, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        end = time.monotonic()+60
        while not cancel.is_set() and time.monotonic() < end:
            if self.proc.poll() is not None:
                raise ValueError("Vision worker exited. Check target/vision.log and the vision port.")
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                if resp.status == 200 and json.loads(resp.read(16384)).get("status") == "ok":
                    env.update(WARP_VISION_MODEL="warp-eye", WARP_VISION_PORT=str(self.port))
                    return
            except (OSError, http.client.HTTPException, ValueError):
                pass
            finally:
                conn.close()
            cancel.wait(.4)
        self.close()
        raise ValueError("Vision startup timed out or stopped.")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
