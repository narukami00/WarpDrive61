"""Local model lifecycle. The HTTP listener stays up during model changes."""

import json
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

DEFAULT = {
    "ctx": 32768,
    "threads": 8,
    "batch": 0,
    "gpu": -1,
    "expert_cache": False,
    "lazy": False,
}
GEMMA_DEFAULT = {
    "ctx": 16384,
    "threads": 4,
    "batch": 0,
    "gpu": -1,
    "expert_cache": False,
    "lazy": False,
}
STORE = Path(__file__).resolve().parent / "target/workbench/engine.json"


def config_file(qwen4=False, gemma4=False):
    if gemma4:
        return STORE.with_name("engine-gemma4.json")
    return STORE.with_name("engine-qwen4.json") if qwen4 else STORE


def validate(settings, qwen4=False, gemma4=False):
    if not isinstance(settings, dict) or settings.keys() != DEFAULT.keys():
        raise ValueError("Expected all six engine settings")
    for k, low, high in (
        ("ctx", 1024, 131072),
        ("threads", 1, 8),
        ("batch", 0, 8192),
        ("gpu", -1, 10),
    ):
        if type(settings[k]) is not int or not low <= settings[k] <= high:
            raise ValueError(f"{k} must be {low} to {high}")
    if any(type(settings[k]) is not bool for k in ("expert_cache", "lazy")):
        raise ValueError("Invalid switch")
    if gemma4:
        if settings["expert_cache"]:
            raise ValueError("Gemma 4 light mode requires expert cache off")
        return dict(settings)
    if qwen4:
        if settings["batch"] > 512 or settings["expert_cache"]:
            raise ValueError("Qwen4 requires batch 0–512 and expert cache off")
        return dict(settings)
    batch = settings["batch"] or (5120 if settings["ctx"] > 8192 else 128)
    if settings["expert_cache"] and (settings["threads"] != 8 or batch < 192):
        raise ValueError(
            "Expert cache needs eight threads and a batch of at least 192. Choose 512 or higher for small contexts."
        )
    return dict(settings)


def initial(args):
    q4 = getattr(args, "qwen4", None)
    g4 = bool(getattr(args, "gemma4", False))
    base = GEMMA_DEFAULT if g4 else DEFAULT
    try:
        values = validate(
            json.loads(config_file(q4, gemma4=g4).read_text(encoding="utf8")),
            q4,
            gemma4=g4,
        )
    except (OSError, ValueError):
        values = base.copy()
    if args.ctx is not None:
        values["ctx"] = args.ctx
    if args.expert_cache:
        values.update(expert_cache=True, threads=8)
    if (
        values["expert_cache"]
        and (values["batch"] or (128 if values["ctx"] <= 8192 else 5120)) < 192
    ):
        values["batch"] = 512
    return validate(values, q4, gemma4=g4)


def flags(args):
    result = ["--ctx", str(args.ctx), "--threads", str(args.threads)]
    if args.batch:
        result.extend(["--batch", str(args.batch)])
    if args.gpu >= 0:
        result.extend(["--gpu-layers", str(args.gpu)])
    if args.lazy:
        result.append("--lazy")
    if args.expert_cache:
        result.append("--expert-cache")
    if args.model:
        result.extend(["--model", args.model])
    if getattr(args, "qwen4", None):
        result.extend(["--qwen4", args.qwen4])
    return result


class Runtime:
    def __init__(self, server, args, factory):
        self.server = server
        self.factory = factory
        self.model = args.model
        self.qwen4 = getattr(args, "qwen4", None)
        self.gemma4 = bool(getattr(args, "gemma4", False))
        self.store = config_file(self.qwen4, gemma4=self.gemma4)
        self.current = initial(args)
        self.transition = False
        self.error = ""
        self.closed = False
        self.mutex = threading.Lock()
        self.log = deque(maxlen=200)
        self.launch(self.current)

    def launch(self, settings):
        with self.mutex:
            if self.closed:
                return
            self.current = settings
            self.server.worker = self.factory(
                SimpleNamespace(
                    **settings,
                    model=self.model,
                    qwen4=self.qwen4,
                    gemma4=self.gemma4,
                    log=self.log,
                )
            )

    def describe(self):
        worker = self.server.worker
        default_label = (
            "Gemma 4 E4B · Q4_K_M"
            if self.gemma4
            else "Cyber-Tiel Coder · UD-Q4_K_XL"
        )
        return {
            "config": self.current,
            "defaults": GEMMA_DEFAULT if self.gemma4 else DEFAULT,
            "changing": self.transition,
            "error": self.error,
            "log": list(self.log.copy()),
            "model": Path(self.model).name if self.model else default_label,
            "status": worker.status,
            "pid": worker.proc.pid if worker.proc.poll() is None else None,
        }

    def change(self, settings):
        if settings is not None:
            settings = validate(settings, self.qwen4, gemma4=self.gemma4)
        old = self.server.worker
        if self.transition or old.status == "loading" or not old.lock.acquire(False):
            raise ValueError("Worker busy. Wait for the active request or model load.")
        try:
            if old.status == "generating":
                raise ValueError("Stop generation first")
            fallback = self.current if old.status == "ready" else None
            self.transition = True
            self.error = ""
            old.status = "offline"
            threading.Thread(
                target=self.replace, args=(old, settings, fallback), daemon=True
            ).start()
        finally:
            old.lock.release()

    def replace(self, old, settings, fallback):
        try:
            old.stop()
            if settings is None:
                self.log.append(
                    "Worker unloaded. Browser controls are still available."
                )
                return
            for candidate in [settings, fallback]:
                if not candidate or self.closed:
                    break
                self.log.append(f"Starting worker · {candidate['ctx']:,} tokens")
                try:
                    self.launch(candidate)
                    worker = self.server.worker
                    deadline = time.monotonic() + 300
                    while (
                        worker.status == "loading"
                        and time.monotonic() < deadline
                        and not self.closed
                    ):
                        time.sleep(0.15)
                    if self.closed:
                        return
                    if worker.status == "ready":
                        if candidate is settings:
                            self.store.parent.mkdir(parents=True, exist_ok=True)
                            tmp = self.store.with_suffix(".tmp")
                            tmp.write_text(json.dumps(settings), encoding="utf8")
                            tmp.replace(self.store)
                        else:
                            self.error += " Restored previous settings."
                        return
                    worker.stop()
                except OSError as exc:
                    self.error = str(exc)
                    if self.server.worker.status == "ready":
                        return
                self.error = "Model load failed. Check the worker log and reduce GPU layers, context or batch size."
                if fallback == settings:
                    break
        except (OSError, RuntimeError) as exc:
            self.error = str(exc)
        finally:
            self.transition = False

    def close(self):
        with self.mutex:
            self.closed = True
            self.server.worker.stop()
