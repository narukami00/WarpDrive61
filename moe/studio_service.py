"""Trusted Work control plane. Draft frames cannot call these endpoints."""

import secrets
import subprocess
import threading
import time

from studio_browser import Viewer, api_request
from studio_process import IDLE_SECONDS, Managed, catalog, fingerprint, manifest


class StudioHub:
    def __init__(self, work):
        self.work = work
        self.lock = threading.RLock()
        self.pending = {}
        self.runs = {}
        self.closed = threading.Event()
        threading.Thread(target=self._reap, daemon=True, name="studio-reaper").start()

    def _reap(self):
        while not self.closed.wait(10):
            with self.lock:
                now = time.monotonic()
                self.pending = {k: r for k, r in self.pending.items() if now - r.started <= 120}
                stale = [
                    k
                    for k, r in self.runs.items()
                    if now - r.seen > IDLE_SECONDS
                    or r.kind in ("pip", "npm", "notebook")
                    and now - r.started > 600
                ]
                expired = [self.runs.pop(k) for k in stale]
            for job in expired:
                job.stop()

    def close(self):
        with self.lock:
            self.closed.set()
            jobs = list(self.runs.values())
            self.pending.clear()
            self.runs.clear()
        for job in jobs:
            job.stop()

    def forget(self, sid):
        with self.lock:
            self.pending = {k: r for k, r in self.pending.items() if r.session != sid}
            job = self.runs.pop(sid, None)
        if job:
            job.stop()

    def request(self, action, b):
        sid = b.get("id")
        with self.work.lock:
            p = self.work.projects.get(sid)
            if not p:
                raise ValueError("Choose a project.")
            if action in ("prepare", "start", "sync") and (
                self.work.active == sid or self.work.goal_active == sid
            ):
                raise ValueError("Wait for this project to become idle before launching or syncing.")
        if self.closed.is_set():
            raise ValueError("Studio closed.")
        if action in ("pdf", "database"):
            import studio_files

            return (studio_files.database if action == "database" else studio_files.pdf_page)(p, b)
        if action in ("office", "spreadsheet", "drawio"):
            import studio_docs

            fn = {
                "office": studio_docs.office_page,
                "spreadsheet": studio_docs.spreadsheet,
                "drawio": studio_docs.drawio_preview,
            }[action]
            return fn(p, b)
        if action == "history":
            import studio_history

            return studio_history.handle(self.work, p, b)
        if action == "replay":
            from studio_replay import static_replay

            return static_replay(p, b)
        if action == "profiles":
            with self.lock:
                run = self.runs.get(sid)
                return {"profiles": catalog(p), "current": run.status() if run else None}
        if action == "prepare":
            kind, key = b["kind"], b["entry"]
            if not any(r["kind"] == kind and r["entry"] == key for r in catalog(p)):
                raise ValueError("Unknown launch profile.")
            run = Managed(p, kind, key, manifest(p))
            count = len(run.files)
            # The digest pins approval. Re-read exactly that version on launch.
            # Avoid retaining 64 MiB per abandoned review dialog.
            run.files = {}
            nonce = secrets.token_hex(18)
            with self.lock:
                if len(self.pending) >= 6:
                    self.pending.pop(next(iter(self.pending)))
                self.pending[nonce] = run
            return dict(
                ticket=nonce,
                kind=kind,
                entry=key,
                port=run.port,
                command=subprocess.list2cmdline(run.argv),
                notes=run.notes,
                cwd=str(run.cwd),
                digest=run.digest[:12],
                count=count,
            )
        if action == "start":
            if b.get("confirm") is not True:
                raise ValueError("Approve the exact command first.")
            with self.lock:
                run = self.pending.pop(b.get("ticket"), None)
                if not run or run.session != sid or time.monotonic() - run.started > 120:
                    raise ValueError("Approval expired. Review the command again.")
                run.files = manifest(p)
                if fingerprint(run.files) != run.digest:
                    raise ValueError("Draft changed. Review the updated command.")
                old = self.runs.get(sid)
                if old and old.alive():
                    raise ValueError("Stop the active process first.")
                if old:
                    old.stop()
                if len([r for r in self.runs.values() if r.alive()]) >= 3:
                    raise ValueError("Up to three active projects. Stop an app first.")
                self.runs[sid] = run
                run.auto = b.get("auto") is True and bool(run.port)
                try:
                    run.start()
                except Exception:
                    run.stop()
                    self.runs.pop(sid, None)
                    raise
                return run.status()
        with self.lock:
            run = self.runs.get(sid)
        if not run or b.get("run") != run.run_id:
            raise ValueError("Process changed or already closed.")
        run.seen = time.monotonic()
        if action == "notebook_output":
            import studio_files

            return studio_files.notebook_output(run)
        if action == "stop":
            run.stop()
            return run.status()
        if action == "status":
            return run.status(int(b.get("offset", 0)))
        if action == "input":
            run.terminal(b)
            return run.status(int(b.get("offset", 0)))
        if action == "detach":
            with run.lock:
                if run.browser:
                    run.browser.close()
                run.browser = None
            return {"closed": True}
        if not run.port or not run.alive():
            raise ValueError("App is not running.")
        if action == "sync":
            if not run.auto and b.get("confirm") is not True:
                raise ValueError("Approve running the changed draft first.")
            with self.lock:
                if self.runs.get(sid) is not run or not run.alive() or not run.ready:
                    raise ValueError("Start the server before syncing.")
                files = manifest(p)
                changed = run.sync(p, files)
                restart = changed and run.kind not in ("vite", "next", "streamlit")
                if restart:
                    # Python and plain Node servers may still have the old code
                    # in memory. Replace only this session's process and viewer.
                    new = Managed(p, run.kind, run.key, files)
                    new.auto = run.auto
                    run.stop()
                    self.runs[sid] = new
                    try:
                        new.start()
                    except Exception:
                        new.stop()
                        raise
                    return {"changed": changed, "replacement": new.status()}
            return {"changed": changed}
        if not run.ready:
            raise ValueError("Wait for the loopback server to start.")
        if action == "api":
            run.verify_listener(force=True)
            return api_request(run.port, b)
        if action == "viewer":
            run.verify_listener(force=any(k in b for k in ("path", "replay")))
            with run.lock:
                if run.stopped:
                    raise ValueError("App stopped.")
                if not run.browser or run.browser.closed.is_set():
                    run.browser = Viewer(run.port)
                viewer = run.browser
            return viewer.call(b)
        raise ValueError("Unknown Studio request.")


_creation_lock = threading.Lock()


def handle(server, action, body):
    with _creation_lock:
        if not hasattr(server, "studio"):
            server.studio = StudioHub(server.work)
    return server.studio.request(action, body)
