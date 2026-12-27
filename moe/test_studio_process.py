"""Local process, request isolation, browser and cleanup tests. No model calls."""

import socket
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from studio_browser import local_path
from studio_service import StudioHub
from workbench import Workbench

APP = """from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app=FastAPI()

@app.get("/",response_class=HTMLResponse)
def root():
    return '<h1>Server preview</h1><button id="add" onclick="this.textContent=42">Add</button>'

@app.post("/echo")
def echo(payload:dict):
    return payload
"""


class ManagedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve() / "Demo"
        root.mkdir()
        (root / "main.py").write_text(APP)
        self.w = Workbench(SimpleNamespace(), root.parent / "work")
        self.p = self.w.add(root)
        self.hub = StudioHub(self.w)
        self.addCleanup(self.hub.close)

    def send(self, action, **data):
        return self.hub.request(action, dict(id=self.p.meta["id"], **data))

    def launch(self, kind="asgi", entry="main.py"):
        plan = self.send("prepare", kind=kind, entry=entry)
        return self.send("start", ticket=plan["ticket"], confirm=True)

    def ready(self, run):
        for _ in range(150):
            status = self.send("status", run=run)
            if status["ready"]:
                return status
            if not status["running"]:
                break
            time.sleep(0.15)
        self.fail(str(status)[-1000:])

    def test_approval_and_paths(self):
        with self.assertRaises(ValueError):
            self.send("prepare", kind="node", entry="main.py")
        with self.assertRaises(ValueError):
            self.send("prepare", kind="asgi", entry="../main.py")
        plan = self.send("prepare", kind="asgi", entry="main.py")
        with self.assertRaises(ValueError):
            self.send("start", ticket=plan["ticket"])
        (self.p.draft / "main.py").write_text(APP + "\n")
        with self.assertRaisesRegex(ValueError, "Draft changed"):
            self.send("start", ticket=plan["ticket"], confirm=True)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.send("start", ticket=plan["ticket"], confirm=True)
        self.w.active = self.p.meta["id"]
        with self.assertRaisesRegex(ValueError, "idle"):
            self.launch()
        for path in ("//elsewhere", "http://example.org", "/\\elsewhere", "/bad\r\nheader"):
            with self.assertRaises(ValueError):
                local_path(path)

    def test_api_and_preview(self):
        job = self.launch()
        run = job["run"]
        self.ready(run)
        with self.assertRaises(ValueError):
            self.send("api", run=run, path="/echo", method="POST")
        res = self.send(
            "api", run=run, path="/echo", method="POST", body='{"hello":"world"}', confirm=True
        )
        self.assertEqual(res["status"], 200)
        self.assertIn("world", res["body"])
        im = self.send("viewer", run=run, path="/", width=430, height=660)
        self.assertEqual(im["width"], 430)
        self.assertTrue(im["frame"].startswith("data:image/jpeg"))
        with self.assertRaises(ValueError):
            self.send("viewer", run=run, command="eval")
        self.assertIn(
            "#add",
            str(
                self.send(
                    "viewer",
                    run=run,
                    command="regions",
                    args=dict(boxes=[dict(x=0, y=0.12, w=0.1, h=0.03)]),
                )
            ),
        )
        (self.p.draft / "main.py").write_text(APP.replace("Server preview", "Server updated"))
        with self.assertRaisesRegex(ValueError, "Approve"):
            self.send("sync", run=run)
        result = self.send("sync", run=run, confirm=True)
        self.assertEqual(result["changed"], 1)
        previous = run
        run = result["replacement"]["run"]
        self.assertNotEqual(run, previous)
        self.ready(run)
        self.assertIn("Server updated", self.send("api", run=run, path="/")["body"])
        with self.assertRaisesRegex(ValueError, "Process changed"):
            self.send("api", run=previous, path="/")
        self.assertEqual((self.p.root / "main.py").read_text(), APP)
        self.assertTrue(self.send("detach", run=run)["closed"])
        self.assertFalse(self.send("stop", run=run)["running"])
        with socket.socket() as sock:
            sock.settimeout(1)
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", job["port"])), 0)

    def test_terminal(self):
        run = self.launch("terminal", "")["run"]
        self.ready(run)
        self.send("input", run=run, input="echo $((37+5))\r", rows=20, cols=100)
        for _ in range(100):
            out = self.send("status", run=run)
            if "42" in out["log"]:
                break
            time.sleep(0.1)
        self.assertIn("42", out["log"])
        self.assertFalse(self.send("stop", run=run)["running"])

    def test_offline_python_setup_and_reuse(self):
        # Exercise the real venv and pip paths without any external package or index.
        (self.p.draft / "requirements.txt").write_text("--no-index\n")
        plan = self.send("prepare", kind="pip", entry="requirements.txt")
        self.assertIn("studio_python.py", plan["command"])
        run = self.send("start", ticket=plan["ticket"], confirm=True)
        for _ in range(300):
            state = self.send("status", run=run["run"])
            if not state["running"]:
                break
            time.sleep(0.15)
        self.assertEqual(state["exit"], 0, state)
        job = self.hub.runs[self.p.meta["id"]]
        self.assertTrue((job.directory / "venv" / "pyvenv.cfg").is_file())
        for home in (self.p.root, self.p.draft):
            self.assertFalse((home / "venv").exists())
        repeat = self.send("prepare", kind="asgi", entry="main.py")
        self.assertIn(str(job.directory / "venv"), repeat["command"])
        (self.p.draft / "requirements.txt").write_text("--no-index\n# changed\n")
        renewed = self.send("prepare", kind="asgi", entry="main.py")
        self.assertNotEqual(renewed["cwd"], repeat["cwd"])

    def test_npm_script_review_and_launch(self):
        # An entirely local dependency exercises setup without contacting npm.
        lib = self.p.draft / "packages" / "fixture"
        lib.mkdir(parents=True)
        lib.joinpath("package.json").write_text(
            '{"name":"preview-fixture","version":"1.0.0","scripts":{"install":"exit 37"}}'
        )
        lib.joinpath("index.js").write_text("module.exports='Ready'")
        (self.p.draft / "package.json").write_text(
            '{"private":true,"scripts":{"dev":"node local.js"},"dependencies":{"preview-fixture":"file:packages/fixture"}}'
        )
        (self.p.draft / "local.js").write_text(
            'require("node:http").createServer((req,res)=>res.end(require("preview-fixture"))).listen(+process.env.PORT,process.env.HOST)'
        )
        setup = self.send("prepare", kind="npm", entry="package.json")
        self.assertIn("--ignore-scripts", setup["command"])
        install = self.send("start", ticket=setup["ticket"], confirm=True)
        for _ in range(120):
            result = self.send("status", run=install["run"])
            if not result["running"]:
                break
            time.sleep(0.15)
        self.assertFalse(result["running"], result)
        self.assertFalse(result.get("error"), result)
        self.assertFalse((self.p.root / "node_modules").exists())
        self.assertFalse((self.p.draft / "node_modules").exists())
        plan = self.send("prepare", kind="npm-dev", entry="package.json")
        self.assertIn("node local.js", plan["notes"])
        job = self.send("start", ticket=plan["ticket"], confirm=True)
        self.ready(job["run"])
        self.assertEqual(self.send("api", run=job["run"], path="/")["body"], "Ready")
        self.hub.forget(self.p.meta["id"])
        self.assertFalse(self.hub.runs)


if __name__ == "__main__":
    unittest.main()
