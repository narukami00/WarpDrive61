"""Optional framework smoke tests. No package installation is triggered here.

Run with WARP_FRAMEWORK_TESTS=1 in an environment containing the Python demo
packages. Set WARP_NODE_FIXTURES to a directory with an existing node_modules.
"""

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from studio_browser import Viewer
from studio_process import Managed, catalog
from workbench import Workbench

VITE = '<div id="app"></div><script type="module" src="/main.js"></script>'
EXAMPLES = {
    "flask": (
        "flask",
        "app.py",
        {
            "app.py": """from flask import Flask
app=Flask(__name__)
@app.route("/")
def index():
    return "Winter sky"
"""
        },
    ),
    "streamlit": ("streamlit", "app.py", {"app.py": "import streamlit as st\nst.title('Winter sky')"}),
    "gradio": (
        "gradio",
        "app.py",
        {
            "app.py": """import gradio as gr
with gr.Blocks() as demo:
    gr.Markdown("# Winter sky")
demo.launch()
"""
        },
    ),
    "node": (
        "node",
        "server.js",
        {
            "server.js": """require('node:http').createServer((req,res)=>res.end('Winter sky')).listen(+process.env.PORT,process.env.HOST)"""
        },
    ),
    "react": (
        "vite",
        "package.json",
        {
            "index.html": VITE,
            "package.json": '{"type":"module","dependencies":{"react":"*","react-dom":"*","vite":"*"}}',
            "main.js": """import React from "react";import {createRoot} from "react-dom/client";
createRoot(document.getElementById("app")).render(React.createElement("h2",{},"Winter sky"))""",
        },
    ),
    "vue": (
        "vite",
        "package.json",
        {
            "index.html": VITE,
            "package.json": '{"type":"module","dependencies":{"vue":"*","vite":"*"}}',
            "main.js": """import {createApp,h} from "vue"; createApp({render:()=>h('h1','Winter sky')}).mount('#app')""",
        },
    ),
    "svelte": (
        "vite",
        "package.json",
        {
            "index.html": VITE,
            "package.json": '{"type":"module","dependencies":{"svelte":"*","vite":"*"}}',
            "vite.config.js": """import {svelte} from '@sveltejs/vite-plugin-svelte';export default {plugins:[svelte()]}""",
            "main.js": """import {mount} from 'svelte';import View from './App.svelte';mount(View,{target:document.getElementById('app')})""",
            "App.svelte": "<h2>Winter sky</h2>",
        },
    ),
    "next": (
        "next",
        "package.json",
        {
            "package.json": '{"dependencies":{"react":"*","react-dom":"*","next":"*"}}',
            "pages/index.js": """export default function Page(){return <h1>Winter sky</h1>}""",
        },
    ),
}


@unittest.skipUnless(os.environ.get("WARP_FRAMEWORK_TESTS") == "1", "Optional installed frameworks")
class Frameworks(unittest.TestCase):
    def demo(self, name):
        kind, entry, source = EXAMPLES[name]
        node = kind in ("vite", "next")
        deps = Path(os.environ.get("WARP_NODE_FIXTURES", "target/framework-deps")).resolve()
        with tempfile.TemporaryDirectory(dir=deps if node else None, ignore_cleanup_errors=True) as tmp:
            root = Path(tmp).resolve() / "test"
            root.mkdir()
            for key, text in source.items():
                (root / key).parent.mkdir(exist_ok=True, parents=True)
                (root / key).write_text(text)
            project = Workbench(SimpleNamespace(), root.parent / "work").add(root)
            self.assertIn((kind, entry), [(r["kind"], r["entry"]) for r in catalog(project)])
            run = Managed(project, kind, entry, {key: text.encode() for key, text in source.items()})
            if node:
                # Share the test dependencies without copying them into the user's draft.
                run.argv[1] = str(deps / Path(run.argv[1]).relative_to(run.cwd))
            try:
                run.start()
                for _ in range(350):
                    if run.ready or not run.alive():
                        break
                    time.sleep(0.2)
                self.assertTrue(run.ready, run.failure + run.log[-1300:])
                run.browser = Viewer(run.port)
                snap = run.browser.call({"path": "/", "width": 900, "height": 600})
                self.assertTrue(snap["frame"].startswith("data:image/jpeg"))
                report = {}
                for _ in range(100):
                    report = run.browser.call({"command": "report"})["value"]
                    if "Winter sky" in report["text"]:
                        break
                    time.sleep(0.18)
                self.assertIn(
                    "Winter sky", report["text"], (run.log[-1200:], run.browser.diagnostics, report)
                )
                if name == "vue":
                    edited = {
                        **run.files,
                        "main.js": source["main.js"].replace("Winter sky", "Summer sky").encode(),
                    }
                    run.sync(project, edited)
                    for _ in range(50):
                        time.sleep(0.2)
                        try:
                            report = run.browser.call({"command": "report"})["value"]
                        except ValueError:
                            continue
                        if "Summer sky" in report["text"]:
                            break
                    self.assertIn("Summer sky", report["text"])
            finally:
                run.stop()


for name in EXAMPLES:
    setattr(Frameworks, "test_" + name, lambda self, n=name: self.demo(n))

if __name__ == "__main__":
    unittest.main(verbosity=2)
