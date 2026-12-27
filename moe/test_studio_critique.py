"""Use the production /v1 streaming and image validation route with deterministic model replies."""

import base64
import io
import json
import threading
import unittest
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import expect

import server
from test_studio import open_view, studio, tool


def layout(root):
    (root / "index.html").write_text("""<!doctype html><style>
    body{margin:0;font:16px system-ui;color:white;background:#162837}
    main{color:#dae7ed;max-width:580px;margin:10vh auto;padding:30px}
    h1{font:italic 68px Georgia;margin-bottom:16px}
    small{letter-spacing:.3em;color:#9cd8b8}
    p{font-size:20px;color:#506271}
    button{margin-top:40px;padding:14px 28px;border:0;border-radius:26px;background:#ffcc86;font:600 16px system-ui}
    #archive{position:relative;left:-48px;background:#90e5c0}
    </style><main><small>SEASON 02 &nbsp; / &nbsp; THE ALPINE SERIES</small>
    <h1>Blue hour</h1><p id=subtitle>Notes from the other side of the ridge.</p>
    <button>Open guide</button><button id=archive>Archive</button></main>""")


class ReviewTests(unittest.TestCase):
    @patch.object(server, "MODEL", "qwen4")
    def test_real_stream_and_blocked_worker(self):
        with studio(layout) as (p, s, project):
            requests = []
            output = [
                {
                    "title": "Unbalanced grouping",
                    "detail": "Bring these actions closer to the heading.",
                    "box": [155, 205, 835, 487],
                }
            ]

            def run(body, tools, emit, tick):
                requests.append(body)
                assert tools == [] or not tools
                text = "Here is the review.\n" + json.dumps(output)
                for i in range(0, len(text), 7):
                    emit({"content": text[i : i + 7]})
                return "stop", {"completion_tokens": 66, "prompt_tokens": 123}

            s.worker.run = run
            s.worker.lock = threading.Lock()
            f = open_view(p)
            f.locator("#subtitle").wait_for()
            tool(p, "critique")
            expect(p.locator(".ws-findings")).to_contain_text("Low text contrast")
            expect(p.locator(".ws-findings")).to_contain_text("Overlapping controls")
            assert not requests
            with s.worker.lock:
                p.click("#askVision")
                expect(p.locator(".ws-critique .ws-error")).to_contain_text("busy")
            assert not requests
            s.worker.status = "generating"
            p.click("#askVision")
            expect(p.locator(".ws-critique .ws-error")).to_contain_text("busy")
            assert not requests
            s.worker.status = "ready"
            p.click("#askVision")
            expect(p.locator('[data-source="Qwen"]')).to_contain_text("Unbalanced grouping")
            assert len(requests) == 1
            msg = requests[0]["messages"]
            assert len(msg) == 2 and requests[0]["enable_thinking"] is False
            image = msg[-1]["content"][0]["image_url"]["url"]
            assert image.startswith("data:image/jpeg;base64,")
            with Image.open(io.BytesIO(base64.b64decode(image.split(",")[1]))) as im:
                assert im.width > 400 and im.getextrema()[0][1] > 200
            p.wait_for_selector("#notice", state="hidden")
            p.screenshot(path="target/studio-review.png")
            p.click("#reviewAll")
            assert p.is_disabled("#useFindings")
            p.check('[data-source="Qwen"] input')
            p.click("#useFindings")
            prompt = p.input_value("#workPrompt")
            assert "#1 Qwen" in prompt and "contrast" not in prompt and "Overlapping" not in prompt, (
                prompt
            )
            expect(p.locator("#workRefs img")).to_have_count(1)
            assert not s.calls

    def test_invalid_model_output(self):
        with patch.object(server, "MODEL", "qwen4"), studio(layout) as (p, s, project):
            s.worker.lock = threading.Lock()

            def run(body, tools, emit, tick):
                emit({"content": '[{"box":[-2,3,20,22],"title":"<b>bad</b>","detail":"test"}]'})
                return "stop", {}

            s.worker.run = run
            open_view(p).locator("#subtitle").wait_for()
            tool(p, "critique")
            p.click("#askVision")
            expect(p.locator(".ws-critique .ws-error")).to_contain_text("No valid")
            expect(p.locator(".ws-findings")).to_contain_text("Low text contrast")
            assert not p.locator(".ws-findings b").count()

    def test_text_only_audit(self):
        with studio(layout, vision=False, width=390, height=844) as (p, s, project):
            open_view(p).locator("#subtitle").wait_for()
            tool(p, "critique")
            p.wait_for_selector(".ws-finding")
            assert p.is_disabled("#askVision") and p.is_disabled("#useFindings")
            p.click(".ws-critique button[aria-label='Text only']")
            assert "Low text contrast" in p.input_value("#workPrompt")
            assert not s.calls
