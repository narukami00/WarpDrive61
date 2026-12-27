"""Opt-in native Qwen checks. Leaves existing Work sessions and projects alone.

Requires an idle Qwen4 server on 127.0.0.1:8787. Only bounded inference requests
are forwarded. This uses the GPU and may replace the model's warm prefix.
"""

import http.client
import json
import os
import re
import time
import unittest
from unittest.mock import patch

import server
from test_studio import Silent, drag, expect, open_view, studio, tool
from test_studio_critique import layout


def ready():
    with_connection = http.client.HTTPConnection("127.0.0.1", 8787, timeout=4)
    try:
        with_connection.request("GET", "/health")
        response = with_connection.getresponse()
        state = json.loads(response.read())
        if (
            response.status != 200
            or state.get("model") != "qwen4"
            or not state.get("nativeVision")
            or state.get("status") != "ready"
            or any(state.get(k) for k in ("working", "changing", "encoding", "goalActive"))
        ):
            raise RuntimeError("Use an idle Qwen4 server with native vision.")
    finally:
        with_connection.close()


class LocalModel(Silent):
    def do_POST(self):
        route = re.fullmatch(
            r"/reason/(off|auto|[0-9]{1,6})(?:/run/[0-9a-f]{32})?/v1/chat/completions", self.path
        )
        if not route and self.path != "/v1/chat/completions":
            return super().do_POST()
        try:
            ready()
        except Exception as exc:
            return self.error(409, str(exc))
        if self.server.calls >= 8:
            return self.error(409, "Live smoke test call budget reached.")
        url = "/reason/" + route[1] + "/v1/chat/completions" if route else self.path
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls += 1
        images = sum(
            1
            for msg in body["messages"]
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if part.get("type") == "image_url"
        )
        self.server.inputs.append(images)
        if route:
            body["max_tokens"] = min(1536, body.get("max_tokens", 1536))
        req = http.client.HTTPConnection("127.0.0.1", 8787, timeout=240)
        start = time.monotonic()
        try:
            req.request(
                "POST",
                url,
                json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "X-Warp-Preview": "vision-review"},
            )
            res = req.getresponse()
            self.send_response(res.status)
            self.send_header("Content-Type", res.getheader("Content-Type", "application/json"))
            self.end_headers()
            while line := res.readline():
                self.wfile.write(line)
                if line.startswith(b"data: [DONE]"):
                    break
        finally:
            req.close()
            print(
                "Live",
                self.server.calls,
                "images",
                images,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )


@unittest.skipUnless(os.environ.get("WARP_STUDIO_LIVE") == "1", "Explicitly opt in to live GPU testing")
@patch.object(server, "MODEL", "qwen4")
class NativeVision(unittest.TestCase):
    def test_review_repair(self):
        ready()
        with studio(layout, handler=LocalModel) as (p, s, project):
            original = (project.root / "index.html").read_bytes()
            p.select_option("#workKind", "build")
            p.click("#taskSettings")
            p.select_option("#piGuided", "off")
            p.select_option("#piBudget", "256")
            p.fill("#piTokens", "1536")
            p.fill("#piSteps", "6")
            p.fill("#piAllowed", "index.html")
            for feature in ("piCommands", "piWebSearch", "piDynamic", "piVision", "piProjectRules"):
                p.uncheck("#" + feature)
            p.click("#piForm .primary")
            p.fill(
                "#workPrompt",
                "Fix the selected issues. Keep the wording and use CSS only. Finish after editing.",
            )
            open_view(p).locator("#subtitle").wait_for()
            tool(p, "critique")
            p.click("#askVision")
            p.wait_for_function(
                """()=>document.querySelector('.ws-critique .ws-error:not([hidden])')||
              document.querySelector('#askVision span')?.textContent==='Review again'""",
                timeout=200000,
            )
            assert s.inputs == [1] and p.locator(".ws-finding[data-source=Qwen]").count() > 0
            p.screenshot(path="target/studio-live-issues.png")
            p.click("#useFindings")
            print("Asked", p.input_value("#workPrompt")[:1200], flush=True)
            p.click("#closeStudio")
            p.click("#workSend")
            p.wait_for_selector(".refNames", timeout=15000)
            p.wait_for_selector("#workTurns .live", state="detached", timeout=480000)
            assert original == (project.root / "index.html").read_bytes()
            assert s.inputs[1] == 1
            f = open_view(p)
            expect(f.locator("#archive")).to_have_text("Archive")
            p.screenshot(path="target/studio-live-repair.png")
            issues = p.evaluate("async()=> (await warpStudio.send('audit')).issues")
            print("After repair", issues, flush=True)
            assert not [
                i for i in issues if i["title"] in ("Overlapping controls", "Low text contrast")
            ]

    def test_review(self):
        ready()
        with studio(layout, handler=LocalModel) as (p, s, project):
            open_view(p).locator("#subtitle").wait_for()
            tool(p, "critique")
            expect(p.locator(".ws-findings")).to_contain_text("Overlapping controls")
            p.click("#askVision")
            p.wait_for_function(
                """()=>document.querySelector('.ws-critique .ws-error:not([hidden])')||
              document.querySelector('#askVision span')?.textContent==='Review again'""",
                timeout=200000,
            )
            p.screenshot(path="target/studio-live-review.png")
            findings = p.locator(".ws-finding[data-source=Qwen]").all_inner_texts()
            print("Native review", json.dumps(findings, ensure_ascii=True), flush=True)
            assert not p.is_visible(".ws-critique .ws-error"), p.inner_text(".ws-critique .ws-error")
            assert s.calls == 1 and s.inputs == [1]
            assert findings, "The model returned no findings."
            p.click("#useFindings")
            expect(p.locator("#workRefs img")).to_have_count(1)
            assert "Qwen" in p.input_value("#workPrompt")

    def test_pi_build(self):
        ready()
        with studio(handler=LocalModel) as (p, s, project):
            original = (project.root / "index.html").read_bytes()
            p.select_option("#workKind", "build")
            p.click("#taskSettings")
            p.select_option("#piGuided", "off")
            p.select_option("#piBudget", "256")
            p.fill("#piTokens", "1536")
            p.fill("#piSteps", "6")
            p.fill("#piAllowed", "index.html")
            for feature in ("piCommands", "piWebSearch", "piDynamic", "piVision", "piProjectRules"):
                p.uncheck("#" + feature)
            p.click("#piForm .primary")
            f = open_view(p)
            f.locator("body[data-loaded]").wait_for()
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.34, 0.714), (0.66, 0.827))
            p.fill(
                "#markNote",
                "Change only the button label here to See the route. Preserve the arrow. Use read and edit only. Finish after the edit.",
            )
            p.click("#addMarkup")
            expect(p.locator("#workRefs img")).to_have_count(2)
            p.click("#closeStudio")
            p.click("#workSend")
            p.wait_for_selector(".refNames", timeout=15000)
            p.wait_for_selector("#workTurns .live", state="detached", timeout=480000)
            p.screenshot(path="target/studio-live-build.png")
            assert s.inputs[0] == 2, s.inputs
            assert original == (project.root / "index.html").read_bytes()
            raw = (project.draft / "index.html").read_bytes()
            edited = raw.decode("utf8")
            print("Result", edited[edited.find("<button") : edited.find("</button>") + 9], flush=True)
            expected = original.replace(b"Explore trails", b"See the route")
            print(
                "Byte-exact change",
                raw == expected,
                "CRLFs",
                original.count(b"\r\n"),
                raw.count(b"\r\n"),
                flush=True,
            )
            assert raw == expected, (edited, expected.decode("utf8"))
            f = open_view(p)
            expect(f.locator("#explore")).to_contain_text("See the route")
            p.screenshot(path="target/studio-live-edit.png")
