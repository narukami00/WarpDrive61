"""Regression checks for the static browser UI. Run with Playwright and Chrome."""

import json
from pathlib import Path


def main():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        page.set_default_timeout(3500)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        def mock(route):
            path = route.request.url.split("/")[-1]
            if not path:
                return route.fulfill(
                    path=Path(__file__).parent / "ui" / "index.html",
                    content_type="text/html; charset=utf-8",
                )
            if path == "health":
                return route.fulfill(
                    json={"status": "ready", "context": 32768, "last": {}}
                )
            if path == "token-count":
                data = route.request.post_data_json
                return route.fulfill(
                    json={
                        "tokens": sum(len(m["content"]) for m in data["messages"]),
                        "context": 32768,
                    }
                )
            if path == "completions":
                data = route.request.post_data_json
                if not data.get("stream"):
                    return route.fulfill(
                        json={
                            "choices": [
                                {
                                    "message": {"content": "Remember project Orbit."},
                                    "finish_reason": "stop",
                                }
                            ]
                        }
                    )
                if data.get("continue_final_message"):
                    assert data["messages"][-1]["content"] == "Ready."
                    assert not data["enable_thinking"]
                    delta = {"choices": [{"delta": {"content": " More."}}]}
                    return route.fulfill(
                        body="data: " + json.dumps(delta) + "\n\ndata: [DONE]\n\n",
                        content_type="text/event-stream",
                    )
                assert data["warp_progress"] and data["enable_thinking"]
                items = [
                    {
                        "warp_progress": {
                            "prompt": 200,
                            "cached": 0,
                            "processed": 0,
                            "budget": 158,
                            "available": 476,
                        }
                    },
                    {
                        "warp_progress": {
                            "prompt": 200,
                            "cached": 0,
                            "processed": 200,
                            "budget": 158,
                            "available": 476,
                        }
                    },
                    {"reasoning_content": "<img onerror=fail>sample text"},
                    {"content": "Ready."},
                ]
                payload = "".join(
                    "data: " + json.dumps({"choices": [{"delta": item}]}) + "\n\n"
                    for item in items
                )
                return route.fulfill(
                    body=payload
                    + 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                    + "data: [DONE]\n\n",
                    content_type="text/event-stream",
                )
            route.abort()

        page.route("**/*", mock)
        page.goto("http://127.0.0.1:8787/")
        page.click("#reason")
        page.click("#quota")
        page.fill("#max", "15000")
        assert "1,024" in page.inner_text("#budgetHint")
        page.fill("#max", "476")
        assert "158" in page.inner_text("#budgetHint")
        page.click(".primary")
        page.evaluate("""()=>{
          live={start:performance.now(),tokens:0,output:0}
          busy=true
          current.title='Test'
          current.messages=[{role:'user',content:'Design a circuit.'},{role:'assistant',content:''}]
          render();update()
          progress({prompt:756,processed:250,cached:0,budget:158,available:476})
        }""")
        assert page.inner_text("#phase") == "Reading prompt"
        page.evaluate("showThought('A sample stream')")
        assert page.is_visible("#liveThought[open] div")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.evaluate("""()=>{
          busy=false;live=null
          current.messages=[{role:'user',content:'Project Orbit. '+('x'.repeat(27000))},{role:'assistant',content:'OK'},{role:'user',content:'Something else'},{role:'assistant',content:'OK'}]
          render();update()
        }""")
        page.fill("#prompt", "Start")
        page.wait_for_function(
            "document.querySelector('#note').textContent.includes('compact older turns')"
        )
        page.click("#send")
        page.wait_for_selector("#retry")
        assert page.is_visible("#recap")
        assert page.locator(".divider").count() == 1
        assert page.locator(".thought img").count() == 0
        assert page.locator(".answer").last.inner_text() == "Ready."
        page.click(".thought summary")
        assert "sample text" in page.inner_text(".thought div")
        page.click("#continue")
        page.wait_for_selector("#retry")
        assert page.locator(".answer").last.inner_text() == "Ready. More."
        assert not page.is_visible("#continue")
        page.click("#recap")
        page.fill("#memoryText", "Project Violet.")
        page.click("#saveMemory")
        page.wait_for_function(
            "document.querySelector('#memoryStatus').textContent.startsWith('Saved')"
        )
        page.click("#restoreHistory")
        assert page.is_hidden("#recap") and page.locator(".user").count() == 3
        page.evaluate("""()=>{
         sessionStorage.warpKey='only-in-this-tab'
         current.title='Example'
         persist()
         live={}; busy=true;checkpoint()
         live=null;busy=false
        }""")
        page.reload()
        page.wait_for_selector("#history .active", state="attached")
        assert page.evaluate("current.title.startsWith('Recovered')")
        assert page.is_visible("#continue")
        page.set_viewport_size({"width": 1200, "height": 800})
        page.fill("#search", "Project Orbit")
        assert page.locator(".historyItem").count() == 2
        page.fill("#search", "")
        page.set_viewport_size({"width": 1200, "height": 800})
        page.click("#prefs")
        with page.expect_download() as saved:
            page.click("#backup")
        raw = saved.value.path().read_text(encoding="utf8")
        assert "only-in-this-tab" not in raw
        page.on("dialog", lambda d: d.accept())
        page.set_input_files(
            "#archiveFile",
            {"name": "chat.json", "mimeType": "application/json", "buffer": raw.encode()},
        )
        page.wait_for_function("document.querySelectorAll('.historyItem').length===3")
        assert page.locator(".user").count() == 3
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    main()
