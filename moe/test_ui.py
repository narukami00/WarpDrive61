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

        seen_image_urls = []

        def mock(route):
            path = route.request.url.split("/")[-1]
            if not path:
                return route.fulfill(
                    path=Path(__file__).parent / "ui" / "index.html",
                    content_type="text/html; charset=utf-8",
                )
            if path == "health":
                return route.fulfill(
                    json={"status": "ready", "context": 32768, "nativeVision": True, "last": {}}
                )
            if path == "token-count":
                data = route.request.post_data_json
                return route.fulfill(
                    json={
                        "tokens": sum(
                            len(m["content"]) if isinstance(m["content"], str) else sum(len(str(p)) for p in m["content"])
                            for m in data["messages"]
                        ),
                        "context": 32768,
                    }
                )
            if path == "completions":
                data = route.request.post_data_json
                for m in data.get("messages") or []:
                    if isinstance(m.get("content"), list):
                        for p in m["content"]:
                            if p.get("type") == "image_url":
                                seen_image_urls.append(p["image_url"]["url"])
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
        page.keyboard.press("Control+k")
        assert page.is_visible("#commandDialog")
        page.fill("#commandSearch", "display")
        page.get_by_role("button", name="Display preferences", exact=True).last.click()
        assert page.is_visible("#displayDialog")
        page.select_option("#readingFont", "serif")
        page.select_option("#codeFont", "serifmono")
        page.select_option("#density", "compact")
        page.click("#displayDone")
        page.reload()
        assert page.evaluate("document.documentElement.dataset.font") == "serif"
        assert page.evaluate("document.documentElement.dataset.codeFont") == "serifmono"
        assert page.evaluate("document.documentElement.dataset.density") == "compact"
        assert not page.is_visible("#toggle")
        assert page.is_visible("#railToggle")
        assert not page.locator("#history h3").count()
        page.focus("#sideResize")
        page.keyboard.press("ArrowRight")
        assert page.get_attribute("#sideResize","aria-valuenow")=="274"
        page.click("#railToggle")
        assert page.evaluate("document.body.classList.contains('rail')")
        page.reload()
        assert page.evaluate("document.body.classList.contains('rail')")
        assert page.get_attribute("#sideResize","aria-valuenow")=="274"
        page.click("#railToggle")
        page.click("#openPreferences")
        assert page.is_visible("#preferences")
        page.keyboard.press("Escape")
        page.click("#zenButton")
        assert page.is_visible("#zenExit")
        page.keyboard.press("Escape")
        assert not page.is_visible("#zenExit")
        assert page.get_attribute("#chatContextRing", "aria-label").startswith("Chat context:")
        page.click("#paletteButton")
        for theme in ("paper", "iris", "mint"):
            page.click(f'[data-theme-choice="{theme}"]')
            assert page.evaluate("document.documentElement.dataset.theme") == theme
            assert page.evaluate("localStorage.warpTheme") == theme
            assert page.is_visible("#paletteDialog")
        page.click('[data-theme-choice="paper"]')
        page.keyboard.press("Escape")
        assert not page.is_visible("#paletteDialog")
        page.reload()
        assert page.evaluate("document.documentElement.dataset.theme") == "paper"
        page.click("#paletteButton")
        page.click('[data-theme-choice="mint"]')
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function("matchMedia('(max-width:760px)').matches && document.body.classList.contains('hide')")
        if not page.is_visible("#paletteButton"):
            page.click("#toggle")
        page.click("#paletteButton")
        page.click('[data-theme-choice="iris"]')
        assert page.evaluate("document.documentElement.dataset.theme") == "iris"
        assert page.is_visible("#paletteDialog")
        page.keyboard.press("Escape")
        page.reload()
        assert page.evaluate("document.documentElement.dataset.theme") == "iris"
        if not page.is_visible("#paletteButton"):
            page.click("#toggle")
        page.click("#paletteButton")
        page.click('[data-theme-choice="mint"]')
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 1200, "height": 800})
        page.evaluate("""()=>{ current.title='Original'; current.messages=[{role:'user',content:'First'},{role:'assistant',content:'Answer'},{role:'user',content:'Later'},{role:'assistant',content:'Later answer'}]; current.memory={text:'Later summary',until:4}; current.used=42; persist(); render() }""")
        original_id = page.evaluate("current.id")
        page.locator('[data-branch="1"]').click()
        assert page.evaluate("current.id") != original_id
        assert page.evaluate("current.title") == "Branch · Original"
        assert page.evaluate("current.messages.length") == 2
        assert page.evaluate("current.used") == 0
        assert page.evaluate("!current.memory")
        assert page.evaluate("id=>chats.find(c=>c.id===id).messages.length", original_id) == 4
        page.click("#newChat")
        page.evaluate("chats=[]; persist()")
        assert page.evaluate("current.limit") == 15000
        for level,n in (("Low",512),("Medium",2048),("High",4096),("Max",8192),("Off",0)):
            page.click("#reason")
            page.click(f'#reasonMenu [data-level="{level}"]')
            assert page.evaluate("[current.limit,current.budget||0,current.thinking]") == [15000+n,n,n>0]
            assert page.inner_text("#reason") == level
        page.click("#reason")
        page.click('#reasonMenu [data-level="Customize"]')
        page.check("#manualThinking")
        page.click("#form .primary")
        assert page.inner_text("#reason") == "Custom"
        for width, height in ((1200, 800), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            assert not page.is_visible("#quota")
            page.click("#chatSettingsButton")
            assert all(page.is_visible("#" + name) for name in ("quota", "limit", "meter"))
            page.keyboard.press("Escape")
            assert not page.is_visible("#quota")
        page.set_viewport_size({"width": 1200, "height": 800})
        page.click("#chatSettingsButton")
        page.click("#quota")
        page.fill("#max", "15000")
        assert "1,024" in page.inner_text("#budgetHint")
        page.fill("#max", "476")
        assert "158" in page.inner_text("#budgetHint")
        page.click("#form .primary")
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
        page.locator(".historyItem .pin").first.click()
        assert page.locator("#history h3").first.inner_text() == "Pinned"
        page.locator(".historyItem .pin").first.click()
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
        # Verify user-bubble Undo prompt button sits under user bubble and rewinds cleanly
        page.locator(".userWrap .chatUndo").last.click()
        assert page.locator(".user").count() == 2
        assert page.input_value("#prompt") == "Start"
        # Verify native vision image attach, preview chip, multimodal send, bubble thumbnail, and undo restore
        import base64
        tiny_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        page.set_input_files(
            "#file",
            {"name": "sample.png", "mimeType": "image/png", "buffer": tiny_png},
        )
        page.wait_for_selector("#files button.imgChip img")
        page.fill("#prompt", "Describe this pixel")
        page.click("#send")
        page.wait_for_selector(".userImgs img")
        page.wait_for_selector(".userWrap .chatUndo")
        assert seen_image_urls and seen_image_urls[-1].startswith("data:image/png;base64,")
        page.locator(".userWrap .chatUndo").last.click()
        page.wait_for_selector("#files button.imgChip img")
        assert page.input_value("#prompt") == "Describe this pixel"
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    main()
