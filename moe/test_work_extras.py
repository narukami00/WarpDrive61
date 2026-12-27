"""Unit and UI tests for Work Mode Extras (work_extras.py, work_queue_snaps.js/css)."""

import base64
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import projects
import work_extras

HERE = Path(__file__).resolve().parent
JS_PATH = HERE / "ui" / "work_queue_snaps.js"
CSS_PATH = HERE / "ui" / "work_queue_snaps.css"

# Valid 1x1 transparent PNG bytes
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def _make_temp_project(tmp_root: Path):
    repo = tmp_root / "repo"
    repo.mkdir()
    (repo / "index.html").write_text("<h1>v1</h1>", encoding="utf8")
    (repo / "app.js").write_text("console.log('v1');\n", encoding="utf8")
    home = tmp_root / "session_abcd"
    proj = projects.Project.create(home, repo)
    proj.shots.mkdir(parents=True, exist_ok=True)
    return proj


class TestGoldenSnapshots(unittest.TestCase):
    def test_save_list_restore_delete_lifecycle(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _make_temp_project(Path(td).resolve())
            orig_shot = "shot-1700000001-abcdef.png"
            (proj.shots / orig_shot).write_bytes(TINY_PNG)
            proj.meta["turns"] = [
                {
                    "id": "t1",
                    "state": "done",
                    "shots": [{"url": f"/preview/{proj.meta['id']}/.shot/{orig_shot}", "label": "Home"}],
                }
            ]
            proj.save()

            snap = work_extras.save_snapshot(proj, "Clean v1", "Initial working state")
            self.assertEqual(snap["name"], "Clean v1")
            self.assertEqual(snap["note"], "Initial working state")
            self.assertEqual(snap["fileCount"], 2)
            self.assertEqual(snap["turnCount"], 1)
            self.assertRegex(snap["shotFile"], r"^shot-[0-9]+-[a-f0-9]{6}\.png$")
            self.assertNotEqual(snap["shotFile"], orig_shot)
            self.assertTrue((proj.shots / snap["shotFile"]).is_file())
            self.assertTrue(snap["shotUrl"].endswith("/.shot/" + snap["shotFile"]))

            listed = work_extras.list_snapshots(proj)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["id"], snap["id"])

            # Modify draft file and add a new file + nested dir
            (proj.draft / "index.html").write_text("<h1>v2 broken</h1>", encoding="utf8")
            (proj.draft / "sub").mkdir()
            (proj.draft / "sub" / "extra.js").write_text("const x = 1;\n", encoding="utf8")
            proj.inspect()

            # Restore snapshot: modified file reverted, added file & empty dir removed
            res = work_extras.restore_snapshot(proj, snap["id"])
            self.assertEqual(res["restored"]["id"], snap["id"])
            self.assertEqual((proj.draft / "index.html").read_text(encoding="utf8"), "<h1>v1</h1>")
            self.assertFalse((proj.draft / "sub" / "extra.js").exists())
            self.assertFalse((proj.draft / "sub").exists())

            # Delete snapshot
            del_res = work_extras.delete_snapshot(proj, snap["id"])
            self.assertEqual(del_res["deleted"], snap["id"])
            self.assertEqual(del_res["snapshots"], [])
            self.assertFalse((proj.home / "golden" / snap["id"]).exists())
            self.assertFalse((proj.shots / snap["shotFile"]).exists())

    def test_validation_and_cap(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _make_temp_project(Path(td).resolve())
            with self.assertRaises(ValueError):
                work_extras.save_snapshot(proj, "   ")
            with self.assertRaises(ValueError):
                work_extras.save_snapshot(proj, "x" * 81)
            with self.assertRaises(ValueError):
                work_extras.restore_snapshot(proj, "missing-snap")
            with self.assertRaises(ValueError):
                work_extras.delete_snapshot(proj, "../escape")

            # Enforce max 20 snapshots
            ids = []
            for i in range(22):
                s = work_extras.save_snapshot(proj, f"Snap {i}")
                ids.append(s["id"])
                time.sleep(0.002)
            listed = work_extras.list_snapshots(proj)
            self.assertEqual(len(listed), 20)
            self.assertEqual(listed[0]["name"], "Snap 21")
            self.assertNotIn(ids[0], [x["id"] for x in listed])


class TestSteerImageSaver(unittest.TestCase):
    def test_valid_png_and_data_url(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _make_temp_project(Path(td).resolve())
            b64 = base64.b64encode(TINY_PNG).decode("ascii")
            saved = work_extras.save_steer_images(
                proj,
                [
                    {"name": "ui shot (1).png", "base64": b64},
                    {"name": "second.png", "base64": f"data:image/png;base64,{b64}"},
                ],
            )
            self.assertEqual(len(saved), 2)
            for item in saved:
                self.assertRegex(item["file"], r"^shot-[0-9]+-[a-f0-9]{6}\.png$")
                self.assertEqual(item["mimeType"], "image/png")
                self.assertTrue((proj.shots / item["file"]).is_file())
            self.assertNotEqual(saved[0]["file"], saved[1]["file"])

    def test_rejections(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _make_temp_project(Path(td).resolve())
            b64 = base64.b64encode(TINY_PNG).decode("ascii")
            # > 2 images
            with self.assertRaises(ValueError):
                work_extras.save_steer_images(proj, [{"base64": b64}] * 3)
            # Invalid magic bytes
            with self.assertRaises(ValueError):
                work_extras.save_steer_images(
                    proj, [{"base64": base64.b64encode(b"not an image").decode("ascii")}]
                )
            # Oversized (> 1.5 MiB)
            big = TINY_PNG + b"\x00" * (work_extras.MAX_STEER_BYTES + 10)
            with self.assertRaises(ValueError):
                work_extras.save_steer_images(
                    proj, [{"base64": base64.b64encode(big).decode("ascii")}]
                )
            # Invalid base64
            with self.assertRaises(ValueError):
                work_extras.save_steer_images(proj, [{"base64": "!!!bad-base64!!!"}])


class TestChatResearch(unittest.TestCase):
    def test_enriches_top_urls_and_survives_partial_fetch_error(self):
        fake_search = {
            "provider": "arxiv+web",
            "results": [
                {"title": "A", "url": "https://example.com/a", "snippet": "snA", "source": "web"},
                {"title": "B", "url": "https://example.com/b", "snippet": "snB", "source": "web"},
                {"title": "A dup", "url": "https://example.com/a", "snippet": "dup", "source": "web"},
                {"title": "C", "url": "https://example.com/c", "snippet": "snC", "source": "arxiv"},
            ],
            "errors": [],
        }

        def fake_fetch(url, max_chars=2800):
            if url.endswith("/a"):
                return {"content": "Readable content from A"}
            raise TimeoutError("timed out")

        with mock.patch("research_tools.research_search", return_value=fake_search), mock.patch(
            "websearch.fetch_page", side_effect=fake_fetch
        ):
            res = work_extras.chat_research("quantum widgets", max_results=5, fetch_top=2)

        self.assertTrue(res["ok"])
        self.assertEqual(res["provider"], "arxiv+web")
        self.assertEqual(len(res["results"]), 3)
        self.assertEqual(res["results"][0]["excerpt"], "Readable content from A")
        self.assertNotIn("excerpt", res["results"][1])
        self.assertNotIn("excerpt", res["results"][2])
        self.assertTrue(any("timed out" in e for e in res["errors"]))

    def test_fallback_to_websearch_when_research_search_fails(self):
        ws_res = {
            "provider": "mdn",
            "results": [
                {"title": "MDN Doc", "url": "https://developer.mozilla.org/en-US/docs/Web", "snippet": "Web docs"}
            ],
        }
        with mock.patch("research_tools.research_search", side_effect=RuntimeError("boom")), mock.patch(
            "websearch.search", return_value=ws_res
        ), mock.patch("websearch.fetch_page", return_value="MDN excerpt text"):
            res = work_extras.chat_research("css grid", max_results=3, fetch_top=1)

        self.assertTrue(res["ok"])
        self.assertEqual(res["provider"], "mdn")
        self.assertEqual(res["results"][0]["excerpt"], "MDN excerpt text")
        self.assertTrue(any("boom" in e for e in res["errors"]))


class TestWorkExtrasUI(unittest.TestCase):
    def test_queue_and_golden_modal_playwright(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright not installed")

        js_src = JS_PATH.read_text(encoding="utf8")
        css_src = CSS_PATH.read_text(encoding="utf8")
        png_url = "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")

        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>{css_src}</style></head>
<body>
  <div id="workDock">
    <div id="workComposer">
      <textarea id="workPrompt"></textarea>
      <div class="workTools">
        <select id="workKind"><option value="build">Build</option><option value="plan">Plan</option></select>
        <button id="workSteer" type="button" hidden>Steer</button>
        <button id="workSend" type="button">Send</button>
      </div>
    </div>
    <div id="workHint"></div>
  </div>
  <dialog id="sessionActions"><footer><button>Close</button></footer></dialog>
  <dialog id="shotDialog">
    <h2 id="shotTitle"></h2><p id="shotMeta"></p>
    <nav id="captureStrip"></nav>
    <div class="shotChoices"><select id="shotBefore"></select><select id="shotAfter"></select></div>
    <div id="shotFrame"><div id="shotCompare"><img id="shotImg"><div id="shotOverlay"><img id="shotAfterImg"></div></div></div>
    <label class="shotSlider"><input id="shotSplit" type="range" min="0" max="100" value="50"></label>
  </dialog>
  <script>{js_src}</script>
</body></html>"""

        with sync_playwright() as p:
            browser = None
            last_err = None
            for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
                try:
                    browser = p.chromium.launch(**kw)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if browser is None:
                self.skipTest(f"No Chromium browser available for Playwright: {last_err}")
            page = browser.new_page()
            page.set_content(html)

            # Configure mock backend and running state
            page.evaluate(
                """(pngUrl) => {
                  window.__dispatched = [];
                  window.__snaps = [{
                    id: 'snap-1',
                    name: 'Pinned Hero',
                    note: 'Clean header',
                    createdAt: 1700000100,
                    turnCount: 1,
                    fileCount: 3,
                    shotFile: 'shot-1700000100-abcdef.png',
                    shotUrl: pngUrl
                  }];
                  const proj = {
                    id: 'proj1',
                    name: 'Demo',
                    turns: [
                      { state: 'done', shots: [{ url: pngUrl + '#t1', label: 'Turn 1 Home' }] },
                      { state: 'done', shots: [{ url: pngUrl + '#t2', label: 'Turn 2 Home' }] },
                    ]
                  };
                  window.warpWorkExtras.configure({
                    ask: async (action, body) => {
                      if (action === 'snapshots_list') return { snapshots: window.__snaps };
                      if (action === 'snapshot_save') {
                        const s = { id: 'snap-2', name: body.name, note: body.note, createdAt: 1700000200, turnCount: 2, fileCount: 4, shotFile: '', shotUrl: '' };
                        window.__snaps.unshift(s);
                        return { snapshot: s, snapshots: window.__snaps };
                      }
                      if (action === 'snapshot_delete') {
                        window.__snaps = window.__snaps.filter(x => x.id !== body.snapId);
                        return { snapshots: window.__snaps };
                      }
                      return { ok: true };
                    },
                    getProject: () => proj,
                    getActive: () => window.__active,
                    dispatch: (item) => window.__dispatched.push(item),
                  });
                  window.__active = 'proj1';
                  window.warpWorkExtras.setProject(proj, 'proj1');
                }""",
                png_url,
            )

            # Queue button visible while running
            self.assertTrue(page.locator("#workQueueBtn").is_visible())

            # Enqueue via button and Ctrl+Enter
            page.fill("#workPrompt", "First queued task")
            page.click("#workQueueBtn")
            page.fill("#workPrompt", "Second queued task")
            page.press("#workPrompt", "Control+Enter")

            self.assertTrue(page.locator("#workQueueBar").is_visible())
            self.assertEqual(page.locator(".wqChip").count(), 2)

            # Transition to idle with 'done' -> auto-dispatch first item
            page.evaluate(
                """() => {
                  window.__active = null;
                  window.warpWorkExtras.setProject({ id: 'proj1', turns: [] }, null);
                  window.warpWorkExtras.onIdle('proj1', 'done', (item) => window.__dispatched.push(item));
                }"""
            )
            dispatched = page.evaluate("() => window.__dispatched")
            self.assertEqual(len(dispatched), 1)
            self.assertEqual(dispatched[0]["prompt"], "First queued task")
            self.assertEqual(page.locator(".wqChip").count(), 1)

            # Transition to idle with 'error' -> pause queue & show Run queued (1)
            page.evaluate("() => window.warpWorkExtras.onIdle('proj1', 'error', (item) => window.__dispatched.push(item))")
            self.assertEqual(len(page.evaluate("() => window.__dispatched")), 1)
            self.assertIn("Run queued (1)", page.locator(".wqResumeBtn").text_content())

            # Open Golden Snapshots modal and save a new snapshot
            page.evaluate(
                """() => {
                  window.warpWorkExtras.setProject({
                    id: 'proj1',
                    turns: [
                      { state: 'done', shots: [{ url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=#t1', label: 'Turn 1' }] },
                      { state: 'done', shots: [{ url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=#t2', label: 'Turn 2' }] },
                    ]
                  }, null);
                  window.warpWorkExtras.openGoldenDialog();
                }"""
            )
            page.locator("#goldenDialog").wait_for(state="visible")
            page.fill("#goldenNameInput", "Milestone B")
            page.click("#goldenSaveBtn")
            page.wait_for_function("() => document.querySelectorAll('.goldenCard').length === 2")

            # Click Compare on Pinned Hero -> opens #shotDialog with all turns + snapshot
            page.locator(".goldenCard").nth(1).get_by_text("Compare").click()
            page.locator("#shotDialog").wait_for(state="visible")
            option_count = page.locator("#shotAfter option").count()
            self.assertGreaterEqual(option_count, 3)

            browser.close()


if __name__ == "__main__":
    unittest.main()
