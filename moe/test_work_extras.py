"""Unit and UI tests for Work Mode Extras (work_extras.py, work_queue_snaps.js/css)."""

import base64
import io
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import projects
import visual_review
import work_extras
import workbench

HERE = Path(__file__).resolve().parent
JS_PATH = HERE / "ui" / "work_queue_snaps.js"
CSS_PATH = HERE / "ui" / "work_queue_snaps.css"
SI_JS_PATH = HERE / "ui" / "shot_inspector.js"
SI_CSS_PATH = HERE / "ui" / "shot_inspector.css"


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (width, height), rgb)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _make_detailed_png(width: int, height: int) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (36, 48, 64))
    draw = ImageDraw.Draw(img)
    step = max(8, width // 16)
    for y in range(0, height, step):
        for x in range(0, width, step):
            color = (225, 196, 120) if ((x // step + y // step) % 2 == 0) else (62, 148, 172)
            draw.rectangle([x + 1, y + 1, x + step - 2, y + step - 2], fill=color, outline=(250, 250, 255))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()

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
            self.assertIn("quality", snap)
            self.assertIn("flatTiles", snap["quality"])
            self.assertIn("meanLuma", snap["quality"])
            self.assertIn("edgePct", snap["quality"])

            listed = work_extras.list_snapshots(proj)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["id"], snap["id"])
            self.assertEqual(listed[0]["quality"], snap["quality"])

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
            # No turn shot exists -> quality metadata gracefully omitted
            self.assertNotIn("quality", listed[0])


class TestDiffMetricsAndShotDiff(unittest.TestCase):
    def test_diff_metrics_identical_changed_and_flat_warning(self):
        flat_dark = _make_solid_png(160, 160, (24, 24, 28))
        rich = _make_detailed_png(160, 160)

        same = visual_review.diff_metrics(rich, rich)
        self.assertEqual(same["changedPct"], 0.0)
        self.assertEqual(same["meanDelta"], 0.0)
        self.assertEqual(same["lumaDelta"], 0.0)
        self.assertEqual(same["detailDelta"], 0.0)
        self.assertIn("Nearly identical", same["verdict"])

        improved = visual_review.diff_metrics(flat_dark, rich)
        self.assertGreater(improved["changedPct"], 20.0)
        self.assertGreater(improved["detailDelta"], 0.0)
        self.assertGreater(improved["lumaDelta"], 0.0)
        self.assertEqual(improved["flatTilesBefore"], 16)
        self.assertEqual(improved["flatTilesAfter"], 0)
        self.assertIn("Detail +", improved["verdict"])
        self.assertIn("0 flat tiles", improved["verdict"])

        regressed = visual_review.diff_metrics(rich, flat_dark)
        self.assertGreaterEqual(regressed["flatTilesAfter"], 12)
        self.assertIn("Warning:", regressed["verdict"])
        self.assertIn("flat tiles", regressed["verdict"])

        # Different resolutions resize cleanly without throwing
        wide_rich = _make_detailed_png(320, 180)
        resized = visual_review.diff_metrics(flat_dark, wide_rich)
        self.assertGreater(resized["changedPct"], 20.0)

    def test_workbench_shot_diff_and_path_safety(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            server = SimpleNamespace(worker=SimpleNamespace(native_vision=False))
            wb = workbench.Workbench(server, home=root / "home")
            repo_a = root / "repo_a"
            repo_b = root / "repo_b"
            repo_a.mkdir()
            repo_b.mkdir()
            (repo_a / "index.html").write_text("<h1>a</h1>", encoding="utf8")
            (repo_b / "index.html").write_text("<h1>b</h1>", encoding="utf8")
            proj_a = wb.add(repo_a)
            proj_b = wb.add(repo_b)
            proj_a.shots.mkdir(parents=True, exist_ok=True)
            proj_b.shots.mkdir(parents=True, exist_ok=True)
            snap_dir = proj_a.home / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)

            before_name = "shot-1700000001-aaaaaa.png"
            after_name = "shot-1700000002-bbbbbb.png"
            snap_name = "snap-v1.png"
            (proj_a.shots / before_name).write_bytes(_make_solid_png(128, 128, (20, 20, 25)))
            (proj_a.shots / after_name).write_bytes(_make_detailed_png(128, 128))
            (snap_dir / snap_name).write_bytes(_make_detailed_png(128, 128))
            (proj_b.shots / before_name).write_bytes(_make_solid_png(128, 128, (20, 20, 25)))

            pid_a = proj_a.meta["id"]
            pid_b = proj_b.meta["id"]

            # Valid .shot comparison works even while a run is active
            wb.active = pid_a
            res = wb.request(
                "shot_diff",
                {
                    "id": pid_a,
                    "beforeUrl": f"/preview/{pid_a}/.shot/{before_name}",
                    "afterUrl": f"/preview/{pid_a}/.shot/{after_name}",
                },
            )
            self.assertGreater(res["changedPct"], 20.0)
            self.assertGreater(res["detailDelta"], 0.0)

            # Valid .snapshots comparison also works
            res_snap = wb.request(
                "shot_diff",
                {
                    "id": pid_a,
                    "beforeUrl": f"/preview/{pid_a}/.shot/{before_name}",
                    "afterUrl": f"/preview/{pid_a}/.snapshots/{snap_name}",
                },
            )
            self.assertGreater(res_snap["changedPct"], 20.0)

            # Reject path traversal, backslashes, cross-project URLs, and arbitrary paths
            bad_urls = [
                f"/preview/{pid_a}/.shot/../state.json",
                f"/preview/{pid_a}/.shot/%2e%2e/state.json",
                f"/preview/{pid_a}/.shot/..%5csecret.png",
                f"/preview/{pid_b}/.shot/{before_name}",
                f"/preview/{pid_a}/index.html",
                "/control/state",
                "",
            ]
            for bad in bad_urls:
                with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                    wb.request(
                        "shot_diff",
                        {
                            "id": pid_a,
                            "beforeUrl": bad,
                            "afterUrl": f"/preview/{pid_a}/.shot/{after_name}",
                        },
                    )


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
            console_errors = []
            page_errors = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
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

            # Click Compare on Pinned Hero -> opens #shotDialog with Before = ★ Golden, After = Latest at 50%
            page.locator(".goldenCard").nth(1).get_by_text("Compare").click()
            page.locator("#shotDialog").wait_for(state="visible")
            option_count = page.locator("#shotAfter option").count()
            self.assertGreaterEqual(option_count, 3)
            before_label = page.evaluate("() => document.getElementById('shotBefore').selectedOptions[0].textContent")
            after_label = page.evaluate("() => document.getElementById('shotAfter').selectedOptions[0].textContent")
            self.assertIn("★ Pinned Hero", before_label)
            self.assertIn("T2 · Turn 2", after_label)
            self.assertEqual(page.locator("#shotSplit").input_value(), "50")

            # #shotPinGoldenBtn renders inside #shotDialog and quick-pins cleanly
            self.assertTrue(page.locator("#shotPinGoldenBtn").is_visible())
            page.click("#shotPinGoldenBtn")
            page.locator("#shotPinPopover").wait_for(state="visible")
            page.fill("#shotPinNameInput", "Quick Pinned Shot")
            page.click("#shotPinSaveBtn")
            page.wait_for_function("() => document.getElementById('shotPinPopover').hidden === true")
            snaps_after_pin = page.evaluate("() => window.__snaps.length")
            self.assertEqual(snaps_after_pin, 3)
            self.assertEqual(page.evaluate("() => window.__snaps[0].name"), "Quick Pinned Shot")

            self.assertEqual(console_errors, [])
            self.assertEqual(page_errors, [])
            browser.close()

    def test_shot_inspector_diff_metrics_and_themes_playwright(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright not installed")

        js_src = JS_PATH.read_text(encoding="utf8")
        css_src = CSS_PATH.read_text(encoding="utf8")
        si_js = SI_JS_PATH.read_text(encoding="utf8")
        si_css = SI_CSS_PATH.read_text(encoding="utf8")
        png_url = "data:image/png;base64," + base64.b64encode(_make_detailed_png(120, 80)).decode("ascii")

        html = f"""<!doctype html>
<html lang="en" data-theme="mint"><head><meta charset="utf-8"><style>
  [data-theme="mint"]{{--base:#101318;--rail:#0c0e12;--panel:#151a22;--raised:#1d242e;--hover:#27303c;--line:#2d3745;--ink:#eef3f8;--muted:#95a3b4;--accent:#78f5d0;--link:#a29bff;--selected:#18322c;--onAccent:#0c221d;--warning:#ffd58c;--warningSoft:#3c301c;--danger:#ffacac;--dangerSoft:#3b2024;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  [data-theme="iris"]{{--base:#171527;--rail:#100f1e;--panel:#211e34;--raised:#29253f;--hover:#373150;--line:#433e5c;--ink:#f6f2ff;--muted:#b6aecf;--accent:#c3a4ff;--link:#85ccff;--selected:#2d2549;--onAccent:#171321;--warning:#ffd58c;--warningSoft:#3c301c;--danger:#ffacac;--dangerSoft:#3b2024;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  [data-theme="ember"]{{--base:#211919;--rail:#181313;--panel:#2d2221;--raised:#362926;--hover:#48352f;--line:#54403b;--ink:#fff2e5;--muted:#d0b6a8;--accent:#ffae76;--link:#ffda84;--selected:#402b22;--onAccent:#1f130f;--warning:#ffd58c;--warningSoft:#443222;--danger:#ffacac;--dangerSoft:#442323;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  [data-theme="paper"]{{color-scheme:light;--base:#f5f7fb;--rail:#e9eef6;--panel:#fff;--raised:#fff;--hover:#e4ebf5;--line:#c9d4e3;--ink:#19293d;--muted:#50647a;--accent:#245ec5;--link:#6944bc;--selected:#e7effc;--onAccent:#fff;--warning:#875000;--warningSoft:#fff3d6;--danger:#ae263c;--dangerSoft:#fdecef;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  [data-theme="sage"]{{color-scheme:light;--base:#f2f6ed;--rail:#e4ecdf;--panel:#fcfff9;--raised:#fff;--hover:#deead9;--line:#c4d3c1;--ink:#1d342b;--muted:#496456;--accent:#146849;--link:#22668b;--selected:#e2efe8;--onAccent:#fff;--warning:#875000;--warningSoft:#fff3d6;--danger:#ae263c;--dangerSoft:#fdecef;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  [data-theme="clay"]{{color-scheme:light;--base:#fcf4ea;--rail:#f4e6d8;--panel:#fffaf4;--raised:#fffdf9;--hover:#f2e1d0;--line:#deccbc;--ink:#38281f;--muted:#735847;--accent:#a53f26;--link:#834576;--selected:#f6e6df;--onAccent:#fff;--warning:#875000;--warningSoft:#fff3d6;--danger:#ae263c;--dangerSoft:#fdecef;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}}
  {si_css}
  {css_src}
</style></head>
<body>
  <dialog id="sessionActions"><footer><button>Close</button></footer></dialog>
  <dialog id="shotDialog">
    <div class="engineTitle"><h2 id="shotTitle">Browser capture</h2><button type="button" data-dismiss aria-label="Close screenshot">✕</button></div>
    <p id="shotMeta" class="small"></p>
    <nav id="captureStrip"></nav>
    <div class="shotChoices"><label>Before <select id="shotBefore"></select></label><label>After <select id="shotAfter"></select></label></div>
    <div id="shotFrame"><div id="shotCompare"><img id="shotImg"><div id="shotOverlay"><img id="shotAfterImg"></div></div></div>
    <label class="shotSlider">Compare <input id="shotSplit" type="range" min="0" max="100" value="50"></label>
    <footer><button type="button" data-dismiss class="primary">Close</button></footer>
  </dialog>
  <script>{si_js}</script>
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

            page = browser.new_page(viewport={"width": 1280, "height": 800})
            console_errors = []
            page_errors = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # Serve synthetic PNGs for /preview/proj1/.shot/... URLs without needing a live server
            png_bytes = _make_detailed_png(120, 80)
            page.route(
                "**/preview/proj1/.shot/**",
                lambda route: route.fulfill(status=200, content_type="image/png", body=png_bytes),
            )
            page.set_content(html)

            page.evaluate(
                """(pngUrl) => {
                  window.__diffCalls = 0;
                  window.__diffMode = 'normal';
                  window.__snaps = [{
                    id: 'snap-g1',
                    name: 'Golden v1',
                    note: 'Clean shading',
                    createdAt: 1700000100,
                    turnCount: 1,
                    fileCount: 4,
                    shotFile: 'shot-1700000100-aaaaaa.png',
                    shotUrl: '/preview/proj1/.shot/shot-1700000100-aaaaaa.png',
                    quality: { flatTiles: 1, meanLuma: 142.3, edgePct: 18.4 }
                  }, {
                    id: 'snap-g2',
                    name: 'Flat draft',
                    note: '',
                    createdAt: 1700000050,
                    turnCount: 1,
                    fileCount: 2,
                    shotFile: 'shot-1700000050-cccccc.png',
                    shotUrl: '/preview/proj1/.shot/shot-1700000050-cccccc.png',
                    quality: { flatTiles: 13, meanLuma: 28.0, edgePct: 1.2 }
                  }];
                  window.__proj = {
                    id: 'proj1',
                    name: 'Demo',
                    turns: [
                      { state: 'done', shots: [{ url: '/preview/proj1/.shot/shot-1700000200-bbbbbb.png', label: 'Latest Home' }] }
                    ]
                  };
                  window.warpWorkExtras.configure({
                    ask: async (action, body) => {
                      if (action === 'snapshots_list') return { snapshots: window.__snaps };
                      if (action === 'shot_diff') {
                        window.__diffCalls++;
                        if (window.__diffMode === 'fail') throw new Error('offline');
                        if (window.__diffMode === 'flat') {
                          return {
                            changedPct: 48.2, meanDelta: 33.4, lumaBefore: 120, lumaAfter: 30, lumaDelta: -90,
                            detailBefore: 18.0, detailAfter: 1.0, detailDelta: -17.0,
                            flatTilesBefore: 1, flatTilesAfter: 13,
                            verdict: 'Warning: 13/16 flat tiles — check textures & shading'
                          };
                        }
                        return {
                          changedPct: 24.8, meanDelta: 19.2, lumaBefore: 98.0, lumaAfter: 122.4, lumaDelta: 24.4,
                          detailBefore: 7.0, detailAfter: 18.4, detailDelta: 11.4,
                          flatTilesBefore: 6, flatTilesAfter: 0,
                          verdict: 'Δ 24.8% pixels · Detail +11.4% · 0 flat tiles'
                        };
                      }
                      return { ok: true };
                    },
                    getProject: () => window.__proj,
                    getActive: () => null,
                  });
                  window.warpWorkExtras.setProject(window.__proj, null);
                }""",
                png_url,
            )

            # Open Golden Dialog & verify quality badges across all 6 themes
            page.evaluate("() => window.warpWorkExtras.openGoldenDialog()")
            page.locator("#goldenDialog").wait_for(state="visible")
            self.assertEqual(page.locator(".goldenQuality").count(), 2)
            self.assertIn("Luma 142 · Detail 18.4% · 1/16 flat", page.locator(".goldenQuality").nth(0).text_content())
            self.assertTrue(page.locator(".goldenQuality").nth(1).evaluate("el => el.classList.contains('is-warning')"))

            for theme in ("mint", "iris", "ember", "paper", "sage", "clay"):
                page.evaluate("(t) => document.documentElement.setAttribute('data-theme', t)", theme)
                bg = page.evaluate("() => getComputedStyle(document.getElementById('goldenDialog')).backgroundColor")
                if theme in ("paper", "sage", "clay"):
                    # Light themes must render light panel backgrounds, never dark hardcoded hex
                    nums = [int(x) for x in re.findall(r"\d+", bg)[:3]]
                    self.assertGreater(sum(nums) / 3, 200, f"Theme {theme} leaked dark bg: {bg}")

            # 1-Click Compare on Golden v1 -> Before = ★ Golden v1, After = Latest, #shotDiffMetrics renders
            page.locator(".goldenCard").nth(0).get_by_text("Compare").click()
            page.locator("#shotDialog").wait_for(state="visible")
            page.wait_for_function("() => !document.getElementById('shotDiffMetrics').hidden && document.getElementById('shotDiffMetrics').textContent.includes('24.8%')")
            self.assertIn("Δ 24.8% pixels · Detail +11.4% · 0 flat tiles", page.locator("#shotDiffMetrics").text_content())
            self.assertEqual(page.evaluate("() => window.__diffCalls"), 1)
            self.assertTrue(page.locator("#shotPinGoldenBtn").is_visible())

            # Caching: re-calling updateDiffMetrics() without force keeps __diffCalls == 1
            page.evaluate("() => window.warpWorkExtras.updateDiffMetrics()")
            self.assertEqual(page.evaluate("() => window.__diffCalls"), 1)

            # Warning state when flatTilesAfter >= 10
            page.evaluate(
                """() => {
                  window.__diffMode = 'flat';
                  window.__proj = {
                    id: 'proj1',
                    name: 'Demo',
                    turns: [{ state: 'done', shots: [{ url: '/preview/proj1/.shot/shot-1700000300-dddddd.png', label: 'Flat Turn' }] }]
                  };
                  window.warpWorkExtras.setProject(window.__proj, null);
                  window.warpWorkExtras.openSnapshotDiff(window.__snaps[1]);
                }"""
            )
            page.wait_for_function("() => document.getElementById('shotDiffMetrics').classList.contains('is-warning')")
            self.assertIn("13/16 flat tiles", page.locator("#shotDiffMetrics").text_content())

            # Graceful silent fallback when backend fails
            page.evaluate(
                """() => {
                  window.__diffMode = 'fail';
                  window.__proj = {
                    id: 'proj1',
                    name: 'Demo',
                    turns: [{ state: 'done', shots: [{ url: '/preview/proj1/.shot/shot-1700000400-eeeeee.png', label: 'Offline Turn' }] }]
                  };
                  window.warpWorkExtras.setProject(window.__proj, null);
                  window.warpWorkExtras.openSnapshotDiff(window.__snaps[0]);
                }"""
            )
            page.wait_for_function("() => document.getElementById('shotDiffMetrics').hidden === true")
            self.assertTrue(page.locator("#shotDiffMetrics").is_hidden())

            self.assertEqual(console_errors, [])
            self.assertEqual(page_errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
