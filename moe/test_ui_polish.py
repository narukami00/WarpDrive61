"""Self-contained Playwright regression tests for WarpDrive61 UI/UX polish layer.

Injects `ui_polish.css` and `ui_polish.js` cleanly on top of the real `index.html`
+ `work.html` + `work.css` template (without requiring `server.py` to wire them yet).
Also checks that if a live served HTML already contains `ui_polish`, it isn't double-injected.
"""

from __future__ import annotations

import math
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import workbench

UI_DIR = Path(__file__).resolve().parent / "ui"


def _parse_rgb(color_str: str) -> tuple[float, float, float, float]:
    """Parse computed CSS rgb()/rgba()/color(srgb ...) into (r, g, b, a) in [0..255] / [0..1]."""
    nums = [float(x) for x in re.findall(r"[\d.]+", color_str)]
    if color_str.strip().lower().startswith("color(srgb"):
        if len(nums) >= 4:
            return nums[0] * 255.0, nums[1] * 255.0, nums[2] * 255.0, nums[3]
        if len(nums) == 3:
            return nums[0] * 255.0, nums[1] * 255.0, nums[2] * 255.0, 1.0
        return 0.0, 0.0, 0.0, 0.0
    if len(nums) >= 4:
        return nums[0], nums[1], nums[2], nums[3]
    if len(nums) == 3:
        return nums[0], nums[1], nums[2], 1.0
    return 0.0, 0.0, 0.0, 0.0


def _rel_luminance(rgb: tuple[float, float, float, float]) -> float:
    def chan(v: float) -> float:
        s = v / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * chan(rgb[0]) + 0.7152 * chan(rgb[1]) + 0.0722 * chan(rgb[2])


def _composite_rgba(
    fg: tuple[float, float, float, float], bg: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Composite straight-alpha fg over straight-alpha bg."""
    fa, ba = fg[3], bg[3]
    out_a = fa + ba * (1.0 - fa)
    if out_a <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        (fg[0] * fa + bg[0] * ba * (1.0 - fa)) / out_a,
        (fg[1] * fa + bg[1] * ba * (1.0 - fa)) / out_a,
        (fg[2] * fa + bg[2] * ba * (1.0 - fa)) / out_a,
        out_a,
    )


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _rel_luminance(_parse_rgb(fg))
    l2 = _rel_luminance(_parse_rgb(bg))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _contrast_ratio_layers(fg: str, bg_layers: list[str]) -> float:
    """Composite bg_layers from outermost to innermost, then compute WCAG ratio."""
    bg = (0.0, 0.0, 0.0, 1.0)
    for layer in bg_layers:
        rgba = _parse_rgb(layer)
        if rgba[3] > 0.0:
            bg = _composite_rgba(rgba, bg)
    fg_rgba = _composite_rgba(_parse_rgb(fg), bg)
    l1 = _rel_luminance(fg_rgba)
    l2 = _rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _build_test_html() -> str:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace("__MODEL_ID__", "cyber-tiel")
    work_html = (UI_DIR / "work.html").read_text(encoding="utf-8")
    work_css = (UI_DIR / "work.css").read_text(encoding="utf-8")
    polish_css = (UI_DIR / "ui_polish.css").read_text(encoding="utf-8")
    polish_js = (UI_DIR / "ui_polish.js").read_text(encoding="utf-8")

    # Match server.py injection order; inject ui_polish cleanly if not already present.
    extra_css = work_css
    if "WarpDrive61 — UI/UX Craft & Micro-Interaction Polish" not in html:
        extra_css += "\n" + polish_css

    html = html.replace("</head>", f"<style>{extra_css}</style></head>", 1)

    extra_js = ""
    if "window.__warpUiPolishInit" not in html:
        extra_js = f"<script>{polish_js}</script>"

    html = html.replace(
        "</script></body></html>",
        f"</script>{work_html}{extra_js}</body></html>",
        1,
    )
    return html


class TestUiPolish(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._pw = sync_playwright().start()
        cls.browser = cls._pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        cls.html = _build_test_html()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls._pw.stop()

    def _open_page(self, viewport=None):
        page = self.browser.new_page(
            viewport=viewport or {"width": 1280, "height": 800}
        )
        page.set_default_timeout(4000)
        console_errors: list[str] = []
        page_errors: list[str] = []
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text)
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        def mock(route):
            url = route.request.url
            if url == "http://127.0.0.1:8787/" or url.endswith("/"):
                return route.fulfill(
                    body=self.html, content_type="text/html; charset=utf-8"
                )
            if url.endswith("/health"):
                return route.fulfill(
                    json={
                        "status": "ready",
                        "context": 32768,
                        "nativeVision": True,
                        "last": {"tok_s": 42.3, "prompt": 120, "generated": 80},
                    }
                )
            if url.endswith("/favicon.ico"):
                return route.fulfill(body="", content_type="image/svg+xml")
            return route.fulfill(status=404, body="")

        page.route("**/*", mock)
        page.goto("http://127.0.0.1:8787/")
        page.wait_for_selector("#composer")
        return page, console_errors, page_errors

    def test_01_zero_errors_chat_and_work(self):
        page, console_errors, page_errors = self._open_page()
        try:
            # Verify polish script initialized and zero errors in Chat
            self.assertEqual(page.evaluate("window.__warpUiPolish?.version"), "1.0.0")
            # Switch into Work mode and verify zero errors
            page.evaluate("document.body.classList.add('working')")
            page.evaluate("document.getElementById('workSession').hidden = false")
            page.evaluate("document.getElementById('landing').hidden = true")
            page.wait_for_selector("#workComposer")
            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_02_all_six_palettes_legible_contrast(self):
        page, console_errors, page_errors = self._open_page()
        palettes = ("mint", "iris", "ember", "paper", "sage", "clay")
        try:
            for theme in palettes:
                page.evaluate(f"applyPalette('{theme}')")
                page.wait_for_timeout(40)
                self.assertEqual(
                    page.evaluate("document.documentElement.dataset.theme"), theme
                )
                metrics = page.evaluate(
                    """() => {
                        const pick = (sel) => {
                            const el = document.querySelector(sel);
                            const cs = getComputedStyle(el);
                            return { color: cs.color, bg: cs.backgroundColor };
                        };
                        return {
                            composer: pick('#composer'),
                            prompt: pick('#prompt'),
                            header: pick('main > header'),
                            model: pick('#model'),
                            aside: pick('aside'),
                            brand: pick('.brand'),
                        };
                    }"""
                )
                # Verify effective foreground/background contrast >= 4.5 on key surfaces
                checks = [
                    ("composer", metrics["prompt"]["color"], metrics["composer"]["bg"]),
                    ("header", metrics["model"]["color"], metrics["header"]["bg"]),
                    ("aside", metrics["brand"]["color"], metrics["aside"]["bg"]),
                ]
                for label, fg, bg in checks:
                    ratio = _contrast_ratio(fg, bg)
                    self.assertTrue(
                        not math.isnan(ratio) and ratio >= 4.5,
                        f"{theme}/{label} contrast too low: {ratio:.2f} (fg={fg}, bg={bg})",
                    )
            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_03_slash_shortcut_focuses_composer_without_hijacking_inputs(self):
        page, console_errors, page_errors = self._open_page()
        try:
            # Blur everything so focus is on body
            page.evaluate("document.activeElement?.blur?.()")
            page.keyboard.press("/")
            self.assertEqual(
                page.evaluate("document.activeElement?.id"),
                "prompt",
                "Pressing / when idle must focus #prompt",
            )

            # Typing / inside #search must NOT hijack focus to #prompt
            page.focus("#search")
            page.keyboard.type("a/b")
            self.assertEqual(
                page.evaluate("document.activeElement?.id"),
                "search",
                "Pressing / inside #search must stay in #search",
            )
            self.assertEqual(page.input_value("#search"), "a/b")

            # Typing / inside #prompt itself must insert '/' normally
            page.focus("#prompt")
            page.fill("#prompt", "")
            page.keyboard.type("x/y")
            self.assertEqual(page.input_value("#prompt"), "x/y")

            # In Work mode, / when idle focuses #workPrompt
            page.evaluate(
                """() => {
                    document.body.classList.add('working');
                    document.getElementById('landing').hidden = true;
                    document.getElementById('workSession').hidden = false;
                    document.activeElement?.blur?.();
                }"""
            )
            page.keyboard.press("/")
            self.assertEqual(
                page.evaluate("document.activeElement?.id"),
                "workPrompt",
                "Pressing / in Work mode when idle must focus #workPrompt",
            )

            self.assertEqual(console_errors, [])
            self.assertEqual(page_errors, [])
        finally:
            page.close()

    def test_04_ctrl_shift_l_toggles_and_persists_theme(self):
        page, console_errors, page_errors = self._open_page()
        try:
            # Start on dark 'iris'
            page.evaluate("applyPalette('iris'); localStorage.warpTheme = 'iris';")
            page.keyboard.press("Control+Shift+L")
            theme_light = page.evaluate("document.documentElement.dataset.theme")
            self.assertIn(theme_light, ("paper", "sage", "clay"))
            self.assertEqual(page.evaluate("localStorage.warpTheme"), theme_light)
            self.assertEqual(
                page.evaluate("document.getElementById('warpPolishToast')?.dataset.open"),
                "true",
            )

            # Toggle back → must restore remembered dark theme 'iris'
            page.keyboard.press("Control+Shift+L")
            self.assertEqual(
                page.evaluate("document.documentElement.dataset.theme"), "iris"
            )
            self.assertEqual(page.evaluate("localStorage.warpTheme"), "iris")

            # Pick 'sage' as light theme, toggle dark → light → must restore 'sage'
            page.evaluate("document.querySelector('[data-theme-choice=\"sage\"]').click()")
            page.keyboard.press("Control+Shift+L")
            self.assertEqual(
                page.evaluate("document.documentElement.dataset.theme"), "iris"
            )
            page.keyboard.press("Control+Shift+L")
            self.assertEqual(
                page.evaluate("document.documentElement.dataset.theme"), "sage"
            )
            self.assertEqual(page.evaluate("localStorage.warpTheme"), "sage")

            self.assertEqual(console_errors, [])
            self.assertEqual(page_errors, [])
        finally:
            page.close()

    def test_05_header_scroll_hairline_and_copy_feedback(self):
        page, console_errors, page_errors = self._open_page()
        try:
            # Populate chat with tall content so #feed scrolls
            page.evaluate(
                """() => {
                    current.title = 'Scroll test';
                    current.messages = [
                        { role: 'user', content: 'Hello' },
                        { role: 'assistant', content: '```js\\nconst x = 1;\\n```\\n' + ('Line of text.\\n\\n'.repeat(60)) },
                    ];
                    render();
                }"""
            )
            page.evaluate("document.getElementById('feed').scrollTop = 0")
            page.evaluate("window.__warpUiPolish.syncHeaderScroll()")
            self.assertIsNone(
                page.evaluate("document.querySelector('main > header').dataset.scrolled ?? null")
            )

            # Scroll down past 12px → data-scrolled="true"
            page.evaluate("document.getElementById('feed').scrollTop = 120")
            page.wait_for_function(
                "document.querySelector('main > header').dataset.scrolled === 'true'"
            )

            # Click .copyCode → tactile data-copied="1" pulse without mutating aria-label/text
            copy_btn = page.locator("button.copyCode").first
            orig_text = copy_btn.inner_text()
            copy_btn.click()
            self.assertEqual(copy_btn.get_attribute("data-copied"), "1")
            self.assertEqual(copy_btn.get_attribute("data-copied-kind"), "text")
            self.assertEqual(copy_btn.inner_text(), orig_text)

            # Click icon-only copy button → floating pill kind
            icon_copy = page.locator(".actions button[data-copy]").first
            orig_aria = icon_copy.get_attribute("aria-label")
            icon_copy.click()
            self.assertEqual(icon_copy.get_attribute("data-copied"), "1")
            self.assertEqual(icon_copy.get_attribute("data-copied-kind"), "icon")
            self.assertEqual(icon_copy.get_attribute("aria-label"), orig_aria)

            # Scroll back to top → clears data-scrolled
            page.evaluate("document.getElementById('feed').scrollTop = 0")
            page.wait_for_function(
                "!document.querySelector('main > header').dataset.scrolled"
            )

            # Esc closes open popover menu cleanly
            page.click("#reason")
            page.wait_for_function("document.querySelector('#reasonMenu:popover-open')")
            page.evaluate("document.querySelector('#reasonMenu button')?.focus()")
            page.keyboard.press("Escape")
            page.wait_for_function("!document.querySelector('#reasonMenu:popover-open')")

            # Mobile viewport sanity: zero horizontal overflow
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(120)
            self.assertLessEqual(
                page.evaluate("document.documentElement.scrollWidth"), 390
            )

            self.assertEqual(console_errors, [])
            self.assertEqual(page_errors, [])
        finally:
            page.close()


class TestWorkOpenFolderBackend(unittest.TestCase):
    def _make_work(self, project):
        w = object.__new__(workbench.Workbench)
        w.lock = threading.Lock()
        w.projects = {project.meta["id"]: project}
        w.active = None
        w.goal_active = None
        w.picking = False
        w.server = SimpleNamespace(worker=None, runtime=SimpleNamespace(transition=False))
        return w

    def test_open_folder_real_project_opens_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "my_project"
            draft = Path(tmp) / "draft"
            root.mkdir()
            draft.mkdir()
            proj = SimpleNamespace(
                meta={"id": "p1", "kind": "project"},
                root=root,
                draft=draft,
            )
            work = self._make_work(proj)
            with patch.object(workbench, "_open_in_explorer") as mock_open:
                res = work.request("open_folder", {"id": "p1"})
            self.assertEqual(res, {"opened": str(root)})
            mock_open.assert_called_once_with(root)

    def test_open_folder_sandbox_opens_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sandbox_root"
            draft = Path(tmp) / "sandbox_draft"
            root.mkdir()
            draft.mkdir()
            proj = SimpleNamespace(
                meta={"id": "s1", "kind": "sandbox"},
                root=root,
                draft=draft,
            )
            work = self._make_work(proj)
            with patch.object(workbench, "_open_in_explorer") as mock_open:
                res = work.request("open_folder", {"id": "s1"})
            self.assertEqual(res, {"opened": str(draft)})
            mock_open.assert_called_once_with(draft)

    def test_open_folder_unknown_project_raises(self):
        work = object.__new__(workbench.Workbench)
        work.lock = threading.Lock()
        work.projects = {}
        work.active = None
        work.goal_active = None
        work.picking = False
        work.server = SimpleNamespace(worker=None, runtime=SimpleNamespace(transition=False))
        with self.assertRaisesRegex(ValueError, "Unknown project"):
            work.request("open_folder", {"id": "missing"})


class TestWorkUiUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._pw = sync_playwright().start()
        cls.browser = cls._pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        base = _build_test_html()
        work_js = (UI_DIR / "work.js").read_text(encoding="utf-8").replace("__CONTROL__", "test")
        cls.html = base.replace("</body></html>", f"<script>{work_js}</script></body></html>", 1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls._pw.stop()

    def _open_work_page(
        self,
        *,
        remove_pi_version: bool = False,
        turns: list[dict] | None = None,
        extra_projects: list[dict] | None = None,
        active_id: str | None = None,
    ):
        page = self.browser.new_page(viewport={"width": 1280, "height": 800})
        page.set_default_timeout(4000)
        console_errors: list[str] = []
        page_errors: list[str] = []
        opened_ids: list[str] = []
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text)
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        proj = {
            "id": "abcdef1234567890abcdef1234567890",
            "name": "AlphaApp",
            "root": "C:/Projects/AlphaApp",
            "kind": "project",
            "revision": 1,
            "skipped": 0,
            "changes": [],
            "files": ["index.html", "app.js"],
            "activeThreadId": "t1",
            "threads": [{"id": "t1", "title": "Main thread", "turnCount": 0}],
            "turns": turns if turns is not None else [],
        }
        all_projects = [proj, *(extra_projects or [])]
        by_id = {p["id"]: p for p in all_projects}

        html = self.html
        if remove_pi_version:
            html = html.replace('<div id="sideNote"><strong id="piVersion">Pi</strong><small>Local files · Review before apply</small></div>', "")

        def mock(route):
            url = route.request.url
            if url == "http://127.0.0.1:8787/" or url.endswith("/"):
                return route.fulfill(body=html, content_type="text/html; charset=utf-8")
            if url.endswith("/health"):
                return route.fulfill(json={"status": "ready", "context": 32768, "nativeVision": True})
            if url.endswith("/control/state"):
                req_id = None
                try:
                    req_id = json.loads(route.request.post_data or "{}").get("id")
                except Exception:
                    pass
                chosen = by_id.get(req_id, proj)
                return route.fulfill(
                    json={
                        "active": active_id,
                        "pi": "1.2.3",
                        "project": chosen,
                        "projects": all_projects,
                    }
                )
            if url.endswith("/control/open_folder"):
                payload = json.loads(route.request.post_data or "{}")
                opened_ids.append(payload.get("id", ""))
                return route.fulfill(json={"opened": proj["root"]})
            if url.endswith("/favicon.ico"):
                return route.fulfill(body="", content_type="image/svg+xml")
            return route.fulfill(json={"ok": True})

        page.route("**/*", mock)
        page.goto("http://127.0.0.1:8787/")
        page.click("#workMode")
        page.wait_for_selector("#projectRoot.projectRootLink")
        return page, console_errors, page_errors, opened_ids

    def test_project_root_clickable_and_sidebar_clean(self):
        page, console_errors, page_errors, opened_ids = self._open_work_page(remove_pi_version=True)
        try:
            root_el = page.locator("#projectRoot")
            self.assertEqual(root_el.get_attribute("role"), "button")
            self.assertEqual(root_el.get_attribute("tabindex"), "0")
            self.assertIn("File Explorer", root_el.get_attribute("title") or "")

            root_el.click()
            page.wait_for_timeout(100)
            self.assertEqual(opened_ids, ["abcdef1234567890abcdef1234567890"])

            root_el.focus()
            page.keyboard.press("Enter")
            page.wait_for_timeout(100)
            self.assertEqual(len(opened_ids), 2)

            # Sidebar row has folder SVG icon and no raw 6-char hex hash
            main_btn = page.locator("#sessionList .projectMain").first
            self.assertEqual(main_btn.locator(".projectGlyph").count(), 1)
            self.assertNotIn("abcdef", main_btn.inner_text())
            self.assertTrue(main_btn.inner_text().startswith("AlphaApp"))

            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_drawer_and_studio_animations_and_reduced_motion(self):
        page, console_errors, page_errors, _ = self._open_work_page()
        try:
            page.click("#goalOpen")
            page.wait_for_selector("#goalPanel:not([hidden])")
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('goalPanel')).animationName"),
                "warpDrawerIn",
            )

            page.click("#inspectFiles")
            page.wait_for_selector("#inspector:not([hidden])")
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('inspector')).animationName"),
                "warpDrawerIn",
            )

            page.evaluate("openStudio('markdown', '# Hello')")
            page.wait_for_selector("#studio:not([hidden])")
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('studio')).animationName"),
                "warpStudioIn",
            )

            page.emulate_media(reduced_motion="reduce")
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('studio')).animationName"),
                "none",
            )
            page.evaluate("document.getElementById('goalPanel').hidden = false")
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('goalPanel')).animationName"),
                "none",
            )
            self.assertEqual(
                page.evaluate("getComputedStyle(document.getElementById('inspector')).animationName"),
                "none",
            )

            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_work_kind_menu_contrast_mint_and_clay(self):
        page, console_errors, page_errors, _ = self._open_work_page()
        try:
            for theme in ("mint", "clay"):
                page.evaluate(f"applyPalette('{theme}')")
                page.click("#workKindBtn")
                page.wait_for_selector("#workKindMenu:popover-open")
                page.wait_for_timeout(40)
                metrics = page.evaluate(
                    """() => {
                        const opt = document.querySelector('#workKindMenu .workKindOpt[aria-checked="true"]');
                        const strong = opt.querySelector('strong');
                        const small = opt.querySelector('small');
                        const layers = [];
                        let cur = opt;
                        while (cur && cur.nodeType === 1) {
                            const bg = getComputedStyle(cur).backgroundColor;
                            if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') layers.unshift(bg);
                            cur = cur.parentElement;
                        }
                        return {
                            layers,
                            strongColor: getComputedStyle(strong).color,
                            smallColor: getComputedStyle(small).color,
                        };
                    }"""
                )
                for label, fg in (
                    ("strong", metrics["strongColor"]),
                    ("small", metrics["smallColor"]),
                ):
                    ratio = _contrast_ratio_layers(fg, metrics["layers"])
                    self.assertGreaterEqual(
                        ratio,
                        4.5,
                        f"{theme} #workKindMenu {label} contrast too low: {ratio:.2f} (fg={fg}, layers={metrics['layers']})",
                    )
                page.keyboard.press("Escape")
                page.wait_for_function("!document.querySelector('#workKindMenu:popover-open')")

            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_work_markdown_table_blockquote_and_branch_icon(self):
        md_answer = (
            "Summary of passes:\n"
            "| Pass | Shader Stage | Decode Speed | Status |\n"
            "| :--- | :---: | ---: | :--- |\n"
            "| **Base** | `vert` | 12.4ms | OK |\n"
            "| <img src=x onerror=alert(1)> | `frag` | 8.1ms | *fast* |\n"
            "\n"
            "> Tip: keep **buffers** aligned.\n"
            "> Second line with `main.js`.\n"
        )
        turn = {
            "state": "done",
            "answer": md_answer,
            "started": 100.0,
            "seconds": 3,
            "tools": 0,
            "attempt": 1,
            "canBranch": True,
            "canRewind": True,
            "settings": {"mode": "build", "steps": 20},
            "prompt": "Compare shader passes.",
            "events": ["read  shaders.glsl"],
        }
        page, console_errors, page_errors, _ = self._open_work_page(turns=[turn])
        try:
            res = page.locator("#workTurns .result").first
            res.wait_for()
            self.assertEqual(res.locator(".piTableWrap table").count(), 1)
            self.assertEqual(res.locator("thead th").count(), 4)
            self.assertEqual(res.locator("tbody tr").count(), 2)
            self.assertEqual(res.locator("tbody td").count(), 8)
            self.assertEqual(res.locator("thead strong, tbody strong").first.inner_text(), "Base")
            self.assertEqual(res.locator("tbody code").first.inner_text(), "vert")
            self.assertEqual(res.locator("tbody em").first.inner_text(), "fast")
            self.assertEqual(res.locator("img").count(), 0, "Raw HTML inside table cell must be escaped")
            self.assertNotIn("| :--- |", res.inner_text())

            # Check GFM column alignment
            aligns = res.evaluate(
                "el => Array.from(el.querySelectorAll('thead th')).map(th => th.style.textAlign)"
            )
            self.assertEqual(aligns, ["left", "center", "right", "left"])

            # Check blockquote rendering
            bq = res.locator("blockquote")
            self.assertEqual(bq.count(), 1)
            self.assertEqual(bq.locator("strong").inner_text(), "buffers")
            self.assertEqual(bq.locator("code").inner_text(), "main.js")
            self.assertIn("Second line", bq.inner_text())

            # Check crisp branch SVG icon button with zero text node
            branch = page.locator("#workTurns .branchTurn").first
            branch.wait_for()
            self.assertEqual(branch.locator("svg").count(), 1)
            self.assertEqual((branch.text_content() or "").strip(), "")
            self.assertTrue(bool(branch.get_attribute("aria-label")))

            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()

    def test_project_sidebar_alignment_and_animated_chevron(self):
        other = {
            "id": "1234567890abcdef1234567890abcdef",
            "name": "BetaApp",
            "root": "C:/Projects/BetaApp",
            "kind": "project",
            "revision": 1,
            "skipped": 0,
            "changes": [],
            "files": ["main.py"],
            "activeThreadId": "tb1",
            "threads": [{"id": "tb1", "title": "Beta thread", "turnCount": 0}],
            "turns": [],
        }
        page, console_errors, page_errors, _ = self._open_work_page(extra_projects=[other])
        try:
            chosen_btn = page.locator("#sessionList .projectMain.chosen").first
            other_btn = page.locator("#sessionList .projectMain:not(.chosen)").first
            chosen_btn.wait_for()
            other_btn.wait_for()

            # Folder icon left X coordinate matches between active and inactive rows
            x1 = chosen_btn.locator(".projectGlyph").bounding_box()["x"]
            x2 = other_btn.locator(".projectGlyph").bounding_box()["x"]
            self.assertLessEqual(
                abs(x1 - x2),
                1.0,
                f"Folder glyph X mismatch: chosen={x1}, inactive={x2}",
            )

            # No neon ::before bar on chosen row
            before_content = chosen_btn.evaluate(
                "el => getComputedStyle(el, '::before').content"
            )
            self.assertEqual(before_content, "none")

            # Clicking active project toggles aria-expanded and rotates .projectChevron
            self.assertEqual(chosen_btn.get_attribute("aria-expanded"), "true")
            t_expanded = chosen_btn.locator(".projectChevron").evaluate(
                "el => getComputedStyle(el).transform"
            )
            chosen_btn.click()
            page.wait_for_timeout(320)
            self.assertEqual(chosen_btn.get_attribute("aria-expanded"), "false")
            t_collapsed = chosen_btn.locator(".projectChevron").evaluate(
                "el => getComputedStyle(el).transform"
            )
            self.assertNotEqual(
                t_expanded,
                t_collapsed,
                f"Chevron transform did not animate between expanded ({t_expanded}) and collapsed ({t_collapsed})",
            )

            # Clicking chevron directly on UNSELECTED project toggles it without switching active project
            self.assertEqual(other_btn.get_attribute("aria-expanded"), "false")
            other_btn.locator(".projectChevron").click()
            page.wait_for_timeout(60)
            self.assertEqual(other_btn.get_attribute("aria-expanded"), "true")
            self.assertEqual(page.locator("#projectName").inner_text(), "AlphaApp")
            other_btn.locator(".projectChevron").click()
            page.wait_for_timeout(60)
            self.assertEqual(other_btn.get_attribute("aria-expanded"), "false")

            self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
            self.assertEqual(page_errors, [], f"Page errors: {page_errors}")
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()
