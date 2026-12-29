"""Offline Playwright unit tests for WarpDrive61 Universal Dialog UX Upgrade."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

UI_DIR = Path(__file__).resolve().parent / "ui"

TEST_HTML = """<!doctype html>
<html lang="en" data-theme="mint">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dialogs UX Test Harness</title>
<style>
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  :root {
    color-scheme: dark;
    --ink: #f2f4f6;
    --muted: #969da8;
    --accent: #78f5d0;
    --line: #292e35;
    --panel: #181c22;
    --mono: Consolas, monospace;
  }
  body {
    margin: 0;
    background: var(--theme-base, #101318);
    color: var(--ink);
    font: 14px 'Segoe UI', system-ui, sans-serif;
    min-height: 100vh;
  }
  button, input, textarea, select { font: inherit; color: inherit; background: none; border: 0; }
  button { cursor: pointer; border-radius: 9px; display: inline-flex; gap: 8px; align-items: center; justify-content: center; padding: 9px; color: var(--theme-muted, #bac1cb); }
  .primary { background: var(--accent); color: var(--onAccent, #0f3029); font-weight: 600; }
  dialog {
    background: var(--panel);
    border: 1px solid var(--theme-line, #3a424d);
    color: var(--ink);
    border-radius: 20px;
    width: min(450px, 95vw);
    padding: 24px;
  }
  dialog label { display: block; margin: 15px 0 6px; }
  dialog input, dialog textarea, dialog select {
    display: block;
    border: 1px solid var(--theme-line, #38414c);
    background: var(--theme-panel, #11151b);
    border-radius: 9px;
    padding: 10px;
    width: 100%;
    font-size: 14px;
  }
  dialog footer { display: flex; gap: 8px; justify-content: flex-end; margin-top: 18px; }
  #dialog, #memory { overflow: auto; max-height: 90vh; }
  #dialog footer { position: sticky; bottom: -24px; background: var(--panel); border-top: 1px solid var(--line); padding: 12px 0; margin-top: 4px; }
  #engineDialog, #piOptions { width: min(560px, 94vw); max-height: 93dvh; overflow: auto; }
  #shotDialog { width: min(960px, 95vw); max-height: 94dvh; overflow: auto; }
  #sessionActions > button { display: flex; width: 100%; justify-content: start; padding: 12px; }
  #paletteDone { display: flex; margin: 20px 0 0 auto; padding: 9px 19px; }
  .fields { display: grid; grid-template-columns: 1fr 1fr; gap: 0 14px; margin: 8px 0; }
  .engineTitle { display: flex; align-items: center; justify-content: space-between; }
  .engineTitle h2 { margin: 0; }

  [data-theme="mint"]{--base:#101318;--rail:#0c0e12;--accent:#78f5d0;--link:#a29bff}
  [data-theme="iris"]{--base:#171527;--rail:#100f1e;--panel:#211e34;--raised:#29253f;--hover:#373150;--line:#433e5c;--ink:#f6f2ff;--muted:#b6aecf;--accent:#c3a4ff;--link:#85ccff}
  [data-theme="ember"]{--base:#211919;--rail:#181313;--panel:#2d2221;--raised:#362926;--hover:#48352f;--line:#54403b;--ink:#fff2e5;--muted:#d0b6a8;--accent:#ffae76;--link:#ffda84}
  [data-theme="paper"]{--base:#f5f7fb;--rail:#e9eef6;--panel:#fff;--raised:#fff;--hover:#e4ebf5;--line:#c9d4e3;--ink:#19293d;--muted:#50647a;--accent:#245ec5;--link:#6944bc}
  [data-theme="sage"]{--base:#f2f6ed;--rail:#e4ecdf;--panel:#fcfff9;--raised:#fff;--hover:#deead9;--line:#c4d3c1;--ink:#1d342b;--muted:#496456;--accent:#146849;--link:#22668b}
  [data-theme="clay"]{--base:#fcf4ea;--rail:#f4e6d8;--panel:#fffaf4;--raised:#fffdf9;--hover:#f2e1d0;--line:#deccbc;--ink:#38281f;--muted:#735847;--accent:#a53f26;--link:#834576}
  :root[data-theme]:not([data-theme="mint"]){
    --theme-ink:var(--ink);--theme-muted:var(--muted);--theme-line:var(--line);
    --theme-accent:var(--accent);--theme-panel:var(--panel);--theme-link:var(--link);
    --theme-base:var(--base);--theme-rail:var(--rail);--onAccent:#171321;
  }
  :root[data-theme]:is([data-theme="paper"],[data-theme="sage"],[data-theme="clay"]){
    color-scheme:light;--onAccent:white;--danger:#ae263c;--warning:#875000;
  }
</style>
<link rel="stylesheet" href="/dialogs_ux.css">
</head>
<body>

<dialog id="paletteDialog" aria-labelledby="paletteTitle">
  <h2 id="paletteTitle">Color palette</h2>
  <p>Applies to Chat and Work on this browser.</p>
  <div class="paletteGrid"><div>Mint</div><div>Iris</div><div>Clay</div></div>
  <button class="primary" id="paletteDone">Done</button>
</dialog>

<dialog id="dialog">
  <form id="form">
    <h2>Chat settings</h2>
    <div class="small" id="modelSpec">Qwen4 · UD-Q4_K_S · Greedy decoding</div>
    <label for="sys">System prompt for this chat</label>
    <textarea id="sys" rows="10" placeholder="How should the model respond?"></textarea>
    <label for="max">Total tokens · answer and thinking</label>
    <input type="number" id="max" min="1" max="131072" value="8192" required>
    <label><input type="checkbox" id="manualThinking"> Enable thinking</label>
    <label for="budget">Reasoning budget · tokens</label>
    <input type="number" min="1" max="131072" id="budget" placeholder="Auto · based on context">
    <p id="budgetHint">Extra reasoning guidance text.</p>
    <div id="optionsLine"><input type="checkbox" id="autoCompact"><label for="autoCompact">Auto-compact long chats near 80%</label></div>
    <label for="key">API key (optional, this tab only)</label>
    <input type="password" id="key" autocomplete="off">
    <div id="archive">
      <b>Conversation backup</b>
      <p>JSON includes the system prompt, attached text, reasoning and summary.</p>
      <button type="button" id="backup">Save JSON</button>
      <button type="button" id="restoreBackup">Import as new chat</button>
    </div>
    <footer>
      <button type="button" id="off" style="margin-right:auto;color:#f49f9f">Stop server</button>
      <button type="button" id="dismiss">Cancel</button>
      <button class="primary" id="saveChat">Save settings</button>
    </footer>
  </form>
</dialog>

<dialog id="memory">
  <h2>Conversation context</h2>
  <p id="memoryStatus">Using 12% of context window.</p>
  <label id="memoryLabel" for="memoryText">Working summary</label>
  <textarea id="memoryText" rows="8"></textarea>
  <button id="saveMemory">Save summary</button>
  <footer>
    <button id="restoreHistory">Restore full history</button>
    <button id="closeMemory">Close</button>
    <button class="primary" id="compact">Compact now</button>
  </footer>
</dialog>

<dialog id="sessionActions">
  <h2 id="sessionTitle">Project session</h2>
  <p id="activeFolder">f:/demo/project</p>
  <div id="contextBreakdown" class="small" style="margin:0 0 10px;opacity:.88">12k tokens</div>
  <button id="openProject" hidden>Open draft in Chrome</button>
  <button id="compactSession">Compact session context</button>
  <button id="distillMemory">Distill memory to WARP.md</button>
  <button id="rewindLast">Undo last prompt</button>
  <button id="newWorktree">Isolate in a new Git worktree</button>
  <button id="forkSession">New session from disk</button>
  <button id="renameSession">Rename session</button>
  <button id="refreshProject">Refresh files from disk</button>
  <button id="undoApply">Undo last apply</button>
  <button id="exportWork">Save task history</button>
  <button id="forgetProject">Remove session</button>
  <footer><button data-dismiss>Close</button></footer>
</dialog>

<dialog id="piOptions">
  <form id="piForm">
    <h2>Pi controls</h2>
    <p>Limits apply to this session. Each Pi request shares its output budget between reasoning and the reply.</p>
    <div class="fields">
      <label>Reasoning tokens per request<select id="piBudget"><option value="adaptive">Auto+</option><option value="auto">Auto</option></select></label>
      <label>Max output tokens<input id="piTokens" type="number" required min="128" max="32768" value="15000"></label>
      <label>Tool calls per task<input id="piSteps" type="number" required min="1" max="128" value="32"></label>
      <label>Minutes per task<input id="piMinutes" type="number" required min="1" max="120" value="30"></label>
    </div>
    <div class="switchStack">
      <label class="switch"><input type="checkbox" id="piVision">Review browser captures with vision model</label>
      <label class="switch"><input type="checkbox" id="piDynamic">Enable dynamic browser &amp; code testing</label>
      <label class="switch"><input type="checkbox" id="piWebSearch">Enable live web search &amp; doc fetch</label>
      <label class="switch"><input type="checkbox" id="piCommands">Enable command execution in Build</label>
      <label class="switch"><input type="checkbox" id="piAskUser">Allow Pi to ask clarification questions</label>
      <label class="switch"><input type="checkbox" id="piProjectRules">Auto-load project conventions</label>
      <label class="switch"><input type="checkbox" id="piRepair">Retry once after failed check</label>
    </div>
    <label for="piAllowed">Limit edits to these files</label>
    <textarea id="piAllowed" rows="8" placeholder="src/main.py"></textarea>
    <label for="webEntry">Automatic Chrome smoke test</label>
    <input id="webEntry" placeholder="index.html">
    <footer>
      <button type="button" data-dismiss id="piCancel">Cancel</button>
      <button class="primary" id="piSave">Save controls</button>
    </footer>
  </form>
</dialog>

<dialog id="shotDialog">
  <div class="engineTitle"><h2 id="shotTitle">Browser capture</h2><button type="button" data-dismiss aria-label="Close screenshot">✕</button></div>
  <p id="shotMeta" class="small">1280×720 capture</p>
  <div id="shotFrame" style="height:260px;background:#0a0d12;border-radius:10px;"></div>
  <footer><button type="button" data-dismiss class="primary">Close</button></footer>
</dialog>

<dialog id="engineDialog">
  <form id="engineForm">
    <div class="engineTitle"><h2>Local engine</h2><button type="button" data-dismiss aria-label="Close engine">✕</button></div>
    <div class="machineCard"><strong id="engineName">Qwen4</strong><span id="engineStatus">Ready</span></div>
    <label for="engineCtx">Context window</label>
    <input id="engineCtx" type="number" required value="32768">
    <p>Reloading clears the model cache for all clients.</p>
    <footer>
      <button id="engineDefaults" type="button">Defaults</button>
      <button class="primary" id="restartModel">Save &amp; reload</button>
    </footer>
  </form>
</dialog>

<dialog id="commandDialog" aria-label="Command palette">
  <h2>Commands</h2>
  <input id="commandSearch" aria-label="Search commands" placeholder="Search commands">
  <div id="commandResults"></div>
</dialog>

<dialog id="preferences" aria-label="Preferences">
  <div id="prefTitle">Preferences<button id="closePrefs" aria-label="Close preferences">✕</button></div>
  <h3>Appearance</h3>
  <button data-target="paletteButton"><span>Color palette</span></button>
  <h3>Workspace</h3>
  <button data-target="settings"><span>Chat settings</span></button>
</dialog>

<dialog id="warpLightboxDialog" class="warpModalDialog">
  <div class="warpModalHead"><h2>Lightbox</h2><button type="button" class="warpModalClose">✕</button></div>
  <div style="height:180px;background:#111;"></div>
</dialog>

<dialog id="goldenDialog">
  <div class="goldenHeader"><h2>Golden snapshots &amp; visual diff</h2><button type="button" aria-label="Close golden snapshots">✕</button></div>
  <form id="goldenForm"><input id="goldenNameInput" placeholder="Snapshot name"></form>
  <div class="goldenList"></div>
  <div class="goldenFooter"><button type="button" class="primary">Close</button></div>
</dialog>

<dialog id="chatPresetDialog" class="preset-dialog">
  <form id="presetDlgForm">
    <div class="preset-dlg-head"><h2>New custom profile</h2><button type="button" class="preset-dlg-close" aria-label="Close">✕</button></div>
    <label for="presetNameInput">Profile name</label>
    <input id="presetNameInput" value="Tutor">
    <footer><button type="button">Cancel</button><button type="submit" class="primary">Save &amp; apply</button></footer>
  </form>
</dialog>

<dialog id="lockedDialog" data-no-backdrop-close="1">
  <h2>Locked dialog</h2>
  <p>Must not close on backdrop click.</p>
</dialog>

<script src="/dialogs_ux.js"></script>
<script>
  // Populate command results so #commandDialog scrolls internally
  const cmdResults = document.getElementById('commandResults');
  for (let i = 0; i < 40; i++) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = 'Command item ' + (i + 1);
    cmdResults.appendChild(b);
  }
  // Legacy per-dialog click handler on lightbox to verify drag-out protection
  const lb = document.getElementById('warpLightboxDialog');
  lb.addEventListener('click', (e) => {
    if (e.target === lb) lb.close('legacy-click');
  });
</script>
</body>
</html>
"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path in ("/", "/index.html"):
            data = TEST_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class TestDialogsUx(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler = functools.partial(_QuietHandler, directory=str(UI_DIR))
        cls.server = _ThreadedServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.url = f"http://127.0.0.1:{cls.port}/"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch(
                channel="chrome", headless=True, args=["--disable-gpu"]
            )
        except Exception:
            cls.browser = cls.pw.chromium.launch(headless=True, args=["--disable-gpu"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.pw.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def _new_page(self, theme: str = "mint", width: int = 1024, height: int = 600, reduced_motion: bool = False):
        ctx = self.browser.new_context(
            viewport={"width": width, "height": height},
            reduced_motion="reduce" if reduced_motion else "no-preference",
        )
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
        page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
        page.goto(self.url, wait_until="networkidle")
        page.evaluate("(t) => { document.documentElement.dataset.theme = t }", theme)
        return ctx, page, errors

    def _backdrop_point(self, page, selector: str) -> tuple[float, float]:
        rect = page.locator(selector).evaluate(
            """(el) => {
                const r = el.getBoundingClientRect();
                return { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
            }"""
        )
        x = max(6.0, rect["left"] - 24.0)
        y = max(6.0, (rect["top"] + rect["bottom"]) / 2.0)
        return x, y

    def test_backdrop_click_closes_all_dialog_types(self) -> None:
        ctx, page, errors = self._new_page("mint")
        try:
            for dlg_id in (
                "piOptions",
                "dialog",
                "sessionActions",
                "shotDialog",
                "engineDialog",
                "memory",
                "paletteDialog",
                "commandDialog",
                "preferences",
                "warpLightboxDialog",
                "goldenDialog",
                "chatPresetDialog",
            ):
                page.evaluate("(id) => document.getElementById(id).showModal()", dlg_id)
                x, y = self._backdrop_point(page, f"#{dlg_id}")
                page.mouse.click(x, y)
                state = page.evaluate(
                    "(id) => { const d = document.getElementById(id); return { open: d.open, rv: d.returnValue }; }",
                    dlg_id,
                )
                self.assertFalse(state["open"], f"#{dlg_id} should close on backdrop click")
                self.assertEqual(state["rv"], "backdrop", f"#{dlg_id} returnValue should be 'backdrop'")

            # Dynamic dialog created and opened synchronously on the same tick
            page.evaluate(
                """() => {
                    const d = document.createElement('dialog');
                    d.id = 'dynTestDialog';
                    const h = document.createElement('h2');
                    h.textContent = 'Dynamic modal';
                    const p = document.createElement('p');
                    p.textContent = 'Created right before showModal().';
                    d.append(h, p);
                    document.body.append(d);
                    d.showModal();
                }"""
            )
            self.assertTrue(page.evaluate("() => document.getElementById('dynTestDialog').classList.contains('warp-dlg-upgraded')"))
            x, y = self._backdrop_point(page, "#dynTestDialog")
            page.mouse.click(x, y)
            self.assertFalse(page.evaluate("() => document.getElementById('dynTestDialog').open"))

            # Dialog opting out via data-no-backdrop-close="1" must stay open
            page.evaluate("() => document.getElementById('lockedDialog').showModal()")
            x, y = self._backdrop_point(page, "#lockedDialog")
            page.mouse.click(x, y)
            self.assertTrue(page.evaluate("() => document.getElementById('lockedDialog').open"))
            page.evaluate("() => document.getElementById('lockedDialog').close()")

            # Skip-layout dialogs must NOT get .warp-dlg-upgraded
            self.assertFalse(page.evaluate("() => document.getElementById('shotDialog').classList.contains('warp-dlg-upgraded')"))
            self.assertFalse(page.evaluate("() => document.getElementById('warpLightboxDialog').classList.contains('warp-dlg-upgraded')"))

            self.assertEqual(errors, [])
        finally:
            ctx.close()

    def test_drag_out_does_not_close_and_synthetic_click_ignored(self) -> None:
        ctx, page, errors = self._new_page("mint")
        try:
            for dlg_id in ("piOptions", "dialog", "shotDialog", "warpLightboxDialog"):
                page.evaluate("(id) => document.getElementById(id).showModal()", dlg_id)
                rect = page.locator(f"#{dlg_id}").evaluate(
                    "el => { const r = el.getBoundingClientRect(); return { x: r.left + r.width/2, y: r.top + r.height/2, bx: Math.max(6, r.left - 30) }; }"
                )
                page.mouse.move(rect["x"], rect["y"])
                page.mouse.down()
                page.mouse.move(rect["bx"], rect["y"])
                page.mouse.up()
                self.assertTrue(
                    page.evaluate("(id) => document.getElementById(id).open", dlg_id),
                    f"#{dlg_id} must NOT close when dragging from inside to backdrop",
                )

                # Keyboard / synthetic click (detail === 0) must NOT close
                page.evaluate(
                    "(id) => document.getElementById(id).dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail: 0, clientX: 2, clientY: 2 }))",
                    dlg_id,
                )
                self.assertTrue(
                    page.evaluate("(id) => document.getElementById(id).open", dlg_id),
                    f"#{dlg_id} must NOT close on detail===0 click",
                )
                page.evaluate("(id) => document.getElementById(id).close()", dlg_id)

            self.assertEqual(errors, [])
        finally:
            ctx.close()

    def test_constrained_viewport_sticky_header_footer_and_internal_scroll(self) -> None:
        ctx, page, errors = self._new_page("clay", width=1024, height=600)
        try:
            for dlg_id in ("piOptions", "dialog"):
                page.evaluate("(id) => document.getElementById(id).showModal()", dlg_id)
                metrics = page.evaluate(
                    """(id) => {
                        const d = document.getElementById(id);
                        const x = d.querySelector('.warp-dlg-x');
                        const f = d.querySelector('.warp-dlg-foot');
                        const b = d.querySelector('.warp-dlg-body');
                        const dr = d.getBoundingClientRect();
                        const xr = x.getBoundingClientRect();
                        const fr = f.getBoundingClientRect();
                        const beforeScroll = b.scrollTop;
                        b.scrollTop = 260;
                        const afterScroll = b.scrollTop;
                        return {
                            dlgScrollH: d.scrollHeight,
                            dlgClientH: d.clientHeight,
                            bodyScrollH: b.scrollHeight,
                            bodyClientH: b.clientHeight,
                            beforeScroll,
                            afterScroll,
                            xr: { top: xr.top, bottom: xr.bottom, left: xr.left, right: xr.right },
                            fr: { top: fr.top, bottom: fr.bottom },
                            dr: { top: dr.top, bottom: dr.bottom },
                            xStillTop: x.getBoundingClientRect().top,
                            fStillBottom: f.getBoundingClientRect().bottom,
                        };
                    }""",
                    dlg_id,
                )
                self.assertLessEqual(
                    metrics["dlgScrollH"],
                    metrics["dlgClientH"] + 1,
                    f"#{dlg_id} outer dialog must not scroll vertically: {metrics}",
                )
                self.assertGreater(
                    metrics["bodyScrollH"],
                    metrics["bodyClientH"],
                    f"#{dlg_id} .warp-dlg-body should scroll internally on 1024x600",
                )
                self.assertGreater(metrics["afterScroll"], metrics["beforeScroll"])
                # Top-right X and bottom footer remain visible inside 600px viewport
                self.assertGreaterEqual(metrics["xr"]["top"], 0)
                self.assertLessEqual(metrics["xr"]["bottom"], 600)
                self.assertGreaterEqual(metrics["fr"]["top"], 0)
                self.assertLessEqual(metrics["fr"]["bottom"], 600)
                # Header and footer stay pinned after scrolling body
                self.assertAlmostEqual(metrics["xr"]["top"], metrics["xStillTop"], delta=0.5)
                self.assertAlmostEqual(metrics["fr"]["bottom"], metrics["fStillBottom"], delta=0.5)
                page.evaluate("(id) => document.getElementById(id).close()", dlg_id)

            # Command dialog keeps #commandSearch pinned while #commandResults scrolls
            page.evaluate("() => document.getElementById('commandDialog').showModal()")
            cmd_metrics = page.evaluate(
                """() => {
                    const d = document.getElementById('commandDialog');
                    const s = d.querySelector('#commandSearch');
                    const b = d.querySelector('.warp-dlg-body');
                    const topBefore = s.getBoundingClientRect().top;
                    b.scrollTop = 300;
                    return {
                        inBody: b.contains(s),
                        bodyScrolled: b.scrollTop > 0,
                        topBefore,
                        topAfter: s.getBoundingClientRect().top,
                    };
                }"""
            )
            self.assertFalse(cmd_metrics["inBody"])
            self.assertTrue(cmd_metrics["bodyScrolled"])
            self.assertAlmostEqual(cmd_metrics["topBefore"], cmd_metrics["topAfter"], delta=0.5)
            page.evaluate("() => document.getElementById('commandDialog').close()")

            self.assertEqual(errors, [])
        finally:
            ctx.close()

    def test_close_x_no_submit_and_form_submit_works(self) -> None:
        ctx, page, errors = self._new_page("mint")
        try:
            for dlg_id, form_id, save_sel in (
                ("piOptions", "piForm", "#piSave"),
                ("dialog", "form", "#saveChat"),
            ):
                page.evaluate(
                    """(fid) => {
                        window.__submitted = 0;
                        const form = document.getElementById(fid);
                        form.addEventListener('submit', (e) => { e.preventDefault(); window.__submitted += 1; }, { once: false });
                    }""",
                    form_id,
                )
                page.evaluate("(id) => document.getElementById(id).showModal()", dlg_id)
                page.locator(f"#{dlg_id} .warp-dlg-x").click()
                self.assertFalse(page.evaluate("(id) => document.getElementById(id).open", dlg_id))
                self.assertEqual(page.evaluate("() => window.__submitted"), 0, f"#{dlg_id} × must not submit form")

                page.evaluate("(id) => document.getElementById(id).showModal()", dlg_id)
                page.locator(save_sel).click()
                self.assertEqual(page.evaluate("() => window.__submitted"), 1, f"#{dlg_id} save button must fire submit")
                page.evaluate("(id) => document.getElementById(id).close()", dlg_id)

            self.assertEqual(errors, [])
        finally:
            ctx.close()

    def test_idempotence_late_adoption_palette_footer_and_themes(self) -> None:
        ctx, page, errors = self._new_page("mint", reduced_motion=True)
        try:
            # Late-appended nodes into upgraded dialogs are adopted into .warp-dlg-body
            late_ok = page.evaluate(
                """() => {
                    const sa = document.getElementById('sessionActions');
                    const btn = document.createElement('button');
                    btn.id = 'openGoldenBtn';
                    btn.textContent = 'Golden snapshots';
                    sa.querySelector('footer').before(btn);

                    const prefs = document.getElementById('preferences');
                    const row = document.createElement('label');
                    row.id = 'lateAlertRow';
                    row.textContent = 'Sound alerts';
                    prefs.append(row);
                    return true;
                }"""
            )
            self.assertTrue(late_ok)
            page.wait_for_timeout(50)
            self.assertTrue(page.evaluate("() => document.querySelector('#sessionActions .warp-dlg-body').contains(document.getElementById('openGoldenBtn'))"))
            self.assertTrue(page.evaluate("() => document.querySelector('#preferences .warp-dlg-body').contains(document.getElementById('lateAlertRow'))"))

            # Palette standalone Done button wrapped in sticky footer
            self.assertTrue(page.evaluate("() => document.querySelector('#paletteDialog .warp-dlg-foot').contains(document.getElementById('paletteDone'))"))

            # Engine dialog adopts existing .engineTitle without duplicate X buttons
            self.assertEqual(page.evaluate("() => document.querySelectorAll('#engineDialog .warp-dlg-head button').length"), 1)

            # Preferences dialog adopts #prefTitle (ID, matching index.html) without duplicate empty header or X
            self.assertEqual(page.evaluate("() => document.querySelectorAll('#preferences .warp-dlg-head').length"), 1)
            self.assertEqual(page.evaluate("() => document.querySelectorAll('#preferences .warp-dlg-head-minimal').length"), 0)
            self.assertEqual(page.evaluate("() => document.querySelectorAll('#preferences .warp-dlg-head button').length"), 1)

            # Structural fallback adopts generic header div containing h2 + close button
            struct_ok = page.evaluate(
                """() => {
                    const d = document.createElement('dialog');
                    d.id = 'structHeadDialog';
                    const h = document.createElement('div');
                    h.className = 'customRow';
                    const t = document.createElement('h2');
                    t.textContent = 'Custom header';
                    const x = document.createElement('button');
                    x.type = 'button';
                    x.setAttribute('aria-label', 'Close dialog');
                    x.textContent = '✕';
                    h.append(t, x);
                    const p = document.createElement('p');
                    p.textContent = 'Body content';
                    d.append(h, p);
                    document.body.append(d);
                    d.showModal();
                    const res = {
                        heads: d.querySelectorAll('.warp-dlg-head').length,
                        minimal: d.querySelectorAll('.warp-dlg-head-minimal').length,
                        closeBtns: d.querySelectorAll('.warp-dlg-head button').length,
                        adopted: h.classList.contains('warp-dlg-head'),
                    };
                    d.close();
                    d.remove();
                    return res;
                }"""
            )
            self.assertEqual(struct_ok, {"heads": 1, "minimal": 0, "closeBtns": 1, "adopted": True})

            # Re-running upgradeAll / upgradeDialog is completely idempotent
            page.evaluate("() => { window.warpDialogsUx.upgradeAll(); window.warpDialogsUx.upgradeDialog(document.getElementById('piOptions')); }")
            for dlg_id in ("piOptions", "dialog", "sessionActions", "engineDialog", "paletteDialog"):
                counts = page.evaluate(
                    """(id) => {
                        const d = document.getElementById(id);
                        return {
                            heads: d.querySelectorAll('.warp-dlg-head').length,
                            bodies: d.querySelectorAll('.warp-dlg-body').length,
                            foots: d.querySelectorAll('.warp-dlg-foot').length,
                        };
                    }""",
                    dlg_id,
                )
                self.assertEqual(counts, {"heads": 1, "bodies": 1, "foots": 1}, f"Duplicate zones in #{dlg_id}: {counts}")

            # Verify no errors across clay & mint and reduced-motion disables open animation
            for theme in ("clay", "mint"):
                page.evaluate("(t) => { document.documentElement.dataset.theme = t; }", theme)
                page.evaluate("() => document.getElementById('piOptions').showModal()")
                anim = page.evaluate("() => getComputedStyle(document.getElementById('piOptions')).animationName")
                self.assertEqual(anim, "none")
                page.evaluate("() => document.getElementById('piOptions').close()")

            self.assertEqual(errors, [])
        finally:
            ctx.close()

    def test_real_app_popovers_and_dialogs_regression(self) -> None:
        """Regression tests against the real assembled WarpDrive61 UI HTML (no GPU/LLM)."""
        import sys
        import tempfile

        moe_dir = str(Path(__file__).resolve().parent)
        if moe_dir not in sys.path:
            sys.path.insert(0, moe_dir)
        import server as warp_server

        html = (UI_DIR / "index.html").read_text(encoding="utf8")
        panel = (UI_DIR / "work.html").read_text(encoding="utf8")
        css = (UI_DIR / "work.css").read_text(encoding="utf8")
        js = (UI_DIR / "work.js").read_text(encoding="utf8").replace("__CONTROL__", "test-token")
        js += "\n;\n" + (UI_DIR / "workspace.js").read_text(encoding="utf8")
        js += "\n;\n" + warp_server.ui_bundle("studio")
        css += "\n" + warp_server.ui_bundle("studio", "css")
        for ext_name in (
            "annotator",
            "chat_ext",
            "chat_visuals",
            "work_queue_snaps",
            "power_tools",
            "project_hub",
            "work_skills",
            "dialogs_ux",
            "shot_inspector",
            "brand_signature",
            "ui_polish",
        ):
            ext_css = UI_DIR / f"{ext_name}.css"
            ext_js = UI_DIR / f"{ext_name}.js"
            if ext_css.is_file():
                css += "\n" + ext_css.read_text(encoding="utf8")
            if ext_js.is_file():
                js += "\n;\n" + ext_js.read_text(encoding="utf8")
        css += "\n" + (UI_DIR / "assets/terminal.css").read_text(encoding="utf8")
        html = html.replace("</head>", "<style>" + css + "</style></head>", 1)
        html = html.replace(
            "</script></body></html>",
            "</script>" + panel + "<script>" + js + "</script></body></html>",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            app_html = Path(tmpdir) / "app.html"
            app_html.write_text(html, encoding="utf8")

            for vp_w, vp_h in ((1280, 800), (320, 640)):
                ctx, page, errors = self._new_page("mint", width=vp_w, height=vp_h)
                try:
                    page.route(
                        "**/health",
                        lambda r: r.fulfill(
                            status=200,
                            content_type="application/json",
                            body='{"status":"ready","model":"TestModel","context":32768,"nativeVision":false,"changing":false,"working":false}',
                        ),
                    )
                    page.route(
                        "**/v1/**",
                        lambda r: r.fulfill(
                            status=200,
                            content_type="application/json",
                            body='{"data":[]}',
                        ),
                    )
                    page.route(
                        "**/projects**",
                        lambda r: r.fulfill(
                            status=200,
                            content_type="application/json",
                            body='{"projects":[]}',
                        ),
                    )
                    page.route(
                        "**/studio-assets/**",
                        lambda r: r.fulfill(
                            status=200,
                            content_type="application/javascript",
                            body="",
                        ),
                    )
                    page.goto(app_html.as_uri(), wait_until="domcontentloaded")
                    page.wait_for_timeout(250)

                    # 1. Preferences dialog: exactly 1 visible close button, no empty duplicate header
                    prefs = page.evaluate(
                        """() => {
                            const d = document.getElementById('preferences');
                            d.showModal();
                            const closeBtns = [...d.querySelectorAll('button')].filter(b => {
                                const cs = getComputedStyle(b);
                                if (cs.display === 'none' || cs.visibility === 'hidden') return false;
                                return /close/i.test(b.getAttribute('aria-label') || '') ||
                                    /^[×✕✖]$/.test((b.textContent || '').trim()) ||
                                    b.classList.contains('warp-dlg-x') ||
                                    b.classList.contains('warp-dlg-x-native');
                            });
                            const res = {
                                heads: d.querySelectorAll('.warp-dlg-head').length,
                                minimalHeads: d.querySelectorAll('.warp-dlg-head-minimal').length,
                                prefTitleAdopted: document.getElementById('prefTitle').classList.contains('warp-dlg-head'),
                                closeCount: closeBtns.length,
                            };
                            d.close();
                            return res;
                        }"""
                    )
                    self.assertEqual(prefs["heads"], 1, f"({vp_w}x{vp_h}) #preferences heads: {prefs}")
                    self.assertEqual(prefs["minimalHeads"], 0, f"({vp_w}x{vp_h}) #preferences empty header: {prefs}")
                    self.assertTrue(prefs["prefTitleAdopted"], f"({vp_w}x{vp_h}) #prefTitle not adopted: {prefs}")
                    self.assertEqual(prefs["closeCount"], 1, f"({vp_w}x{vp_h}) #preferences close buttons: {prefs}")

                    # 2. #chatPresetMenu: zero horizontal overflow & no child clipped past right border
                    page.click("#chatPresetBtn")
                    page.wait_for_timeout(150)
                    preset = page.evaluate(
                        """() => {
                            const menu = document.getElementById('chatPresetMenu');
                            const mr = menu.getBoundingClientRect();
                            const overflowing = [];
                            for (const el of menu.querySelectorAll('*')) {
                                const er = el.getBoundingClientRect();
                                if (er.width > 0 && er.right > mr.right + 0.5) {
                                    overflowing.push({ tag: el.tagName, cls: el.className, over: +(er.right - mr.right).toFixed(1) });
                                }
                            }
                            const descs = [...menu.querySelectorAll('.preset-select small')].map(s => getComputedStyle(s).whiteSpace);
                            const out = {
                                open: menu.matches(':popover-open'),
                                scrollW: menu.scrollWidth,
                                clientW: menu.clientWidth,
                                overflowing,
                                descs,
                                count: menu.querySelectorAll('.preset-item').length,
                            };
                            menu.hidePopover();
                            return out;
                        }"""
                    )
                    self.assertTrue(preset["open"], f"({vp_w}x{vp_h}) #chatPresetMenu did not open")
                    self.assertGreater(preset["count"], 0, f"({vp_w}x{vp_h}) #chatPresetMenu empty")
                    self.assertLessEqual(
                        preset["scrollW"],
                        preset["clientW"],
                        f"({vp_w}x{vp_h}) #chatPresetMenu horizontal overflow: {preset}",
                    )
                    self.assertEqual(
                        preset["overflowing"],
                        [],
                        f"({vp_w}x{vp_h}) #chatPresetMenu children extend past right border: {preset}",
                    )
                    self.assertTrue(
                        all(ws == "normal" for ws in preset["descs"]),
                        f"({vp_w}x{vp_h}) preset descriptions should wrap: {preset['descs']}",
                    )

                    # 3. #dialog ("Chat settings") at 1280x800: 1 close button & budgetHint fully visible
                    if vp_w == 1280 and vp_h == 800:
                        chat_dlg = page.evaluate(
                            """() => {
                                document.getElementById('prefs').click();
                                const d = document.getElementById('dialog');
                                const body = d.querySelector('.warp-dlg-body');
                                const foot = d.querySelector('.warp-dlg-foot');
                                const saveBtn = foot.querySelector('button.primary');
                                const hint = document.getElementById('budgetHint');
                                const sysLabel = d.querySelector('label[for="sys"]');
                                const sysInput = document.getElementById('sys');
                                const maxLabel = d.querySelector('label[for="max"]');
                                const maxInput = document.getElementById('max');
                                const thinkLabel = document.getElementById('manualThinking').closest('label');
                                const dr = d.getBoundingClientRect();
                                const br = body.getBoundingClientRect();
                                const fr = foot.getBoundingClientRect();
                                const sr = saveBtn.getBoundingClientRect();
                                const hr = hint.getBoundingClientRect();
                                const footStyle = getComputedStyle(foot);
                                const res = {
                                    closeCount: d.querySelectorAll('.warp-dlg-head button').length,
                                    hintTop: hr.top,
                                    hintBottom: hr.bottom,
                                    bodyTop: br.top,
                                    bodyBottom: br.bottom,
                                    bodyPadBottom: getComputedStyle(body).paddingBottom,
                                    footPadBottom: parseFloat(footStyle.paddingBottom),
                                    footPadRight: parseFloat(footStyle.paddingRight),
                                    saveClearBottom: dr.bottom - sr.bottom,
                                    saveClearRight: dr.right - sr.right,
                                    sysLabelGap: sysInput.getBoundingClientRect().top - sysLabel.getBoundingClientRect().bottom,
                                    maxLabelGap: maxInput.getBoundingClientRect().top - maxLabel.getBoundingClientRect().bottom,
                                    thinkGapAbove: thinkLabel.getBoundingClientRect().top - maxInput.getBoundingClientRect().bottom,
                                    hintText: hint.textContent,
                                };
                                d.close();
                                return res;
                            }"""
                        )
                        self.assertEqual(chat_dlg["closeCount"], 1)
                        self.assertEqual(chat_dlg["bodyPadBottom"], "24px")
                        self.assertGreaterEqual(chat_dlg["footPadBottom"], 16, f"footer padding-bottom too tight: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["footPadRight"], 20, f"footer padding-right too tight: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["saveClearBottom"], 16, f"Save button too close to bottom edge: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["saveClearRight"], 16, f"Save button too close to right edge: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["sysLabelGap"], 6, f"sys label-to-input gap too tight: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["maxLabelGap"], 6, f"max label-to-input gap too tight: {chat_dlg}")
                        self.assertGreaterEqual(chat_dlg["thinkGapAbove"], 10, f"Enable thinking hugs input above: {chat_dlg}")
                        self.assertIn("Up to", chat_dlg["hintText"])
                        self.assertGreaterEqual(chat_dlg["hintTop"], chat_dlg["bodyTop"])
                        self.assertLessEqual(
                            chat_dlg["hintBottom"],
                            chat_dlg["bodyBottom"] + 0.5,
                            f"#budgetHint clipped inside #dialog at 1280x800: {chat_dlg}",
                        )

                        # 4. Empty-chat Focus mode (body.empty.zen): composer stays centered with zero overlap against #zenExit
                        zen = page.evaluate(
                            """() => {
                                document.body.classList.add('empty', 'zen');
                                const composer = document.getElementById('composer').getBoundingClientRect();
                                const exitBtn = document.getElementById('zenExit').getBoundingClientRect();
                                const res = {
                                    composerTop: composer.top,
                                    composerBottom: composer.bottom,
                                    exitTop: exitBtn.top,
                                    exitBottom: exitBtn.bottom,
                                    viewportH: window.innerHeight,
                                };
                                document.body.classList.remove('zen');
                                return res;
                            }"""
                        )
                        self.assertGreaterEqual(
                            zen["composerTop"],
                            zen["exitBottom"] + 40,
                            f"Empty focus mode #composer overlaps/crowds #zenExit: {zen}",
                        )

                        # 5. Work sidebar #sessionList has zero left vertical neon bars on chosen project or active thread
                        sidebar_bar = page.evaluate(
                            """() => {
                                const list = document.getElementById('sessionList');
                                if (!list) return null;
                                const probe = document.createElement('div');
                                probe.className = 'projectLine chosen';
                                const main = document.createElement('button');
                                main.type = 'button';
                                main.className = 'projectMain chosen';
                                main.textContent = 'Probe';
                                const tl = document.createElement('div');
                                tl.className = 'threadList';
                                const ti = document.createElement('div');
                                ti.className = 'threadItem active';
                                const tm = document.createElement('button');
                                tm.type = 'button';
                                tm.className = 'threadMain';
                                tm.textContent = 'Thread';
                                ti.append(tm);
                                tl.append(ti);
                                probe.append(main, tl);
                                list.append(probe);
                                const mainBeforeWithThread = getComputedStyle(main, '::before');
                                const tiBefore = getComputedStyle(ti, '::before');
                                const mainContent = mainBeforeWithThread.content;
                                const mainDisplay = mainBeforeWithThread.display;
                                const tiContent = tiBefore.content;
                                const tiDisplay = tiBefore.display;
                                ti.classList.remove('active');
                                const mainBeforeAlone = getComputedStyle(main, '::before');
                                const mainAloneContent = mainBeforeAlone.content;
                                const mainAloneDisplay = mainBeforeAlone.display;
                                const chosenPadLeft = getComputedStyle(main).paddingLeft;
                                main.classList.remove('chosen');
                                const inactivePadLeft = getComputedStyle(main).paddingLeft;
                                const res = {
                                    mainContent,
                                    mainDisplay,
                                    mainAloneContent,
                                    mainAloneDisplay,
                                    tiContent,
                                    tiDisplay,
                                    chosenPadLeft,
                                    inactivePadLeft,
                                };
                                probe.remove();
                                return res;
                            }"""
                        )
                        if sidebar_bar is not None:
                            self.assertEqual(sidebar_bar["mainContent"], "none", f"Project neon bar still present: {sidebar_bar}")
                            self.assertEqual(sidebar_bar["mainAloneContent"], "none", f"Standalone chosen project neon bar still present: {sidebar_bar}")
                            self.assertEqual(sidebar_bar["tiContent"], "none", f"Thread neon bar still present: {sidebar_bar}")
                            self.assertEqual(sidebar_bar["chosenPadLeft"], sidebar_bar["inactivePadLeft"], f"Project padding-left shifts when chosen: {sidebar_bar}")

                        # Audit every single dialog in the real app for <= 1 header close button
                        all_dlgs = page.evaluate(
                            """() => [...document.querySelectorAll('dialog')].map(d => {
                                const btns = [...d.querySelectorAll('button')].filter(b =>
                                    /close/i.test(b.getAttribute('aria-label') || '') ||
                                    /^[×✕✖]$/.test((b.textContent || '').trim()) ||
                                    b.classList.contains('warp-dlg-x') ||
                                    b.classList.contains('warp-dlg-x-native')
                                );
                                return { id: d.id, closeCount: btns.length };
                            })"""
                        )
                        for entry in all_dlgs:
                            self.assertLessEqual(
                                entry["closeCount"],
                                1,
                                f"Dialog #{entry['id']} has duplicate close buttons: {entry}",
                            )

                        # Switch across all 6 dark & light themes with zero errors
                        for theme in ("mint", "iris", "ember", "paper", "sage", "clay"):
                            page.evaluate("(t) => { document.documentElement.dataset.theme = t; }", theme)
                            page.evaluate("() => document.getElementById('dialog').showModal()")
                            page.evaluate("() => document.getElementById('dialog').close()")

                    self.assertEqual(errors, [], f"({vp_w}x{vp_h}) unexpected console/page errors: {errors}")
                finally:
                    ctx.close()


if __name__ == "__main__":
    unittest.main()
