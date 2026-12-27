"""Playwright UI tests for WarpDrive61 Work Mode Skills, Starter Templates & Artifacts."""

import functools
import http.server
import json
import os
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False

UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")

HARNESS_HTML = r"""<!doctype html>
<html lang="en" data-theme="__THEME__">
<head>
<meta charset="utf-8">
<title>WarpDrive61 Skills Harness</title>
<style>
  :root[data-theme="mint"]{--base:#101318;--rail:#0c0e12;--panel:#151a22;--raised:#1b222c;--hover:#232c38;--line:#2d3746;--ink:#edf1f5;--muted:#93a0b0;--accent:#78f5d0;--selected:#18332f;--edge:#498174;--onAccent:#0c2620;--mono:ui-monospace,Consolas,monospace;--theme-base:#101318;--theme-rail:#0c0e12;--theme-panel:#151a22;--theme-line:#2d3746;--theme-ink:#edf1f5;--theme-muted:#93a0b0}
  :root[data-theme="clay"]{--base:#fcf4ea;--rail:#f4e6d8;--panel:#fffaf4;--raised:#fffdf9;--hover:#f2e1d0;--line:#deccbc;--ink:#38281f;--muted:#735847;--accent:#a53f26;--selected:#f4dfd5;--edge:#c58d7c;--onAccent:#fffaf4;--mono:ui-monospace,Consolas,monospace;--theme-base:#fcf4ea;--theme-rail:#f4e6d8;--theme-panel:#fffaf4;--theme-line:#deccbc;--theme-ink:#38281f;--theme-muted:#735847}
  body{margin:0;background:var(--base);color:var(--ink);font-family:system-ui,sans-serif;padding:20px}
  #workDock{position:relative;max-width:760px;margin:40px auto 0}
  #workComposer{border:1px solid var(--line);border-radius:16px;background:var(--panel)}
  #workPrompt{width:100%;box-sizing:border-box;padding:12px 14px;border:0;background:transparent;color:var(--ink);font-size:14px;outline:0}
  .workTools{display:flex;align-items:center;gap:6px;padding:6px 10px}
  #workTurns{max-width:760px;margin:20px auto}
  .byline{font-size:12px;color:var(--muted);margin-bottom:6px}
  .piActions{display:flex;gap:8px;margin-top:8px}
  #landing{text-align:center;max-width:560px;margin:0 auto 24px}
  .hubDialog,.hubDrawer{background:var(--panel);color:var(--ink);border:1px solid var(--line);padding:16px;width:min(520px,94vw)}
  .hubTabs{display:flex;gap:6px;margin-bottom:12px;border-bottom:1px solid var(--line);padding-bottom:6px}
  .hubTab{background:transparent;border:0;color:var(--muted);cursor:pointer;padding:4px 8px}
  .hubTab[aria-selected="true"]{color:var(--accent);font-weight:600}
</style>
<link rel="stylesheet" href="/work_skills.css">
</head>
<body>
<div id="landing">
  <h1>Work with Pi</h1>
  <p>Open a trusted folder to start.</p>
  <div><button id="pickStart" type="button">Open folder</button> <button id="emptyStart" type="button">Start empty</button></div>
  <div id="recentWork" hidden></div>
</div>

<div id="workTurns">
  <article id="sampleTurn">
    <div class="byline">Pi · Build <small>4s</small></div>
    <div class="result">Generated your slides and report.</div>
    <div class="piActions"><button type="button">Copy</button></div>
  </article>
</div>

<div id="workDock">
  <div id="mentionMenu" hidden></div>
  <div id="workComposer">
    <div id="workRefs" hidden></div>
    <textarea id="workPrompt" rows="2" placeholder="Describe a task..."></textarea>
    <div class="workTools">
      <button id="workAttach" type="button">Attach</button>
      <button id="workToolsButton" type="button">Tools</button>
      <div id="workToolsMenu" popover>
        <button id="toggleDirector" type="button">Guided workflow</button>
      </div>
      <button id="workSend" type="button">Run</button>
    </div>
  </div>
</div>

<dialog id="projectDrawer" class="hubDrawer">
  <div class="hubHead"><h2 id="hubDrawerTitle">Demo Project</h2></div>
  <div class="hubTabs" role="tablist">
    <button type="button" class="hubTab" id="hubTab-overview" role="tab" aria-selected="true">Overview</button>
    <button type="button" class="hubTab" id="hubTab-memory" role="tab" aria-selected="false">Memory</button>
  </div>
  <div class="hubBody" id="hubDrawerBody">
    <div class="hubTabPane" id="hubPane-overview">Overview pane</div>
    <div class="hubTabPane" id="hubPane-memory" hidden>Memory pane</div>
  </div>
</dialog>

<script>
  window.__calls = [];
  window.__openedDrafts = [];
  window.__toasts = [];
  window.__stateUpdates = [];

  const mockSkills = [
    {
      slug: 'slides',
      name: 'Presentation Deck',
      description: 'Create clean PowerPoint decks with python-pptx.',
      source: 'builtin',
      editable: false,
      hasScripts: true,
      hasReferences: false,
      tags: ['pptx', 'deck'],
    },
    {
      slug: 'rrra-slides',
      name: 'RRRA Editorial Slides',
      description: 'Light-canvas editorial research talk decks with PNG checks.',
      source: 'external',
      editable: false,
      hasScripts: true,
      hasReferences: true,
      tags: ['pptx', 'editorial'],
    },
    {
      slug: 'cs-lab-report-writer',
      name: 'CS Lab Report Writer',
      description: 'Concept-rich academic lab report and study guide.',
      source: 'external',
      editable: false,
      hasScripts: false,
      hasReferences: true,
      tags: ['docx', 'pdf', 'report'],
    },
    {
      slug: 'my-notes',
      name: 'My Custom Notes',
      description: 'Concise engineering memo format.',
      source: 'custom',
      editable: true,
      hasScripts: false,
      hasReferences: false,
      tags: ['memo'],
    },
  ];

  const mockProject = {
    id: 'proj1234',
    name: 'Demo Project',
    revision: 3,
    files: ['deck.pptx', 'paper.tex', 'template.docx', 'src/main.py'],
    changes: [
      { path: 'deck.pptx', status: 'modified' },
      { path: 'report.docx', status: 'added' },
      { path: 'summary.pdf', status: 'added' },
      { path: 'metrics.xlsx', status: 'added' },
    ],
  };

  let mockPinned = ['slides'];
  let mockStyleRef = '';

  async function mockAsk(action, body) {
    window.__calls.push({ action, body });
    if (action === 'skills_list') {
      return { skills: mockSkills.slice(), pinned: mockPinned.slice(), styleRef: mockStyleRef };
    }
    if (action === 'skill_get') {
      const found = mockSkills.find(s => s.slug === body.slug) || mockSkills[0];
      return {
        skill: {
          ...found,
          body: '# ' + found.name + '\n\nFollow editorial typography and clean layouts.',
          dir: '/skills/' + found.slug,
          scripts: found.hasScripts ? ['render.py'] : [],
          references: found.hasReferences ? ['guide.md'] : [],
        },
      };
    }
    if (action === 'skill_save') {
      const entry = {
        slug: body.slug,
        name: body.name,
        description: body.description,
        source: 'custom',
        editable: true,
        hasScripts: false,
        hasReferences: false,
        tags: [],
      };
      const idx = mockSkills.findIndex(s => s.slug === body.slug);
      if (idx >= 0) mockSkills[idx] = entry;
      else mockSkills.push(entry);
      return { ok: true, skill: { ...entry, body: body.body }, skills: mockSkills.slice() };
    }
    if (action === 'skill_delete') {
      const idx = mockSkills.findIndex(s => s.slug === body.slug);
      if (idx >= 0) mockSkills.splice(idx, 1);
      return { ok: true, skills: mockSkills.slice() };
    }
    if (action === 'project_skills_set') {
      mockPinned = Array.isArray(body.pinned) ? body.pinned.slice() : [];
      mockStyleRef = body.styleRef || '';
      return { project: { ...mockProject, pinnedSkills: mockPinned, styleRef: mockStyleRef } };
    }
    if (action === 'templates_list') {
      return {
        templates: [
          { id: 'ieee-paper', title: 'IEEE Paper', subtitle: 'Two-column LaTeX draft', kind: 'paper', defaultSkills: [] },
          { id: 'animated-deck', title: 'Animated Deck', subtitle: 'Editorial PPTX deck', kind: 'deck', defaultSkills: ['rrra-slides'] },
          { id: 'lab-report', title: 'Lab Report', subtitle: 'CS lab report scaffold', kind: 'report', defaultSkills: ['cs-lab-report-writer'] },
          { id: 'data-analysis', title: 'Data Analysis', subtitle: 'Notebook & summary workbook', kind: 'data', defaultSkills: [] },
        ],
      };
    }
    if (action === 'template_create') {
      return { project: { ...mockProject, id: 'tpl-' + body.templateId, name: 'New ' + body.templateId } };
    }
    if (action === 'open_artifact') {
      return { ok: true, opened: body.path };
    }
    return { ok: true };
  }

  window.__mockProject = mockProject;
  window.__warpAsk = mockAsk;
</script>
<script src="/work_skills.js"></script>
<script>
  window.warpSkillsUi.init({
    ask: window.__warpAsk,
    getProject: () => window.__mockProject,
    onState: (data) => window.__stateUpdates.push(data),
    openDraft: (path) => window.__openedDrafts.push(path),
    toast: (msg) => window.__toasts.push(msg),
  });
  window.warpSkillsUi.onState(window.__mockProject, window.__mockProject.id);
</script>
</body>
</html>
"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path.startswith("/harness"):
            theme = "clay" if "theme=clay" in self.path else "mint"
            html = HARNESS_HTML.replace("__THEME__", theme).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path.startswith("/preview/"):
            data = b"mock-artifact-bytes"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()


@unittest.skipUnless(HAS_PLAYWRIGHT, "playwright not installed")
class WorkSkillsUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = functools.partial(_QuietHandler, directory=UI_DIR)
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.pw = sync_playwright().start()
        cls.browser = cls.pw.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--disable-gpu"],
        )

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def _open_theme(self, theme):
        page = self.browser.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
        page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
        page.goto(f"http://127.0.0.1:{self.port}/harness?theme={theme}", wait_until="networkidle")
        return page, errors

    def _run_full_flow(self, theme):
        page, errors = self._open_theme(theme)
        try:
            # Verify no extra buttons added to #workComposer .workTools
            tool_btn_ids = page.eval_on_selector_all(
                "#workComposer .workTools > button",
                "els => els.map(e => e.id)"
            )
            self.assertEqual(tool_btn_ids, ["workAttach", "workToolsButton", "workSend"])
            # Subtle Skills… item lives inside #workToolsMenu
            self.assertTrue(page.locator("#workToolsSkillsBtn").count() == 1)

            # 1. Slash autocomplete: /rrra -> Enter selects rrra-slides -> chip -> remove
            ta = page.locator("#workPrompt")
            ta.click()
            ta.fill("/rrra")
            ta.dispatch_event("input")
            page.wait_for_selector("#skillMenu:not([hidden])")
            items = page.locator("#skillMenu .skillMenuItem")
            self.assertEqual(items.count(), 1)
            self.assertIn("rrra-slides", items.first.text_content())
            self.assertIn("Imported", items.first.text_content())

            ta.press("Enter")
            self.assertTrue(page.locator("#skillMenu").is_hidden())
            self.assertEqual(ta.input_value(), "")
            self.assertEqual(page.evaluate("() => window.warpSkillsUi.getActiveSkills()"), ["rrra-slides"])
            self.assertTrue(page.locator("#workSkillBar").is_visible())
            self.assertIn("rrra-slides", page.locator("#workSkillBar .skillChip").first.text_content())

            # Adding a second skill works; a third is blocked by max 2 limit
            ta.fill("make notes /slides")
            ta.dispatch_event("input")
            page.wait_for_selector("#skillMenu:not([hidden])")
            ta.press("Enter")
            self.assertEqual(page.evaluate("() => window.warpSkillsUi.getActiveSkills()"), ["rrra-slides", "slides"])

            ta.fill("also /my-notes")
            ta.dispatch_event("input")
            page.wait_for_selector("#skillMenu:not([hidden])")
            ta.press("Enter")
            self.assertEqual(len(page.evaluate("() => window.warpSkillsUi.getActiveSkills()")), 2)

            # Removing first chip via × button
            page.locator("#workSkillBar .skillChipRemove").first.click()
            self.assertEqual(page.evaluate("() => window.warpSkillsUi.getActiveSkills()"), ["slides"])
            page.evaluate("() => window.warpSkillsUi.clearActiveSkills()")
            self.assertTrue(page.locator("#workSkillBar").is_hidden())

            # 2. Landing starter templates strip
            chips = page.locator("#landingTemplates .templateChip")
            self.assertEqual(chips.count(), 4)
            labels = [chips.nth(i).text_content().strip() for i in range(4)]
            self.assertEqual(labels, ["IEEE Paper", "Animated Deck", "Lab Report", "Data Analysis"])
            chips.nth(1).click()
            page.wait_for_function("() => window.__calls.some(c => c.action === 'template_create')")
            tpl_calls = page.evaluate("() => window.__calls.filter(c => c.action === 'template_create')")
            self.assertEqual(tpl_calls[0]["body"]["templateId"], "animated-deck")

            # 3. Skills manager inside #projectDrawer
            page.evaluate("() => window.warpSkillsUi.openSkillsManager()")
            page.wait_for_selector("#projectDrawer[open]")
            self.assertEqual(page.locator("#hubTab-skills").get_attribute("aria-selected"), "true")
            page.wait_for_selector("#skillsLibraryList .skillsListRow")

            # Lists built-in + imported + custom (4 skills)
            self.assertEqual(page.locator("#skillsLibraryList .skillsListRow").count(), 4)

            # Toggle pinned skill
            page.locator(".skillPinChip[data-slug='rrra-slides']").click()
            page.wait_for_function("() => window.__calls.some(c => c.action === 'project_skills_set')")
            pin_call = page.evaluate("() => window.__calls.filter(c => c.action === 'project_skills_set').at(-1)")
            self.assertIn("rrra-slides", pin_call["body"]["pinned"])

            # Set styleRef
            page.locator("#skillStyleRef").select_option("deck.pptx")
            page.wait_for_function("() => window.__calls.filter(c => c.action === 'project_skills_set').some(c => c.body.styleRef === 'deck.pptx')")

            # Create a custom skill
            page.locator("#newCustomSkillBtn").click()
            page.locator("#skillEditSlug").fill("ieee-draft")
            page.locator("#skillEditName").fill("IEEE Draft Style")
            page.locator("#skillEditDesc").fill("Compact two-column LaTeX conventions")
            page.locator("#skillEditBody").fill("# IEEE Draft\nUse IEEEtran class.")
            page.locator("#skillEditorForm button[type='submit']").click()
            page.wait_for_function("() => window.__calls.some(c => c.action === 'skill_save')")
            save_call = page.evaluate("() => window.__calls.filter(c => c.action === 'skill_save').at(-1)")
            self.assertEqual(save_call["body"]["slug"], "ieee-draft")
            page.wait_for_selector("#skillsLibraryList .skillsListRow[data-slug='ieee-draft']")

            # Close drawer cleanly
            page.evaluate("() => document.getElementById('projectDrawer').close()")

            # 4. Turn artifacts & whisper skill badge
            page.evaluate("""() => {
              const turn = {
                settings: { mode: 'build', skills: ['rrra-slides'] },
                artifacts: ['deck.pptx', 'report.docx', 'summary.pdf', 'metrics.xlsx'],
              };
              window.warpSkillsUi.renderTurnArtifacts(turn, document.getElementById('sampleTurn'), window.__mockProject);
            }""")
            self.assertIn("Skill · rrra-slides", page.locator("#sampleTurn .turnSkillBadge").text_content())
            art_items = page.locator("#sampleTurn .artifactItem")
            self.assertEqual(art_items.count(), 4)
            # Check Preview, Open app ↗, Download buttons exist and fire expected hooks
            first_item = art_items.first
            self.assertIn("PPTX", first_item.locator(".artifactExtBadge").text_content())
            first_item.get_by_role("button", name="Preview").click()
            self.assertEqual(page.evaluate("() => window.__openedDrafts"), ["deck.pptx"])
            first_item.get_by_role("button", name="Open app ↗").click()
            page.wait_for_function("() => window.__calls.some(c => c.action === 'open_artifact')")
            open_call = page.evaluate("() => window.__calls.filter(c => c.action === 'open_artifact').at(-1)")
            self.assertEqual(open_call["body"], {"id": "proj1234", "path": "deck.pptx"})
            self.assertTrue(first_item.get_by_role("button", name="Download").is_visible())

            self.assertEqual(errors, [], f"Unexpected browser errors in {theme} theme: {errors}")
        finally:
            page.close()

    def test_clay_theme_full_flow(self):
        self._run_full_flow("clay")

    def test_mint_theme_full_flow(self):
        self._run_full_flow("mint")

    def test_standalone_modal_fallback(self):
        page, errors = self._open_theme("clay")
        try:
            # Remove #projectDrawer to verify #skillsModal fallback
            page.evaluate("() => document.getElementById('projectDrawer').remove()")
            page.evaluate("() => window.warpSkillsUi.openSkillsManager()")
            page.wait_for_selector("#skillsModal[open]")
            page.wait_for_selector("#skillsLibraryList .skillsListRow")
            self.assertEqual(page.locator("#skillsLibraryList .skillsListRow").count(), 4)
            # Delete custom skill
            page.locator("#skillsLibraryList .skillsListRow[data-slug='my-notes']").click()
            page.wait_for_selector(".skillsDetailCard button.danger")
            page.locator(".skillsDetailCard button.danger").click()
            page.wait_for_function("() => window.__calls.some(c => c.action === 'skill_delete')")
            self.assertEqual(errors, [])
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()
