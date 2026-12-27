"""Isolated unit tests for WarpDrive61 Chat Mode Feature Pack (ui/chat_ext.js & ui/chat_ext.css)."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JS_PATH = ROOT / "ui" / "chat_ext.js"
CSS_PATH = ROOT / "ui" / "chat_ext.css"


def run_node(script: str) -> dict:
    """Execute a Node snippet with ui/chat_ext.js loaded and return parsed JSON stdout."""
    js_lit = json.dumps(str(JS_PATH))
    full = f"const ext = require({js_lit});\n{script}\n"
    proc = subprocess.run(
        ["node", "-e", full],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=15,
    )
    return json.loads(proc.stdout)


class TestChatExtSyntaxAndAssets(unittest.TestCase):
    def test_files_exist(self) -> None:
        self.assertTrue(JS_PATH.is_file(), "ui/chat_ext.js missing")
        self.assertTrue(CSS_PATH.is_file(), "ui/chat_ext.css missing")

    def test_node_syntax_check(self) -> None:
        proc = subprocess.run(
            ["node", "--check", str(JS_PATH)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_css_contains_core_selectors_and_no_cdn(self) -> None:
        css = CSS_PATH.read_text(encoding="utf-8")
        for selector in (
            "#chatQueueBar",
            "#chatQueueBtn",
            "#chatBranchBar",
            ".warp-math",
            ".warp-math-block",
            ".warp-mermaid-wrap",
            "#studioSendToChat",
            "#chatPresetBtn",
            "#chatSlashMenu",
        ):
            self.assertIn(selector, css)
        self.assertNotIn("https://", css)
        self.assertNotIn("http://", css)

    def test_js_no_external_cdn_or_eval(self) -> None:
        js = JS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("https://", js)
        self.assertNotIn("cdn.", js)
        self.assertNotIn("eval(", js)
        self.assertNotIn("new Function", js)


class TestMathFormatter(unittest.TestCase):
    def test_fraction_sqrt_sup_sub_greek_ops(self) -> None:
        out = run_node(
            r"""
            console.log(JSON.stringify({
              frac: ext.formatLatex('\\frac{a+b}{c}', false),
              sqrt: ext.formatLatex('\\sqrt{x^2 + 1}', false),
              greek: ext.formatLatex('\\alpha + \\beta \\le \\Omega', false),
              bb: ext.formatLatex('x \\in \\mathbb{R}', false),
              block: ext.formatLatex('\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}', true),
            }));
            """
        )
        self.assertIn('class="warp-frac"', out["frac"])
        self.assertIn('class="warp-num"', out["frac"])
        self.assertIn('class="warp-den"', out["frac"])
        self.assertIn("√", out["sqrt"])
        self.assertIn("<sup>2</sup>", out["sqrt"])
        self.assertIn("α", out["greek"])
        self.assertIn("β", out["greek"])
        self.assertIn("≤", out["greek"])
        self.assertIn("Ω", out["greek"])
        self.assertIn("∈", out["bb"])
        self.assertIn("ℝ", out["bb"])
        self.assertIn('class="warp-math-block"', out["block"])
        self.assertIn("∑", out["block"])
        self.assertIn("<sub>", out["block"])

    def test_price_safety_and_delimiters(self) -> None:
        out = run_node(
            r"""
            console.log(JSON.stringify({
              price1: ext.renderMathInHtml('The cost is $100 today.'),
              price2: ext.renderMathInHtml('Between $50 and $100 total.'),
              price3: ext.renderMathInHtml('Item costs $19.99 or $24.50.'),
              inline: ext.renderMathInHtml('Energy is $E=mc^2$ here.'),
              paren: ext.renderMathInHtml('Formula \\(a_i + b_i\\) works.'),
              bracket: ext.renderMathInHtml('Block \\[x^2 = 4\\] end.'),
              inCode: ext.renderMathInHtml('<code>$E=mc^2$</code> and <pre>$a+b$</pre>'),
              pureNum: ext.renderMathInHtml('Only $100$ dollars.'),
            }));
            """
        )
        self.assertNotIn("warp-math", out["price1"])
        self.assertNotIn("warp-math", out["price2"])
        self.assertNotIn("warp-math", out["price3"])
        self.assertNotIn("warp-math", out["pureNum"])
        self.assertIn('class="warp-math"', out["inline"])
        self.assertIn("<sup>2</sup>", out["inline"])
        self.assertIn('class="warp-math"', out["paren"])
        self.assertIn("<sub>i</sub>", out["paren"])
        self.assertIn('class="warp-math-block"', out["bracket"])
        self.assertNotIn("warp-math", out["inCode"])

    def test_xss_escaping_in_latex_and_urls(self) -> None:
        out = run_node(
            r"""
            console.log(JSON.stringify({
              xss1: ext.formatLatex('<script>alert(1)</script>', false),
              xss2: ext.formatLatex('\\text{<img src=x onerror=alert(1)>}', false),
              urlJs: ext.safeHttpUrl('javascript:alert(1)'),
              urlData: ext.safeHttpUrl('data:text/html,<script>alert(1)</script>'),
              urlOk: ext.safeHttpUrl('https://example.com/path?q=1'),
            }));
            """
        )
        self.assertNotIn("<script>", out["xss1"])
        self.assertIn("&lt;script&gt;", out["xss1"])
        self.assertNotIn("<img ", out["xss2"])
        self.assertIn("&lt;img ", out["xss2"])
        self.assertIsNone(out["urlJs"])
        self.assertIsNone(out["urlData"])
        self.assertEqual(out["urlOk"], "https://example.com/path?q=1")


class TestSlashCommandsAndPresets(unittest.TestCase):
    def test_slash_command_parsing(self) -> None:
        out = run_node(
            r"""
            console.log(JSON.stringify({
              off: ext.parseSlashCommand('/off'),
              high: ext.parseSlashCommand('/high'),
              search: ext.parseSlashCommand('/search quantum error correction'),
              preset: ext.parseSlashCommand('/preset code'),
              partial: ext.parseSlashCommand('/c'),
              normal: ext.parseSlashCommand('hello /off'),
              multiline: ext.parseSlashCommand('/off\nline2'),
            }));
            """
        )
        self.assertEqual(out["off"]["exact"]["level"], 0)
        self.assertEqual(out["high"]["exact"]["level"], 4096)
        self.assertEqual(out["search"]["exact"]["name"], "/search")
        self.assertEqual(out["search"]["arg"], "quantum error correction")
        self.assertEqual(out["preset"]["exact"]["name"], "/preset")
        self.assertEqual(out["preset"]["arg"], "code")
        match_names = [m["name"] for m in out["partial"]["matches"]]
        self.assertIn("/compact", match_names)
        self.assertIn("/clear", match_names)
        self.assertIsNone(out["normal"])
        self.assertIsNone(out["multiline"])

    def test_presets_builtin_and_custom_storage(self) -> None:
        out = run_node(
            r"""
            const mem = new Map();
            const storage = {
              getItem: k => mem.has(k) ? mem.get(k) : null,
              setItem: (k, v) => mem.set(k, String(v)),
            };
            const builtins = ext.getPresets(storage).map(p => p.name);
            const saved = ext.saveCustomPreset('Rust Coach', 'Teach idiomatic Rust.', 'Rust expert', storage);
            const found = ext.findPreset('rust', storage);
            let overwriteErr = null;
            try { ext.saveCustomPreset('Default', 'nope', 'nope', storage); } catch (e) { overwriteErr = e.message; }
            const countAfterSave = ext.getPresets(storage).length;
            const deleted = ext.deleteCustomPreset('Rust Coach', storage);
            const countAfterDel = ext.getPresets(storage).length;
            console.log(JSON.stringify({ builtins, saved, found, overwriteErr, countAfterSave, deleted, countAfterDel }));
            """
        )
        self.assertEqual(
            out["builtins"],
            ["Default", "Code Reviewer", "Deep Researcher", "UI & SVG Craft", "Concise Direct"],
        )
        self.assertEqual(out["found"]["name"], "Rust Coach")
        self.assertEqual(out["saved"]["system"], "Teach idiomatic Rust.")
        self.assertIsNotNone(out["overwriteErr"])
        self.assertEqual(out["countAfterSave"], 6)
        self.assertTrue(out["deleted"])
        self.assertEqual(out["countAfterDel"], 5)


class TestQueueAndBranching(unittest.TestCase):
    def test_queue_enqueue_remove_pop_pause(self) -> None:
        out = run_node(
            r"""
            const q = ext.createQueueController();
            const empty = q.enqueue('   ');
            const a = q.enqueue('First follow-up');
            const b = q.enqueue('Second follow-up', { images: [{ kind: 'image', name: 'x.png' }] });
            const c = q.enqueue('Third follow-up');
            const removed = q.remove(b.id);
            const sizeAfterRm = q.size();
            q.setPaused(true);
            const pausedState = q.isPaused();
            const first = q.popNext();
            const second = q.popNext();
            const none = q.popNext();
            q.clear();
            console.log(JSON.stringify({
              empty, removedName: removed.text, sizeAfterRm, pausedState,
              first: first.text, second: second.text, none, finalPaused: q.isPaused()
            }));
            """
        )
        self.assertIsNone(out["empty"])
        self.assertEqual(out["removedName"], "Second follow-up")
        self.assertEqual(out["sizeAfterRm"], 2)
        self.assertTrue(out["pausedState"])
        self.assertEqual(out["first"], "First follow-up")
        self.assertEqual(out["second"], "Third follow-up")
        self.assertIsNone(out["none"])
        self.assertFalse(out["finalPaused"])

    def test_branch_fork_user_and_assistant_and_siblings(self) -> None:
        out = run_node(
            r"""
            const src = {
              id: 'root-1',
              title: 'Architecture chat',
              messages: [
                { role: 'user', content: 'Q1' },
                { role: 'assistant', content: 'A1' },
                { role: 'user', content: 'Q2' },
                { role: 'assistant', content: 'A2' },
              ],
              memory: { until: 4, text: 'summary' },
              touched: 1000,
              used: 500,
            };
            const forkUser = ext.buildForkChat(src, 2);
            const forkAsst = ext.buildForkChat(src, 1);
            const badFork = ext.buildForkChat(src, 99);
            const sibs = ext.getSiblingBranches([forkAsst, forkUser, src], forkUser);
            console.log(JSON.stringify({
              srcGroup: src.branchGroup,
              forkUserLen: forkUser.messages.length,
              forkUserParent: forkUser.parentId,
              forkUserAt: forkUser.branchAt,
              forkUserGroup: forkUser.branchGroup,
              forkUserMemory: forkUser.memory || null,
              forkAsstLen: forkAsst.messages.length,
              forkAsstTitle: forkAsst.title,
              badFork,
              sibIds: sibs.map(s => s.id),
              sibCount: sibs.length,
            }));
            """
        )
        self.assertTrue(out["srcGroup"])
        self.assertEqual(out["forkUserGroup"], out["srcGroup"])
        self.assertEqual(out["forkUserParent"], "root-1")
        self.assertEqual(out["forkUserAt"], 2)
        self.assertEqual(out["forkUserLen"], 3)
        self.assertIsNone(out["forkUserMemory"])
        self.assertEqual(out["forkAsstLen"], 2)
        self.assertEqual(out["forkAsstTitle"], "Branch · Architecture chat")
        self.assertIsNone(out["badFork"])
        self.assertEqual(out["sibCount"], 3)
        self.assertEqual(out["sibIds"][0], "root-1")


if __name__ == "__main__":
    unittest.main()
