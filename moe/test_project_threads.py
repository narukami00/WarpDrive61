"""Unit, integration, and live Chromium E2E tests for multi-thread projects and sandboxes."""

import base64
import json
import tempfile
import threading
import time
import unittest
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from playwright.sync_api import sync_playwright

import project_threads
import projects
import server
import workbench

SCRATCH_DIR = Path(
    r"C:\Users\Rafsan Riasat\.gemini\antigravity\brain\cc5030aa-be24-4f5d-b8c5-2f874766869c\scratch"
)

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _dummy_server():
    return SimpleNamespace(
        worker=SimpleNamespace(ctx=81920, status="ready", last={}, native_vision=False),
        runtime=SimpleNamespace(transition=False),
        server_port=0,
        model_id="cyber-tiel",
    )


class TestProjectThreadsBackend(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name).resolve()
        self.home = self.tmp_root / "workbench_home"
        self.home.mkdir(parents=True)
        self.orig_home = projects.HOME
        projects.HOME = self.home
        self.srv = _dummy_server()
        self.wb = workbench.Workbench(self.srv, home=self.home)

    def tearDown(self):
        self.wb.active = None
        self.wb.ipc_token = None
        projects.HOME = self.orig_home
        self._tmp.cleanup()

    def _make_real_folder(self, name="demo-app", files=None):
        folder = self.tmp_root / name
        folder.mkdir(parents=True, exist_ok=True)
        if files is None:
            files = {"README.md": "# Demo\n", "main.py": "print('hello')\n"}
        for rel, content in files.items():
            dst = folder / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                dst.write_bytes(content)
            else:
                dst.write_text(content, encoding="utf8")
        return folder

    def test_v1_to_v2_migration(self):
        real_root = self._make_real_folder("legacy-proj")
        uid = uuid.uuid4().hex
        session_dir = self.home / "sessions" / uid
        (session_dir / "base").mkdir(parents=True)
        (session_dir / "draft").mkdir(parents=True)
        old_session = uuid.uuid4().hex
        v1_turns = [
            {
                "id": uuid.uuid4().hex[:16],
                "prompt": "Fix the startup crash",
                "answer": "Fixed the missing guard.",
                "state": "done",
                "started": time.time() - 30,
            }
        ]
        v1_state = {
            "id": uid,
            "root": str(real_root),
            "name": real_root.name,
            "session": old_session,
            "revision": 3,
            "turns": v1_turns,
            "undo": None,
            "changes": [],
            "skipped": 0,
            "files": ["README.md", "main.py"],
        }
        (session_dir / "state.json").write_text(
            json.dumps(v1_state), encoding="utf8"
        )

        p = projects.Project.open(session_dir)

        self.assertEqual(p.meta["schemaVersion"], 2)
        self.assertTrue((session_dir / "state.v1.bak.json").is_file())
        self.assertEqual(p.meta["kind"], "project")
        active_tid = p.meta.get("activeThreadId")
        self.assertTrue(active_tid)
        self.assertEqual(p.meta["turns"], v1_turns)
        self.assertEqual(p.meta["session"], old_session)
        loaded = project_threads.load_thread(p, active_tid)
        self.assertEqual(loaded["turns"], v1_turns)
        self.assertEqual(loaded["piSession"], old_session)
        bak = json.loads((session_dir / "state.v1.bak.json").read_text(encoding="utf8"))
        self.assertNotIn("schemaVersion", bak)

    def test_multi_thread_lifecycle_and_workspace_sync(self):
        real_root = self._make_real_folder("sync-proj")
        p = self.wb.add(real_root)
        t1_id = p.meta["activeThreadId"]
        t1_sess = p.meta["session"]
        t1_rules = {"session": t1_sess, "name": "WARP.md", "text": "Original frozen rule"}
        p.meta["_sessionRules"] = t1_rules
        p.meta["turns"] = [
            {
                "id": uuid.uuid4().hex[:16],
                "prompt": "Explore architecture",
                "answer": "Looks modular.",
                "state": "done",
                "started": time.time() - 10,
            }
        ]
        project_threads.record_draft_change(p, ["README.md"])
        p.save()

        # Create Thread 2 and confirm independent Pi session UUID and turns[]
        t2 = project_threads.create_thread(p, title="Feature Two")
        t2_id = t2["id"]
        t2_sess = t2["piSession"]
        self.assertNotEqual(t1_id, t2_id)
        self.assertNotEqual(t1_sess, t2_sess)
        self.assertEqual(p.meta["turns"], [])

        # Edit a file in Thread 2
        project_threads.create_file(p, "beta.py", "print('from thread 2')\n")
        project_threads.import_files(
            p,
            [{"name": "note.txt", "base64": base64.b64encode(b"hi").decode("ascii")}],
        )

        # Switch back to Thread 1 and verify KV-cache-safe sync notice
        project_threads.select_thread(p, t1_id)
        self.assertEqual(len(p.meta["turns"]), 1)
        self.assertEqual(p.meta["turns"][0]["prompt"], "Explore architecture")
        self.assertEqual(p.meta["_sessionRules"], t1_rules)
        notice = project_threads.workspace_sync_notice(p)
        self.assertTrue(notice.startswith("[Workspace sync:"))
        self.assertIn("Feature Two", notice)
        self.assertIn("note.txt", notice)

        # Confirm Thread 1's persisted rulesSnapshot stayed untouched
        t1_disk = project_threads.load_thread(p, t1_id)
        self.assertEqual(t1_disk["rulesSnapshot"], t1_rules)

        # Rename and pin Thread 2
        project_threads.rename_thread(p, t2_id, "Renamed Feature")
        project_threads.pin_thread(p, t2_id, True)
        listed = project_threads.list_threads(p)
        t2_item = next(item for item in listed if item["id"] == t2_id)
        self.assertEqual(t2_item["title"], "Renamed Feature")
        self.assertTrue(t2_item["pinned"])
        # Pinned thread should sort first
        self.assertEqual(listed[0]["id"], t2_id)

        # Create synthetic Pi JSONL file for Thread 2 and delete Thread 2
        sess_dir = p.home / "pi" / "sessions" / "nested"
        sess_dir.mkdir(parents=True, exist_ok=True)
        t2_jsonl = sess_dir / f"2026-12-25T00-00-00-000Z_{t2_sess}.jsonl"
        t2_jsonl.write_text(
            json.dumps({"type": "session", "id": t2_sess}) + "\n", encoding="utf8"
        )
        res = project_threads.delete_thread(p, t2_id)
        self.assertEqual(res["deleted"], t2_id)
        self.assertEqual(res["activeThreadId"], t1_id)
        self.assertEqual(p.meta["activeThreadId"], t1_id)
        self.assertFalse(t2_jsonl.exists())
        self.assertEqual(len(project_threads.list_threads(p)), 1)

    def test_in_project_branching(self):
        real_root = self._make_real_folder("branch-proj")
        p = self.wb.add(real_root)
        t1_id = p.meta["activeThreadId"]
        old_sess = p.meta["session"]
        rules_snap = {"session": old_sess, "name": "WARP.md", "text": "Keep deterministic"}
        p.meta["_sessionRules"] = rules_snap
        p.meta["turns"] = [
            {
                "id": uuid.uuid4().hex[:16],
                "prompt": "Implement baseline",
                "answer": "Baseline implemented.",
                "state": "done",
                "started": time.time() - 5,
            }
        ]
        p.save()

        sessions_dir = p.home / "pi" / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        src_jsonl = sessions_dir / f"2026-12-25T01-00-00-000Z_{old_sess}.jsonl"
        header = {"type": "session", "id": old_sess, "timestamp": "2026-12-25T01:00:00.000Z"}
        msg_line = {"type": "message", "id": "m1", "message": {"role": "user", "content": "hi"}}
        src_jsonl.write_text(
            json.dumps(header) + "\n" + json.dumps(msg_line) + "\n",
            encoding="utf8",
        )

        branched = project_threads.branch_thread(p, 0)
        new_sess = branched["piSession"]
        self.assertNotEqual(branched["id"], t1_id)
        self.assertNotEqual(new_sess, old_sess)
        self.assertEqual(len(project_threads.list_threads(p)), 2)
        self.assertEqual(len(branched["turns"]), 1)
        self.assertEqual(branched["turns"][0]["prompt"], "Implement baseline")
        self.assertEqual(branched["rulesSnapshot"], rules_snap)

        matches = list(sessions_dir.rglob(f"*_{new_sess}.jsonl"))
        self.assertEqual(len(matches), 1)
        cloned_lines = matches[0].read_text(encoding="utf8").splitlines()
        self.assertEqual(len(cloned_lines), 2)
        cloned_header = json.loads(cloned_lines[0])
        self.assertEqual(cloned_header["id"], new_sess)
        self.assertEqual(json.loads(cloned_lines[1]), msg_line)

    def test_shared_memory_and_read_thread_ipc(self):
        real_root = self._make_real_folder("mem-proj")
        p = self.wb.add(real_root)
        pid = p.meta["id"]
        t1_id = p.meta["activeThreadId"]

        self.wb.request(
            "project_memory_set",
            {
                "id": pid,
                "private": "Always run smoke tests before apply.",
                "warpMd": "# WARP Rules\nUse standard library only.\n",
            },
        )
        label, combined = project_threads.combined_project_rules(p)
        self.assertIn("WARP.md", label)
        self.assertIn("memory.md", label)
        self.assertIn("Use standard library only.", combined)
        self.assertIn("Always run smoke tests before apply.", combined)

        # Add a sibling thread with a turn so IPC read_thread can list and inspect it
        t2 = project_threads.create_thread(p, title="Cache Investigation")
        t2_id = t2["id"]
        p.meta["turns"] = [
            {
                "id": uuid.uuid4().hex[:16],
                "prompt": "Why is cache cold?",
                "answer": "System prompt mutated on toggle.",
                "state": "done",
                "started": time.time(),
            }
        ]
        p.save()

        self.wb.active = pid
        self.wb.ipc_token = "tok-valid-123456"
        with self.assertRaises(PermissionError):
            self.wb.handle_thread_read_ipc("tok-wrong", {"query": "list"})

        listing = self.wb.handle_thread_read_ipc("tok-valid-123456", {"query": "list"})
        self.assertTrue(listing["ok"])
        self.assertIn(t1_id, listing["text"])
        self.assertIn(t2_id, listing["text"])
        self.assertIn("Cache Investigation", listing["text"])

        detail = self.wb.handle_thread_read_ipc("tok-valid-123456", {"query": t2_id})
        self.assertTrue(detail["ok"])
        self.assertIn("Why is cache cold?", detail["text"])
        self.assertIn("System prompt mutated on toggle.", detail["text"])

    def test_sandbox_promote_and_cleanup(self):
        st = self.wb.request("playground", {})
        sb_id = st["project"]["id"]
        sb = self.wb.projects[sb_id]
        old_sb_root = sb.root
        self.assertEqual(st["project"]["kind"], "sandbox")
        self.assertTrue(project_threads.is_sandbox_root(old_sb_root))
        self.assertTrue(old_sb_root.is_dir())

        st = self.wb.request(
            "create_file",
            {
                "id": sb_id,
                "revision": sb.meta["revision"],
                "path": "hello.txt",
                "content": "hello from sandbox",
            },
        )
        self.wb.request("thread_create", {"id": sb_id, "title": "Second thought"})
        self.assertEqual(len(project_threads.list_threads(sb)), 2)

        parent_dir = self.tmp_root / "promoted_parent"
        parent_dir.mkdir()
        promoted = project_threads.promote_sandbox(
            sb,
            str(parent_dir),
            folder_name="promoted-app",
            display_name="Promoted App",
            copy_draft=True,
            git_init=False,
        )
        expected_root = (parent_dir / "promoted-app").resolve()
        self.assertEqual(Path(promoted["root"]), expected_root)
        self.assertEqual(sb.meta["kind"], "project")
        self.assertEqual(sb.root, expected_root)
        self.assertEqual(
            (expected_root / "hello.txt").read_text(encoding="utf8"),
            "hello from sandbox",
        )
        self.assertEqual(len(project_threads.list_threads(sb)), 2)
        self.assertFalse(old_sb_root.exists())

        # Forgetting a second sandbox cleans up its playgrounds/Sandbox-* directory
        st2 = self.wb.request("playground", {})
        sb2_id = st2["project"]["id"]
        sb2 = self.wb.projects[sb2_id]
        sb2_root = sb2.root
        self.assertTrue(sb2_root.is_dir())
        self.wb.request("forget", {"id": sb2_id, "revision": sb2.meta["revision"]})
        self.assertFalse(sb2_root.exists())
        self.assertNotIn(sb2_id, self.wb.projects)

        # Forgetting a real project preserves its real folder on disk
        self.wb.request("forget", {"id": sb_id, "revision": sb.meta["revision"]})
        self.assertTrue(expected_root.is_dir())
        self.assertEqual(
            (expected_root / "hello.txt").read_text(encoding="utf8"),
            "hello from sandbox",
        )

    def test_import_files_and_chat_to_project(self):
        real_root = self._make_real_folder("import-proj")
        p = self.wb.add(real_root)
        pid = p.meta["id"]

        imported = project_threads.import_files(
            p,
            [
                {
                    "name": "notes.txt",
                    "base64": base64.b64encode(b"asset note").decode("ascii"),
                },
                {
                    "name": "tiny.png",
                    "base64": base64.b64encode(TINY_PNG).decode("ascii"),
                },
            ],
            subdir="assets",
        )
        self.assertEqual(imported, ["assets/notes.txt", "assets/tiny.png"])
        self.assertEqual((p.draft / "assets" / "notes.txt").read_bytes(), b"asset note")
        self.assertEqual((p.draft / "assets" / "tiny.png").read_bytes(), TINY_PNG)
        changed_paths = {c["path"] for c in p.meta["changes"]}
        self.assertIn("assets/notes.txt", changed_paths)
        self.assertIn("assets/tiny.png", changed_paths)

        with self.assertRaises(ValueError):
            project_threads.import_files(
                p,
                [{"name": "../evil.txt", "base64": base64.b64encode(b"no").decode("ascii")}],
            )
        with self.assertRaises(ValueError):
            project_threads.import_files(
                p,
                [{"name": "ok.txt", "base64": base64.b64encode(b"no").decode("ascii")}],
                subdir="../outside",
            )

        msgs = [
            {"role": "user", "content": "Design a clean caching layer."},
            {"role": "assistant", "content": "Use an LRU L1 map with disk snapshots."},
        ]

        # Chat -> existing project with transcript file
        res_existing = self.wb.request(
            "chat_to_project",
            {
                "projectId": pid,
                "title": "Caching Discussion",
                "messages": msgs,
                "includeTranscriptFile": True,
            },
        )
        self.assertEqual(res_existing["projectId"], pid)
        th_existing = project_threads.load_thread(p, res_existing["threadId"])
        self.assertEqual(th_existing["kind"], "imported")
        self.assertTrue(th_existing["handoffFrom"]["summary"])
        handoff_files = list(p.draft.glob("chat-handoff-*.md"))
        self.assertEqual(len(handoff_files), 1)
        self.assertIn("Design a clean caching layer.", handoff_files[0].read_text(encoding="utf8"))

        # Chat -> new sandbox with transcript file
        res_sb = self.wb.request(
            "chat_to_project",
            {
                "createSandbox": True,
                "projectName": "Bridged Sandbox",
                "title": "Sandbox Handoff",
                "messages": msgs,
                "includeTranscriptFile": True,
            },
        )
        sb = self.wb.projects[res_sb["projectId"]]
        self.assertEqual(sb.meta["kind"], "sandbox")
        self.assertEqual(sb.meta["name"], "Bridged Sandbox")
        th_sb = project_threads.load_thread(sb, res_sb["threadId"])
        self.assertEqual(th_sb["kind"], "imported")
        self.assertTrue(th_sb["handoffFrom"]["summary"])
        sb_handoffs = list(sb.draft.glob("chat-handoff-*.md"))
        self.assertEqual(len(sb_handoffs), 1)


def exercise_e2e(httpd, real_proj_dir, promote_parent_dir):
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        page.goto(f"http://127.0.0.1:{httpd.server_port}")

        # 1. Open Work mode -> create real project + sandbox
        page.click("#workMode")
        page.click("#pickProject")
        page.locator("#projectName", has_text=real_proj_dir.name).wait_for()
        page.click("#playground")
        page.locator("#sandboxBadge:visible").wait_for()

        # 2. Verify grouped Projects & Sandboxes sections and sandbox controls
        groups = page.locator("#sessionList .projectGroup")
        assert groups.count() == 2, f"Expected 2 project groups, got {groups.count()}"
        group_labels = [
            groups.nth(i).locator(".projectGroupHead span").inner_text().strip().lower()
            for i in range(2)
        ]
        assert "projects" in group_labels and "sandboxes" in group_labels, group_labels
        assert page.is_visible("#sandboxBadge")
        assert page.is_visible("#promoteQuick")

        # Switch to real project and verify sandbox badges hide
        proj_group = page.locator("#sessionList .projectGroup", has_text="Projects")
        sb_group = page.locator("#sessionList .projectGroup", has_text="Sandboxes")
        proj_group.locator(".projectLine .projectMain").first.click()
        page.locator("#projectName", has_text=real_proj_dir.name).wait_for()
        assert not page.is_visible("#sandboxBadge")
        assert not page.is_visible("#promoteQuick")

        # 3. Create a second thread via .newThreadBtn and switch via sidebar + #threadPickerBtn
        proj_row = proj_group.locator(".projectLine").first
        proj_row.locator(".newThreadBtn").click()
        proj_row.locator(".threadList .threadItem").nth(1).wait_for()
        assert proj_row.locator(".threadList").is_visible()
        assert proj_row.locator(".threadList .threadItem").count() == 2
        page.locator("#activeThreadTitle", has_text="New thread").wait_for()

        # Switch back via sidebar
        proj_row.locator(".threadList .threadItem", has_text="Main thread").locator(".threadMain").click()
        page.locator("#activeThreadTitle", has_text="Main thread").wait_for()

        # Switch via #threadPickerBtn popover
        page.click("#threadPickerBtn")
        page.locator("#threadPickerMenu .threadMenuItem", has_text="New thread").wait_for()
        page.locator("#threadPickerMenu .threadMenuItem", has_text="New thread").click()
        page.locator("#activeThreadTitle", has_text="New thread").wait_for()

        # 4. Open #sessionMenu -> calm 3-tab #projectDrawer -> Memory tab persistence
        page.click("#sessionMenu")
        page.locator("#projectDrawer[open]").wait_for()
        assert page.locator('#projectDrawer [role="tab"]').count() == 3
        page.click("#hubTab-memory")
        shared_note = "Shared note: keep prompts KV-cache safe."
        page.fill("#hubPrivateMemory", shared_note)
        page.click('#hubPane-memory button:has-text("Save memory")')
        page.locator("#hubMemoryStatus", has_text="Saved").wait_for()
        page.screenshot(path=str(SCRATCH_DIR / "hub_drawer_memory.png"))

        page.click("#projectDrawer .hubClose")
        page.locator("#projectDrawer[open]").wait_for(state="detached")
        page.click("#sessionMenu")
        page.locator("#projectDrawer[open]").wait_for()
        page.click("#hubTab-memory")
        page.wait_for_function(
            "expected => document.getElementById('hubPrivateMemory')?.value === expected",
            arg=shared_note,
        )
        page.click("#projectDrawer .hubClose")
        page.locator("#projectDrawer[open]").wait_for(state="detached")

        # 5. Create notes.md via #newFileBtn in #inspector
        page.click("#inspectFiles")
        page.locator("#inspector:visible").wait_for()
        page.click("#newFileBtn")
        page.locator("#newFileDialog[open]").wait_for()
        page.fill("#newFilePath", "notes.md")
        page.fill("#newFileContent", "# Notes\nCreated from Project Hub.\n")
        page.click("#newFileSubmit")
        page.locator("#newFileDialog[open]").wait_for(state="detached")
        page.locator("#fileItems", has_text="notes.md").wait_for()
        page.click("#changeList")
        page.locator("#fileItems", has_text="notes.md").wait_for()

        # Capture dark mint & light paper screenshots of grouped Work sidebar + breadcrumb
        page.wait_for_timeout(150)
        page.screenshot(path=str(SCRATCH_DIR / "hub_sidebar_mint.png"))

        page.click("#paletteButton")
        page.locator("#paletteDialog[open]").wait_for()
        page.click('[data-theme-choice="paper"]')
        page.click("#paletteDone")
        page.wait_for_timeout(150)
        page.screenshot(path=str(SCRATCH_DIR / "hub_sidebar_paper.png"))

        # Restore mint theme for remaining assertions
        page.click("#paletteButton")
        page.locator("#paletteDialog[open]").wait_for()
        page.click('[data-theme-choice="mint"]')
        page.click("#paletteDone")
        page.wait_for_timeout(100)

        # 6. Switch to Sandbox, create sandbox_test.txt, verify #promoteToSaveBtn, promote
        sb_group.locator(".projectLine .projectMain").first.click()
        page.locator("#sandboxBadge:visible").wait_for()
        if not page.is_visible("#inspector"):
            page.click("#inspectFiles")
            page.locator("#inspector:visible").wait_for()
        page.click("#newFileBtn")
        page.locator("#newFileDialog[open]").wait_for()
        page.fill("#newFilePath", "sandbox_test.txt")
        page.fill("#newFileContent", "promoted sandbox content")
        page.click("#newFileSubmit")
        page.locator("#newFileDialog[open]").wait_for(state="detached")

        page.click("#changeList")
        page.locator("#promoteToSaveBtn:visible").wait_for()

        page.click("#promoteQuick")
        page.locator("#promoteDialog[open]").wait_for()
        page.fill("#promoteName", "Saved Sandbox")
        page.fill("#promoteFolder", "saved-sandbox")
        page.fill("#promoteParent", str(promote_parent_dir))
        page.click("#promoteSubmit")
        page.locator("#promoteDialog[open]").wait_for(state="detached")

        page.locator("#projectName", has_text="Saved Sandbox").wait_for()
        page.locator("#sandboxBadge").wait_for(state="hidden")
        assert sb_group.count() == 0, "Sandboxes group should disappear after promote"
        assert (
            promote_parent_dir / "saved-sandbox" / "sandbox_test.txt"
        ).read_text(encoding="utf8") == "promoted sandbox content"

        # 7. Switch to Chat mode, inject 2 messages, move conversation to existing project
        page.click("#chatMode")
        page.wait_for_function("() => !document.body.classList.contains('working')")
        page.evaluate(
            """() => {
                current.title = 'Architecture Bridge Chat';
                current.messages.splice(
                    0,
                    current.messages.length,
                    { role: 'user', content: 'Plan the modular thread sync design.' },
                    { role: 'assistant', content: 'Use per-thread JSON files and a frozen rules snapshot.' }
                );
                render();
            }"""
        )
        page.locator("#chatMoveToProject:visible").wait_for()
        page.click("#chatMoveToProject")
        page.locator("#chatToProjectDialog[open]").wait_for()
        page.click("#c2pModeExisting")
        page.locator("#c2pProjectSelect option", has_text=real_proj_dir.name).wait_for(state="attached")
        target_val = page.evaluate(
            """name => {
                const opts = [...document.querySelectorAll('#c2pProjectSelect option')];
                const match = opts.find(o => o.textContent.includes(name));
                return match ? match.value : '';
            }""",
            real_proj_dir.name,
        )
        assert target_val, "Existing project option not found in chat bridge dialog"
        page.select_option("#c2pProjectSelect", target_val)
        page.fill("#c2pThreadTitle", "Imported Architecture Chat")
        page.screenshot(path=str(SCRATCH_DIR / "hub_chat_bridge.png"))

        page.click("#c2pSubmit")
        page.locator("#chatToProjectDialog[open]").wait_for(state="detached")
        page.wait_for_function("() => document.body.classList.contains('working')")
        page.locator("#activeThreadTitle", has_text="Imported Architecture Chat").wait_for()

        # 8. Mobile viewport check (zero horizontal overflow)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(120)
        scroll_w = page.evaluate("document.documentElement.scrollWidth")
        assert scroll_w <= 390, f"Mobile horizontal overflow detected: {scroll_w}px"

        assert not errors, f"Browser pageerrors: {errors}"
        browser.close()


def run_e2e():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp).resolve()
        tmp_home = tmp_root / "workbench_home"
        tmp_home.mkdir(parents=True)
        real_proj_dir = tmp_root / "alpha-project"
        real_proj_dir.mkdir()
        (real_proj_dir / "index.js").write_text("console.log('alpha');\n", encoding="utf8")
        promote_parent_dir = tmp_root / "saved_projects"
        promote_parent_dir.mkdir()

        orig_home = projects.HOME
        orig_pick = workbench.pick
        orig_pick_parent = workbench.pick_parent
        projects.HOME = tmp_home
        workbench.pick = lambda title="": real_proj_dir
        workbench.pick_parent = lambda: promote_parent_dir
        try:
            with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
                httpd.control = "test-hub"
                httpd.worker = SimpleNamespace(
                    ctx=81920, status="ready", last={}, native_vision=False
                )
                httpd.runtime = SimpleNamespace(transition=False)
                httpd.work = workbench.Workbench(httpd, home=tmp_home)
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                try:
                    exercise_e2e(httpd, real_proj_dir, promote_parent_dir)
                finally:
                    httpd.shutdown()
        finally:
            projects.HOME = orig_home
            workbench.pick = orig_pick
            workbench.pick_parent = orig_pick_parent


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestProjectThreadsBackend)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    run_e2e()
    print("Project threads backend unit tests + Playwright E2E passed")


if __name__ == "__main__":
    main()
