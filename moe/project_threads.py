"""Multi-thread state, shared project memory, branching, and sandbox helpers for WarpDrive61 Work."""

import base64
import binascii
import copy
import datetime
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import projects

SCHEMA_VERSION = 2
THREAD_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
MAX_THREADS = 80
MAX_MEMORY_CHARS = 12000

_PROJECT_RULE_FILES = ("WARP.md", "AGENTS.md", "CLAUDE.md")
_SANDBOX_NAME_RE = re.compile(r"Sandbox-[a-f0-9]{6}")
_ILLEGAL_WIN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RESERVED_WIN_NAMES = re.compile(
    r"^(?:nul|con|prn|aux|com[1-9]|lpt[1-9])(?:\.|$)", re.IGNORECASE
)
_GOAL_PREFIX_RE = re.compile(r"^\s*\[Goal\b[^\]]*\]\s*", re.IGNORECASE)
_FENCE_BLOCK_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*[\r\n]+.*?```\s*", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*")
_SESSION_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_DATA_URL_B64_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)


def _norm_parts(path):
    return tuple(os.path.normcase(part) for part in path.parts)


def is_sandbox_root(root_path):
    """Return True if root_path sits inside (projects.HOME / 'playgrounds')."""
    if not root_path:
        return False
    try:
        base = (projects.HOME / "playgrounds").resolve(strict=False)
        target = Path(root_path).resolve(strict=False)
    except (OSError, ValueError, TypeError, RuntimeError):
        try:
            base = Path(os.path.abspath(str(projects.HOME / "playgrounds")))
            target = Path(os.path.abspath(str(root_path)))
        except (OSError, ValueError, TypeError):
            return False
    b_parts = _norm_parts(base)
    t_parts = _norm_parts(target)
    return len(t_parts) > len(b_parts) and t_parts[: len(b_parts)] == b_parts


def _clean_title(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def auto_title_from_prompt(prompt, fallback="New thread"):
    """Extract a crisp 2-6 word title (<= 48 chars) from a user prompt."""
    if not isinstance(prompt, str):
        return fallback
    text = prompt.strip()
    if not text:
        return fallback
    # Strip leading [Goal ...] tag and markdown code fences.
    for _ in range(3):
        prev = text
        text = _GOAL_PREFIX_RE.sub("", text)
        text = _FENCE_BLOCK_RE.sub("", text)
        text = _FENCE_OPEN_RE.sub("", text)
        if text == prev:
            break
    # Take first non-empty line without leading markdown markers.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return fallback
    first = re.sub(r"^[#>*\-+]+\s*", "", lines[0])
    first = first.replace("`", "")
    first = re.sub(r"\s+", " ", first).strip()
    if not first:
        return fallback
    words = first.split(" ")[:6]
    candidate = " ".join(words).rstrip(".,:;!?-–—")
    if len(candidate) > 48:
        trimmed = candidate[:48].rsplit(" ", 1)[0].rstrip(".,:;!?-–—")
        candidate = trimmed if trimmed else candidate[:48].rstrip()
    return candidate or fallback


def threads_dir(project):
    return project.home / "threads"


def thread_path(project, tid):
    if not isinstance(tid, str) or not THREAD_ID_RE.fullmatch(tid):
        raise ValueError("Invalid thread id")
    return threads_dir(project) / f"{tid}.json"


def _write_state_no_bump(project):
    projects.atomic(
        project.home / "state.json",
        json.dumps(project.meta, ensure_ascii=False).encode("utf8"),
    )


def _new_thread_dict(
    *,
    tid=None,
    title="Main thread",
    auto_titled=True,
    kind="chat",
    pi_session=None,
    turns=None,
    created=None,
    updated=None,
    pinned=False,
    last_draft_rev=0,
    last_memory_rev=0,
    rules_snapshot=None,
    handoff_from=None,
    handoff_delivered=False,
    summary="",
):
    now = time.time()
    return {
        "id": tid or uuid.uuid4().hex[:16],
        "title": title,
        "autoTitled": bool(auto_titled),
        "kind": kind,
        "piSession": pi_session or uuid.uuid4().hex,
        "turns": list(turns) if turns is not None else [],
        "created": float(created) if isinstance(created, (int, float)) else now,
        "updated": float(updated) if isinstance(updated, (int, float)) else now,
        "pinned": bool(pinned),
        "lastDraftRev": int(last_draft_rev or 0),
        "lastMemoryRev": int(last_memory_rev or 0),
        "rulesSnapshot": rules_snapshot,
        "handoffFrom": handoff_from,
        "handoffDelivered": bool(handoff_delivered),
        "summary": str(summary or ""),
    }


def _list_thread_files(project):
    tdir = threads_dir(project)
    if not tdir.is_dir():
        return []
    out = []
    for item in tdir.iterdir():
        if item.suffix != ".json" or not THREAD_ID_RE.fullmatch(item.stem):
            continue
        try:
            info = item.lstat()
        except OSError:
            continue
        if not projects.linked(info) and item.is_file():
            out.append(item)
    return out


def _load_all_threads(project):
    threads = []
    for path in _list_thread_files(project):
        try:
            data = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            data["id"] = path.stem
            threads.append(data)
    return threads


def _apply_thread_to_meta(project, thread):
    project.meta["activeThreadId"] = thread["id"]
    project.meta["session"] = thread.get("piSession") or uuid.uuid4().hex
    project.meta["turns"] = list(thread.get("turns") or [])
    project.meta["_sessionRules"] = thread.get("rulesSnapshot")


def _extract_turn_ts(turn, fallback):
    if isinstance(turn, dict):
        val = turn.get("started")
        if isinstance(val, (int, float)):
            return float(val)
    return fallback


# ---------------------------------------------------------------------------
# 1. Schema v1 -> v2 Migration & Sync
# ---------------------------------------------------------------------------


def load_thread(project, tid):
    path = thread_path(project, tid)
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError("Thread not found") from exc
    if projects.linked(info) or not path.is_file():
        raise ValueError("Invalid thread file")
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Could not read thread state") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid thread state")
    data["id"] = tid
    if not isinstance(data.get("turns"), list):
        data["turns"] = []
    return data


def save_thread(project, thread):
    if not isinstance(thread, dict):
        raise ValueError("Invalid thread object")
    path = thread_path(project, thread.get("id"))
    projects.atomic(path, json.dumps(thread, ensure_ascii=False).encode("utf8"))
    return thread


def ensure_v2(project):
    """Idempotently migrate project state to schema v2 with multi-thread files."""
    dirty = False
    kind = "sandbox" if is_sandbox_root(project.root) else "project"
    if "kind" not in project.meta:
        project.meta["kind"] = kind
        dirty = True
    if "draftRevision" not in project.meta:
        project.meta["draftRevision"] = int(project.meta.get("revision", 0) or 0)
        dirty = True
    if "memoryRevision" not in project.meta:
        project.meta["memoryRevision"] = 0
        dirty = True
    if "lastDraftEditor" not in project.meta:
        project.meta["lastDraftEditor"] = None
        dirty = True

    existing_files = _list_thread_files(project)
    needs_migration = (
        int(project.meta.get("schemaVersion", 1) or 1) < SCHEMA_VERSION
        or not existing_files
    )

    if needs_migration:
        state_file = project.home / "state.json"
        bak_file = project.home / "state.v1.bak.json"
        if state_file.is_file() and not bak_file.exists():
            try:
                projects.atomic(bak_file, state_file.read_bytes())
            except OSError:
                pass
        turns = list(project.meta.get("turns") or [])
        pi_session = project.meta.get("session") or uuid.uuid4().hex
        now = time.time()
        created = _extract_turn_ts(turns[0], now) if turns else now
        updated = _extract_turn_ts(turns[-1], created) if turns else now
        first_prompt = turns[0].get("prompt", "") if (turns and isinstance(turns[0], dict)) else ""
        title = auto_title_from_prompt(first_prompt, "Main thread") if turns else "Main thread"
        thread = _new_thread_dict(
            title=title,
            auto_titled=not bool(turns),
            kind="chat",
            pi_session=pi_session,
            turns=turns,
            created=created,
            updated=updated,
            pinned=False,
            last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
            last_memory_rev=0,
            rules_snapshot=project.meta.get("_sessionRules"),
            handoff_from=None,
            summary="",
        )
        save_thread(project, thread)
        project.meta["activeThreadId"] = thread["id"]
        project.meta["schemaVersion"] = SCHEMA_VERSION
        project.meta["session"] = pi_session
        project.meta["turns"] = turns
        dirty = True
    else:
        active_tid = project.meta.get("activeThreadId")
        valid_active = False
        if isinstance(active_tid, str) and THREAD_ID_RE.fullmatch(active_tid):
            try:
                load_thread(project, active_tid)
                valid_active = True
            except ValueError:
                valid_active = False
        if not valid_active:
            all_threads = _load_all_threads(project)
            if all_threads:
                all_threads.sort(key=lambda t: float(t.get("updated") or 0), reverse=True)
                _apply_thread_to_meta(project, all_threads[0])
            else:
                fresh = _new_thread_dict(
                    title="Main thread",
                    auto_titled=True,
                    last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
                    last_memory_rev=int(project.meta.get("memoryRevision", 0) or 0),
                )
                save_thread(project, fresh)
                _apply_thread_to_meta(project, fresh)
            dirty = True

    if dirty:
        _write_state_no_bump(project)
    return project


def sync_active_to_disk(project):
    """Persist live active-thread fields from project.meta to threads/<tid>.json."""
    active_tid = project.meta.get("activeThreadId")
    thread = None
    if isinstance(active_tid, str) and THREAD_ID_RE.fullmatch(active_tid):
        try:
            thread = load_thread(project, active_tid)
        except ValueError:
            thread = None

    turns = list(project.meta.get("turns") or [])
    if thread is None:
        thread = _new_thread_dict(
            tid=active_tid if (isinstance(active_tid, str) and THREAD_ID_RE.fullmatch(active_tid)) else None,
            title="Main thread",
            auto_titled=True,
            pi_session=project.meta.get("session") or uuid.uuid4().hex,
            turns=turns,
            last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
            last_memory_rev=int(project.meta.get("memoryRevision", 0) or 0),
            rules_snapshot=project.meta.get("_sessionRules"),
        )
        project.meta["activeThreadId"] = thread["id"]
        project.meta["schemaVersion"] = SCHEMA_VERSION

    thread["turns"] = turns
    thread["piSession"] = project.meta.get("session") or thread.get("piSession") or uuid.uuid4().hex
    thread["rulesSnapshot"] = project.meta.get("_sessionRules")
    thread["updated"] = time.time()

    sandbox_renamed = False
    if turns:
        first_prompt = turns[0].get("prompt", "") if isinstance(turns[0], dict) else ""
        if thread.get("autoTitled"):
            thread["title"] = auto_title_from_prompt(first_prompt, thread.get("title") or "Main thread")
            thread["autoTitled"] = False
        if (
            project.meta.get("kind") == "sandbox"
            and _SANDBOX_NAME_RE.fullmatch(str(project.meta.get("name", "")))
        ):
            new_name = auto_title_from_prompt(first_prompt, project.meta["name"])
            if new_name and new_name != project.meta["name"]:
                project.meta["name"] = new_name
                sandbox_renamed = True

    save_thread(project, thread)
    if sandbox_renamed:
        _write_state_no_bump(project)
    return thread


def _thread_is_goal(thread, turns):
    if thread.get("kind") == "goal":
        return True
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        if turn.get("goal") or turn.get("isGoal"):
            return True
        if str(turn.get("prompt") or "").lstrip().startswith("[Goal"):
            return True
    return False


def list_threads(project):
    """Return lightweight thread summaries sorted by pinned desc, updated desc."""
    items = []
    for thread in _load_all_threads(project):
        turns = thread.get("turns") if isinstance(thread.get("turns"), list) else []
        last_state = "idle"
        if turns and isinstance(turns[-1], dict):
            last_state = str(turns[-1].get("state") or "done")
        hf = thread.get("handoffFrom")
        hf_summary = (
            {"threadId": str(hf.get("threadId", "")), "title": str(hf.get("title", ""))}
            if isinstance(hf, dict)
            else None
        )
        items.append(
            {
                "id": thread["id"],
                "title": str(thread.get("title") or "Thread"),
                "kind": str(thread.get("kind") or "chat"),
                "created": float(thread.get("created") or 0),
                "updated": float(thread.get("updated") or 0),
                "pinned": bool(thread.get("pinned")),
                "turnCount": len(turns),
                "state": last_state,
                "isGoal": _thread_is_goal(thread, turns),
                "hasSummary": bool(str(thread.get("summary") or "").strip()),
                "handoffFrom": hf_summary,
            }
        )
    items.sort(key=lambda t: (not t["pinned"], -t["updated"]))
    return items


# ---------------------------------------------------------------------------
# 2. Thread Lifecycle & Cross-Thread Workspace Sync (KV-Cache Safe)
# ---------------------------------------------------------------------------


def create_thread(
    project,
    title="",
    kind="chat",
    handoff_from=None,
    initial_context="",
    pi_session=None,
):
    if len(_list_thread_files(project)) >= MAX_THREADS:
        raise ValueError(f"Maximum of {MAX_THREADS} threads reached. Delete an old thread first.")
    sync_active_to_disk(project)

    cleaned_title = _clean_title(title)[:80]
    auto_titled = not bool(cleaned_title)
    if not cleaned_title:
        cleaned_title = "New thread"

    if pi_session is not None and not _SESSION_ID_SAFE_RE.fullmatch(str(pi_session)):
        raise ValueError("Invalid Pi session id")
    sess = str(pi_session) if pi_session else uuid.uuid4().hex

    hf = None
    extra = str(initial_context or "").strip()
    if isinstance(handoff_from, dict):
        summary = str(handoff_from.get("summary") or "").strip()
        if extra and extra not in summary:
            summary = f"{summary}\n\n{extra}".strip() if summary else extra
        hf = {
            "threadId": str(handoff_from.get("threadId") or "")[:64],
            "title": str(handoff_from.get("title") or "")[:120],
            "summary": summary[:4000],
        }
    elif extra:
        hf = {"threadId": "", "title": "Context", "summary": extra[:4000]}

    thread = _new_thread_dict(
        title=cleaned_title,
        auto_titled=auto_titled,
        kind=str(kind or "chat"),
        pi_session=sess,
        turns=[],
        last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
        last_memory_rev=int(project.meta.get("memoryRevision", 0) or 0),
        rules_snapshot=None,
        handoff_from=hf,
        handoff_delivered=False,
    )
    save_thread(project, thread)
    project.meta["activeThreadId"] = thread["id"]
    project.meta["schemaVersion"] = SCHEMA_VERSION
    project.meta["session"] = sess
    project.meta["turns"] = []
    project.meta["_sessionRules"] = None
    project.save()
    return thread


def select_thread(project, tid):
    thread_path(project, tid)
    if tid == project.meta.get("activeThreadId"):
        thread = load_thread(project, tid)
        if isinstance(project.meta.get("turns"), list):
            thread["turns"] = list(project.meta["turns"])
        else:
            project.meta["turns"] = list(thread.get("turns") or [])
        if not project.meta.get("session"):
            project.meta["session"] = thread.get("piSession") or uuid.uuid4().hex
        return thread

    sync_active_to_disk(project)
    thread = load_thread(project, tid)
    _apply_thread_to_meta(project, thread)
    project.save()
    return thread


def rename_thread(project, tid, title):
    thread = load_thread(project, tid)
    cleaned = _clean_title(title)
    if not (1 <= len(cleaned) <= 80):
        raise ValueError("Thread title must be between 1 and 80 characters.")
    thread["title"] = cleaned
    thread["autoTitled"] = False
    thread["updated"] = time.time()
    save_thread(project, thread)
    project.save()
    return thread


def pin_thread(project, tid, pinned=None):
    thread = load_thread(project, tid)
    thread["pinned"] = (not bool(thread.get("pinned"))) if pinned is None else bool(pinned)
    save_thread(project, thread)
    project.save()
    return thread


def _find_session_jsonl(base_dir, pi_session):
    if not base_dir or not base_dir.is_dir() or not pi_session:
        return None
    suffix = f"_{pi_session}.jsonl"
    for item in base_dir.rglob(f"*{suffix}"):
        try:
            info = item.lstat()
        except OSError:
            continue
        if not projects.linked(info) and item.is_file() and item.name.endswith(suffix):
            return item
    return None


def _cleanup_pi_session_files(project, pi_session):
    if not pi_session or not _SESSION_ID_SAFE_RE.fullmatch(pi_session):
        return
    # Do not remove session files if another thread still references them.
    for other in _load_all_threads(project):
        if str(other.get("piSession") or "") == pi_session:
            return
    sessions_dir = project.home / "pi" / "sessions"
    if not sessions_dir.is_dir():
        return
    suffix = f"_{pi_session}.jsonl"
    for item in list(sessions_dir.rglob(f"*{suffix}")):
        try:
            info = item.lstat()
            if not projects.linked(info) and item.is_file() and item.name.endswith(suffix):
                item.unlink(missing_ok=True)
        except OSError:
            continue


def delete_thread(project, tid):
    thread = load_thread(project, tid)
    pi_session = str(thread.get("piSession") or "")
    thread_path(project, tid).unlink(missing_ok=True)
    _cleanup_pi_session_files(project, pi_session)

    if tid == project.meta.get("activeThreadId"):
        remaining = _load_all_threads(project)
        if remaining:
            remaining.sort(key=lambda t: float(t.get("updated") or 0), reverse=True)
            _apply_thread_to_meta(project, remaining[0])
        else:
            fresh = _new_thread_dict(
                title="Main thread",
                auto_titled=True,
                last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
                last_memory_rev=int(project.meta.get("memoryRevision", 0) or 0),
            )
            save_thread(project, fresh)
            _apply_thread_to_meta(project, fresh)

    project.save()
    return {"deleted": tid, "activeThreadId": project.meta.get("activeThreadId")}


def _clone_pi_jsonl_with_new_id(src_file, dest_dir, new_session_id):
    raw_lines = src_file.read_text(encoding="utf8").splitlines(keepends=True)
    if not raw_lines:
        return None
    try:
        header = json.loads(raw_lines[0])
    except ValueError as exc:
        raise ValueError("Pi session header is corrupted.") from exc
    if not isinstance(header, dict) or header.get("type") != "session":
        raise ValueError("Invalid Pi session header.")
    header["id"] = new_session_id
    newline = "\r\n" if raw_lines[0].endswith("\r\n") else ("\n" if raw_lines[0].endswith("\n") else "")
    rewritten_first = json.dumps(header, ensure_ascii=False) + newline
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%f")[:-3] + "Z"
    dest_file = dest_dir / f"{stamp}_{new_session_id}.jsonl"
    payload = rewritten_first + "".join(raw_lines[1:])
    projects.atomic(dest_file, payload.encode("utf8"))
    return dest_file


def branch_thread(project, turn_index):
    """Create a sibling thread branching from a completed turn inside the same project."""
    if len(_list_thread_files(project)) >= MAX_THREADS:
        raise ValueError(f"Maximum of {MAX_THREADS} threads reached. Delete an old thread first.")
    sync_active_to_disk(project)

    cur_tid = project.meta.get("activeThreadId")
    cur_thread = load_thread(project, cur_tid)
    turns = cur_thread.get("turns") or []
    if type(turn_index) is not int or not 0 <= turn_index < len(turns):
        raise ValueError("Invalid response to branch from.")
    if turns[turn_index].get("state") != "done":
        raise ValueError("Only completed responses can be branched.")

    old_pi_session = str(cur_thread.get("piSession") or project.meta.get("session") or "")
    checkpoint = project.branch_checkpoint(turn_index)
    active_sessions_dir = project.home / "pi" / "sessions"
    src_root = None
    src_jsonl = None

    if checkpoint is not None:
        cp_sessions = checkpoint / "pi_sessions"
        src_jsonl = _find_session_jsonl(cp_sessions, old_pi_session)
        if src_jsonl is not None:
            src_root = cp_sessions

    if src_jsonl is None:
        last_done = max(
            (i for i, t in enumerate(turns) if isinstance(t, dict) and t.get("state") == "done"),
            default=-1,
        )
        if turn_index == last_done and turn_index == len(turns) - 1:
            src_jsonl = _find_session_jsonl(active_sessions_dir, old_pi_session)
            if src_jsonl is not None:
                src_root = active_sessions_dir
        elif checkpoint is None:
            raise ValueError(
                "Pi session checkpoint after this response is unavailable; branch cannot be created."
            )

    new_pi_session = uuid.uuid4().hex
    if src_jsonl is not None and src_root is not None:
        rel_parent = src_jsonl.parent.relative_to(src_root)
        dest_dir = active_sessions_dir / rel_parent
        _clone_pi_jsonl_with_new_id(src_jsonl, dest_dir, new_pi_session)

    cur_title = str(cur_thread.get("title") or "Thread")
    branch_title = cur_title[:42] + " · Branch"
    branched_turns = copy.deepcopy(turns[: turn_index + 1])
    rules_snap = copy.deepcopy(cur_thread.get("rulesSnapshot"))

    new_thread = _new_thread_dict(
        title=branch_title,
        auto_titled=False,
        kind="chat",
        pi_session=new_pi_session,
        turns=branched_turns,
        pinned=False,
        last_draft_rev=int(project.meta.get("draftRevision", 0) or 0),
        last_memory_rev=int(project.meta.get("memoryRevision", 0) or 0),
        rules_snapshot=rules_snap,
    )
    save_thread(project, new_thread)
    _apply_thread_to_meta(project, new_thread)
    project.save()
    return new_thread


def record_draft_change(project, paths=None, thread_id=None, thread_title=None):
    """Record a draft modification so sibling threads receive a KV-cache-safe sync notice."""
    rev = int(project.meta.get("draftRevision", 0) or 0) + 1
    project.meta["draftRevision"] = rev

    active_tid = str(project.meta.get("activeThreadId") or "")
    editor_tid = str(thread_id if thread_id is not None else active_tid)
    editor_title = str(thread_title or "").strip()
    if not editor_title and editor_tid and THREAD_ID_RE.fullmatch(editor_tid):
        try:
            editor_title = str(load_thread(project, editor_tid).get("title") or "")
        except ValueError:
            editor_title = ""

    file_list = [str(p) for p in (paths or []) if p][:25]
    project.meta["lastDraftEditor"] = {
        "threadId": editor_tid,
        "threadTitle": editor_title[:80],
        "files": file_list,
        "at": time.time(),
    }

    if editor_tid and editor_tid == active_tid and THREAD_ID_RE.fullmatch(active_tid):
        try:
            thread = load_thread(project, active_tid)
            thread["lastDraftRev"] = rev
            save_thread(project, thread)
        except ValueError:
            pass
    return rev


def _read_private_memory(project, limit=MAX_MEMORY_CHARS):
    mem_file = project.home / "memory.md"
    try:
        info = mem_file.lstat()
    except OSError:
        return ""
    if projects.linked(info) or not mem_file.is_file():
        return ""
    try:
        return mem_file.read_text(encoding="utf8", errors="replace")[:limit]
    except OSError:
        return ""


def workspace_sync_notice(project, thread=None):
    """Build a compact KV-cache-safe notice of sibling draft edits, memory updates, or handoffs."""
    if thread is None:
        active_tid = project.meta.get("activeThreadId")
        if not isinstance(active_tid, str) or not THREAD_ID_RE.fullmatch(active_tid):
            return ""
        try:
            thread = load_thread(project, active_tid)
        except ValueError:
            return ""

    parts = []
    cur_draft_rev = int(project.meta.get("draftRevision", 0) or 0)
    thr_draft_rev = int(thread.get("lastDraftRev", 0) or 0)
    editor = project.meta.get("lastDraftEditor")
    if (
        cur_draft_rev > thr_draft_rev
        and isinstance(editor, dict)
        and editor.get("threadId") != thread.get("id")
    ):
        etitle = _clean_title(str(editor.get("threadTitle") or "another thread")) or "another thread"
        files = [str(f) for f in (editor.get("files") or []) if f]
        if files:
            shown = ", ".join(files[:8])
            if len(files) > 8:
                shown += f" (+{len(files) - 8} more)"
        else:
            shown = "workspace files"
        parts.append(
            f'[Workspace sync: Sibling thread "{etitle}" updated draft files ({shown}) '
            "since your last turn. Re-read modified files before editing.]"
        )

    cur_mem_rev = int(project.meta.get("memoryRevision", 0) or 0)
    thr_mem_rev = int(thread.get("lastMemoryRev", 0) or 0)
    if cur_mem_rev > thr_mem_rev:
        snippet = _read_private_memory(project, limit=800).strip()
        if snippet:
            parts.append(f"[Project memory updated: {snippet}]")

    hf = thread.get("handoffFrom")
    turns = thread.get("turns") if isinstance(thread.get("turns"), list) else []
    if (
        isinstance(hf, dict)
        and str(hf.get("summary") or "").strip()
        and len(turns) <= 1
        and not thread.get("handoffDelivered")
    ):
        htitle = _clean_title(str(hf.get("title") or "previous thread")) or "previous thread"
        parts.append(f'[Context carried from "{htitle}":\n{str(hf["summary"]).strip()}]')

    return "\n".join(parts)


def mark_thread_synced(project, tid=None):
    target_tid = tid or project.meta.get("activeThreadId")
    if not isinstance(target_tid, str) or not THREAD_ID_RE.fullmatch(target_tid):
        return None
    thread = load_thread(project, target_tid)
    thread["lastDraftRev"] = int(project.meta.get("draftRevision", 0) or 0)
    thread["lastMemoryRev"] = int(project.meta.get("memoryRevision", 0) or 0)
    thread["handoffDelivered"] = True
    save_thread(project, thread)
    return thread


# ---------------------------------------------------------------------------
# 3. Shared Project Brain & Thread Summarization
# ---------------------------------------------------------------------------


def read_project_memory(project):
    """Read private project memory (memory.md) and draft rule file (WARP/AGENTS/CLAUDE.md)."""
    private_text = _read_private_memory(project, limit=MAX_MEMORY_CHARS)
    project_file = ""
    project_text = ""
    for name in _PROJECT_RULE_FILES:
        try:
            data = projects.read(project.draft, name)
        except (OSError, ValueError):
            data = None
        if data is not None:
            project_file = name
            project_text = data.decode("utf8", errors="replace")[:4000]
            break
    return {
        "private": private_text,
        "projectFile": project_file,
        "projectText": project_text,
    }


def write_project_memory(project, private=None, warp_md=None):
    """Update private memory.md and/or draft WARP.md, bumping memoryRevision."""
    if private is not None:
        if not isinstance(private, str):
            raise ValueError("Private memory must be text.")
        if len(private) > MAX_MEMORY_CHARS:
            raise ValueError(f"Private memory exceeds {MAX_MEMORY_CHARS} characters.")
    if warp_md is not None:
        if not isinstance(warp_md, str):
            raise ValueError("WARP.md content must be text.")
        if len(warp_md) > MAX_MEMORY_CHARS:
            raise ValueError(f"WARP.md exceeds {MAX_MEMORY_CHARS} characters.")
        warp_target = projects.safe(project.draft, "WARP.md")
    else:
        warp_target = None

    if private is not None:
        mem_file = project.home / "memory.md"
        if private.strip():
            projects.atomic(mem_file, private.encode("utf8"))
        else:
            mem_file.unlink(missing_ok=True)

    if warp_md is not None and warp_target is not None:
        encoded = warp_md.encode("utf8")
        if len(encoded) > projects.file_limit("WARP.md"):
            raise ValueError("WARP.md exceeds file size limit.")
        projects.atomic(warp_target, encoded)
        record_draft_change(project, ["WARP.md"])
        project.inspect()

    mem_rev = int(project.meta.get("memoryRevision", 0) or 0) + 1
    project.meta["memoryRevision"] = mem_rev
    active_tid = project.meta.get("activeThreadId")
    if isinstance(active_tid, str) and THREAD_ID_RE.fullmatch(active_tid):
        try:
            thread = load_thread(project, active_tid)
            thread["lastMemoryRev"] = mem_rev
            save_thread(project, thread)
        except ValueError:
            pass
    project.save()
    return read_project_memory(project)


def combined_project_rules(project):
    """Combine draft rule file and private memory.md (bounded to 4,500 chars) for system prompt freeze."""
    mem = read_project_memory(project)
    pfile = mem["projectFile"]
    ptext = mem["projectText"].strip()
    priv = mem["private"].strip()

    if not ptext and not priv:
        return "", ""

    labels = []
    blocks = []
    if ptext:
        labels.append(pfile)
        budget = 2500 if priv else 4500
        blocks.append(f"## {pfile}\n{ptext[:budget]}")
    if priv:
        labels.append("memory.md")
        budget = 1900 if ptext else 4500
        blocks.append(f"## Shared Project Memory\n{priv[:budget]}")

    combined = "\n\n".join(blocks)[:4500]
    return " + ".join(labels), combined


def _extract_files_from_turns(turns):
    seen = []
    seen_set = set()

    def add(val):
        if isinstance(val, str):
            s = val.strip()
            if s and s not in seen_set and len(s) <= 200:
                seen_set.add(s)
                seen.append(s)

    for turn in turns:
        if not isinstance(turn, dict):
            continue
        events = turn.get("events")
        if not isinstance(events, list):
            continue
        for ev in events:
            if not isinstance(ev, dict):
                continue
            for key in ("path", "file", "filePath"):
                if key in ev:
                    add(ev.get(key))
            files = ev.get("files")
            if isinstance(files, list):
                for f in files:
                    add(f)
            args = ev.get("args")
            if isinstance(args, dict):
                for key in ("path", "file", "file_path", "target"):
                    if key in args:
                        add(args.get(key))
    return seen[:20]


def _turn_answer_text(turn):
    if not isinstance(turn, dict):
        return ""
    for key in ("answer", "response", "text", "output"):
        val = turn.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def heuristic_thread_summary(thread):
    """Build a deterministic, compact summary of a thread (<= 1,600 chars)."""
    turns = thread.get("turns") if isinstance(thread.get("turns"), list) else []
    if not turns:
        return "No turns recorded yet."

    prompts = []
    for turn in turns:
        if isinstance(turn, dict):
            p = _clean_title(str(turn.get("prompt") or ""))
            if p:
                prompts.append(p[:180])

    files = _extract_files_from_turns(turns)
    last_answer = ""
    for turn in reversed(turns):
        ans = _turn_answer_text(turn)
        if ans:
            last_answer = re.sub(r"\s+", " ", ans)[:500]
            break

    sections = []
    if prompts:
        sections.append(f"Goal: {prompts[0]}")
        if len(prompts) > 1:
            tail = prompts[-5:]
            sections.append("Recent prompts: " + " | ".join(tail))
    if files:
        sections.append("Files touched: " + ", ".join(files[:15]))
    if last_answer:
        sections.append(f"Latest conclusion: {last_answer}")

    result = "\n".join(sections).strip()
    return result[:1600] if result else "No summary content available."


def summarize_thread(project, tid, oneshot_fn=None, save_to_memory=False):
    """Summarize a thread (via optional oneshot_fn, falling back to heuristic) and cache it."""
    thread = load_thread(project, tid)
    heuristic = heuristic_thread_summary(thread)
    summary = heuristic

    if callable(oneshot_fn) and (thread.get("turns") or []):
        turns = thread.get("turns") or []
        lines = []
        for idx, turn in enumerate(turns[-12:], 1):
            if not isinstance(turn, dict):
                continue
            p = str(turn.get("prompt") or "").strip()[:600]
            a = _turn_answer_text(turn)[:800]
            lines.append(f"Turn {idx} User: {p}\nTurn {idx} Assistant: {a}")
        files = _extract_files_from_turns(turns)
        if files:
            lines.append("Files touched: " + ", ".join(files))
        user_prompt = (
            f"Thread title: {thread.get('title', 'Thread')}\n\n"
            + "\n\n".join(lines)[:9000]
        )
        sys_prompt = (
            "Summarize this coding thread in under 280 words using four concise sections: "
            "Goal, Key Decisions, Files Touched, Open Items. Be factual and terse."
        )
        try:
            generated = oneshot_fn(sys_prompt, user_prompt)
            if isinstance(generated, str) and generated.strip():
                summary = generated.strip()[:2400]
        except Exception:
            summary = heuristic

    thread["summary"] = summary
    save_thread(project, thread)

    if save_to_memory:
        date_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        section = f"### From thread: {thread.get('title', 'Thread')} ({date_str})\n{summary}"
        existing = _read_private_memory(project, limit=MAX_MEMORY_CHARS).strip()
        if existing:
            combined = f"{existing}\n\n{section}"
            if len(combined) > MAX_MEMORY_CHARS:
                if len(section) >= MAX_MEMORY_CHARS:
                    combined = section[:MAX_MEMORY_CHARS]
                else:
                    keep = MAX_MEMORY_CHARS - len(section) - 2
                    combined = existing[-keep:].lstrip() + "\n\n" + section
        else:
            combined = section[:MAX_MEMORY_CHARS]
        write_project_memory(project, private=combined)

    return {
        "threadId": tid,
        "title": str(thread.get("title") or "Thread"),
        "summary": summary,
        "savedToMemory": bool(save_to_memory),
    }


def read_thread_for_tool(project, query):
    """Read-only lookup helper for Pi's read_thread tool (bounded to 5,500 chars)."""
    q = str(query or "").strip()
    active_tid = project.meta.get("activeThreadId")
    threads = _load_all_threads(project)
    threads.sort(key=lambda t: (not bool(t.get("pinned")), -float(t.get("updated") or 0)))

    if not q or q.lower() == "list":
        if not threads:
            return "No threads exist in this project yet."
        lines = [f"Project threads ({len(threads)}):"]
        for t in threads:
            turns = t.get("turns") if isinstance(t.get("turns"), list) else []
            marker = " [active]" if t["id"] == active_tid else ""
            preview = str(t.get("summary") or "").strip()
            if not preview and turns and isinstance(turns[-1], dict):
                preview = str(turns[-1].get("prompt") or "").strip()
            preview = re.sub(r"\s+", " ", preview)[:160]
            lines.append(
                f"- {t['id']} | {t.get('title', 'Thread')}{marker} ({len(turns)} turns)"
                + (f" — {preview}" if preview else "")
            )
        return "\n".join(lines)[:5500]

    q_low = q.lower()
    match = next((t for t in threads if t["id"] == q_low), None)
    if match is None:
        match = next((t for t in threads if t["id"].startswith(q_low)), None)
    if match is None:
        exact_title = [t for t in threads if str(t.get("title") or "").strip().lower() == q_low]
        sub_title = [t for t in threads if q_low in str(t.get("title") or "").lower()]
        if exact_title:
            match = exact_title[0]
        elif sub_title:
            match = max(sub_title, key=lambda t: float(t.get("updated") or 0))

    if match is None:
        available = ", ".join(f"{t['id']} ({t.get('title', 'Thread')})" for t in threads[:12])
        return f"No thread matched '{q}'. Available: {available or 'none'}."

    turns = match.get("turns") if isinstance(match.get("turns"), list) else []
    summary = str(match.get("summary") or "").strip() or heuristic_thread_summary(match)
    parts = [
        f"Thread: {match.get('title', 'Thread')} (id: {match['id']}, turns: {len(turns)})",
        f"Summary:\n{summary[:1800]}",
    ]
    recent = turns[-5:]
    if recent:
        parts.append("Recent turns:")
        start_idx = len(turns) - len(recent) + 1
        for offset, turn in enumerate(recent):
            if not isinstance(turn, dict):
                continue
            p = re.sub(r"\s+", " ", str(turn.get("prompt") or "")).strip()[:450]
            a = re.sub(r"\s+", " ", _turn_answer_text(turn)).strip()[:650]
            parts.append(f"[{start_idx + offset}] User: {p}\nAssistant: {a}")
    return "\n\n".join(parts)[:5500]


# ---------------------------------------------------------------------------
# 4. Sandbox Promotion, File Import, New File, Chat->Project Bridge & Cleanup
# ---------------------------------------------------------------------------


def _sanitize_folder_name(raw_name, fallback="WarpProject"):
    cleaned = _ILLEGAL_WIN_CHARS.sub("-", str(raw_name or "")).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned or cleaned in (".", "..") or _RESERVED_WIN_NAMES.search(cleaned):
        return fallback
    return cleaned[:80].rstrip(" .") or fallback


def promote_sandbox(
    project,
    parent_dir,
    folder_name="",
    display_name="",
    copy_draft=True,
    git_init=False,
):
    """Promote a sandbox playground into a real local project folder."""
    if project.meta.get("kind") != "sandbox":
        raise ValueError("Only sandbox playgrounds can be promoted.")
    if not parent_dir or str(parent_dir).startswith("\\\\"):
        raise ValueError("Pick a local parent directory, not a network path.")

    try:
        parent_path = Path(parent_dir).resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise ValueError("Parent directory does not exist.") from exc

    if (
        not parent_path.is_dir()
        or projects.linked(parent_path.lstat())
        or parent_path == parent_path.parent
        or str(parent_path).startswith("\\\\")
    ):
        raise ValueError("Pick a specific, unlinked local directory.")

    home_resolved = projects.HOME.resolve(strict=False)
    if parent_path.is_relative_to(home_resolved):
        raise ValueError("Cannot promote into the private Work data directory.")

    raw_folder = folder_name or display_name or project.meta.get("name") or "WarpProject"
    clean_folder = _sanitize_folder_name(raw_folder, fallback="WarpProject")
    target = parent_path / clean_folder
    if target.resolve(strict=False).is_relative_to(home_resolved):
        raise ValueError("Cannot promote into the private Work data directory.")

    existed_before = target.exists()
    if target.is_symlink():
        raise ValueError("Target path is a symlink.")
    if existed_before:
        if not target.is_dir() or projects.linked(target.lstat()):
            raise ValueError("Target path is not a valid directory.")
        if any(target.iterdir()):
            raise ValueError("Target folder already exists and is not empty.")

    target.mkdir(parents=True, exist_ok=True)
    src = project.draft if copy_draft else project.base
    try:
        names, _ = projects.scan(src, strict=False)
        for rel in names:
            data = projects.read(src, rel)
            if data is None:
                continue
            dst_file = target / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            dst_file.write_bytes(data)
    except Exception:
        if not existed_before:
            shutil.rmtree(target, ignore_errors=True)
        raise

    git_ok = False
    if git_init:
        git_exe = shutil.which("git.exe") or shutil.which("git")
        if git_exe:
            try:
                res = subprocess.run(
                    [git_exe, "-c", "core.hooksPath=NUL", "init"],
                    cwd=str(target),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ValueError(f"git init failed: {exc}") from exc
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[:240]
                raise ValueError(f"git init failed: {detail or 'unknown error'}")
            git_ok = True

    old_root = project.root
    resolved_target = target.resolve(strict=True)
    project.root = resolved_target
    project.meta["root"] = str(resolved_target)
    project.meta["kind"] = "project"
    project.meta["name"] = (
        str(display_name or clean_folder).strip() or clean_folder
    )[:80]
    project.meta["undo"] = None
    project.refresh()
    record_draft_change(project, [])
    project.save()

    if is_sandbox_root(old_root) and old_root.is_dir():
        shutil.rmtree(old_root, ignore_errors=True)

    return {
        "root": str(project.root),
        "name": project.meta["name"],
        "gitInited": bool(git_ok),
    }


def _clean_subdir(subdir):
    if not subdir:
        return ""
    norm = str(subdir).replace("\\", "/").strip("/")
    if not norm:
        return ""
    parts = norm.split("/")
    for seg in parts:
        if not seg or seg in (".", "..") or projects.DENY.search(seg) or seg.lower() in projects.SKIP:
            raise ValueError("Invalid target subfolder.")
    return "/".join(parts)


def import_files(project, files, subdir=""):
    """Import 1..32 base64-encoded files directly into project.draft."""
    if not isinstance(files, list) or not (1 <= len(files) <= 32):
        raise ValueError("Provide between 1 and 32 files to import.")
    clean_sub = _clean_subdir(subdir)
    imported = []

    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid file payload.")
        name = str(item.get("name") or "").strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"Invalid filename: {name or '(empty)'}")
        b64 = item.get("base64")
        if not isinstance(b64, str):
            raise ValueError(f"Missing base64 data for {name}.")
        b64 = _DATA_URL_B64_RE.sub("", b64.strip())
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 encoding for {name}.") from exc

        rel = f"{clean_sub}/{name}" if clean_sub else name
        dst = projects.safe(project.draft, rel)
        if len(data) > projects.file_limit(rel):
            raise ValueError(f"File too large: {rel}")
        if not projects.is_binary(rel):
            if b"\x00" in data:
                raise ValueError(f"Binary content is not allowed in text file: {rel}")
            try:
                data.decode("utf8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"File must be valid UTF-8: {rel}") from exc

        projects.atomic(dst, data)
        imported.append(rel)

    record_draft_change(project, imported)
    project.inspect()
    return imported


def create_file(project, rel_path, content="", overwrite=False):
    """Create a new UTF-8 text file inside project.draft."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Invalid relative filename.")
    if not isinstance(content, str):
        raise ValueError("File content must be text.")
    rel = rel_path.replace("\\", "/").strip("/")
    if not rel or projects.is_binary(rel):
        raise ValueError("Only supported text files can be created directly.")
    dst = projects.safe(project.draft, rel)
    if dst.exists() and not overwrite:
        raise ValueError("File already exists in draft.")
    data = content.encode("utf8")
    if b"\x00" in data or len(data) > projects.file_limit(rel):
        raise ValueError("Invalid or oversized file content.")
    projects.atomic(dst, data)
    record_draft_change(project, [rel])
    project.inspect()
    return rel


def import_chat_into_project(project, title, messages, include_transcript_file=False):
    """Bridge a Chat conversation into a new project thread (and optional markdown transcript)."""
    if not isinstance(messages, list) or not messages or len(messages) > 200:
        raise ValueError("Provide between 1 and 200 chat messages to import.")
    cleaned_msgs = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned_msgs.append({"role": role, "content": content})
    if not cleaned_msgs:
        raise ValueError("No valid user or assistant messages found.")

    clean_title = _clean_title(title)[:80] or "Imported chat"
    tail = cleaned_msgs[-16:]
    summary_parts = []
    budget = 3400
    used = 0
    for msg in tail:
        label = "User" if msg["role"] == "user" else "Assistant"
        snippet = re.sub(r"\s+", " ", msg["content"])
        if len(snippet) > 480:
            snippet = snippet[:480].rstrip() + "…"
        line = f"- **{label}**: {snippet}"
        if used + len(line) + 1 > budget:
            break
        summary_parts.append(line)
        used += len(line) + 1
    summary = "\n".join(summary_parts)

    transcript_rel = ""
    if include_transcript_file:
        slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:40] or "chat"
        candidate = f"chat-handoff-{slug}.md"
        dst = projects.safe(project.draft, candidate)
        if dst.exists():
            candidate = f"chat-handoff-{slug}-{uuid.uuid4().hex[:6]}.md"
            dst = projects.safe(project.draft, candidate)
        transcript_lines = [f"# {clean_title}", ""]
        for msg in cleaned_msgs:
            label = "User" if msg["role"] == "user" else "Assistant"
            transcript_lines.append(f"## {label}")
            transcript_lines.append(msg["content"])
            transcript_lines.append("")
        transcript_bytes = "\n".join(transcript_lines).encode("utf8")
        if len(transcript_bytes) > projects.file_limit(candidate):
            transcript_bytes = transcript_bytes[: projects.file_limit(candidate)]
        projects.atomic(dst, transcript_bytes)
        transcript_rel = candidate
        record_draft_change(project, [candidate])
        project.inspect()
        summary = f"Full transcript saved in `{transcript_rel}`.\n\n{summary}"[:4000]

    return create_thread(
        project,
        title=clean_title,
        kind="imported",
        handoff_from={"threadId": "chat", "title": clean_title, "summary": summary},
    )


def cleanup_sandbox_root(project):
    """Safely remove a sandbox playground directory on project deletion."""
    if project.meta.get("kind") == "sandbox" and is_sandbox_root(project.root):
        shutil.rmtree(project.root, ignore_errors=True)
        return True
    return False
