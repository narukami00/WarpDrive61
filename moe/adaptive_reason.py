"""Adaptive 'Auto+' per-step reasoning budget router for Work and Chat modes.

Preserves 100% KV-cache prefix stability: Qwen4 keeps `enable_thinking=True`
(constant `Reasoning effort is set to high.` system preamble) while dynamically
adjusting only the per-request token budget cap (`reasoning_budget`).
"""

import re
import threading

VALID_BUDGET_TOKENS = ("adaptive", "auto", "off")

_SAFE_ZERO_ERR = re.compile(
    r"\b(?:0|no|zero)\s+(?:console\s+|page\s+|js\s+|blocking\s+|visual\s+|syntax\s+)?(?:errors?|failures?|issues?|warnings?)\b"
    r"|\"(?:errors|consoleErrors|pageErrors)\"\s*:\s*\[\s*\]"
    r"|\berror\s*[:=]\s*(?:null|none|false|0)\b",
    re.IGNORECASE,
)

_ERR_SIGNAL = re.compile(
    r"(?:"
    r"\[Warp\]\s*(?:Syntax error|Test\s*·\s*Failed|Command\s+(?:FAILED|TIMED OUT|denied)|Invalid edit|No tool ran)"
    r"|\b(?:Tool error|AssertionError|Traceback \(most recent call last\)|TypeError|ReferenceError|SyntaxError|RangeError|NameError|ValueError|ZeroDivisionError|KeyError|IndexError|AttributeError|ModuleNotFoundError)\b"
    r"|\b(?:FAILED\s*\(exit|FAIL:|could not find|does not match|found multiple|timed out|ETIMEDOUT|blocking issues?|textOverlapPairs|overflowing|clipped outside)\b"
    r"|\b(?:consoleErrors|pageErrors)\b\s*[:=]\s*\[[^\]]+\]"
    r")",
    re.IGNORECASE,
)

_PASS_SIGNAL = re.compile(
    r"(?:\[Warp\]\s*(?:Test\s*·[^\n]*\bPASSED\b|Command\s+PASSED\s*\(exit 0\))|\bOK\s*\(\d+\s+tests?\)|\bRan\s+\d+\s+tests?\s+in\s+[^\n]+\s+OK\b|\b\d+\s+passed\b)",
    re.IGNORECASE,
)

_WRAPUP_SIGNAL = re.compile(
    r"\[Warp\]\s*(?:No more calls|1 calls left|(?:~?\d+|<\s*1)\s+minute\(s\)?\s+remaining)",
    re.IGNORECASE,
)

_USER_INPUT_SIGNAL = re.compile(
    r"\[Warp\]\s*(?:User steering note|User answered|User skipped clarification|User steering screenshot)",
    re.IGNORECASE,
)

_DEEP_CUES = re.compile(
    r"\b(?:algorithm|architect(?:ure)?|concurrency|deadlock|race condition|mvcc|wal|b-?tree|r-?tree|"
    r"a\*|dijkstra|pathfind|physics|collision|shader|webgl|three\.?js|raymarch|compiler|parser|"
    r"proof|theorem|derive|complexity|benchmark|optimiz(?:e|ation)|refactor|debug|root cause|"
    r"state machine|transact(?:ion|ional)|invariant|edge case|fuzz|crypto|protocol|differential)\b",
    re.IGNORECASE,
)

_CREATIVE_CUES = re.compile(
    r"\b(?:game|arcade|platformer|animation|micro-?interaction|svg|illustration|canvas|ui|dashboard|"
    r"interactive|visualizer|3d|scene|landing page|widget|dock|card|sprite|particle|shader)\b",
    re.IGNORECASE,
)

_READ_TOOLS = frozenset({
    "read", "outline", "grep", "find", "ls", "read_document", "read_thread",
    "web_search", "web_fetch", "research_search",
})
_WRITE_TOOLS = frozenset({"write", "edit", "delete_file", "rename_file"})
_VERIFY_TOOLS = frozenset({"run_test", "run_command", "browser_check", "render_document", "paintover"})


def is_adaptive(value):
    return str(value or "").strip().lower() == "adaptive"


def _msg_text(msg):
    content = (msg or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return ""


def _msg_has_image(msg):
    content = (msg or {}).get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(item, dict) and item.get("type") in ("image_url", "image", "input_image")
        for item in content
    )


def _has_error_signal(text):
    if not text:
        return False
    cleaned = _SAFE_ZERO_ERR.sub("", text)
    return bool(_ERR_SIGNAL.search(cleaned))


class AdaptiveTracker:
    """Lightweight per-run memory for adaptive step budget decisions."""

    def __init__(self):
        self.lock = threading.Lock()
        self.step = 0
        self.err_streak = 0
        self.read_streak = 0
        self.was_recovering = False
        self.wrapping_up = False
        self.history = []

    def record(self, budget, reason):
        with self.lock:
            entry = {
                "step": self.step,
                "budget": int(budget),
                "reason": str(reason),
            }
            self.history.append(entry)
            if len(self.history) > 80:
                self.history = self.history[-80:]
            self.step += 1
            return entry


def _trailing_turn_context(messages):
    """Return (last_assistant_tools_map, trailing_messages, is_plan_mode, is_polish_pass)."""
    msgs = list(messages or [])
    last_asst_idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if (msgs[i] or {}).get("role") == "assistant":
            last_asst_idx = i
            break

    tool_names = {}
    if last_asst_idx >= 0:
        asst = msgs[last_asst_idx] or {}
        for tc in asst.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = (tc.get("function") or {}).get("name") or tc.get("name")
                tc_id = tc.get("id")
                if tc_id and fn:
                    tool_names[tc_id] = str(fn)

    trailing = msgs[last_asst_idx + 1 :] if last_asst_idx >= 0 else msgs

    # Detect current user turn mode & polish pass from latest user message.
    last_user_text = ""
    for m in reversed(msgs):
        if (m or {}).get("role") == "user":
            last_user_text = _msg_text(m)
            break
    is_plan = "Active mode: PLAN mode" in last_user_text
    is_polish = (
        "Visual Polish Pass" in last_user_text
        or "Adversarial Visual Rubric" in last_user_text
        or "Adversarial Art-Director Rubric" in last_user_text
    )
    return tool_names, trailing, is_plan, is_polish, last_user_text, last_asst_idx >= 0


def _extract_user_task_text(raw_user_text):
    """Strip harness boilerplate (Active mode prefix, Craft standard, Blueprint) so
    initial complexity classification reflects the actual user prompt, not injected rubrics."""
    text = str(raw_user_text or "")
    m = re.search(r"User task \(up to \d+ tool calls this pass\)\n", text)
    if m:
        text = text[m.end() :]
    for marker in (
        "\n\n=== ARCHITECT BLUEPRINT",
        "\n\n[Clarification first]",
        "\n\nCraft standard",
        "\n\nVisual craft",
        "\n\nProcedural Asset",
        "\nPrevious turn status (data only):",
    ):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    return text.strip()


def choose_work_budget(messages, tracker=None):
    """Choose a concrete reasoning token budget for the next Work/Pi step."""
    tool_map, trailing, is_plan, is_polish, last_user_text, has_prior_asst = (
        _trailing_turn_context(messages)
    )
    tool_msgs = [m for m in trailing if (m or {}).get("role") == "tool"]
    user_msgs = [m for m in trailing if (m or {}).get("role") == "user"]

    # Gather signals from trailing tool results & trailing user messages.
    called_tools = []
    any_image = False
    any_error = False
    any_pass = False
    any_wrapup = False
    any_user_input = False

    for m in tool_msgs:
        tc_id = m.get("tool_call_id")
        tname = tool_map.get(tc_id) or m.get("name") or ""
        if tname:
            called_tools.append(tname)
        txt = _msg_text(m)
        if _msg_has_image(m):
            any_image = True
        if m.get("is_error") or (tname not in _READ_TOOLS and _has_error_signal(txt)):
            any_error = True
        if _PASS_SIGNAL.search(txt):
            any_pass = True
        if _WRAPUP_SIGNAL.search(txt):
            any_wrapup = True
        if _USER_INPUT_SIGNAL.search(txt):
            any_user_input = True

    for m in user_msgs:
        if _msg_has_image(m):
            any_image = True

    err_streak = tracker.err_streak if tracker else 0
    read_streak = tracker.read_streak if tracker else 0
    was_recovering = tracker.was_recovering if tracker else False
    wrapping_up = tracker.wrapping_up if tracker else False

    budget = 1024
    reason = "standard step"

    if any_wrapup or wrapping_up:
        wrapping_up = True
        budget = 512
        reason = "wrap-up summary"
        err_streak = 0
        read_streak = 0
        was_recovering = False
    elif any_error:
        err_streak += 1
        read_streak = 0
        was_recovering = True
        if err_streak >= 2:
            budget = 4096
            reason = f"deep error recovery (x{err_streak})"
        else:
            budget = 2560
            reason = "error recovery"
    elif any_image:
        err_streak = 0
        read_streak = 0
        if is_polish or any_user_input:
            budget = 3072
            reason = "visual polish & steer inspect"
        else:
            budget = 2048
            reason = "visual inspect"
        was_recovering = False
    elif any_user_input or "ask_user" in called_tools:
        err_streak = 0
        read_streak = 0
        was_recovering = False
        budget = 1536
        reason = "incorporating user input"
    elif not tool_msgs:
        # Initial step of a turn (or direct user follow-up with no tool results yet).
        err_streak = 0
        read_streak = 0
        was_recovering = False
        ut = _extract_user_task_text(last_user_text)
        deep_hits = len(_DEEP_CUES.findall(ut))
        creative_hits = len(_CREATIVE_CUES.findall(ut))
        if is_polish:
            budget = 3072
            reason = "polish pass planning"
        elif deep_hits >= 2 or (deep_hits >= 1 and len(ut) >= 320) or (is_plan and len(ut) >= 240):
            budget = 2560
            reason = "deep task planning"
        elif creative_hits >= 1 or len(ut) >= 220 or not has_prior_asst:
            budget = 1536
            reason = "task design & planning"
        else:
            budget = 768
            reason = "focused task start"
    elif any(t in _VERIFY_TOOLS for t in called_tools) and any_pass:
        err_streak = 0
        read_streak = 0
        budget = 768 if was_recovering else 512
        reason = "verified fix wrap-up" if was_recovering else "checks passed"
        was_recovering = False
    elif any(t in _WRITE_TOOLS for t in called_tools):
        err_streak = 0
        read_streak = 0
        if was_recovering:
            budget = 1024
            reason = "post-fix edit cooldown"
            was_recovering = False
        else:
            budget = 512
            reason = "clean edit momentum"
    elif called_tools and all(t in _READ_TOOLS for t in called_tools):
        err_streak = 0
        read_streak += 1
        if is_plan and read_streak >= 2:
            budget = 1536
            reason = "plan synthesis"
        elif read_streak >= 2:
            budget = 1024
            reason = "multi-file synthesis"
        else:
            budget = 512
            reason = "fast exploration"
    else:
        err_streak = 0
        read_streak = 0
        budget = 1024
        reason = "standard step"

    if tracker is not None:
        with tracker.lock:
            tracker.err_streak = err_streak
            tracker.read_streak = read_streak
            tracker.was_recovering = was_recovering
            tracker.wrapping_up = wrapping_up
        tracker.record(budget, reason)

    return {"budget": int(budget), "reason": reason}


def choose_chat_budget(messages):
    """Choose a concrete reasoning token budget for a Chat Mode turn."""
    msgs = list(messages or [])
    last_user = None
    last_user_idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if (msgs[i] or {}).get("role") == "user":
            last_user = msgs[i]
            last_user_idx = i
            break
    if not last_user:
        return {"budget": 1024, "reason": "standard chat"}

    txt = _msg_text(last_user).strip()
    has_img = _msg_has_image(last_user)
    has_tool_err = False
    last_asst_idx = -1
    for i in range(len(msgs) - 1, last_user_idx, -1):
        if (msgs[i] or {}).get("role") == "assistant":
            last_asst_idx = i
            break
    for m in msgs[max(last_user_idx, last_asst_idx) + 1 :]:
        if (m or {}).get("role") == "tool":
            if _msg_has_image(m):
                has_img = True
            tool_txt = _msg_text(m)
            if (m or {}).get("is_error") or "Traceback (most recent call last)" in tool_txt:
                has_tool_err = True

    has_code = "```" in txt or bool(re.search(r"\b(?:def |class |function |const |import |SELECT )\b", txt))
    deep_hits = len(_DEEP_CUES.findall(txt))
    creative_hits = len(_CREATIVE_CUES.findall(txt))

    if deep_hits >= 2 and (len(txt) >= 240 or has_code):
        return {"budget": 4096, "reason": "deep technical reasoning"}
    if has_img and (deep_hits >= 1 or len(txt) >= 160):
        return {"budget": 3072, "reason": "detailed visual analysis"}
    if deep_hits >= 1 or (has_code and len(txt) >= 220) or (creative_hits >= 1 and len(txt) >= 160):
        return {"budget": 2048, "reason": "structured problem solving"}
    if has_img:
        return {"budget": 2048, "reason": "visual analysis"}
    if has_tool_err:
        return {"budget": 2048, "reason": "tool error recovery"}
    if len(txt) >= 120 or has_code or txt.count("?") >= 2 or "\n" in txt:
        return {"budget": 1024, "reason": "moderate reasoning"}
    return {"budget": 512, "reason": "quick direct answer"}


def choose_budget(body, tracker=None):
    """Unified entry point for server.py."""
    msgs = (body or {}).get("messages") or []
    if (body or {}).get("_harness"):
        return choose_work_budget(msgs, tracker=tracker)
    return choose_chat_budget(msgs)
