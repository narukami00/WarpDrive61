"""Small declarative action subset shared by preview recordings and browser_check."""

import base64
import math
import re
import tempfile
from pathlib import Path


def normalize(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 20:
        raise ValueError("Record 1 to 20 actions.")
    out = []
    last = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid replay step.")
        kind = item.get("type")
        if kind not in ("click", "fill", "select", "press", "drag", "wheel", "wait"):
            raise ValueError("Only recorded interactions are supported.")
        action = {"type": kind}
        when = max(0, min(int(item.get("at", 0)), 600000))
        if when > last and last:
            action["delay"] = min(1200, when - last)
        last = when
        if kind not in ("press", "wait"):
            sel = item.get("selector")
            if (
                not isinstance(sel, str)
                or not sel
                or len(sel) > 300
                or ">>" in sel
                or re.match(r"^\w+\s*=", sel)
            ):
                raise ValueError("Use a short CSS selector.")
            action["selector"] = sel
        if kind in ("fill", "select"):
            val = item.get("value")
            if not isinstance(val, str) or len(val) > 512:
                raise ValueError("Invalid recorded form value.")
            action["value"] = val
        if kind == "press":
            key = item.get("key", "")
            if not re.fullmatch(
                r"Arrow(Left|Up|Down|Right)|Space|Escape|Tab|Enter|Backspace|Delete|[a-zA-Z0-9]", key
            ):
                raise ValueError("Unsupported replay key.")
            action["key"] = key
            action["ms"] = min(1500, max(0, int(item.get("ms", 40))))
        if kind in ("click", "drag", "wheel"):
            for k in ("x", "y"):
                val = float(item.get(k, 0.5))
                if not math.isfinite(val) or not 0 <= val <= 1:
                    raise ValueError("Invalid offset.")
                action[k] = round(val, 3)
        if kind in ("drag", "wheel"):
            for k in ("dx", "dy"):
                action[k] = max(-1800, min(1800, int(item.get(k, 0))))
        if kind == "wait":
            action["ms"] = max(10, min(1500, int(item.get("ms", 200))))
        out.append(action)
    return out


def static_replay(p, b):
    import webcheck

    actions = normalize(b.get("actions"))
    with tempfile.TemporaryDirectory() as tmp:
        result = webcheck.run(
            p.draft,
            b["entry"],
            actions=actions,
            viewport=b.get("viewport"),
            mode="quick",
            shot_dir=tmp,
            mask_form_fields=True,
        )
        shot = result.get("screenshot") or result.get("fallback")
        data = ""
        if shot:
            raw = (Path(tmp) / Path(shot).name).read_bytes()
            if len(raw) < 12000000:
                data = "data:image/png;base64," + base64.b64encode(raw).decode()
        errors = result.get("errors", [])[:8]
        if result.get("error"):
            errors.append(str(result["error"])[:240])
        return dict(
            frame=data,
            errors=errors,
            actions=result.get("actions", []),
            flags=result.get("visualFlags", []),
            partial=bool(result.get("partial")),
        )


def app_replay(page, items):
    log = []
    for action in normalize(items):
        if action.get("delay"):
            page.wait_for_timeout(action["delay"])
        kind = action["type"]
        if kind == "press":
            page.keyboard.press(action["key"], delay=action["ms"])
        elif kind == "wait":
            page.wait_for_timeout(action["ms"])
        else:
            node = page.locator("css=" + action["selector"]).first
            if kind in ("fill", "select"):
                if kind == "fill":
                    node.fill(action["value"])
                else:
                    node.select_option(action["value"])
            else:
                node.scroll_into_view_if_needed()
                rect = node.bounding_box()
                if not rect:
                    raise ValueError("Replay target is not visible.")
                x = rect["x"] + action["x"] * rect["width"]
                y = rect["y"] + action["y"] * rect["height"]
                page.mouse.move(x, y)
                if kind == "click":
                    page.mouse.click(x, y)
                elif kind == "wheel":
                    page.mouse.wheel(action["dx"], action["dy"])
                else:
                    page.mouse.down()
                    try:
                        page.mouse.move(x + action["dx"], y + action["dy"], steps=8)
                    finally:
                        page.mouse.up()
        log.append(kind + " " + action.get("selector", action.get("key", "")))
    return log
