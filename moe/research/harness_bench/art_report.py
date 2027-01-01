"""Offline two-arm viewer. Uses only the Pi draft PNG and SVG as image sources."""

import html
import json
import sys
from pathlib import Path

TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Pi / Art trials</title>
<style>
:root{color-scheme:dark;font:16px/1.5 Segoe UI,sans-serif;color:#f6f3ec;background:#141619}
*{box-sizing:border-box}body{max-width:1680px;margin:auto;padding:3vw}
header,nav,.caption{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding-bottom:24px;border-bottom:1px solid #36383c}strong{letter-spacing:.09em;color:#ace4c8;font-size:14px}
button{font:inherit;font-size:14px;color:inherit;background:#24272a;border:1px solid #434649;padding:7px 16px;border-radius:20px;cursor:pointer}
button[aria-pressed=true]{background:#ace4c8;color:#14271e}h1{font:normal clamp(32px,4vw,58px) Georgia;margin:24px 0 8px}
p{max-width:900px;color:#c1c2c2;margin:0 0 24px}section{margin-bottom:48px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.frame{aspect-ratio:3/2;display:grid;place-items:center;background:#202227;overflow:hidden;border-radius:6px}
img{display:block;width:100%;height:100%;object-fit:contain;min-height:0;min-width:0}
.caption{margin:10px 0}span,small{font-size:14px;color:#b5b8b8}small{display:block;margin:9px 0;overflow-wrap:anywhere}
body.gray img{filter:grayscale(1)}body.soft img{filter:grayscale(1) blur(8px)}body.mini img{width:120px;height:120px}
body.mini .frame{aspect-ratio:auto;height:160px}body.stack .grid{grid-template-columns:1fr}.grid article:nth-child(3){grid-column:1/-1;max-width:960px;width:100%;margin:auto}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
</style>
<header><strong>WARPDRIVE61 &nbsp; / &nbsp; PI ART TRIALS</strong>
<nav><button data-mode="" aria-pressed="true">Original</button><button data-mode="gray">Values</button>
<button data-mode="soft">Soft focus</button><button data-mode="mini">Thumbnail</button><button data-mode="stack">Full width</button></nav></header>
<main>__CONTENT__</main>
<script>
const buttons=document.querySelectorAll("button");
for(const b of buttons)b.onclick=()=>{document.body.className=b.dataset.mode;for(const item of buttons)item.setAttribute("aria-pressed",String(b===item))};
</script></html>"""


def build(root):
    blocks = []
    for name, title, filename in (
        ("harbor", "Harbor at twilight", "harbor.png"),
        ("fox", "The tightrope", "fox.svg"),
    ):
        arms = []
        request = None
        versions = [("baseline", "Before"), ("upgraded", "After")]
        if (root / "retest" / name / "turn.json").exists():
            versions.append(("retest", "Revised engine · fresh run"))
        for arm, label in versions:
            folder = root / arm / name
            opts = json.loads((folder / "request.json").read_text())
            for key in ("id", "revision"):
                opts.pop(key, None)
            if request is not None and opts != request:
                raise ValueError("Mismatched requests")
            request = opts
            turn = json.loads((folder / "turn.json").read_text(encoding="utf8"))
            file = folder / "draft" / filename
            if file.is_file() and file.resolve().parent == (folder / "draft").resolve():
                view = f'<img alt="{label} {name}" src="{arm}/{name}/draft/{filename}">'
            else:
                view = f"<span>No {filename} delivered</span>"
            note = html.escape(str(turn.get("error") or turn.get("verification") or turn.get("state")))
            seconds = round(turn.get("seconds", 0))
            arms.append(
                f'<article><div class="caption"><b>{label}</b><span>{seconds}s · {turn.get("tools", 0)} calls</span></div><div class="frame">{view}</div><small>{note}</small></article>'
            )
        blocks.append(
            f'<section><h1>{title}</h1><p>{html.escape(request["prompt"])}</p><div class="grid">{"".join(arms)}</div></section>'
        )
    (root / "index.html").write_text(TEMPLATE.replace("__CONTENT__", "".join(blocks)), encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
