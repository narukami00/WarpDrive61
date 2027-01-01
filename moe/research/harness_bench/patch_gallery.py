"""Local read-only side-by-side of the actual edited pixels, with audited final passes."""

import json
import html
import sys
from pathlib import Path
from urllib.parse import quote

from PIL import Image


def build(root):
    panels = []
    for title, case in (
        ("Rolled cuff", "cuff"),
        ("Courier insignia", "badge"),
        ("A rainy window", "window"),
        ("A visitor in the kelp", "kelp"),
    ):
        runs = []
        for method in ("svg", "brush"):
            folder = root / f"{case}-{method}"
            if (folder / "audit.json").is_file():
                runs.append((method, folder, json.loads((folder / "audit.json").read_text("utf8"))))
        if not runs:
            continue
        assert len(set(r["sourceSHA"] for _, _, r in runs)) == 1
        x, y, w, h = runs[0][2]["rect"]
        src = runs[0][1] / "source.png"
        W, H = Image.open(src).size
        pad = min(42, x, y, W - x - w, H - y - h)

        def card(path, name, caption):
            if not path or not path.is_file():
                return f"<figure><strong>{name}</strong><p>No rendered output</p></figure>"
            link = quote(path.relative_to(root).as_posix())
            px, py = x - pad, y - pad
            width, height = w + 2 * pad, h + 2 * pad
            return f'''<figure><strong>{name}</strong>
            <a href="{link}" style="aspect-ratio:{width}/{height}"><img alt="{name}" src="{link}" style="width:{100 * W / width}%;left:{-100 * px / width}%;top:{-100 * py / height}%"></a>
            <small>{html.escape(caption)}</small></figure>'''

        prompt = json.loads((runs[0][1] / "request.json").read_text("utf8"))["prompt"].split(
            " Confine"
        )[0]
        panels.append("<section><h2>" + title + "</h2><p>" + html.escape(prompt) + "</p><div>")
        panels.append(card(src, "Source", f"Allowed area {w} × {h} at ({x}, {y})"))
        for method, folder, r in runs:
            last = r["results"][-1] if r["results"] else {}
            path = folder / "draft" / last["path"] if "path" in last else None
            label = "SVG" if method == "svg" else "Brush"
            info = f"{r['state']} · {r['seconds']:.0f}s · {r['tools']} calls"
            if "outside" in last:
                info += (
                    f" · {last['changed']} changed · {last['outside']} outside · {last['alpha']} alpha"
                )
            panels.append(card(path, label, info))
        panels.append("</div></section>")
    (root / "index.html").write_text(
        """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Pi · Paint-over trials</title>
<style>body{margin:4vw auto;background:#141714;color:#edeae0;font:16px/1.5 system-ui;width:91%;max-width:1300px}h1,h2{font:normal 44px Georgia;margin:18px 0}h2{font-size:32px}small,p{color:#bcc4bd}p{max-width:78ch}strong{color:#beddb9}section{margin-top:38px;padding:16px 0;border-top:1px solid #414841}div{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}figure{margin:0}a{display:block;position:relative;overflow:hidden;margin:12px 0;border-radius:8px}img{position:absolute;height:auto}@media(max-width:720px){div{grid-template-columns:1fr}}</style>
<h1>Paint-over trials</h1><p>Qwen4 · Pi Work · 1,024 thinking tokens. Identical crops show the last rendered pass for each medium. Open an image to inspect the full canvas.</p>"""
        + "".join(panels),
        "utf8",
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
