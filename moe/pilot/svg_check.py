"""Check the poster brief and render it as an image in offline Chrome."""

import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from playwright.sync_api import sync_playwright


def run(path):
    svg = path.read_text(encoding="utf8")
    root = ElementTree.fromstring(svg)
    ids = [e.attrib["id"] for e in root.iter() if "id" in e.attrib]
    names = [e.tag.split("}")[-1] for e in root.iter()]
    groups = {e.attrib.get("id") for e in root.iter() if e.tag.endswith("}g")}
    links = set(re.findall(r'(?:href="|url\()#([\w.-]+)', svg))
    title = " ".join(
        " ".join(e.itertext()) for e in root.iter() if e.tag.endswith("}text")
    )
    checks = {
        "dimensions": root.get("viewBox") == "0 0 900 1200",
        "namespace": root.tag == "{http://www.w3.org/2000/svg}svg",
        "role": root.get("role") == "img",
        "title": "title" in names,
        "desc": "desc" in names,
        "groups": {"sky", "cliffs", "lighthouse", "sea", "type", "frame"} <= groups,
        "unique ids": len(ids) == len(set(ids)),
        "local references": bool(links) and links <= set(ids),
        "symbol reuse": "use" in names,
        "clip": "clipPath" in names and "clip-path=" in svg,
        "linear": names.count("linearGradient") >= 2,
        "radial": "radialGradient" in names,
        "headline": "TIDAL SIGNAL" in title,
        "subtitle": "NORTH ATLANTIC / 62° N" in " ".join(title.split()),
    }
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = b.new_page(viewport={"width": 630, "height": 840}, offline=True)
        page.route("**/*", lambda r: r.abort())
        page.set_content('<style>*{margin:0}</style><img width="630" height="840">')
        checks["renders"] = page.evaluate(
            """async svg=>{
            let img=document.querySelector('img')
            img.src=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml'}))
            await img.decode()
            return img.naturalWidth>0
        }""",
            svg,
        )
        page.screenshot(path=str(path.parent / "poster.png"))
        b.close()
    print(sum(checks.values()), len(checks), [k for k, v in checks.items() if not v])
    (path.parent / "checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
