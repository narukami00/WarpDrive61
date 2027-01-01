"""Read-only report over completed Work runs. Screenshots and images reference archived files directly."""

import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote


def image_card(root, path, label, selected=False):
    if not path or not path.is_file():
        return '<div class="empty">No saved render</div>'
    rel = quote(path.relative_to(root).as_posix())
    return (
        f'<figure class="{"selected" if selected else ""}"><button class="view" data-image="{rel}" title="Inspect render">'
        f'<img src="{rel}" alt="{html.escape(label)}"></button><figcaption>{html.escape(label)}'
        f"{'<b>Kept</b>' if selected else ''}</figcaption></figure>"
    )


def case(root, folder):
    opts = json.loads((folder / "request.json").read_text(encoding="utf8"))
    turn = json.loads((folder / "turn.json").read_text(encoding="utf8"))
    record = turn.get("artContest") or {}
    target = record.get("target", "")
    if not re.fullmatch(r"[\w-]+\.(png|svg)", target):
        return ""
    if not re.fullmatch(r"[a-f0-9]{32}", record["folder"]):
        return ""
    trial = folder / "art-trials" / record["folder"]
    result = folder / "draft" / target
    title = folder.name.replace("-", " ").title()
    title = {
        "Market": "The monsoon market",
        "Dive": "The missing flash",
        "Crossing": "The crossing",
        "Chase": "The chase",
        "Kiln": "The glassblower",
        "Moth": "A thread of gold",
        "Estuary": "Passing squall",
    }.get(title, title)
    tag = folder.parent.name.replace("-", " ")
    status = turn.get("error") or turn.get("verification") or turn.get("state")
    elapsed = int(turn["seconds"])
    thumbs = []
    if result.exists():
        thumbs.append(
            f'<a href="{quote(result.relative_to(root).as_posix())}" download>Save {target}</a>'
        )
    src = result.with_suffix(".paint.txt")
    if src.is_file():
        thumbs.append(f'<a href="{quote(src.relative_to(root).as_posix())}" download>Paint source</a>')
    slug = quote(folder.relative_to(root).as_posix(), safe="")
    chunks = [
        f'<article id="{slug}"><header><div><div class="eyebrow">{html.escape(tag)} &nbsp; / &nbsp; {target[-3:].upper()}</div><h2>{html.escape(title)}</h2></div>'
        f"<aside>{elapsed // 60}m {elapsed % 60:02}s &nbsp; / &nbsp; {turn.get('tools', 0)} calls<br>{html.escape(status)}</aside></header>",
        "<p>" + html.escape(opts["prompt"]) + "</p>",
        '<div class="hero">' + image_card(root, result, "Saved output") + "</div>",
        "<nav>" + "".join(thumbs) + "</nav>",
    ]
    frames = [
        quote(p.relative_to(root).as_posix())
        for p in sorted((folder / "progress").glob("*.png"))
        if re.fullmatch(r"\d+-\d+\.png", p.name)
    ]
    if frames and result.is_file():
        frames.append(quote(result.relative_to(root).as_posix()))
        urls = html.escape(json.dumps(frames), quote=True)
        chunks.append(
            f'<nav class="replay" data-frames="{urls}"><button>Replay</button><input aria-label="Paint progress" type="range" min="0" max="{len(frames) - 1}" value="{len(frames) - 1}"><output>Final</output></nav>'
        )
    for stage in record["stages"]:
        key = stage["stage"]
        if key == "studies":
            heading = "Composition"
            pair = [("Study 1", trial / "study-1.png"), ("Study 2", trial / "study-2.png")]
        elif re.fullmatch(r"pass-\d+", key):
            heading = "Review " + key.split("-")[1]
            pair = [
                ("Initial render", trial / key / "first.png"),
                ("Revision", trial / key / "revision.png"),
            ]
        else:
            continue
        verdict = "Both orders agree" if stage["consensus"] else "No consensus · first retained"
        if stage.get("applied") is False:
            verdict = "Draft changed or comparison stopped"
        elif not stage["votes"]:
            verdict = "No verified change · first retained"
        chunks.append(f'<h3>{heading}<small>{verdict}</small></h3><div class="pair">')
        for i, (label, file) in enumerate(pair):
            chunks.append(
                image_card(root, file, label, i == stage["selected"] and stage.get("applied", True))
            )
        chunks.append("</div>")
        if stage.get("contactCrops"):
            chunks.append(
                '<details><summary>Enlarged contacts shown to the judge</summary><div class="pair">'
            )
            for version, label in zip(("first", "revision"), ("Initial render", "Revision")):
                chunks.append(image_card(root, trial / key / (version + "-contacts.png"), label))
            chunks.append("</div></details>")
        if stage["votes"]:
            chunks.append("<details><summary>Read the visual judgments</summary>")
            for v in stage["votes"]:
                a, b = v["order"]
                chunks.append(
                    f"<h4>A = {pair[a][0]} · B = {pair[b][0]}</h4><p>{html.escape(v['reason'] or 'No vote')}</p>"
                )
            chunks.append("</details>")
    if not any(s["stage"] == "studies" for s in record["stages"]):
        chunks.append(
            '<p class="notice">No study pair was judged. The original workflow continued.</p>'
        )
    notes = [html.escape(event[13:]) for event in turn["events"] if event.startswith("Art review · ")]
    if notes:
        chunks.append(
            "<details><summary>Independent critique</summary><p>"
            + "</p><p>".join(notes)
            + "</p></details>"
        )
    for sheet in record.get("poses", []):
        if not re.fullmatch(r"pose-[a-f0-9]+\.png", sheet["sheet"]):
            continue
        chunks.append(
            "<details><summary>Check body landmarks · "
            + html.escape(sheet.get("phase", "initial"))
            + "</summary>"
            + image_card(
                root, folder / "shots" / sheet["sheet"], "Rendered pixels and intended projection"
            )
            + "</details>"
        )
    chunks.append("</article>")
    return "".join(chunks)


def build(root):
    folders = [f.parent for f in sorted(root.glob("*/*/turn.json"))]
    cases = [case(root, folder) for folder in folders]
    groups = {}
    links = []
    for folder, body in zip(folders, cases):
        if not body:
            continue
        label = folder.relative_to(root).as_posix()
        links.append(f'<a href="#{quote(label, safe="")}">{html.escape(label.replace("/", " · "))}</a>')
        request = json.loads((folder / "request.json").read_text("utf8"))
        target = json.loads((folder / "turn.json").read_text("utf8"))["artContest"]["target"]
        final = folder / "draft" / target
        if final.is_file():
            groups.setdefault((request["prompt"], target), []).append(final)
    pairs = []
    for (prompt, target), assets in groups.items():
        if len(assets) < 2:
            continue
        pairs.append(
            f'<h3>{html.escape(target)}<small>Separate runs with the same request</small></h3><div class="pair">'
        )
        for asset in sorted(assets, key=lambda p: p.stat().st_mtime):
            pairs.append(image_card(root, asset, asset.parents[2].name.replace("-", " ")))
        pairs.append("</div>")
    cases.insert(
        0,
        '<nav class="index">'
        + "".join(links)
        + "</nav>"
        + ('<div class="comparisons">' + "".join(pairs) + "</div>" if pairs else ""),
    )
    if not folders:
        raise RuntimeError("No completed trials")
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (root / "gallery.html").write_text(template.replace("<!--CASES-->", "".join(cases)), "utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
