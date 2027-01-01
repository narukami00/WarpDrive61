"""Audit archived Work trials and test the offline gallery with real Chrome.

Only use this tool on local archives produced by art_trial.py. Model SVGs
are loaded as images, never opened as executable browser documents.
"""

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_case(folder):
    turn = json.loads((folder / "turn.json").read_text("utf8"))
    record = turn.get("artContest") or {}
    asset = record["target"]
    assert re.fullmatch(r"[\w-]+\.(png|svg)", asset), asset
    assert re.fullmatch(r"[a-f0-9]{32}", record["folder"])
    trial = folder / "art-trials" / record["folder"]
    draft = folder / "draft" / asset
    if asset.endswith(".png"):
        src = draft.with_suffix(".paint.txt")
        with Image.open(draft) as im:
            assert im.info["SourceSHA256"] == file_sha(src), src
            assert im.info["PiSource"] == src.name
            im.verify()
    else:
        data = draft.read_bytes()
        assert b"<!ENTITY" not in data.upper()
        assert ET.fromstring(data).tag.split("}")[-1] == "svg"
    retained = None
    selections = []
    for stage in record["stages"]:
        key = stage["stage"]
        votes = stage["votes"]
        assert [v["order"] for v in votes] == [[0, 1], [1, 0]][: len(votes)], key
        outcomes = [v["choice"] for v in votes]
        assert stage["selected"] == int(outcomes == [1, 1])
        assert stage["consensus"] == (outcomes in ([0, 0], [1, 1]))
        selections.append([key, outcomes, stage["selected"]])
        if key == "studies":
            for n in (1, 2):
                with Image.open(trial / f"study-{n}.png") as im:
                    im.verify()
        elif re.fullmatch(r"pass-\d+", key) and stage.get("applied", True):
            retained = trial / key / ("revision" if stage["selected"] else "first")
            assert retained.is_dir()
    if retained:
        for path in retained.iterdir():
            assert file_sha(path) == file_sha(folder / "draft" / path.name), path
    for row in record.get("poses", []):
        assert re.fullmatch(r"pose-[a-f0-9]{32}\.png", row["sheet"])
        with Image.open(folder / "shots" / row["sheet"]) as sheet:
            assert sheet.height == 342 * len(row["actors"])
            sheet.verify()
    return dict(
        asset=asset,
        seconds=turn["seconds"],
        state=turn.get("state"),
        error=turn.get("error"),
        tools=turn.get("tools"),
        votes=selections,
        sourceVerified=bool(retained),
        sha256=file_sha(draft),
    )


def check(root):
    results = {}
    for path in sorted(root.glob("*/*/turn.json")):
        if not json.loads(path.read_text("utf8")).get("artContest"):continue
        label = path.parent.relative_to(root).as_posix()
        item = check_case(path.parent)
        results[label] = item
        print(label, item["seconds"], item["state"], item["votes"], item["sha256"][:12])
    dest = root / "captures"
    dest.mkdir(exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1366, "height": 980})
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(root.as_uri() + "/")
                else route.abort()
            ),
        )
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto((root / "gallery.html").as_uri())
        page.locator("article").first.wait_for()
        assert page.locator("article").count() == len(results)
        page.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
        page.evaluate(
            "Promise.all(Array.from(document.querySelectorAll('main img'),img=>img.decode()))"
        )
        assert page.evaluate(
            "Array.from(document.querySelectorAll('main img')).every(i=>i.naturalWidth&&i.naturalHeight)"
        )
        assert page.evaluate(
            "Array.from(document.querySelectorAll('a[download]')).every(i=>i.protocol==='file:')"
        )
        for i in range(len(results)):
            node = page.locator("article").nth(i)
            hero = node.locator(".hero img")
            src = hero.get_attribute("src")
            label = src.split("/draft/")[0]
            assert label in results, label
            name = label.replace("/", "-")
            hero.screenshot(path=dest / f"{name}.png")
            replay=node.locator(".replay")
            if replay.count():
                timeline=replay.locator("input")
                play=replay.locator("button")
                play.click()
                assert "/progress/" in hero.get_attribute("src")
                play.click()
                timeline.press("End")
                assert hero.get_attribute("src")==src
                assert replay.locator("output").inner_text()=="Final"
                for progress in (root/label/"progress").glob("*.png"):
                    with Image.open(progress) as still:
                        still.verify()
            if node.locator(".pair").count():
                node.locator(".pair").last.screenshot(path=dest / f"{name}-pair.png")
        page.locator("article .view").first.click()
        page.locator("dialog[open] img").evaluate("i=>i.decode()")
        page.locator("dialog button").click()
        assert page.locator("dialog[open]").count() == 0
        for mode in ("values", "small", ""):
            page.locator(f'[data-mode="{mode}"]').click()
            assert page.evaluate("document.body.className") == mode
        if page.locator(".comparisons").count():
            page.locator(".comparisons .pair").first.screenshot(path=dest / "comparison.png")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=dest / "mobile.png")
        assert not errors, errors
        browser.close()
    (dest / "verification.json").write_text(json.dumps(results, indent=2), "utf8")
    print("Chrome desktop, mobile, image decode, zoom, three modes and archives verified")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
