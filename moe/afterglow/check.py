"""Exercise the untouched game using real buttons in offline headless Chrome."""

import json
import re
import sys
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

SOL = [[6, 18], [0, 4, 12, 20], [1, 7, 13, 15, 19, 23]]


def flip(state, i):
    return state ^ {
        j for j in range(25) if abs(i // 5 - j // 5) + abs(i % 5 - j % 5) <= 1
    }


def initial(seq):
    result = set()
    for i in seq:
        result = flip(result, i)
    return result


def test(browser, path):
    page = browser.new_page(viewport={"width": 1280, "height": 800}, offline=True)
    page.route("**/*", lambda r: r.abort())
    page.set_default_timeout(1500)
    results = dict.fromkeys(
        [
            "25 buttons",
            "level 1 pattern",
            *[f"toggle {i}" for i in (0, 4, 12, 20, 24)],
            "undo",
            "reset",
            "arrow",
            "space",
            "freeze on loss",
            "recover loss",
            "play after loss",
            "cleared 1",
            "freeze 1",
            "level 2 pattern",
            "cleared 2",
            "freeze 2",
            "level 3 pattern",
            "cleared 3",
            "freeze 3",
            "replay",
            "phone fits",
            "phone click",
            "no runtime errors",
        ],
        False,
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("dialog", lambda d: d.accept())

    def check(name, condition, detail=""):
        results[name] = bool(condition)
        if not condition:
            print("FAIL", name, str(detail)[:160])

    html = path.read_text(encoding="utf-8-sig")

    def reset():
        page.goto("about:blank")
        page.set_content(html, wait_until="domcontentloaded")
        wait(200)

    def wait(ms=95):
        page.wait_for_timeout(ms)

    def cell(i):
        return page.locator(f'button[data-cell="{i}"]').first

    def action(name):
        return (
            page.locator("button:visible")
            .filter(has_text=re.compile(name, re.IGNORECASE))
            .first
        )

    def text():
        return page.locator("body").inner_text()

    def click(i):
        cell(i).click()
        wait()

    def press(name):
        action(name).click()
        wait(200)

    def state():
        return set(
            page.locator('button[data-cell][aria-pressed="true"]').evaluate_all(
                "xs=>xs.map(b=>Number(b.dataset.cell))"
            )
        )

    def shot(suffix):
        page.screenshot(path=str(path.parent / (suffix + ".png")))

    def run(name, func):
        try:
            func()
        except PlaywrightError as e:
            print(name, str(e)[:150])

    a = initial(SOL[0])
    reset()
    shot("desktop")
    print(path.parent.name, text()[:300])
    check("25 buttons", page.locator("button[data-cell]").count() == 25)
    check("level 1 pattern", state() == a, state())

    def moves():
        for i in (0, 4, 12, 20, 24):
            press("reset")
            click(i)
            check("toggle " + str(i), state() == flip(a, i), state())
        press("undo")
        check("undo", state() == a)
        click(1)
        press("reset")
        check("reset", state() == a)

    def keys():
        reset()
        cell(6).focus()
        page.keyboard.press("ArrowRight")
        wait()
        check("arrow", page.evaluate("document.activeElement.dataset.cell") == "7")
        cell(7).focus()
        page.keyboard.press("Space")
        wait()
        check("space", state() == flip(a, 7))

    def loss():
        reset()
        for _ in range(5):
            click(1)
        wait(500)
        shot("loss")
        print("loss", text()[-220:])
        before = state()
        cell(3).evaluate("b=>b.click()")
        wait()
        check("freeze on loss", before == state())
        press("reset")
        check("recover loss", state() == a)
        click(2)
        check("play after loss", state() == flip(a, 2))

    def solve():
        reset()
        for lev, seq in enumerate(SOL, 1):
            check("level " + str(lev) + " pattern", state() == initial(seq), state())
            if lev == 1:
                for _ in range(4):
                    click(2)
                for _ in range(4):
                    press("undo")
            for i in seq:
                click(i)
            wait(500)
            print("solve", lev, text()[-170:])
            check("cleared " + str(lev), not state())
            cell(0).evaluate("b=>b.click()")
            wait()
            check("freeze " + str(lev), not state())
            if lev == 3:
                shot("win")
                press("replay")
                check("replay", state() == a)
            else:
                press("next")

    def phone():
        page.set_viewport_size({"width": 390, "height": 844})
        reset()
        shot("mobile")
        check(
            "phone fits",
            page.evaluate(
                "document.documentElement.scrollWidth<=390 && document.documentElement.scrollHeight<=844"
            ),
        )
        click(18)
        check("phone click", state() == flip(a, 18))

    for name, fn in [
        ("moves", moves),
        ("keys", keys),
        ("loss", loss),
        ("solve", solve),
        ("phone", phone),
    ]:
        run(name, fn)
    print("errors", errors[:2])
    results["no runtime errors"] = not errors
    (path.parent / "tests.json").write_text(json.dumps(results, indent=2))
    print("checks passed", sum(results.values()), "of", len(results))
    page.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(
            "Pass one or more game HTML paths. Results are saved next to each file."
        )
    sys.stdout.reconfigure(encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        for game in sys.argv[1:]:
            test(browser, Path(game))
        browser.close()
