"""Offline browser checks for the ION DRIFT brief. Review generated files before use."""

import json
import sys
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

# Advance only animation frames so collision timings are reproducible.
CLOCK = """() => {
 let t = 100, next=1, q=new Map();
 window.requestAnimationFrame=fn=>{q.set(next,fn);return next++};
 window.cancelAnimationFrame=id=>q.delete(id);
 performance.now=()=>t;
 window.advance=(ms)=>{
   const end=t+ms;
   while(t<end){
      const batch=[...q.values()];q.clear();t=Math.min(end,t+1000/60);
      batch.forEach(fn=>fn(t));
   }
 };
}"""


def run(browser, path):
    p = browser.new_page(offline=True, viewport={"width": 1280, "height": 800})
    p.route("**/*", lambda route: route.abort())
    p.set_default_timeout(1700)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    html = path.read_text(encoding="utf8")

    def reset():
        p.goto("about:blank")
        p.evaluate(CLOCK)
        p.set_content(html)
        step(80)

    def step(ms=50):
        p.evaluate("ms=>advance(ms)", ms)

    def key(k):
        p.keyboard.press(k)
        step(20)

    def click(id):
        selector = {"start": "#startBtn", "restart": "#againBtn"}.get(id)
        button = (
            p.locator(selector)
            if selector and p.is_visible(selector)
            else p.locator("#" + id)
        )
        button.click(timeout=1400)
        step(20)

    def val(id):
        return p.evaluate(
            """id=>Number(document.getElementById(id)?.textContent.match(/\\d+/)?.[0]??-1)""",
            id,
        )

    def stats():
        return tuple(map(val, ["lane", "shields", "score", "wave"]))

    def shot(tag):
        p.screenshot(path=str(path.parent / (tag + ".png")))

    def body():
        return p.locator("body").inner_text().upper()

    results = {}

    def check(name, value):
        results[name] = bool(value)
        print(name, bool(value), stats(), flush=True)

    def controls():
        reset()
        shot("title")
        check(
            "Title and start",
            "ION" in body() and "DRIFT" in body() and p.is_visible("#start"),
        )
        click("start")
        check("Initial counters", stats() == (1, 3, 0, 0))
        key("ArrowLeft")
        key("a")
        check("Left clamp", val("lane") == 0)
        key("ArrowRight")
        key("d")
        key("d")
        check("Right clamp", val("lane") == 2)
        click("left")
        x = val("lane")
        click("right")
        check("Onscreen controls", x == 1 and val("lane") == 2)
        step(700)
        shot("race")

        # The HUD lives outside the canvas. Sample the road below the horizon.
        def pixels():
            return p.evaluate("""()=>{
              const c=document.querySelector('canvas'),x=c.getContext('2d')
              const data=x.getImageData(0,Math.floor(c.height*.47),c.width,Math.floor(c.height*.52)).data
              let cyan=0,red=0,ship=0
              for(let i=0;i<data.length;i+=4){
                if(data[i+3]<225)continue;let [r,g,b]=[data[i],data[i+1],data[i+2]]
                if(g>130&&b>140&&r<90)cyan++
                if(r>165&&g<150&&b<145&&i>c.width*c.height*.025*4)red++
                if(b>170&&g>170&&r>140)ship++
              }
              return [cyan,red,ship]
            }""")

        cyan, red, ship = pixels()
        print("Pixels below horizon", cyan, red, ship)
        check("Cyan road visible", cyan > 80)
        check("Barrier visible", red > 120)
        check("Bright hull visible", ship > 120)
        key("p")
        before = stats()
        step(2100)
        check("Pause", stats() == before)
        key("p")
        step(850)
        check("Resume and crystal", stats() == (2, 3, 10, 1))
        click("pause")
        before = stats()
        step(1700)
        check("Pause button", stats() == before)

    def lose():
        reset()
        click("start")
        step(1400)
        check("Before first impact", stats() == (1, 3, 0, 0))
        step(150)
        check("First hit", stats() == (1, 2, 0, 1))
        step(9000)
        shot("loss")
        check("Game over", val("shields") == 0 and "GAME OVER" in body())
        a = stats()
        step(1900)
        check("Loss freezes", val("shields") == 0 and a == stats())
        click("restart")
        check("Restart after loss", stats() == (1, 3, 0, 0))

    def win():
        reset()
        click("start")
        step(70)
        allwaves = True
        for i in range(18):
            target = [2, 1, 0][i % 3]
            diff = target - val("lane")
            for j in range(min(abs(diff), 2)):
                key("ArrowLeft" if diff < 0 else "ArrowRight")
            step(1500 - 20 * abs(diff))
            allwaves = allwaves and stats() == (target, 3, 10 * (i + 1), i + 1)
        shot("win")
        check("Exact sequence", allwaves)
        check("Finish", val("score") == 180 and "FINISH" in body())
        a = stats()
        step(2500)
        check("Finish freezes", a == stats() and val("wave") == 18)
        click("restart")
        check("Restart after win", stats() == (1, 3, 0, 0))

    def mobile():
        p.set_viewport_size({"width": 390, "height": 844})
        reset()
        click("start")
        step(1000)
        shot("mobile")
        check(
            "Mobile fit",
            p.evaluate(
                """()=>document.documentElement.scrollWidth<=390&&document.documentElement.scrollHeight<=844&&['left','right','pause'].every(id=>{let b=document.getElementById(id)?.getBoundingClientRect();return b&&b.width>0&&b.left>=0&&b.right<=390&&b.top>=0&&b.bottom<=844})"""
            ),
        )
        check(
            "Mobile canvas fits",
            p.evaluate("""()=>{
            const b=document.querySelector('canvas').getBoundingClientRect()
            return b.left>=0 && b.right<=390 && b.top>=0 && b.bottom<=844
        }"""),
        )
        click("left")
        check("Mobile moves", val("lane") == 0)

    for fn in (controls, lose, win, mobile):
        try:
            fn()
        except PlaywrightError as err:
            print(fn.__name__, str(err)[:180])
    check("No runtime errors", not errors)
    print(errors[:2], sum(results.values()), "of 24")
    (path.parent / "checks.json").write_text(json.dumps(results, indent=2))
    p.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        run(browser, Path(sys.argv[1]))
        browser.close()
