import unittest

from playwright.sync_api import expect

from test_studio import open_view, studio, tool


def scene(root):
    (root / "index.html").write_text("""<!doctype html><style>
    html,body{margin:0;background:#142434;color:white;font:20px system-ui}canvas{width:100%}b{position:absolute;top:15px;left:20px}</style>
    <canvas width=700 height=520></canvas><b id=pose>Front</b><script>
    const g=document.querySelector('canvas').getContext('2d')
    window.count=0;window.times=[]
    let scale=1
    function frame(t){
       times.push(t);count++
       g.fillStyle='#142434';g.fillRect(0,0,700,520)
       const mid=298+90*Math.sin(t/900)
       for(let n=0;n<22;n++){
         const x=350+Math.sin(n/3.5+t/1300)*150*scale,y=mid-7*n
         g.beginPath();g.arc(x,y,96-n*3,0,Math.PI*2);g.fillStyle='hsl('+(143+n*3)+' 65% '+(32+n*1.7)+'%)';g.fill()
       }
       requestAnimationFrame(frame)
    }
    requestAnimationFrame(frame)
    window.__inspect={views:()=>['Front','Side','Orbit'],setView:n=>{pose.textContent=n;scale=n==='Side'?-.6:n==='Orbit'?.4:1},
    setCollisions:flag=>document.body.dataset.hit=String(flag)}
    </script>""")


class GameTests(unittest.TestCase):
    def test_webgl_pause_preserves_backbuffer(self):
        def demo(root):
            (root / "index.html").write_text("""<!doctype html>
            <style>body{margin:0}canvas{display:block;width:100%;height:100vh}</style>
            <canvas width="300" height="300"></canvas><script>
            const gl=document.querySelector('canvas').getContext('webgl',{preserveDrawingBuffer:false})
            window.ticks=0
            function paint(){
              ticks++;gl.clearColor(.9,.3,.1,1);gl.clear(gl.COLOR_BUFFER_BIT);requestAnimationFrame(paint)
            }
            paint()
            </script>""")

        with studio(demo, gpu=True) as (p, s, project):
            canvas = open_view(p).locator("canvas")
            canvas.wait_for()
            tool(p, "game")
            p.get_by_role("button", name="Pause", exact=True).click()
            p.wait_for_selector(".ws-game button[aria-label=Resume]")
            count = canvas.evaluate("()=>ticks")
            p.wait_for_timeout(130)
            self.assertEqual(canvas.evaluate("()=>ticks"), count)
            self.assertTrue(canvas.evaluate("c=>__warpFrame.held(c)!==c"))
            p.click("#burstFrames")
            p.wait_for_selector("#sendFrames", timeout=20000)
            self.assertEqual(canvas.evaluate("()=>ticks"), count + 4)
            swatches = p.locator(".ws-samples canvas").evaluate_all("""els=>els.map(c=>Array.from(
               c.getContext("2d").getImageData(c.width/2,c.height/2,1,1).data))""")
            self.assertEqual(len(swatches), 4)
            for r, g, b, a in swatches:
                assert r > 210 and 60 < g < 90 and b < 45 and a == 255, swatches
            p.keyboard.press("Escape")
            p.wait_for_timeout(100)
            self.assertGreater(canvas.evaluate("()=>ticks"), count + 4)

    def test_controls(self):
        with studio(scene) as (p, s, proj):
            f = open_view(p)
            pose = f.locator("#pose")
            pose.wait_for()
            value = lambda expr: pose.evaluate("()=>" + expr)
            tool(p, "game")
            expect(p.locator(".ws-game .ws-hint").first).to_contain_text("23 2D draws")
            p.get_by_role("button", name="Pause", exact=True).click()
            p.wait_for_selector(".ws-game button[aria-label=Resume]")
            old = value("window.count")
            p.wait_for_timeout(110)
            assert old == value("window.count")
            p.click("#stepFrame")
            p.click("#stepFrame")
            assert old + 2 == value("window.count")
            assert abs(value("times.at(-1)-times.at(-2)") - 1000 / 60) < 0.05
            p.select_option("[aria-label='Camera angle']", "Side")
            expect(pose).to_have_text("Side")
            p.get_by_role("button", name="Collision shapes").click()
            expect(f.locator("body")).to_have_attribute("data-hit", "true")
            p.select_option("[aria-label='Playback speed']", "0.5")
            p.get_by_role("button", name="Resume", exact=True).click()
            p.select_option("[aria-label='Capture sequence']", "views")
            p.click("#burstFrames")
            p.wait_for_selector("#sendFrames", timeout=18000)
            expect(p.locator(".ws-samples canvas")).to_have_count(3)
            expect(pose).to_have_text("Orbit")
            p.wait_for_selector("#notice", state="hidden")
            p.screenshot(path="target/studio-frames.png")
            p.click("#sendFrames")
            expect(p.locator("#workRefs img")).to_have_count(1)
            assert "Front, Side, Orbit" in p.input_value("#workPrompt")
            expect(f.locator("body")).to_have_attribute("data-hit", "false")
            assert not s.calls
            assert value("window.__warpFrame.dispatch('metrics').rate") == 1

    def test_without_hooks(self):
        with studio() as (p, s, proj):
            f = open_view(p)
            f.locator("main").wait_for()
            tool(p, "game")
            assert not p.is_visible("[aria-label='Camera angle']")
            p.get_by_role("button", name="Pause", exact=True).click()
            p.click("#burstFrames")
            p.wait_for_selector("#sendFrames", timeout=20000)
            expect(p.locator(".ws-samples canvas")).to_have_count(4)
            p.keyboard.press("Escape")
            assert not f.locator("main").evaluate("()=>__warpFrame.dispatch('metrics').paused")
