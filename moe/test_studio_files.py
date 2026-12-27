"""Isolated preview inputs. Every binary fixture is generated in a temporary project."""

import json
import math
import sqlite3
import struct
import unittest
import wave

from playwright.sync_api import expect

import studio_files
from test_studio import drag, open_view, studio, tool


def inputs(root):
    import pymupdf

    with pymupdf.open() as d:
        for title in ("First", "Second"):
            page = d.new_page(width=500, height=410)
            page.draw_rect((10, 10, 490, 400), fill=(0.12, 0.27, 0.28), color=None)
            page.insert_text((40, 150), title + " page", fontsize=55, color=(1, 0.86, 0.5))
        d.save(root / "Orchard report.pdf")
    with sqlite3.connect(root / "research.sqlite3") as db:
        db.execute("CREATE TABLE observations(station TEXT, count INTEGER, payload BLOB)")
        db.executemany(
            "INSERT INTO observations VALUES (?,?,?)",
            [("Plot " + str(i), i, b"abc") for i in range(106)],
        )
        db.execute('CREATE TABLE "x""y" ("a""b" TEXT)')
        db.execute('INSERT INTO "x""y" VALUES (?)', ("<b>hello</b>",))
        db.execute("CREATE VIEW hidden AS SELECT * FROM observations")
    db.close()
    (root / "log.csv").write_text(
        'Site,Flowers,Birds\n"Brook, east",56,12\nPond,61,18\nLake,50,24\nBarn,90,13\nField,20,10\nCreek,45,12'
    )
    (root / "list.json").write_text(
        '{"species":[{"name":"<img src=x>","n":11},{"name":"willow","n":2}]}'
    )
    (root / "graph.dot").write_text("digraph { wind -> turbine -> power; tide -> turbine; }")
    (root / "outline.mmd").write_text(
        "flowchart LR\n  A[Survey] --> B[Capture]\n  B --> C{Verify}\n  C -->|Retry| A\n  C -->|Archive| D[Finish]\n"
    )
    (root / "color.frag").write_text(
        "void mainImage(out vec4 o,in vec2 p){vec2 uv=p/iResolution.xy;o=vec4(uv,.45+.15*sin(iTime),1.);}"
    )
    (root / "error.frag").write_text("void main(){notvalid();}")
    (root / "kite.obj").write_text(
        "v -1 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 3 4\nf 2 4 3\nf 1 4 2\n"
    )
    (root / "arch.stl").write_text(
        "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s"
    )
    vertices = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    (root / "part.bin").write_bytes(vertices)
    model = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "scene": 0,
        "buffers": [{"byteLength": len(vertices), "uri": "part.bin"}],
        "bufferViews": [{"buffer": 0, "byteLength": len(vertices)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            }
        ],
    }
    (root / "sail.gltf").write_text(json.dumps(model))
    del model["buffers"][0]["uri"]
    content = json.dumps(model).encode()
    content += b" " * (-len(content) % 4)
    (root / "triangle.glb").write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(content) + len(vertices), len(content), b"JSON")
        + content
        + struct.pack("<I4s", len(vertices), b"BIN\x00")
        + vertices
    )
    (root / "manifest.json").write_text(
        '{"manifest_version":3,"name":"Test","action":{"default_popup":"popup.html"}}'
    )
    (root / "popup.html").write_text("""<body><h1>Loading</h1><script>
    chrome.storage.local.set({count:7}).then(()=>chrome.storage.local.get("count")).then(data=>document.querySelector("h1").textContent="Count "+data.count)
    </script>""")
    (root / "index.html").write_text("<h1>Test suite</h1>")
    with wave.open(str(root / "tone.wav"), "w") as f:
        f.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        f.writeframes(
            b"".join(
                struct.pack("<h", int(8100 * math.sin(n * 0.3) * math.sin(n * 0.004)))
                for n in range(24000)
            )
        )


class AssetTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(studio_files.media_range(100, "bytes=-10"), (206, 90, 100))
        self.assertEqual(studio_files.media_range(100, "bytes=8-"), (206, 8, 100))
        self.assertEqual(studio_files.media_range(100, "bytes=8-180"), (206, 8, 100))
        self.assertEqual(studio_files.media_range(100, "bytes=100-"), (416, 0, 0))
        self.assertEqual(studio_files.media_range(100, "bytes=8-10,20-26"), (416, 0, 0))

    def test_pdf_sql_and_charts(self):
        with studio(inputs) as (p, s, project):
            db = (project.root / "research.sqlite3").read_bytes()
            open_view(p, "research.sqlite3")
            expect(p.locator(".ws-database tbody tr")).to_have_count(50)
            assert (
                p.request.get(
                    p.evaluate("()=>location.origin+warpWorkStudio.url('research.sqlite3')")
                ).status
                == 403
            )
            assert "hidden" not in p.inner_text(".ws-database select")
            for bad in ("hidden", "observations; DROP TABLE observations", "sqlite_schema"):
                with self.assertRaisesRegex(ValueError, "ordinary"):
                    studio_files.database(project, {"path": "research.sqlite3", "table": bad})
            p.click('button[aria-label="Next rows"]')
            expect(p.locator(".ws-database tbody tr").first).to_contain_text("Plot 50")
            p.click('.ws-database button[aria-label="count"]')
            p.wait_for_selector("[aria-sort=ascending]")
            p.click('.ws-database button[aria-label="count"]')
            expect(p.locator(".ws-database tbody tr").first).to_contain_text("Plot 105")
            p.select_option(".ws-database select", 'x"y')
            expect(p.locator(".ws-database tbody")).to_have_text("<b>hello</b>")
            assert db == (project.draft / "research.sqlite3").read_bytes()
            p.select_option("#artifactPicker", "list.json")
            expect(p.locator(".ws-tableArea tbody tr").first).to_contain_text("<img src=x>")
            assert not p.locator(".ws-tableArea img").count()
            p.select_option("#artifactPicker", "log.csv")
            p.click("#toggleChart")
            expect(p.locator(".ws-chart")).to_be_visible()
            expect(p.locator(".ws-tableArea tbody tr").first).to_contain_text("Brook, east")
            p.fill("[aria-label='Filter rows']", "Lake")
            expect(p.locator(".ws-tableArea tbody tr")).to_have_count(1)
            p.fill("[aria-label='Filter rows']", "")
            p.wait_for_selector("#notice", state="hidden")
            p.screenshot(path="target/studio-chart.png")
            p.select_option("#artifactPicker", "Orchard report.pdf")
            p.wait_for_selector(".ws-pdf img[data-capture]")
            p.click("button[aria-label='Next page']")
            expect(p.locator("#previewStatus")).to_contain_text("Page 2")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.07, 0.2), (0.8, 0.41))
            p.click("#addMarkup")
            assert "Page 2 of 2" in p.input_value("#workPrompt")
            expect(p.locator("#workRefs img")).to_have_count(2)

    def test_extension(self):
        with studio(inputs) as (p, s, project):
            f = open_view(p, "popup.html")
            expect(f.locator("h1")).to_have_text("Count 7")
            assert (
                f.locator("body")
                .evaluate("()=>chrome.runtime.getURL('icon.png')")
                .endswith("/" + project.meta["id"] + "/icon.png")
            )
            expect(p.locator("#previewStatus")).to_contain_text("MV3 simulation")
            p.select_option("#artifactPicker", "index.html")
            expect(f.locator("h1")).to_have_text("Test suite")
            assert not f.locator("body").evaluate("()=>window.__warpExtension")

    def viewers(self, formats):
        with studio(inputs, gpu=True) as (p, s, project):
            f = open_view(p)
            for path, format in formats:
                p.select_option("#artifactPicker", path)
                f.locator("body[data-ready], #error:not([hidden])").first.wait_for(timeout=12000)
                if f.locator("#error").is_visible():
                    self.fail(path + " " + f.locator("#error").inner_text())
                expect(f.locator("body")).to_have_attribute("data-ready", format)
                img = p.evaluate("""async()=>{const c=(await warpStudio.capture()).image,
                 d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                 let lo=256,hi=0;for(let i=0;i<d.length;i+=20){lo=Math.min(lo,d[i]);hi=Math.max(hi,d[i])}
                 return [lo,hi]}""")
                assert img[1] - img[0] > 42, (path, img)
                if path == "kite.obj":
                    tool(p, "game")
                    p.select_option("[aria-label='Camera angle']", "Side")
                    p.click('[aria-label="Debug overlay"]')
                    p.wait_for_selector("#notice", state="hidden")
                    p.screenshot(path="target/studio-mesh.png")
                    p.keyboard.press("Escape")
                if path == "outline.mmd":
                    p.screenshot(path="target/studio-diagram.png")

    def test_geometry(self):
        self.viewers(
            [
                ("kite.obj", "model"),
                ("arch.stl", "mesh"),
                ("sail.gltf", "model"),
                ("triangle.glb", "mesh"),
            ]
        )

    def test_diagram(self):
        self.viewers([("outline.mmd", "diagram"), ("graph.dot", "diagram")])

    def test_shader(self):
        self.viewers([("color.frag", "shader")])
        with studio(inputs, gpu=True) as (p, s, project):
            f = open_view(p, "error.frag")
            expect(f.locator("#error")).to_contain_text("notvalid")
            p.click("#editSrc")
            p.fill("#source", "void main(){gl_FragColor=vec4(0.,.4,.5,1.);}")
            p.click("#view")
            expect(f.locator("body")).to_have_attribute("data-ready", "shader")
            assert "notvalid" in (project.root / "error.frag").read_text()
