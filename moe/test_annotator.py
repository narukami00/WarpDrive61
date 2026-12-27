"""Isolated Playwright unit tests for ui/annotator.js & ui/annotator.css.

Does NOT connect to or touch port 8787.
"""

from __future__ import annotations

import base64
import pathlib
import unittest

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent
ANNOTATOR_JS = ROOT / "ui" / "annotator.js"
ANNOTATOR_CSS = ROOT / "ui" / "annotator.css"

FIXTURE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>WarpAnnotator Test Fixture</title>
  <style>
    :root {
      --bg: #101318;
      --panel: #181c22;
      --raised: #1e242c;
      --ink: #f2f4f6;
      --muted: #969da8;
      --accent: #78f5d0;
      --edge: #303944;
      --line: #292e35;
      --tint: #252c36;
    }
    body { margin: 0; padding: 20px; background: var(--bg); color: var(--ink); font-family: system-ui, sans-serif; }
  </style>
</head>
<body>
  <div id="files"></div>
  <dialog id="shotDialog">
    <h2 id="shotTitle">Browser capture · index.html</h2>
    <img id="shotImg" alt="Before">
    <div id="shotOverlay" hidden><img id="shotAfterImg" alt="After"></div>
    <footer>
      <button type="button" id="attachCapture">Attach to prompt</button>
      <button type="button" data-dismiss>Close</button>
    </footer>
  </dialog>
</body>
</html>
"""

# Valid 100x80 solid slate PNG generated dynamically inside the browser fixture
MAKE_SAMPLE_PNG_JS = """() => {
  const c = document.createElement('canvas');
  c.width = 400;
  c.height = 300;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#1c2530';
  ctx.fillRect(0, 0, 400, 300);
  ctx.fillStyle = '#2f3d4f';
  ctx.fillRect(24, 24, 352, 60);
  ctx.fillStyle = '#4f6278';
  ctx.fillRect(24, 110, 160, 150);
  return c.toDataURL('image/png');
}"""


class TestAnnotator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._pw = sync_playwright().start()
        last_err = None
        for kwargs in ({}, {"channel": "chrome"}, {"channel": "msedge"}):
            try:
                cls.browser = cls._pw.chromium.launch(**kwargs)
                return
            except Exception as err:  # pragma: no cover - environment fallback
                last_err = err
        cls._pw.stop()
        raise last_err

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls._pw.stop()

    def _new_page(self):
        page = self.browser.new_page(viewport={"width": 1280, "height": 800})
        page.set_content(FIXTURE_HTML)
        page.add_style_tag(path=str(ANNOTATOR_CSS))
        page.add_script_tag(path=str(ANNOTATOR_JS))
        self.addCleanup(page.close)
        return page

    def test_chip_lightbox_and_no_accidental_delete(self) -> None:
        page = self._new_page()
        sample = page.evaluate(MAKE_SAMPLE_PNG_JS)

        page.evaluate(
            """(dataUrl) => {
                window.__removed = 0;
                window.__updated = null;
                const chip = window.warpAnnotator.renderImageChip({
                    name: 'hero-check.png',
                    dataUrl,
                    disabled: false,
                    onRemove: () => { window.__removed += 1; },
                    onUpdate: (u) => { window.__updated = u; },
                });
                document.getElementById('files').appendChild(chip);
            }""",
            sample,
        )

        # Clicking thumbnail/label opens Lightbox and does NOT remove
        page.click(".warpImgChipMain")
        self.assertTrue(page.evaluate("document.getElementById('warpLightboxDialog').open"))
        self.assertEqual(page.evaluate("window.__removed"), 0)
        self.assertIn("hero-check.png", page.text_content("#warpLightboxDialog .warpModalTitle"))
        page.wait_for_function("document.querySelector('#warpLightboxDialog .warpModalMeta').textContent.includes('400 × 300')")

        # Close lightbox via Close button
        page.click("#warpLightboxDialog .warpModalClose")
        self.assertFalse(page.evaluate("document.getElementById('warpLightboxDialog').open"))
        self.assertEqual(page.evaluate("window.__removed"), 0)

        # Clicking explicit remove button triggers onRemove
        page.click(".warpImgChipRemove")
        self.assertEqual(page.evaluate("window.__removed"), 1)

    def test_annotate_draw_undo_and_save(self) -> None:
        page = self._new_page()
        sample = page.evaluate(MAKE_SAMPLE_PNG_JS)

        page.evaluate(
            """(dataUrl) => {
                window.__saved = null;
                window.__origUrl = dataUrl;
                const chip = window.warpAnnotator.renderImageChip({
                    name: 'defect.png',
                    dataUrl,
                    onRemove: () => {},
                    onUpdate: (u) => { window.__saved = u; },
                });
                document.getElementById('files').appendChild(chip);
            }""",
            sample,
        )

        # Open annotator from the chip's pencil button
        page.click(".warpImgChipEdit")
        page.wait_for_selector("#warpAnnotateDialog[open]")

        def canvas_hash() -> str:
            return page.evaluate("document.getElementById('warpAnnotateCanvas').toDataURL('image/png')")

        base_snap = canvas_hash()
        box = page.locator("#warpAnnotateCanvas").bounding_box()
        self.assertIsNotNone(box)

        def drag(x1_pct: float, y1_pct: float, x2_pct: float, y2_pct: float) -> None:
            page.mouse.move(box["x"] + box["width"] * x1_pct, box["y"] + box["height"] * y1_pct)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"] * x2_pct, box["y"] + box["height"] * y2_pct, steps=5)
            page.mouse.up()

        # 1. Default tool is Circle
        self.assertEqual(page.get_attribute(".warpToolBtn[data-tool='circle']", "aria-pressed"), "true")
        drag(0.15, 0.20, 0.45, 0.55)
        after_circle = canvas_hash()
        self.assertNotEqual(base_snap, after_circle)

        # 2. Box / Rectangle
        page.click(".warpToolBtn[data-tool='rect']")
        drag(0.55, 0.15, 0.85, 0.45)
        after_rect = canvas_hash()
        self.assertNotEqual(after_circle, after_rect)

        # 3. Arrow
        page.click(".warpToolBtn[data-tool='arrow']")
        drag(0.20, 0.80, 0.50, 0.50)
        after_arrow = canvas_hash()
        self.assertNotEqual(after_rect, after_arrow)

        # 4. Text label
        page.click(".warpToolBtn[data-tool='text']")
        page.mouse.click(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.72)
        page.wait_for_selector(".warpTextInputWrap:not([hidden])")
        page.fill(".warpTextInput", "Misaligned button")
        page.press(".warpTextInput", "Enter")
        after_text = canvas_hash()
        self.assertNotEqual(after_arrow, after_text)

        # 5. Undo reverts the text label cleanly
        page.click("#warpAnnotateUndo")
        after_undo = canvas_hash()
        self.assertEqual(after_undo, after_arrow)

        # 6. Save exports valid PNG dataUrl differing from original and triggers onUpdate
        page.click("#warpAnnotateSave")
        self.assertFalse(page.evaluate("document.getElementById('warpAnnotateDialog').open"))

        saved_url = page.evaluate("window.__saved")
        self.assertIsInstance(saved_url, str)
        self.assertTrue(saved_url.startswith("data:image/png;base64,"))
        self.assertNotEqual(saved_url, sample)

        # Thumbnail on chip updates to the new annotated image
        thumb_src = page.get_attribute(".warpImgChipThumb", "src")
        self.assertEqual(thumb_src, saved_url)

    def test_prepare_steer_payload_limits(self) -> None:
        page = self._new_page()
        small_b64 = base64.b64encode(b"x" * 128).decode("ascii")
        oversized_b64 = base64.b64encode(b"z" * (int(1.2 * 1024 * 1024) + 100)).decode("ascii")

        result = page.evaluate(
            """([smallB64, oversizedB64]) => {
                const refs = [
                    { name: 'notes.txt', base64: smallB64 }, // non-image -> skipped
                    { name: 'too-big.png', image: 'data:image/png;base64,' + oversizedB64 }, // >1.2MB -> skipped
                    { name: 'first.png', image: 'data:image/png;base64,' + smallB64 },
                    { name: 'second.jpg', image: 'data:image/jpeg;base64,' + smallB64 },
                    { name: 'third.webp', image: 'data:image/webp;base64,' + smallB64 }, // >2 count cap -> skipped
                ];
                return window.warpAnnotator.prepareSteerPayload('  Fix the header overlap  ', refs);
            }""",
            [small_b64, oversized_b64],
        )

        self.assertEqual(result["text"], "Fix the header overlap")
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(result["images"][0]["name"], "first.png")
        self.assertEqual(result["images"][0]["base64"], small_b64)
        self.assertEqual(result["images"][1]["name"], "second.jpg")
        self.assertEqual(result["images"][1]["base64"], small_b64)

        # Graceful on null/empty inputs
        empty_res = page.evaluate("window.warpAnnotator.prepareSteerPayload(null, null)")
        self.assertEqual(empty_res, {"text": "", "images": []})

    def test_shot_dialog_hook_injected_and_mirrors_state(self) -> None:
        page = self._new_page()
        page.evaluate("document.getElementById('shotDialog').showModal()")
        btn = page.locator("#warpAnnotateCapture")
        self.assertEqual(btn.count(), 1)
        self.assertFalse(btn.is_hidden())
        self.assertFalse(btn.is_disabled())

        # Mirror hidden & disabled changes on #attachCapture
        page.evaluate("document.getElementById('attachCapture').hidden = true")
        page.wait_for_function("document.getElementById('warpAnnotateCapture').hidden === true")

        page.evaluate("document.getElementById('attachCapture').hidden = false; document.getElementById('attachCapture').disabled = true")
        page.wait_for_function("document.getElementById('warpAnnotateCapture').disabled === true")


if __name__ == "__main__":
    unittest.main()
