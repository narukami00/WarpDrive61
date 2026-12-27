import json
import shutil
import subprocess
import unittest

from playwright.sync_api import expect

from test_studio import drag, open_view, studio
from test_studio_files import inputs


def notebook(root):
    (root / "report.ipynb").write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {
                        "cell_type": "markdown",
                        "metadata": {},
                        "id": "overview",
                        "source": ["# Bud count\n", "Total of **five** observations."],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": 2,
                        "metadata": {},
                        "id": "sum",
                        "source": ["print(sum([4,5,6,7,8]))"],
                        "outputs": [
                            {
                                "output_type": "display_data",
                                "data": {
                                    "text/plain": "cached result",
                                    "text/html": "<img src=x onerror='window.pwn=1'>",
                                },
                                "metadata": {},
                            }
                        ],
                    },
                ],
            }
        )
    )


def video(root):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=400x300:rate=20:duration=2",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            str(root / "clip.mp4"),
        ],
        check=True,
        timeout=15,
    )


class MediaTests(unittest.TestCase):
    def test_wav(self):
        with studio(inputs) as (p, s, project):
            open_view(p, "tone.wav")
            p.wait_for_selector(".ws-wave[data-capture]")
            url = p.evaluate("()=>location.origin+warpWorkStudio.url('tone.wav')")
            req = p.request.get(url, headers={"Range": "bytes=0-31"})
            assert req.status == 206 and req.body().startswith(b"RIFF") and len(req.body()) == 32
            assert req.headers["content-range"].startswith("bytes 0-31/")
            assert p.request.get(url, headers={"Range": "bytes=1000000-"}).status == 416
            p.click('[aria-label="Mark in"]')
            p.locator(".ws-wave").click()
            expect(p.locator(".ws-stamp")).to_contain_text("0:01.5")
            p.click("#askTimestamp")
            assert "0:00.00 – 0:01.5" in p.input_value("#workPrompt")
            assert not s.calls

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg fixture generator")
    def test_video(self):
        with studio(video) as (p, s, project):
            open_view(p, "clip.mp4")
            p.wait_for_selector("video[data-capture]")
            p.locator("video").evaluate("n=>{n.currentTime=1.1}")
            p.wait_for_function(
                "()=>{let v=document.querySelector('#stage video');return v.readyState>=2&&!v.seeking}"
            )
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.25, 0.25), (0.75, 0.75))
            p.click("#addMarkup")
            assert "Frame at 1.10 s" in p.input_value("#workPrompt")
            expect(p.locator("#workRefs img")).to_have_count(2)

    def test_notebook(self):
        with studio(notebook) as (p, s, project):
            original = (project.root / "report.ipynb").read_bytes()
            open_view(p, "report.ipynb")
            expect(p.locator(".ws-cell h1")).to_have_text("Bud count")
            expect(p.locator(".ws-cell .ws-output")).to_contain_text("cached result")
            assert not p.locator(".ws-cell img").count()
            p.click("#runNotebook")
            p.click("#reviewRun")
            expect(p.locator(".ws-approve")).to_contain_text("notebook report.ipynb")
            assert not s.studio.runs
            p.click("#approveRun")
            try:
                p.wait_for_selector("#notebookResults", timeout=40000)
                p.click("#notebookResults")
                expect(p.locator(".ws-run .ws-output")).to_contain_text("30")
            except Exception:
                print(p.inner_text("#appLog")[-1200:])
                raise
            assert (
                original
                == (project.root / "report.ipynb").read_bytes()
                == (project.draft / "report.ipynb").read_bytes()
            )
            assert not s.calls
