"""Two frozen images and identical regional edits, counterbalanced by medium."""

import base64
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import art_trial
from run_bench import MOE, control_post, fetch_control_token, wait_server_ready

ROOT = MOE / "target/art-exhibit"
CASES = {
    "window": (
        ROOT / "painter/kiln/draft/kiln.png",
        [703, 118, 82, 113],
        "In the upper left pane of the rainy window add a small, warm crescent moon behind drifting thin clouds. Give it a subtle reflection in the wet glass. Keep the existing rain, frame and lighting believable.",
    ),
    "kelp": (
        ROOT / "round-1/dive/shots/shot-1798617806-5c54ee.png",
        [160, 300, 187, 195],
        "Add a coral-orange five-armed sea star clinging to the left kelp stalk just below the broad leaf. Give it an uneven organic silhouette, a pattern of tiny raised cream dots and a contact shadow on the stalk. Match the original illustration.",
    ),
}


def measure(before, after, box):
    a, b = [np.array(Image.open(file).convert("RGBA"), dtype="int16") for file in (before, after)]
    if a.shape != b.shape:
        raise ValueError("Shape mismatch")
    delta = np.abs(a - b)
    changed = delta.max(axis=2) > 0
    x, y, w, h = box
    inside = changed[y : y + h, x : x + w]
    return dict(
        changed=int(inside.sum()),
        outside=int(changed.sum() - inside.sum()),
        alpha=int((delta[:, :, 3] > 0).sum()),
        border=int(inside.sum() - inside[1:-1, 1:-1].sum()),
    )


def run(port, out, clothing=False, hybrid=False):
    if clothing:
        CASES.update(
            {
                "cuff": (
                    out / "courier.png",
                    [676, 725, 322, 254],
                    "Change only the ivory rolled sleeve cuff to deep burgundy with a narrow gold piping stripe along its lower curved edge. Keep its exact silhouette, folds, cel shading, dark outline and the character's arm intact.",
                ),
                "badge": (
                    out / "courier.png",
                    [765, 532, 200, 205],
                    "Replace the plain yellow sleeve badge with a navy airship courier patch featuring a gold winged star. Preserve the sewn edge, fabric curvature and jacket. Match the illustration's linework and cel shading. No text.",
                ),
            }
        )
    h = wait_server_ready(port, 600)
    if h.get("working") or not h.get("nativeVision"):
        raise RuntimeError("Need idle vision")
    token = fetch_control_token(port)

    def post(action, **data):
        return control_post(port, token, action, data)

    tasks = (
        [("cuff", "SVG"), ("cuff", "brush"), ("badge", "brush"), ("badge", "SVG")]
        if clothing
        else [("window", "brush"), ("window", "SVG"), ("kelp", "SVG"), ("kelp", "brush")]
    )
    if hybrid:
        tasks = [("badge", "hybrid")]
    for case, kind in tasks:
        src, rect, brief = CASES[case]
        clean = src.read_bytes()
        name = case + "-" + kind.lower()
        target = out / name
        target.mkdir(parents=True, exist_ok=False)
        (target / "source.png").write_bytes(clean)
        project = post("playground")["project"]
        pid = project["id"]
        p = post(
            "import_files",
            id=pid,
            revision=project["revision"],
            files=[dict(name="source.png", base64=base64.b64encode(clean).decode())],
        )["project"]
        prompt = (
            f"Paintover source.png. {brief} Confine changes to rect {rect} in x,y,width,height pixels. "
            f"Leave everything else untouched, including the source file. Use {kind} layers. Deliver a rendered PNG and editable layers."
        )
        if hybrid:
            prompt = prompt.replace("Use hybrid layers.", "Give the gold thread a subtle satin sheen.")
        cfg = dict(
            art_trial.OPTIONS,
            id=pid,
            revision=p["revision"],
            prompt=prompt,
            skills=["rra-paintover"],
            budget="1024",
            tokens=14500,
            minutes=18,
            steps=32,
            askUser=False,
            polishPasses=1,
        )
        (target / "request.json").write_text(json.dumps(cfg, indent=2), "utf8")
        print(name, pid, flush=True)
        post("run", **cfg)
        while True:
            time.sleep(3)
            state = post("state", id=pid)
            if state.get("active") != pid:
                break
        turn = state["project"]["turns"][-1]
        (target / "turn.json").write_text(json.dumps(turn, indent=2), "utf8")
        draft = MOE / "target/workbench/sessions" / pid / "draft"
        shutil.copytree(draft, target / "draft")
        results = []
        for file in sorted(draft.rglob("result.png"), key=lambda f: f.stat().st_mtime_ns):
            item = dict(path=file.relative_to(draft).as_posix())
            try:
                item.update(measure(src, file, rect))
            except Exception as exc:
                item["error"] = str(exc)
            results.append(item)
        report = dict(
            rect=rect,
            seconds=turn["seconds"],
            state=turn["state"],
            tools=turn["tools"],
            sourceSHA=hashlib.sha256(clean).hexdigest(),
            intact=(draft / "source.png").is_file() and (draft / "source.png").read_bytes() == clean,
            layers=[
                f.relative_to(draft).as_posix()
                for f in draft.rglob("*")
                if f.name.endswith((".paint.txt", ".svg"))
            ],
            results=results,
        )
        (target / "audit.json").write_text(json.dumps(report, indent=2), "utf8")
        print(name, turn["state"], turn["seconds"], turn.get("error", ""), results[-1:], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]), "--clothing" in sys.argv[3:] or "--hybrid" in sys.argv[3:], "--hybrid" in sys.argv[3:])
