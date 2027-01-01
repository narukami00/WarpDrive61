"""Unassisted Pi Work trial. Run against an idle server with native vision."""

import json
import shutil
import sys
import time
from pathlib import Path

from run_bench import MOE, control_post, fetch_control_token, wait_server_ready

BRIEFS = {
    "harbor": "Paint a 960 by 640 gouache illustration of a fishing harbor after a storm at twilight. A lone returning trawler with a glowing cabin cuts across broken reflections, with gulls, weathered wharves and distant houses fading into mist. Make the mood and brushwork convincing. Deliver harbor.png and editable source.",
    "fox": "Create fox.svg, a standalone full-color editorial illustration of a red fox in a fluttering scarf balancing on a tightrope between two rooftops above a sleeping city. A startled owl flies up from the line. Give it expressive anatomy, a sense of precarious motion and a striking moonlit composition. No text.",
}
OPTIONS = dict(
    mode="build",
    budget="768",
    tokens=10000,
    steps=24,
    minutes=10,
    guidedMode="always",
    polishPasses=1,
    dynamicTest=True,
    visionReview=True,
    repair=True,
    webSearch=False,
    allowCommands=False,
    projectRules=False,
)


def run(port, out, only=None):
    health = wait_server_ready(port, 900)
    if not health.get("nativeVision") or health.get("working"):
        raise RuntimeError("Need idle native vision server")
    token = fetch_control_token(port)

    def post(action, **kwargs):
        return control_post(port, token, action, kwargs)

    for name, prompt in BRIEFS.items():
        if only and name != only:
            continue
        dst = out / name
        dst.mkdir(parents=True, exist_ok=False)
        p = post("playground")["project"]
        pid = p["id"]
        opts = dict(OPTIONS, id=pid, revision=p["revision"], prompt=prompt)
        (dst / "request.json").write_text(json.dumps(opts, indent=2))
        print(name, pid, flush=True)
        start = time.monotonic()
        post("run", **opts)
        while True:
            time.sleep(3)
            state = post("state", id=pid)
            if state.get("active") != pid:
                break
        turn = state["project"]["turns"][-1]
        (dst / "turn.json").write_text(json.dumps(turn, indent=2), encoding="utf8")
        for sub in ("draft", "shots", "art-trials"):
            src = MOE / "target/workbench/sessions" / pid / sub
            if src.is_dir():
                shutil.copytree(
                    src, dst / sub, ignore=shutil.ignore_patterns("node_modules", ".git", "__pycache__")
                )
        print(name, round(time.monotonic() - start), turn.get("error"), turn.get("tools"), flush=True)


if __name__ == "__main__":
    only = sys.argv[3] if len(sys.argv) > 3 else None
    if only and only not in BRIEFS:
        raise ValueError("Unknown trial")
    run(int(sys.argv[1]), Path(sys.argv[2]), only)
