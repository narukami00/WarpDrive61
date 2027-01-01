"""Fresh local painting runs. Records partial frames without changing the artist's input."""

import base64
import hashlib
import json
import sys
from pathlib import Path

import art_trial

CASES = {
    "kiln": "Paint a dramatic 960 by 640 gouache scene inside a midnight glass workshop. A glassblower turns a long blowpipe with a glowing molten vessel at the end. A roaring furnace, the worker's concentrated face, racks of glass bottles and cool rain beyond an open window tell the story. Make the gesture, the heat and the transparent reflections convincing. Deliver kiln.png and editable source.",
    "moth": "Paint a 960 by 640 naturalist's dream in luminous oils. A close-up of a human hand holding a fragile golden thread between thumb and forefinger. A huge pale luna moth has settled on the thread in a moonlit garden of white flowers and dark leaves. Show fine veins, curling antennae, soft skin, and dew reflecting the crescent moon. No lettering. Deliver moth.png and editable source.",
    "estuary": "Paint a 960 by 640 plein-air oil painting of a tidal estuary as a squall passes. A pair of fishing skiffs lean in the chop, one with its rust-red sail catching the first sunlight. Show the movement of reeds, distant chalk cliffs under broken clouds and a heron lifting off. Make the wet light and the physical brushwork distinctive. Deliver estuary.png and editable source.",
}


def run(port, root, names):
    art_trial.OPTIONS.update(budget="1024", tokens=14500, steps=40, minutes=28, askUser=False)
    current = None
    seen = set()
    original = art_trial.control_post

    def observe(*args, **kwargs):
        nonlocal current
        payload = original(*args, **kwargs)
        action = args[2]
        if action == "run":
            current = next(key for key in names if CASES[key] == args[3]["prompt"])
            print(f"Watch http://127.0.0.1:{port}/#work/{args[3]['id']}", flush=True)
        if action == "state" and current:
            frame = payload.get("livePaint") or {}
            data = frame.get("data", "")
            if data.startswith("data:image/png;base64,"):
                key = hashlib.sha256(data.encode()).hexdigest()
                if key not in seen:
                    seen.add(key)
                    folder = root / current / "progress"
                    folder.mkdir(exist_ok=True)
                    name = f"{len(seen):04}-{frame['marks']:03}.png"
                    (folder / name).write_bytes(base64.b64decode(data.partition(",")[2], validate=True))
        return payload

    art_trial.control_post = observe
    try:
        art_trial.BRIEFS = {key: CASES[key] for key in names}
        art_trial.run(port, root)
    finally:
        art_trial.control_post = original


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or list(CASES))
