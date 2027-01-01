"""Two unattended Work builds. Keep both visual ballots and all actual drafts."""

import sys
from pathlib import Path

import art_trial

BRIEFS = {
    "market": "Paint a 960 by 640 gouache night scene in a crowded hillside street market during a monsoon. A dumpling seller lifts a steaming bamboo lid as a customer in a yellow raincoat reaches across the stall. Capture the glow of paper lanterns, a maze of awnings and umbrellas, and the wet stone steps disappearing downhill. Deliver market.png and editable source.",
    "dive": "Create dive.svg, a standalone editorial illustration of a curious sea otter in a vintage brass diving helmet taking a photograph of a mischievous octopus that has stolen the camera flash. Show their expressions, the tug on the flash cord, and a lush underwater kelp forest with small fish. Make it playful and visually striking. No text.",
}

if __name__ == "__main__":
    art_trial.OPTIONS.update(budget="1024", tokens=14500, steps=36, minutes=24, askUser=False)
    art_trial.BRIEFS = BRIEFS
    art_trial.run(int(sys.argv[1]), Path(sys.argv[2]))
