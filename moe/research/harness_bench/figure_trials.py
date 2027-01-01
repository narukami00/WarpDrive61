"""Reuse the locked competition briefs plus two new anatomy challenges."""

import sys
from pathlib import Path

import art_trial
from competitive_art import BRIEFS

CASES = {
    "market": BRIEFS["market"],
    "chase": "Draw chase.svg as a standalone full-color storybook illustration. A red fox carrying a stolen mitten in its jaws leaps over a fallen birch trunk as two magpies give chase above the ferns. The low winter sun breaks through a pine forest. Capture the instant of flight with convincing animal anatomy, speed and character. No lettering.",
    "crossing": "Paint a 960 by 640 gouache adventure poster of an adult trail runner crossing rain-slick boulders above a mountain torrent. One foot is planted, the other mid-stride. The runner braces with a trekking pole as a raven takes flight nearby. Include misty cedars and a waterfall. Capture the weight and urgency of the movement. Deliver crossing.png and editable source.",
    "dive": BRIEFS["dive"],
}

if __name__ == "__main__":
    art_trial.OPTIONS.update(budget="1024", tokens=14500, steps=36, minutes=24, askUser=False)
    art_trial.BRIEFS = {key: CASES[key] for key in sys.argv[3:]} if len(sys.argv) > 3 else CASES
    art_trial.run(int(sys.argv[1]), Path(sys.argv[2]))
