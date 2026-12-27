"""Compare the two Kestrel JSON answers against the approved revisions."""

import json
import sys
from pathlib import Path

FIRST = {
    "site": "FROST-17",
    "owner": "Nila",
    "window_utc": "03:40",
    "cap": 213,
    "reserve": 34,
    "usable": 179,
    "proceed": True,
    "evidence": ["R0002", "R0126", "R0316", "R0483", "R0611", "R0728"],
}
FOLLOW = {
    "site": "FROST-17",
    "owner": "Nila",
    "cap": 196,
    "reserve": 38,
    "usable": 158,
    "proceed": False,
}


def grade(answer, expected):
    try:
        actual = json.loads(answer)
    except ValueError:
        actual = {}
    if not isinstance(actual, dict):
        actual = {}
    result = {"exact keys": set(actual) == set(expected)}
    for key, value in expected.items():
        result[key] = actual.get(key) == value and type(actual.get(key)) is type(value)
    return result


if __name__ == "__main__":
    file = Path(sys.argv[1])
    results = grade(
        file.read_text(encoding="utf8"), FOLLOW if "--follow" in sys.argv else FIRST
    )
    print(sum(results.values()), len(results), results)
    (file.parent / "checks.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
