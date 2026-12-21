"""Recreate the fixed-length synthetic decision task."""

from pathlib import Path

WINNERS = {
    2: "site FROST-17",
    126: "owner Nila",
    316: "window_utc 03:40",
    483: "cap 213",
    611: "reserve 34",
    728: "status GREEN",
}


def ledger():
    filler = ("ORIOLE", "KESTREL-B", "COBALT", "MESA", "LARK", "VIOLET")
    rows = []
    for i in range(740):
        item = f"{filler[i % 6]} v{1 + i % 13} APPROVED site BAY-{i % 67} | depot maintenance record archived"
        if i in WINNERS:
            item = "KESTREL v8 APPROVED " + WINNERS[i]
        if i in {25, 221, 338, 540, 690, 737}:
            item = (
                "KESTREL v11 DRAFT "
                + {
                    25: "site RIDGE-82",
                    221: "owner Omar",
                    338: "window_utc 16:15",
                    540: "cap 550",
                    690: "reserve 21",
                    737: "status RED",
                }[i]
            )
        if i in {29, 214, 351, 559, 701, 735}:
            item = (
                "KESTREL v3 APPROVED "
                + {
                    29: "site LENS-12",
                    214: "owner Vera",
                    351: "window_utc 23:11",
                    559: "cap 120",
                    701: "reserve 8",
                    735: "status AMBER",
                }[i]
            )
        rows.append(f"R{i:04d} | {item}")
    return "\n".join(rows)


if __name__ == "__main__":
    import sys

    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        f.write(ledger())
