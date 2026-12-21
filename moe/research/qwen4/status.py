"""Inspect the active Huihui shard paths and any pending transfers."""
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parent
inventory = json.loads((root / "huihui.json").read_text(encoding="utf8"))
target = root.parents[1] / "target"
hdd = Path("F:/AI Models")
ssd = Path.home() / ".lmstudio/models"


def check():
    ready = True
    cyber = Path("peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP")
    if (ssd / cyber).exists():
        print("Cyber-Tiel: source still present on C, move pending")
        ready = False
    elif (hdd / cyber / "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf").is_file():
        print("Cyber-Tiel: moved to F")
    else:
        print("Cyber-Tiel: check paths")
        ready = False
    for folder, spec in zip((hdd, ssd), inventory["files"], strict=True):
        path = folder / inventory["repo"] / Path(spec["path"]).name
        local = ssd / inventory["repo"] / path.name
        if local.is_file() or local.with_suffix(".gguf.part").exists():
            path = local
        part = path.with_suffix(".gguf.part")
        if path.exists() and path.stat().st_size == spec["bytes"]:
            print("Final file:", path)
            continue
        ready = False
        if part.exists():
            with part.open("rb") as f:
                n = f.seek(0, 2)
            print(f"{n/spec['bytes']:.1%} ({n/1e9:.2f}/{spec['bytes']/1e9:.2f} GB)", path)
        else:
            print("Waiting:", path)
    for job in ["move_cyber", "hui"]:
        for ext in ["log", "err"]:
            path = target / (job + "." + ext)
            if path.is_file() and path.stat().st_size:
                print(path.name, path.read_text(encoding="utf8", errors="replace").splitlines()[-1])
    return ready


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
