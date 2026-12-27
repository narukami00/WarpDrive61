"""Illustrative 100K sensitivity using existing Cyber logs. Never runs inference."""
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[2] / "results"


def rows(file):
    with (RESULTS / (file + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def estimate():
    prompt = rows("attention-102400")[-1]
    n = int(prompt["position"])
    attention_s = sum(float(r["attention_s"]) for r in rows("attention-stages"))
    other_s = float(prompt["prompt_s"]) - attention_s
    trials = [r for r in rows("pipeline-decode")
              if int(r["position"]) == n and r["hint"] == "T0"]
    decode_ms = mean(1000 * float(r["seconds"]) / int(r["steps"]) for r in trials)
    cpu_ms = mean(1000 * float(r["cpu_experts_s"]) / int(r["steps"]) for r in trials)
    kernel = next(r for r in rows("attention-kernels")
                  if int(r["context"]) == n and r["phase"] == "decode")
    attention_ms = 10 * float(kernel["new_ms"])
    print(f"Cyber anchors at {n}: {other_s:.2f}s other + {attention_s:.2f}s attention")
    print(f"Decode {decode_ms:.2f} ms, CPU experts {cpu_ms:.2f} ms, estimated attention {attention_ms:.2f} ms")
    print("Scenarios only. Columns: attention cost fraction, extra ms/token for prompt and decode, PP and TG tok/s")
    for fraction, pp, tg in [(0.25, 0.5, 5), (0.5, 1, 10), (0.75, 1.5, 20), (1, 2, 30)]:
        seconds = other_s + fraction * attention_s + n * pp / 1000
        ms = decode_ms - (1 - fraction) * attention_ms + tg
        print(f"{fraction:5.2f} {pp:5.1f} {tg:5} {n/seconds:8.1f} {1000/ms:7.2f}")


if __name__ == "__main__":
    estimate()
