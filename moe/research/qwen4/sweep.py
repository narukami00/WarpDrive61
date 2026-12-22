"""Run multiple verified A/B jobs on a single resident Qwen4 model.

Example: python -B research/qwen4/sweep.py --log target/trial.log code:dma:3:64:128 edit:wide:3:8:128
Each job specifies task, variant, number of alternating pairs, output cap, batch.
Pair zero warms up. The CLI checks exact live state, history and IDs within each pair.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from copy_bench import BASE, BODY, REL, ROOT, SOURCE, fixture
from smoke import REFERENCE


def report(log, tasks, jobs, audit):
    blocks = log.read_text(encoding="utf8").split("job=")[1:]
    assert len(blocks) == len(jobs)
    seen = {}
    for job, block in zip(jobs, blocks, strict=True):
        assert block.startswith(job + "\n")
        index, variant, pairs, cap, batch = job.split(":")
        task = tasks[int(index)]
        runs = block.split("trial=")[1:]
        assert len(runs) == 2 * int(pairs)
        totals = [[0.] * 4 for _ in range(2)]
        drafts = [0, 0]
        traffic = [0., 0.]
        for i, run in enumerate(runs):
            r, pos = divmod(i, 2)
            side = (r + pos) % 2
            assert run.startswith(f"{r} candidate={str(bool(side)).lower()} ")
            assert run.count("Checked ") == 2
            ids = json.loads(re.search(r"^ids=(\[.*\])$", run, re.M)[1])
            if task == "code":
                assert ids[:64] == REFERENCE[:len(ids)]
            assert ids == seen.setdefault((task, cap), ids)
            m = re.search(r"prompt (\d+) in ([\d.]+)s .*?; decode (\d+) in ([\d.]+)s", run)
            assert int(m[3]) == len(ids) - 1
            if side and variant.startswith("copy"):
                a, b, c = map(int, re.search(r"attempts=(\d+) accepted=(\d+)/(\d+)",run).groups())
                if audit:
                    checks = [int(n) for n in re.findall(r"copy head audit: (\d+) rows matched all logits",run)]
                    assert len(checks) == a and sum(checks) == a + c
                    print("audit", task, sum(checks), "rows")
                if r or int(pairs) == 1:
                    drafts[0] += b
                    drafts[1] += c
            if r:
                estimate = re.search(r"CPU expert weight estimate=([\d.]+) MiB/token", run)
                traffic[side] += float(estimate[1]) * int(m[1])
                for j, value in enumerate(m.groups()):
                    totals[side][j] += float(value)
        print(task, variant, batch, "measured pairs", int(pairs)-1,
              "accepted/proposed" if variant.startswith("copy") else "", drafts if variant.startswith("copy") else "")
        for side, (n,pp,t,tg) in enumerate(totals):
            if n:
                print(" candidate" if side else " control", "PP", round(n/pp,2),
                      "TG", round(t/tg,2) if tg and int(cap) >= 32 else "-",
                      "est. CPU expert MiB/tok", round(traffic[side]/n, 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=ROOT/"target/qwen4-build/release/warp-moe.exe")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--analyze", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("requires Python assertions (remove -O)")
    tasks, jobs = [], []
    for job in a.jobs:
        name, variant, pairs, cap, batch = job.split(":")
        assert name in {"source", "code", "edit", "novel", "sparse", "echo"}
        if not (int(pairs) >= 1 and int(cap) >= 1 and 2 <= int(batch) <= 256):
            p.error("use positive pairs and tokens, batch 2..256")
        if variant.startswith("fill"):
            assert 1 <= int(variant[4:]) <= 512
        else:
            assert re.fullmatch(r"direct|wide|batch|tiles|dma|grouped|copy(?:[2-9]|[12]\d|3[0-2])", variant)
        if variant.startswith("copy"):
            assert int(variant[4:]) <= int(batch)
        if name not in tasks:
            tasks.append(name)
        jobs.append(f"{tasks.index(name)}:{variant}:{int(pairs)}:{int(cap)}:{int(batch)}")
    if not a.analyze:
        env = {k:v for k,v in os.environ.items() if not k.startswith("WARP_Q4_")}
        env.update(WARP_Q4_HOT_MIB="auto", WARP_Q4_VERIFY="1", WARP_Q4_SWEEP=",".join(jobs))
        if a.audit:
            env["WARP_Q4_AUDIT_COPY"]="1"
        cmd = [a.exe,"--model",BODY,"--qwen4",Path.home()/".lmstudio/models"/REL/(BASE+"2-of-00002.gguf"),
               "--ctx",str(a.ctx),"--gpu-layers",str(a.gpu),"--batch",str(max(128,*[int(j.split(":")[-1]) for j in jobs]))]
        for task in tasks:
            prompt = fixture(task) if task != "source" else (
                "Explain what the main function does.\n"+Path(__file__).with_name("smoke.py").read_text(encoding="utf8"))
            cmd.extend(["--qwen4-prompt",prompt])
        with a.log.open("xb") as log, a.log.with_suffix(".out").open("xb") as out:
            subprocess.run(cmd,env=env,stderr=log,stdout=out,check=True)
    report(a.log,tasks,jobs,a.audit)
    for task in ("edit","echo"):
        minimum = sum(2*int(j.split(":")[2]) for j in a.jobs if j.startswith(task+":") and int(j.split(":")[3])>=224)
        if minimum:
            expected = SOURCE if task=="echo" else SOURCE.replace("limit: int = 10","limit: int = 25")
            assert a.log.with_suffix(".out").read_text(encoding="utf8").count(expected)>=minimum
            print(task,"literal matches",minimum)


if __name__ == "__main__":
    main()
