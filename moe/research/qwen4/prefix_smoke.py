"""Isolated real worker prefix test. Requires both WARP_TEST_Q4_* paths and idle GPU."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import chat


@contextmanager
def worker(args, folder, ctx, enabled=True):
    env = dict(os.environ, WARP_Q4_CACHE_DIR=str(folder), WARP_Q4_CACHE_MIB="512" if enabled else "0")
    start = time.monotonic()
    with subprocess.Popen(
        [args.exe, "--worker", "--model", env["WARP_TEST_Q4_HEADER"], "--qwen4",
         env["WARP_TEST_Q4_TABLE"], "--ctx", str(ctx), "--batch", "128", "--gpu-layers", "1",
         "--threads", "6"],
        env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        try:
            assert proc.stdout.readline().startswith(b"ready ")
            print(f"ready {ctx} {time.monotonic()-start:.3f}s", flush=True)
            seq = 0

            def ask(label, prompt, limit=10):
                nonlocal seq
                seq += 1
                data = prompt.encode()
                t0 = time.monotonic()
                proc.stdin.write(f"{seq} {limit} {len(data)} 0 0\n".encode() + data)
                proc.stdin.flush()
                tokens = []
                first = None
                while True:
                    fields = proc.stdout.readline().split()
                    assert fields, "worker exited"
                    if fields[0] == b"count":
                        return int(fields[1])
                    if fields[0] == b"begin":
                        total, cached = map(int, fields[1:3])
                    elif fields[0] == b"token":
                        if first is None:
                            first = time.monotonic() - t0
                        tokens.append(bytes.fromhex(fields[1].decode()))
                    elif fields[0] == b"end":
                        print(f"{label:16} {cached}/{total} TTFT={first:.3f} pre={fields[3].decode()} "
                              f"decode={fields[4].decode()} {b''.join(tokens)!r}", flush=True)
                        return tokens, cached, total
                    else:
                        assert fields[0] == b"progress", fields
            yield ask
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=ROOT / "target/qwen4-build/release/warp-moe.exe")
    ap.add_argument("--lines", type=int, default=150)
    args = ap.parse_args()

    def prompt(text):
        return chat.prompt({"messages": [{"role": "user", "content": text}],
                            "enable_thinking": False}, {}, qwen4=True)
    def rows(n):
        return "".join(f"const item_{i} = {i + 12};\n" for i in range(n))

    a = prompt("Alpha\n" + rows(args.lines) + "Reply only with the value of item_42.")
    b = prompt("Bravo. Reply only with 7.")
    c = prompt("Alpha\n" + rows(args.lines) + "Reply only with the value of item_42.\n" + rows(90) + "Reply only with the value of item_42.")
    with tempfile.TemporaryDirectory() as folder:
        with worker(args, folder, 32768) as ask:
            ref, miss, n = ask("cold", a)
            assert miss == 0 and ref
            assert ask("count", a, 0) == n
            assert ask("ram retry", a) == (ref, n-8, n)
            ask("switch", b)
            assert ask("SSD switch back", a) == (ref, n-8, n)
            extended, hit, m = ask("extend", c)
            assert hit >= n-8 and m > n+512
        files = list((Path(folder)/"prefix-v1").glob("*.kv"))
        assert len(files) == 1, files
        with files[0].open("ab") as f:
            f.write(b"interrupted save")
        with worker(args, folder, 49152) as ask:
            assert ask("restart+resize", c) == (extended, m-8, m)
            ask("switch", b)
            assert ask("prior branch",a)==(ref,n-8,n)
            ask("switch",b)
            with files[0].open("r+b") as f:
                f.seek(256)
                x = f.read(1)[0]
                f.seek(256)
                f.write(bytes([x ^ 1]))
            assert ask("corrupt replay", c) == (extended, 0, m)
            ask("switch", b)
            changed = c.replace("Alpha", "Delta")
            assert ask("edited prefix", changed)[1] == 0
            schema = {"inspect": {"name":"inspect", "description":rows(60)}}
            def project(text):
                return chat.prompt({"messages":[{"role":"user","content":text}],
                                    "enable_thinking":False},schema,qwen4=True)
            _, _, first = ask("new tools", project("Foo. Output just 2."))
            ask("switch", b)
            second=project("Baz. Output just 5.")
            counted=ask("count",second,0)
            _, reused, size=ask("shared tools",second)
            assert size == counted and 512 <= reused < min(first,size) and size-reused < 32
            ask("switch",b)
            assert ask("shared again",project("Third. Output just 8."))[1] == reused
            assert ask("changed schema",project("Test. Output just 2.").replace("inspect","read"))[1]==0
        print("PASS", flush=True)


if __name__ == "__main__":
    main()
