"""Time a fixed pair of text requests on a ready local worker. Displaces its cache."""

import argparse
import hashlib
import json
import os
from statistics import median
from urllib.request import Request, urlopen
from bench import inventory
from smoke import CODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--repeat", type=int, default=4)
    args = parser.parse_args()

    def call(path, body=None):
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.getenv("WARP_API_KEY", ""),
        }
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{args.port}" + path, data, headers)
        with urlopen(req, timeout=900) as response:
            return json.load(response)

    pp = []
    tg = []
    seen = {}
    for i in range(args.repeat + 1):
        for task, prompt in [("manifest", inventory()), ("code", CODE)]:
            h = call("/health")
            if h["model"] != "qwen4" or h["status"] != "ready" or h["working"]:
                raise RuntimeError("Qwen4 worker unavailable or busy")
            body = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
            }
            result = call("/v1/chat/completions", body)
            stats = call("/health")["last"]
            answer = result["choices"][0]["message"]["content"]
            assert stats["cached"] == 0 and seen.setdefault(task, answer) == answer
            if task == "manifest":
                assert answer.strip().lower() == "sunflower", answer
            else:
                assert stats["generated"] == 64
            rate = stats["prompt"] / stats["prefill_s"]
            print(
                i,
                task,
                stats["prompt"],
                round(rate, 2),
                stats["tok_s"],
                hashlib.sha256(answer.encode()).hexdigest()[:16],
                flush=True,
            )
            if i and task == "manifest":
                pp.append(rate)
            if i and task == "code":
                tg.append(stats["tok_s"])
    print("warm medians", round(median(pp), 2), round(median(tg), 2))


if __name__ == "__main__":
    main()
