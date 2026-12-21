"""Test rewind against cold greedy replay. Uses an idle server's current prefix."""

import argparse
import json
import os
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--rows", type=int, default=220)
    args = parser.parse_args()

    def call(path, body=None):
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.getenv("WARP_API_KEY", ""),
        }
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{args.port}" + path, data, headers)
        with urlopen(req, timeout=1200) as response:
            return json.load(response)

    health = call("/health")
    assert (
        health["status"] == "ready"
        and not health["working"]
        and health["model"] == "qwen4"
    )
    text = (
        "The code for Juniper is ORCHID. Remember it.\n"
        + "".join(
            f"Archive {i}: equipment ready in sector {i % 71}.\n"
            for i in range(args.rows)
        )
        + "What is the code? Answer with the word alone."
    )

    def user(t):
        return {"role": "user", "content": t}

    def ask(turns):
        body = {"model": "qwen4", "messages": turns, "max_tokens": 48}
        count = call("/v1/token-count", body)["tokens"]
        assert count + 48 <= health["context"]
        r = call("/v1/chat/completions", body)
        usage = r["usage"]
        assert count == usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        answer = r["choices"][0]["message"]["content"]
        print(
            f"prompt {count}, cached {cached}, prefill {call('/health')['last']['prefill_s']:.2f}s",
            flush=True,
        )
        return answer, count, cached

    # The client rejects a completed reply, so its continuation contains
    # the earlier input and a new user message but no assistant turn.
    first = [user(text)]
    revised = first + [
        user("Now repeat that code four times separated by spaces. No extra text.")
    ]
    answer, n, _ = ask(first)
    assert "ORCHID" in answer.upper()
    saved, count, hit = ask(revised)
    assert hit >= n - 16 and saved.upper().count("ORCHID") == 4, (n, hit, saved)
    # Exercise the count-only path without disturbing a valid branch.
    count_again = call("/v1/token-count", {"messages": revised})["tokens"]
    assert count_again == count
    ask([user("Output just 7.")])
    cold, cold_count, hit = ask(revised)
    assert hit == 0 and cold_count == count and cold == saved, (cold, saved)
    print("Rewind and cold replay agree.")
    if count >= 2048:
        # Change the actual prompt before the assistant header. The
        # original end anchor can no longer match, but earlier ones can.
        edited = [user(text.replace("What is the code?", "Recall the code."))]
        replay, _, hit = ask(edited)
        assert count * 0.85 <= hit < n - 8, hit
        assert "ORCHID" in replay.upper(), replay
        ask([user("Output just 7.")])
        fresh, _, hit = ask(edited)
        assert hit == 0 and replay == fresh, (hit, replay, fresh)
        print("Late edit used an interior checkpoint and matched cold replay.")


if __name__ == "__main__":
    main()
