"""Exercise a running Qwen4 worker. This replaces its cached prefix."""

import argparse
import json
import os
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    key = os.getenv("WARP_API_KEY", "")

    def call(path, body=None):
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        data = None if body is None else json.dumps(body).encode()
        with urlopen(Request(base + path, data, headers), timeout=360) as response:
            return json.load(response)

    info = call("/health")
    assert info["model"] == "qwen4" and info["status"] == "ready", info
    assert info["context"] >= 4096
    assert call("/v1/models")["data"][0]["id"] == "qwen4"
    text = "The access color for Juniper is turquoise.\n"
    text += "".join(
        f"Archive {n} records a completed maintenance visit.\n" for n in range(225)
    )
    text += "What is Juniper's access color? Reply with just the color."
    turns = [{"role": "user", "content": text}]
    body = {"model": "qwen4", "messages": turns, "max_tokens": 24}
    tokens = call("/v1/token-count", body)["tokens"]
    assert 2048 < tokens < info["context"] - 100, tokens
    result = call("/v1/chat/completions", body)
    answer = result["choices"][0]["message"]
    print("Long prompt", tokens, answer["content"], result["usage"], flush=True)
    assert result["usage"]["prompt_tokens"] == tokens
    assert "turquoise" in answer["content"].lower()
    turns.extend(
        [
            answer,
            {
                "role": "user",
                "content": "Spell that color in uppercase. Just the word.",
            },
        ]
    )
    result = call("/v1/chat/completions", body)
    cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
    answer = result["choices"][0]["message"]["content"]
    print("Follow-up", cached, "cached tokens", answer, flush=True)
    assert cached >= tokens and "TURQUOISE" in answer
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "What is 17 + 25? Answer with only the number."}
        ],
        "enable_thinking": True,
        "reasoning_budget": 32,
        "max_tokens": 128,
    }
    result = call("/v1/chat/completions", body)
    usage = result["usage"]
    assert 0 < usage["completion_tokens_details"]["reasoning_tokens"] <= 32
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    assert "42" in result["choices"][0]["message"]["content"]
    print("Reasoning budget and reset passed", flush=True)
    if args.browser:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                channel="chrome", headless=True, args=["--disable-gpu"]
            )
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base)
            if key:
                page.evaluate("key => sessionStorage.warpKey=key", key)
                page.reload()
            page.wait_for_selector("#status.ready")
            assert page.inner_text("#model") == "Qwen4"
            assert page.get_attribute("#engineBatch", "max") == "256"
            assert page.is_disabled("#engineCache")
            page.fill("#prompt", "What is 29 + 13? Reply with the number alone.")
            page.click("#send")
            page.wait_for_selector("#retry", timeout=60000)
            assert "42" in page.inner_text(".answer")
            assert not errors, errors
            browser.close()
            print("Browser streaming passed")


if __name__ == "__main__":
    main()
