"""Start a compact local coding session in the selected project."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEY = os.getenv("WARP_API_KEY") or "local"
HTML_PROMPT = (
    "Create a complete, self-contained HTML document. You have no tools. "
    "Return only the document from <!doctype html> to </html>. "
    "The launcher saves it as index.html. No placeholders, commentary or external resources."
)


def html_document(output):
    match = re.fullmatch(
        r"\s*(?:```(?:html)?\s*)?((?:<!doctype\s+html>\s*)?<html\b[^>]*>.*?</html>)"
        r"\s*(?:```)?\s*",
        output,
        re.IGNORECASE | re.DOTALL,
    )
    if not match or len(re.findall(r"</html>", output, re.IGNORECASE)) != 1:
        raise ValueError("Expected a single complete HTML document")
    return match[1]


def complete_html(output, task):
    try:
        return html_document(output), False
    except ValueError:
        if (
            not re.match(
                r"\s*(?:```(?:html)?\s*)?(?:<!doctype\s+html>\s*)?<html\b",
                output,
                re.IGNORECASE,
            )
            or "</html>" in output.lower()
        ):
            raise
    # One continuation only. Never execute the returned document or call tools.
    import http.client

    print("Incomplete HTML. Continuing once from the last character.", flush=True)
    conn = http.client.HTTPConnection("127.0.0.1", 8787, timeout=300)
    payload = {
        "model": "cyber-tiel",
        "messages": [
            {"role": "system", "content": HTML_PROMPT},
            {"role": "user", "content": task},
            {"role": "assistant", "content": output.removesuffix("\n")},
        ],
        "continue_final_message": True,
        "max_tokens": 2048,
    }
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + KEY,
            },
        )
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise ValueError(
                data.get("error", {}).get("message", "Continuation failed")
            )
        suffix = data["choices"][0]["message"]["content"]
        return html_document(payload["messages"][-1]["content"] + suffix), True
    finally:
        conn.close()


def ready():
    # Never send local credentials to a proxy or a redirect.
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", 8787, timeout=3)
    try:
        conn.request("GET", "/health", headers={"Authorization": "Bearer " + KEY})
        response = conn.getresponse()
        if response.status == 401:
            sys.exit("Set WARP_API_KEY to match the running server.")
        info = json.load(response)
        if info.get("model") != "cyber-tiel":
            sys.exit("Another service is using port 8787.")
        return info
    except ConnectionRefusedError:
        return None
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", nargs="?", type=Path)
    engines = parser.add_mutually_exclusive_group()
    for flag in ("--opencode", "--omp", "--codex"):
        engines.add_argument(flag, action="store_true")
    parser.add_argument("--prompt", help="Run one task and exit")
    parser.add_argument(
        "--html",
        action="store_true",
        help="Pi/OMP only. Save a tool-free answer as a new index.html",
    )
    parser.add_argument(
        "--project-context",
        action="store_true",
        help="Enable Pi project instruction discovery",
    )
    parser.add_argument(
        "--reasoning-budget",
        default="auto",
        help="auto, off, or maximum reasoning tokens per model request",
    )
    args = parser.parse_args()
    if args.html and (not args.prompt or args.opencode or args.codex):
        parser.error("--html requires --prompt and Pi or OMP")
    value = args.reasoning_budget
    if value not in ("auto", "off") and not (
        value.isascii()
        and value.isdigit()
        and len(value) <= 6
        and 0 < int(value) <= 131072
    ):
        parser.error("Expected auto, off or 1..131072")
    base = f"http://127.0.0.1:8787/reason/{value}/v1"
    folder = args.project
    if not folder:
        from tkinter.filedialog import askdirectory

        name = askdirectory(
            title="Choose a trusted project for WarpDrive61", mustexist=True
        )
        if not name:
            return
        folder = Path(name)
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        sys.exit("Expected a project directory")
    destination = folder / "index.html"
    if args.html and destination.exists():
        sys.exit("index.html already exists. Choose a different folder.")
    binary = (
        "codex.exe"
        if args.codex
        else "omp.exe"
        if args.omp
        else "opencode.cmd"
        if args.opencode
        else "pi.cmd"
    )
    exe = shutil.which(binary)
    if not exe:
        sys.exit("Install the selected harness and add it to PATH.")
    info = ready()
    if info is None:
        if not (ROOT / "target/release/warp-moe.exe").exists():
            subprocess.run([ROOT / "build.bat"], check=True)
        print(
            "Starting WarpDrive61 in a separate console. Close that console to unload.",
            flush=True,
        )
        subprocess.Popen(
            [sys.executable, ROOT / "server.py", "--no-browser"],
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    for _ in range(300):
        info = ready()
        if info and info["status"] == "ready":
            break
        if info and info["status"] == "offline":
            sys.exit("The model failed to load. Check the server console.")
        time.sleep(1)
    else:
        sys.exit("Server did not become ready in five minutes.")
    print(
        "Project:",
        folder,
        "\nCreating index.html without tools. Review before running."
        if args.html
        else "\nFile tools may change files directly. Review the diff before keeping changes.",
        flush=True,
    )
    env = os.environ.copy()
    if args.omp:
        config = ROOT / "target/warp-omp"
        config.mkdir(exist_ok=True)
        options = json.loads((ROOT / "pi-models.json").read_text(encoding="utf8"))
        provider = options["providers"]["warp"]
        provider["baseUrl"] = base
        provider["models"][0]["contextWindow"] = info["context"]
        if os.getenv("WARP_API_KEY"):
            provider["apiKey"] = "WARP_API_KEY"
        (config / "models.yml").write_text(json.dumps(options), encoding="utf8")
        env["PI_CODING_AGENT_DIR"] = str(config)
        cmd = [
            exe,
            "--model",
            "warp/cyber-tiel",
            "--offline",
            "--no-tools",
            *([] if args.html else ["--tools", "read,write"]),
            "--system-prompt",
            HTML_PROMPT
            if args.html
            else "You are a concise coding assistant. Use read to inspect files and write for complete file replacements. Use only the listed tools and return a brief summary when done.",
            "--no-skills",
            "--no-extensions",
        ]
        if args.prompt:
            cmd.extend(["--no-session", "--max-time", "300s", "-p"])
    elif args.codex:
        config = ROOT / "target/warp-codex"
        config.mkdir(exist_ok=True)
        env["CODEX_HOME"] = str(config)
        (config / "instructions.md").write_text(
            "You are a coding assistant working on Windows in PowerShell. "
            "Use available tools to make the requested changes in the project. "
            "Prefer apply_patch when listed. For whole files use a PowerShell "
            "literal here-string (@' on its own line, content, then '@ at the "
            "start of a new line) piped to Set-Content -Encoding utf8 -LiteralPath. "
            "Bash heredocs (<<EOF) do not work. Respect task limits on commands and checks.",
            encoding="utf8",
        )
        auth = 'env_key="WARP_API_KEY"' if os.getenv("WARP_API_KEY") else ""
        (config / "config.toml").write_text(
            f"""model="cyber-tiel"
model_provider="warp"
model_context_window={info["context"]}
model_instructions_file="instructions.md"
[model_providers.warp]
name="WarpDrive61"
base_url="{base}"
wire_api="responses"
request_max_retries=0
stream_max_retries=0
{auth}
[windows]
sandbox="unelevated"
""",
            encoding="utf8",
        )
        cmd = [exe]
        if args.prompt:
            cmd.extend(["exec", "--ephemeral", "--skip-git-repo-check"])
        cmd.extend(["--no-subagents", "--sandbox", "workspace-write"])
    elif args.opencode:
        config = ROOT / "target/opconfig"
        config.mkdir(exist_ok=True)
        options = json.loads(
            (ROOT / "opencode.json.example").read_text(encoding="utf8")
        )
        options["provider"]["warp"]["options"]["baseURL"] = base
        options["provider"]["warp"]["models"]["cyber-tiel"]["limit"]["context"] = info[
            "context"
        ]
        if os.getenv("WARP_API_KEY"):
            options["provider"]["warp"]["options"]["apiKey"] = "{env:WARP_API_KEY}"
        env.update(
            OPENCODE_CONFIG_CONTENT=json.dumps(options),
            OPENCODE_CONFIG_DIR=str(config),
            OPENCODE_DISABLE_CLAUDE_CODE="1",
            OPENCODE_DISABLE_EXTERNAL_SKILLS="1",
            OPENCODE_DISABLE_MODELS_FETCH="1",
            OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
        )
        cmd = (
            [
                exe,
                "run",
                "--standalone",
                "--model",
                "warp/cyber-tiel",
                "--title",
                "WarpDrive61",
            ]
            if args.prompt
            else [exe, "--standalone"]
        )
    else:
        config = ROOT / "target/warp-pi"
        config.mkdir(exist_ok=True)
        options = json.loads((ROOT / "pi-models.json").read_text(encoding="utf8"))
        provider = options["providers"]["warp"]
        provider["baseUrl"] = base
        provider["models"][0]["contextWindow"] = info["context"]
        if os.getenv("WARP_API_KEY"):
            provider["apiKey"] = "WARP_API_KEY"
        (config / "models.json").write_text(json.dumps(options), encoding="utf8")
        env["PI_CODING_AGENT_DIR"] = str(config)
        cmd = [
            exe,
            "--provider",
            "warp",
            "--model",
            "cyber-tiel",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            *(
                ["--no-tools", "--system-prompt", HTML_PROMPT]
                if args.html
                else ["--tools", "read,edit,write"]
            ),
        ]
        if not args.project_context:
            cmd.append("--no-context-files")
        if args.prompt:
            cmd.extend(["--no-session", "-p"])
    # Use Node/native entrypoints directly so prompt text never passes through cmd.exe.
    package = Path(exe).parent / "node_modules"
    if args.omp or args.codex:
        pass  # Native executables
    elif args.opencode:
        cmd[0] = package / "@opencode/cli/bin/opencode.exe"
    else:
        manifest = package / "@earendil-works/pi-coding-agent/package.json"
        entry = json.loads(manifest.read_text(encoding="utf8"))["bin"]["pi"]
        cmd[:1] = ["node", manifest.parent / entry]
    if args.prompt:
        cmd.append(args.prompt)
    if args.html:
        result = subprocess.run(
            cmd, cwd=folder, env=env, stdout=subprocess.PIPE, check=False
        )
        if result.returncode:
            sys.exit(result.returncode)
        try:
            document, _ = complete_html(
                result.stdout.decode("utf8").replace("\r\n", "\n"), args.prompt
            )
            with destination.open("x", encoding="utf8", newline="\n") as f:
                f.write(document)
        except (ValueError, OSError) as exc:
            sys.exit(str(exc))
        print("Saved", destination)
        return
    sys.exit(subprocess.call(cmd, cwd=folder, env=env))


if __name__ == "__main__":
    main()
