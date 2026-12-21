"""Start a compact local coding session in the selected project."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEY = os.getenv("WARP_API_KEY") or "local"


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
        "--project-context",
        action="store_true",
        help="Enable Pi project instruction discovery",
    )
    args = parser.parse_args()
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
        "\nFile tools may change files directly. Review the diff before keeping changes.",
        flush=True,
    )
    env = os.environ.copy()
    if args.omp:
        config = ROOT / "target/warp-omp"
        config.mkdir(exist_ok=True)
        options = json.loads((ROOT / "pi-models.json").read_text(encoding="utf8"))
        provider = options["providers"]["warp"]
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
            "--tools",
            "read,write",
            "--system-prompt",
            "You are a concise coding assistant. Use read to inspect files and write for complete file replacements. Use only the listed tools and return a brief summary when done.",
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
            "You are a coding assistant. Use available tools to make the requested changes in the current project. Prefer apply_patch. Verify the result.",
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
base_url="http://127.0.0.1:8787/v1"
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
            "--tools",
            "read,edit,write",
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
    sys.exit(subprocess.call(cmd, cwd=folder, env=env))


if __name__ == "__main__":
    main()
