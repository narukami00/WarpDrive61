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


SVG_PROMPT = (
    "You are an illustrator. Output one complete standalone SVG document, starting "
    "with <svg and ending with </svg>. Include the SVG namespace and viewBox. "
    "Inline presentation attributes only. No external references, scripts, CSS, or prose."
)


def svg_document(output):
    from xml.etree import ElementTree

    text = re.sub(
        r"^\s*```(?:svg|xml)?\s*|\s*```\s*$", "", output.strip(), flags=re.IGNORECASE
    )
    if not text.startswith("<svg") or "<!" in text.replace("<!--", "") or "<?" in text:
        raise ValueError("Expected a standalone SVG without declarations")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as err:
        raise ValueError(f"Incomplete or invalid SVG: {err}") from err
    ns = "{http://www.w3.org/2000/svg}"
    if root.tag != ns + "svg" or "viewBox" not in root.attrib:
        raise ValueError("Missing SVG namespace or viewBox")
    for el in root.iter():
        if not el.tag.startswith(ns) or el.tag[len(ns) :].lower() in {
            "script",
            "style",
            "foreignobject",
            "image",
            "feimage",
            "a",
            "animate",
            "animatetransform",
            "animatemotion",
            "set",
            "discard",
        }:
            raise ValueError("Expected static SVG elements")
        for key, v in el.attrib.items():
            name = key.split("}")[-1].lower()
            if (
                name.startswith("on")
                or name in ("base", "style")
                or (name in ("href", "src") and not v.startswith("#"))
                or ("url" in v.lower() and not re.fullmatch(r"url\(#[\w.-]+\)", v))
                or "\\" in v
            ):
                raise ValueError("Unexpected SVG link or active attribute")
    return text


def pi_settings(context):
    reserve = min(context // 3, max(5120, min(10240, context // 5)))
    keep = min(6144, context // 8)
    return {
        "compaction": {
            "enabled": True,
            "reserveTokens": reserve,
            "keepRecentTokens": keep,
        },
        "httpIdleTimeoutMs": 600000,
        "retry": {"enabled": True, "maxRetries": 1, "provider": {"maxRetries": 0}},
    }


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


def pi_answer(raw):
    # Text mode reports an output limit as a failed process. In JSON mode
    # message_end contains the exact text, without an extra CLI newline.
    final = None
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        event = json.loads(line)
        if (
            event.get("type") == "message_end"
            and event["message"]["role"] == "assistant"
        ):
            final = event["message"]
    if not final or final.get("stopReason") not in ("stop", "length"):
        raise ValueError((final or {}).get("errorMessage", "No complete Pi response"))
    return "".join(
        block["text"] for block in final["content"] if block.get("type") == "text"
    ), final["stopReason"]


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
    return html_document(continue_document(output, task, HTML_PROMPT)), True


def continue_document(output, task, system):
    # One continuation only. Never execute the returned document or call tools.
    import http.client

    print("Continuing once from the last character.", flush=True)
    conn = http.client.HTTPConnection("127.0.0.1", 8787, timeout=300)
    payload = {
        "model": "cyber-tiel",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
            {"role": "assistant", "content": output},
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
        return output + suffix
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
    parser.add_argument(
        "--svg", action="store_true", help="Pi only. Save static art.svg without tools"
    )
    parser.add_argument(
        "--plan", action="store_true", help="Pi read-only project analysis"
    )
    parser.add_argument(
        "--session", help="Create or resume a named Pi session for this folder"
    )
    parser.add_argument(
        "--continue",
        dest="resume_last",
        action="store_true",
        help="Continue the latest Pi session for this folder",
    )
    parser.add_argument(
        "--max-steps", type=int, help="Limit Pi tool calls per prompt (default 32)"
    )
    parser.add_argument(
        "--brief", type=Path, help="Include one project text file with a Pi prompt"
    )
    parser.add_argument(
        "--keep-draft",
        action="store_true",
        help="Keep the plain text response beside a rejected HTML or SVG for review",
    )
    parser.add_argument(
        "--allow-edit",
        action="append",
        default=[],
        type=Path,
        help="Restrict Pi writes to this file inside the project (repeatable)",
    )
    args = parser.parse_args()
    if args.allow_edit and args.plan:
        parser.error("--plan disables all writes")
    if args.keep_draft and not (args.html or args.svg):
        parser.error("--keep-draft is for --html or --svg")
    if args.html and (not args.prompt or args.opencode or args.codex):
        parser.error("--html requires --prompt and Pi or OMP")
    if args.svg and (
        not args.prompt or args.html or args.opencode or args.codex or args.omp
    ):
        parser.error("--svg requires --prompt and Pi")
    if (
        args.plan
        or args.session
        or args.resume_last
        or args.brief
        or args.allow_edit
        or args.max_steps is not None
    ) and (args.opencode or args.codex or args.omp or args.html or args.svg):
        parser.error("These project options require standard Pi mode")
    if args.max_steps is not None and not 1 <= args.max_steps <= 256:
        parser.error("--max-steps must be 1..256")
    if args.session and (
        args.resume_last
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", args.session)
    ):
        parser.error("Use a short session name and omit --continue")
    if args.brief and not args.prompt:
        parser.error("--brief requires --prompt")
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
    allowed = []
    for item in args.allow_edit:
        file = (folder / item).resolve()
        if not file.is_relative_to(folder) or file.is_dir() or item.is_absolute():
            parser.error("--allow-edit requires a relative project file")
        allowed.append(str(file.relative_to(folder)))
    if args.brief:
        brief = (folder / args.brief).resolve(strict=True)
        if (
            not brief.is_relative_to(folder)
            or not brief.is_file()
            or brief.stat().st_size > 600000
        ):
            parser.error("Use a text file under 600 KB inside the project")
        if "\0" in brief.read_text(encoding="utf8"):
            parser.error("Expected a UTF-8 text file")
    artifact = args.html or args.svg
    destination = folder / ("art.svg" if args.svg else "index.html")
    if artifact and destination.exists():
        sys.exit(f"{destination.name} already exists. Choose a different folder.")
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
        f"\nCreating {destination.name} without tools. Review before opening."
        if artifact
        else "\nRead-only project tools."
        if args.plan
        else "\nFile tools may change files directly. Review the diff before keeping changes.",
        flush=True,
    )
    env = os.environ.copy()
    if args.omp:
        config = ROOT / "target/warp-omp"
        config.mkdir(parents=True, exist_ok=True)
        options = json.loads((ROOT / "pi-models.json").read_text(encoding="utf8"))
        provider = options["providers"]["warp"]
        provider["baseUrl"] = base
        provider["models"][0]["contextWindow"] = info["context"]
        if args.html:
            provider["models"][0]["maxTokens"] = min(6144, info["context"] // 2)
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
        config.mkdir(parents=True, exist_ok=True)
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
        config.mkdir(parents=True, exist_ok=True)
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
        env["PI_OFFLINE"] = "1"
        config = ROOT / "target/warp-pi"
        config.mkdir(parents=True, exist_ok=True)
        options = json.loads((ROOT / "pi-models.json").read_text(encoding="utf8"))
        provider = options["providers"]["warp"]
        provider["baseUrl"] = base
        provider["models"][0]["contextWindow"] = info["context"]
        if os.getenv("WARP_API_KEY"):
            provider["apiKey"] = "WARP_API_KEY"
        if artifact:
            provider["models"][0]["maxTokens"] = min(8192, info["context"] // 2)
        (config / "models.json").write_text(json.dumps(options), encoding="utf8")
        settings_file = config / "settings.json"
        settings = (
            json.loads(settings_file.read_text(encoding="utf8"))
            if settings_file.exists()
            else {}
        )
        settings.update(pi_settings(info["context"]))
        settings_file.write_text(json.dumps(settings, indent=2), encoding="utf8")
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
                [
                    "--no-tools",
                    "--mode",
                    "json",
                    "--system-prompt",
                    SVG_PROMPT if args.svg else HTML_PROMPT,
                ]
                if artifact
                else [
                    "--tools",
                    "read,grep,find,ls"
                    if args.plan
                    else "read,edit,write,grep,find,ls",
                    "-e",
                    str(ROOT / "warp-pi.mjs"),
                    "--system-prompt",
                    (
                        "Read-only review. Inspect the project and give a concrete plan with paths. Do not modify files."
                        if args.plan
                        else "Work in this project only. Call tools directly without narration. Begin every tool call with <tool_call>. Read relevant files before editing. Use small targeted edits, write for new files. Respect exact requirements. No shell. Summarize changes, flag untested behavior. Use read with offset and limit for long files."
                        + (
                            f" Only edit these paths: {json.dumps(allowed)}. No scratch files."
                            if allowed
                            else ""
                        )
                    ),
                ]
            ),
        ]
        if not args.project_context:
            cmd.extend(["--no-context-files", "--no-approve"])
        env["WARP_PI_STEPS"] = str(args.max_steps or 32)
        env["WARP_PI_PLAN"] = "1" if args.plan else "0"
        env["WARP_PI_ALLOWED"] = json.dumps(allowed)
        env["WARP_PI_PYTHON"] = sys.executable
        if args.session:
            cmd.extend(["--session-id", args.session])
        elif args.resume_last:
            cmd.append("--continue")
        elif args.prompt:
            cmd.append("--no-session")
        if args.prompt:
            cmd.append("-p")
        if args.brief:
            cmd.append("@" + str(brief))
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
    if artifact:
        result = subprocess.run(
            cmd, cwd=folder, env=env, stdout=subprocess.PIPE, check=False
        )
        output = ""
        try:
            if args.omp:
                if result.returncode:
                    sys.exit(result.returncode)
                output = (
                    result.stdout.decode("utf8")
                    .replace("\r\n", "\n")
                    .removesuffix("\n")
                )
                stop = "stop"
            else:
                output, stop = pi_answer(result.stdout)
                if result.returncode and stop != "length":
                    sys.exit(result.returncode)
            if args.svg:
                if stop == "length" and "</svg>" not in output:
                    output = continue_document(output, args.prompt, SVG_PROMPT)
                document = svg_document(output)
            else:
                document = complete_html(output, args.prompt)[0]
            with destination.open("x", encoding="utf8", newline="\n") as f:
                f.write(document)
        except (ValueError, OSError) as exc:
            if args.keep_draft and output:
                draft = destination.with_suffix(destination.suffix + ".draft.txt")
                try:
                    with draft.open("xb") as f:
                        f.write(output.encode("utf8"))
                    print("Unvalidated text saved for review:", draft)
                except OSError as err:
                    print("Draft could not be saved:", err, file=sys.stderr)
            sys.exit(str(exc))
        print("Saved", destination)
        return
    sys.exit(subprocess.call(cmd, cwd=folder, env=env))


if __name__ == "__main__":
    main()
