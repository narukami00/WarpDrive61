# Local chat and coding

Build the current Rust executable with `.\moe\build.bat` after updating the checkout. Python 3.10+ runs the web and API layer using its standard library. All inference runs in the Rust/CUDA worker. No inference service account is needed.

## Chat

Double-click `start-pascal-server.bat` at the repository root. It opens [the local chat](http://127.0.0.1:8787/) and keeps the model resident. Wait for the ready indicator. A cold load took roughly 65 seconds here. Reopening the launcher connects to the existing server. Closing the browser leaves it running. Use **Settings → Stop server** or Ctrl+C in its console to unload.

- Enter sends, Shift+Enter inserts a line, Escape stops generation and Ctrl+U starts a conversation. Stopping during prefill can take until the current batch finishes.
- Attach or drop UTF-8 text or code. File contents go into the prompt. Chat has no file tools. Switch to Work for local projects.
- Set a per-chat system prompt and reply budget in Settings. The default maximum is 4,096 new tokens. Pause briefly while typing to see the token count including attachments and how many reply tokens fit. When an answer stops at the limit, select **Continue** to append from the last character without starting another reasoning pass. It needs free context space.
- Search by title or message text, double-click a title to rename, edit the last question in a new branch, regenerate, copy code or export Markdown. Chat history including attachments lives in browser local storage. Avoid secrets. A different browser or port has its own history.

- Click the model status to inspect the active worker, context use, prompt reuse and recent decode rates. The list is sampled by this tab every two seconds and can miss short requests.
- The current tab checkpoints a streaming answer every five seconds and on page exit when storage is available. Reloading after an interruption opens a recovered branch. **Continue** starts a fresh generation from its last text. The server does not keep the disconnected job running for you.
- Settings offers **Save JSON** and **Import as new chat**. A backup contains system instructions, reasoning, summaries and attachments. Keep backups private and import only trusted ones. The API key is excluded. The import limit is 4 MB. Markdown export still omits reasoning.

### Reasoning and canvas

- Select **Reason** before sending. Direct answers remain the default. The live panel opens as Cyber-Tiel emits reasoning and folds at the start of its answer. Click the heading to reopen it. Reasoning stays in browser history, counts toward context and is omitted from Markdown exports. The model line shows prompt processing, reasoning and writing progress. While another client uses the worker, chat shows its progress without displaying the client's text.
- Click the budget next to **Reason** or open Settings. Auto uses 1/32 of the context window, bounded to 64–2,048 tokens. The engine further limits any setting to one third of the available reply space, rounded down after reserving one token. The budget includes the closing token. For a fresh 32,768-token window this gives 158 thinking tokens for a 476-token reply or 1,024 for a 15,000-token reply. At the cap the engine inserts the closing token and continues decoding. Output can still reach the total reply limit.
- Click the context counter or **Compact context** after two exchanges. Review and edit the local summary or **Restore full history**. Recent messages stay verbatim and the original transcript remains visible. Automatic compaction checks actual token counts before sending from turn three, near 80% usage or sooner for large reply reservations. Toggle it per chat in Settings. Summaries can lose details and break prefix reuse. A single oversized attachment or very long recent exchange can still exceed the window.
- Fenced code blocks have **Copy**, **Save** and **Preview** or **Open**. The language tag determines the filename and view. Standalone SVG and HTML documents are also detected. Use the book icon under an answer to render the whole response as Markdown.
- Canvas opens beside chat on wide screens. Switch between Preview and Source, edit text, reset, rename downloads or expand the panel. Download edits before closing or opening another block. Changes stay in the canvas and do not alter the chat.
- SVG has checkerboard and dark backgrounds plus PNG export. Markdown handles headings, lists, tables, quotes, emphasis and fenced code. JSON gets formatted. CSV and TSV display as tables.
- HTML opens with scripts disabled. **Run scripts** starts an isolated frame after confirmation. Only run code you trust. External assets, forms and access to the parent page are restricted. Self-contained HTML works best.

## Engine controls

Use **Engine** in the header of either mode. The first launch uses 32,768 tokens. Choose a preset or enter a value from 1,024 through 131,072. **Save & reload** replaces just the Rust worker and clears its prefix cache. Browser history, pending reviews and Pi sessions remain. The HTTP server keeps running. **Unload** frees the GPU until you choose **Load model** or start the server again.

- The log shows the running flags, CPU/GPU expert split, memory estimates and warmup progress. GPU layers default to automatic. The P4000 profile exposes 0–10 manual layers, 1–8 CPU threads and prefill batches up to 8,192 tokens. Batch 0 selects the native default. Expert cache needs eight threads and a batch of at least 192. Skipping warmup can slow the first request.
- Finish active requests before changing the worker. On a failed settings change the controller attempts to reload the previous working configuration. If a saved profile fails at startup, choose **Defaults → Load model**. The last successful reload writes `moe/target/workbench/engine.json`. Defaults, model location and port are local to this installation.
- The web panel controls this engine's supported Cyber-Tiel model. You can still override context at launch, for example from the repo root.

```powershell
.\start-pascal-server.bat --ctx 102400
```

Also accepts `--model PATH` for the supported GGUF, `--no-browser`, `--expert-cache` and `--port N`. The coding launcher expects port 8787. Higher context limits leave less VRAM for resident experts.

## Work with Pi in the browser

The same server launcher provides both modes. Work requires Node, the Windows Pi npm install on PATH and a desktop Python installation with Tk for the native folder picker. The profile was tested with Pi 1.8.0. Tap the top-right ring to show progress. Tap again, click outside or press Escape to collapse it. Open Worker details for recent performance. The server must run in your interactive Windows session.

1. Choose **Work → Open folder** and pick a trusted project in the Windows dialog. **Start empty** creates a durable folder under `moe/target/workbench/playgrounds`. The full path appears under the project name on wide screens and inside the session menu on all screens. Hover to see a clipped path. Copy important projects elsewhere before cleaning build outputs.
2. **Plan** is the read-only default. The **Switch to Build** shortcut prepares the request without running it and preserves any unsent draft. Ask Pi to inspect the project. Use **Files** to browse text, mention a relative path, or preview supported documents in the existing canvas. Mentioning a file inserts its name. Pi can read the file as needed.
3. Select **Build** and open **Controls**. Limit edits to exact relative filenames, optionally require literal text in up to eight files, and adjust thinking, reply tokens, tool calls and wall time. Build works in a separate review copy. New sessions start from disk. Pending edits carry over to the next turn in that session.
4. Inspect activity and the diff. **Apply changes** writes the full reviewed batch after confirmation. It refuses a failed check, a changed draft or a changed source file. A conflict leaves your disk version alone. Copy any draft work you need before discarding it. **Discard** refreshes the review copy and resets that Pi conversation.
5. The **•••** menu includes session naming, a fresh session, refresh, task export, undo and removal. Undo reverses the last apply if its files still match and there are no pending edits. It removes files created by that apply and resets the conversation. Removing a session deletes its private copies and undo history, leaving the selected project in place.

**Live replies.** Work reveals complete sentences and lines as Pi writes. In fenced code, common brace-based languages can reveal groups of balanced statements. Others wait for the closing fence. These boundaries are display heuristics. Ending or stopping a reply releases the remaining text and labels unclosed code. Use the code toolbar to preview, save or copy a block. Activity remembers your choice for each turn in this tab, including after a refresh. Scroll up to pause following the reply and select **Latest** to rejoin it. Animations respect the system’s reduced-motion setting.

**Checks and recovery.** The profile reports parser errors to Pi. The server checks changed Python, JSON, TOML (Python 3.11+), MJS and CJS files and any required text. Other files are marked unchecked. A failed check or malformed tool request can trigger one bounded follow-up within the remaining tool and time limits. This does not prove the program works. Pi has no shell. New Work sessions default to 48 calls and 45 minutes per task. Build with recovery enabled holds back one quarter of calls (up to 12) for a second pass. Pi sees a warning near the limit. Existing saved session limits remain in effect.

**Trusted web drafts only.** Install Chrome and `python -m pip install --user playwright==1.66.1`. In Pi controls, enter a relative HTML path such as `index.html` to enable `browser_check` and an automatic check after Build. Leave blank to disable. Plan never runs the check. The browser loads draft web assets in a temporary profile with intercepted requests, tries a start button and canvas keys, and reports load and runtime errors. It does not validate game rules, visual quality or external dependencies. Verified refers only to these checks. Review failures before applying, as browser failures are advisory. For a project with an index.html or configured entry point, open **••• → Open draft in Chrome**. For manual testing of another page, choose a draft HTML file and **Open in Chrome**. Close that window when done. This runs JavaScript and is intended for trusted projects only.

**Local data and scope.** The server accepts control requests from the loopback page with a per-process token and checks the configured API key. Choose only trusted folders. This is a local desktop tool, not a multi-user sandbox. Supported UTF-8 source and document files are copied up to 512 KiB each, 3,000 files or 64 MiB total. Hidden paths, links, common dependency, build and credential paths are skipped. The filter cannot detect every secret. The allowlist is in [projects.py](projects.py). Deleting and renaming originals are outside this profile.

Active tasks survive a browser refresh. Stop ends the Pi process, and the model can take a moment to finish its current batch. A server restart marks unfinished tasks interrupted and rescans their drafts. Private copies, Pi history, the latest 50 displayed tasks and rollback files are under `moe/target/workbench/sessions`. Browser controls are saved per session in local storage. A fresh server process requires refreshing any old tabs. Keep the server local and avoid sharing chat or task exports.

**Regression tests.** From `moe`, run `python -m unittest test_chat test_workbench` and `node --test test_pi.mjs`. With Playwright and Chrome installed, run `python test_ui.py` and `python test_work_stream.py`. The streaming suite uses scripted snapshots, including delayed responses, and requires no model. With Pi installed, `python test_work_ui.py` exercises the real client with scripted responses, a temporary folder in place of the native picker, and no GPU.

## Work from the terminal

Double-click `start-pascal-code.bat` and select a trusted folder, or pass a folder from PowerShell. The launcher starts the server if needed and waits for readiness. It targets the Windows npm installations of Pi (@earendil-works/pi-coding-agent) and OpenCode (@opencode/cli). Both need Node and their corresponding command shims on PATH. Oh My Pi and Codex use omp.exe and codex.exe on PATH.

```powershell
.\start-pascal-code.bat "D:\projects\demo"
.\start-pascal-code.bat "D:\projects\demo" --opencode
.\start-pascal-code.bat "D:\projects\demo" --omp
.\start-pascal-code.bat "D:\projects\demo" --codex
.\start-pascal-code.bat "D:\projects\demo" --prompt "Read ranges.py and fix merging of adjacent ranges."
```

**The harness can directly change files.** Use a trusted project with a recoverable working tree and inspect the diff. The profiles are conveniences, not sandboxes. **Codex can run shell commands** under its workspace-write sandbox. The other compact profiles request file tools. Review the permissions in your client. Project configurations may still affect harness behavior.

Pi is the default. The profile is tested with Pi 1.8.0. OpenCode runs standalone with a local provider and a restrictive permission list. Oh My Pi uses a short system prompt, read and write, with a five-minute cap on one-shot tasks. Codex uses the local Responses endpoint and an isolated CODEX_HOME. The CLI may warn about fallback model metadata. Runtime profiles use `moe/target` and process environment overrides. The launcher leaves existing global configuration files alone.

All four launcher profiles use automatic reasoning by default. Set `--reasoning-budget 384` to reduce time spent thinking on each request, or `--reasoning-budget off` for direct responses. These limits apply per generation. A multi-step agent can still fill its history, so use the harness's own session compaction when needed.

### Pi for longer projects

```powershell
.\start-pascal-code.bat "D:\projects\demo" --plan --session import-v2 --prompt "Trace how the importer handles duplicate rows."
.\start-pascal-code.bat "D:\projects\demo" --session import-v2 --max-steps 48 --reasoning-budget 512 --prompt "Implement the plan. Keep the old API."
.\start-pascal-code.bat "D:\projects\demo" --continue
.\start-pascal-code.bat "D:\projects\demo" --plan --brief requirements.md --prompt "Audit the project against these requirements."
.\start-pascal-code.bat "D:\projects\demo" --allow-edit ledger.py --allow-edit report.py --prompt "Implement SPEC.md."
```

- **Build** uses read, edit, write, grep, find and ls. **Plan** excludes edit and write. Neither grants a shell. A command to run tests in the final text is a suggestion. Review the diff before you execute anything.
- **Write scope** can be restricted with one `--allow-edit` per file. Use exact project-relative filenames, including case. Reads still work elsewhere inside the project. The list applies to this invocation only. Repeat it when reopening a session. The write tool also refuses to replace a nonempty file with blank text.
- **Warm follow-ups** can reuse the previous local reasoning turn when Pi sends an exact continuation of the visible transcript and the requested reply still fits. Changing a prior message, the tool list or the system prompt can drop reuse. The worker keeps one such prefix in memory. It is lost at shutdown. Check actual reuse in the terminal or by clicking the model status in web chat.
- **Syntax feedback** after a successful edit or write checks UTF-8 Python files (`.py`, `.pyi`) and Node modules (`.mjs`, `.cjs`) up to 512 KiB. Pi receives a short diagnostic if parsing fails. Checks use the launcher’s Python or Node parser without executing the edited program. They do not roll back edits or run tests.
- **Sessions** belong to a project folder. `--session NAME` creates or reopens one. `--continue` resumes the most recent saved session here. One-shot prompts without these flags use no saved conversation. Pi stores session files and original file backups under `moe/target/warp-pi`. Keep them private. Copy important work elsewhere before cleaning the build directory.
- **Context** is tuned to the loaded worker. At 32,768 tokens, Pi starts compacting above 26,215 estimated tokens and aims to keep the latest 8,192. Use `/compact` interactively to focus the summary earlier. A single huge prompt can still exceed the window. Attach a UTF-8 text file inside the project with `--brief` (600 KB file cap). Use search and line ranges when the full file would crowd out the answer.
- **Limits** apply per prompt. The profile stops after 32 tool calls by default, or before a third consecutive identical call. Adjust `--max-steps` from 1 to 256. Reads return at most 180 lines, search and listings at most 60 results, and text results are clipped at 9,000 characters. A malformed function envelope at the end of an answer can trigger one fresh model decision. The omitted call is never executed as text.
- **Backups** capture the first version of each existing regular file before Pi edits it within a prompt. The terminal prints the backup folder. It contains `project.txt` and a `files` tree with the original relative paths. Compare before restoring manually. New files have no prior copy. Files over 8 MiB, linked write targets and direct access to selected sensitive paths are blocked. These checks cover Pi's exposed file tools only. Search, local project instructions, shell commands entered by a user and operating system races are outside this protection.
- The launcher sets `PI_OFFLINE`, loads only [our Pi extension](warp-pi.mjs) for normal tasks, and disables automatic discovery of skills, MCP and templates. Use `--project-context` to enable project instructions in a trusted folder. It writes local provider and compaction defaults on launch, separate from your global Pi installation.

These features adapt ideas from OpenCode’s [compaction](https://opencode.ai/docs/compaction/), [agent roles](https://opencode.ai/docs/agents/) and [snapshots](https://opencode.ai/docs/snapshots/). They use Pi's native session model and extension hooks. Backups are file copies, with no automatic Git rollback.

### Single-file prototypes

For a new single-page prototype, try Pi or OMP with `--html` in an existing project folder. This disables tools, checks for a complete HTML document and writes a new `index.html` without overwriting an existing file. If the document cuts off, the launcher requests one direct continuation of up to 2,048 tokens from the local server. Inspect generated code before running it. The check cannot verify behavior or safety.

```powershell
.\start-pascal-code.bat "D:\projects\demo" --html --reasoning-budget 384 --prompt "Make an interactive piano with eight keys"
```

For Pi, `--svg` saves a static `art.svg`. The launcher parses XML and rejects common active elements and external links. This is a format check, not a security guarantee. The two Pi artifact profiles request up to 8,192 output tokens, capped at half the context, and allow one direct continuation. Use `--keep-draft` for a separate text copy of a rejected answer.

```powershell
.\start-pascal-code.bat "D:\projects\demo" --svg --keep-draft --prompt "Draw a moonlit port as an art deco poster."
```

See the [Pi field trials](pilot/README.md) for reproducible game, SVG, coding and long-session benchmarks.

### Browser game comparison

In the [Afterglow benchmark](afterglow/README.md), Codex passed all 26 browser checks in 8m 41s. OpenCode passed 25 in 3m 16s. In a separate single-file run Pi with `--html` passed all 26 in 2m 57s. For a single offline HTML prototype, start with Pi and `--html`. Use a tool-enabled profile for existing projects.

### Real coding check

With a loaded 32K worker, seven resident expert layers and eight CPU threads, four clients read and rewrote separate copies of a broken Python function in one task. The function had to merge overlapping and adjacent inclusive ranges without mutating its input. Pi, OpenCode and OMP used read and write. Codex used shell commands. Each edit passed 501 independent deterministic tests, including empty, negative, repeated and unsorted ranges.

| Profile | Initial input including task | Next inputs after prefix reuse | Wall time |
|---|---:|---:|---:|
| Oh My Pi 19.4.3 | 1,113 | 31 + 28 | 18 s |
| Pi | 1,196 | 31 + 23 | 22 s |
| OpenCode 2.4.2 | 1,384 | 68 + 25 | 23 s |
| Codex CLI 0.179.0-alpha.5.1 | 3,852 | 4,004 + 4,243 + 4,581 | 68 s |

These are single trials with compact profiles. Pi ran first and paid more first-use overhead. These timings exclude model loading and independent testing. The first OMP attempt with the default system prompt and three tools started at 4,097 tokens and failed with malformed arguments. The table uses the reduced two-tool profile. Codex did not reuse the prefix on this edit, though it did on one subsequent read-only turn. Pi remains the default for targeted edits.

## OpenAI-compatible Chat Completions

Use base URL `http://127.0.0.1:8787/v1`, model `cyber-tiel` and any placeholder key such as `local` when required by the client. To require a bearer token set `WARP_API_KEY` in the server and client environments before starting. In the browser enter the same key in Settings. The server is loopback-only and intended for one trusted local user. Do not expose it via port forwarding.

```powershell
$body = @{
    model = "cyber-tiel"
    messages = @(@{ role = "user"; content = "Write a Python binary search." })
    max_tokens = 512
} | ConvertTo-Json -Depth 6
(Invoke-RestMethod http://127.0.0.1:8787/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message
```

- GET `/health` reports load state, context size and recent timing. GET `/v1/models` and `/v1/models/cyber-tiel` expose discovery.
- POST `/v1/chat/completions` supports plain JSON and SSE, `stream_options.include_usage`, text messages, `stop`, `max_tokens` or `max_completion_tokens`, and function tools. The request body limit is 4 MiB.
- Pass tool definitions and return the assistant message with its tool calls followed by tool results using role `tool` and matching `tool_call_id`. The server converts model XML to structured calls and leaves execution to the client. Validate arguments and permissions before running a tool. Required or named tool choice uses prompting and validation, without constrained decoding.
- Send the full history each turn. A single worker serializes requests. It reuses only an exact continuation of the latest rendered history. Switching conversations, changing system instructions or cancelling can require a fresh prefill. The usage field `prompt_tokens_details.cached_tokens` reports reuse.
- Optional `enable_thinking: true` on Chat Completions opens the native thinking section. Read `reasoning_content` separately from `content` in messages or streaming deltas. Preserve it for prefix reuse. Set `reasoning_budget` to `"auto"` or a positive integer up to 131072. Usage includes `completion_tokens_details.reasoning_tokens`, `reasoning_budget` and `reasoning_capped`. Add `warp_progress: true` to streaming chat requests for `delta.warp_progress` prompt counters. POST `/v1/token-count` with chat `messages` and `enable_thinking` counts a chat prompt without advancing model state. You can also include tool definitions. With `continue_final_message: true`, end the message array with a partial assistant answer and disable thinking and tools. The response contains only the new suffix.
- Coding profiles use `/reason/auto/v1`, `/reason/off/v1` or `/reason/384/v1` as their base URL. The server handles reasoning internally for those routes and sends the client the answer and tool calls.
- POST `/v1/responses` implements a stateless text subset for local coding clients. Send full input history including function calls and outputs. It returns text or calls as JSON or streamed events. There is no stored response retrieval, hosted tool execution or `previous_response_id` chaining.
- Greedy decoding only. Sampling options are ignored. No input images, structured JSON mode, embeddings or multiple choices. Chat rendering supports common inline Markdown and fenced code. The UI is for text chat, while CLI harnesses handle agent loops.

Run `python -m unittest test_chat` in `moe` for the message and tool-format tests. With Playwright for Python and Chrome installed, `python test_ui.py` checks the browser without loading the GPU.
