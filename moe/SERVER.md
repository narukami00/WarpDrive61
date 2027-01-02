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

Use **Engine** in the header of either mode. The first launch uses 32,768 tokens. Choose a preset or enter a value from 1,024 through 131,072. **Save & reload** replaces the Rust worker and clears its in-memory state. Qwen4 can reuse compatible SSD checkpoints after a reload. Browser history, pending reviews and Pi sessions remain. The HTTP server keeps running. **Unload** frees the GPU until you choose **Load model** or start the server again.

- The log shows the running flags, CPU/GPU expert split, memory estimates and warmup progress. GPU layers default to automatic. The P4000 profile exposes 0–10 manual layers, 1–8 CPU threads and prefill batches up to 8,192 tokens. Batch 0 selects the native default. Expert cache needs eight threads and a batch of at least 192. Skipping warmup can slow the first request.
- **Two-project memory exchange** automatically keeps one additional Qwen4 KV prefix warm when there is enough RAM. The worker can retain the untouched end of a longer conversation in GPU space that would otherwise hold experts. This can slow decode on the shorter project. The default host buffer limit is 1,536 MiB, separate from SSD storage. Set `WARP_Q4_RESIDENT_MIB=0` before launch to disable it, or use `2560` to allow whole 100K contexts when memory permits. For long contexts under memory pressure, automatic placement loads higher input embedding rows on demand. See [exchange results and caveats](warpbench61/EXCHANGE.md).
- **Work project prefetch** starts when you select a saved Pi project or thread while Qwen4 is idle. An existing thread needs one successful reasoning-enabled text reply with this version to learn the association. It also needs a matching, sealed SSD checkpoint of at least 8,192 tokens. A different selection can cancel a pending load. A missing hint leaves ordinary prompt reuse available. Set `WARP_Q4_PREFETCH=0` before starting the server to opt out. This requires Pi resume and a worker reporting `prefetch-v1`. Windows protects the small `pi-hints-v1.dpapi` session index beside `pi-v1.dpapi`. The native KV files are unencrypted. See [prefetch measurements](warpbench61/PREFETCH.md).
- An idle Qwen4 worker gets up to five seconds to save a completed reply on a normal stop or reload. A forced close may require replay from an earlier checkpoint. The SSD cache defaults to 4,096 MiB across up to 12 slots. In **Engine → SSD prefix cache slots**, select a 4–16 GiB cap for the next checkpoint without reloading. Budget about 2.2 GiB per independent 100K project. The UI prevents selecting a cap below current usage. An explicit `WARP_Q4_CACHE_MIB` overrides this control. Under pressure, the worker can discard an older checkpoint to keep more projects available. See [WarpBench61](warpbench61/README.md) for limits and tests.
- Finish active requests before changing the worker. On a failed settings change the controller attempts to reload the previous working configuration. If a saved profile fails at startup, choose **Defaults → Load model**. The last successful reload writes `moe/target/workbench/engine.json`. Defaults, model location and port are local to this installation.
- The web panel controls whichever MoE engine is loaded (`qwen4` via `start-pascal-qwen4-server.bat` / `start-warp61-sunna.bat`, or `cyber-tiel` via `start-pascal-server.bat`). You can still override context at launch, for example from the repo root.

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

**Local data and scope.** The loopback page uses a per-process control token and the configured API key. Choose only trusted folders. Work copies up to 3,000 files or 64 MiB total. The usual file limit is 4 MiB. Some media, databases, fonts, PDFs and model assets can be up to 24 MiB each. Hidden paths, links, common dependency, build and credential paths are skipped. The filter cannot detect every secret. Check [projects.py](projects.py) for the allowlist. A Work session can contain a copy of a local database or other sensitive file. Review file changes before applying them.

Active tasks survive a browser refresh. Stop ends the Pi process, and the model can take a moment to finish its current batch. A server restart marks unfinished tasks interrupted and rescans their drafts. Private copies, Pi history, the latest 50 displayed tasks and rollback files are under `moe/target/workbench/sessions`. Browser controls are saved per session in local storage. A fresh server process requires refreshing any old tabs. Keep the server local and avoid sharing chat or task exports.

**Regression tests.** From `moe`, run `python -B -m unittest discover -p "test_*.py"` (excluding opt-in `test_studio_live.py`) and `node --test test_pi.mjs test_capture.mjs`. With Playwright and Chrome installed, run `python test_ui.py`, `python test_work_stream.py`, `python test_work_refs.py`, `python test_preview.py`, and `python test_work_ui.py` (uses scripted responses and requires no GPU).


### Isolated changes and fresh review

In **Work**, open a trusted, clean Git repository root and choose **Isolate in a new Git worktree** from the session menu. Confirm the new sibling directory. Warp creates a local `warp/review-…` branch at the current commit. Apply targets that checkout. The original checkout keeps its own working files. Untracked changes must be resolved first, and ignored local dependencies may need installing in the new directory. Forgetting the session leaves the branch and worktree in place. Inspect them with `git worktree list`. A worktree separates edits but shares repository metadata and does not sandbox terminal commands.

For an autonomous Goal, set explicit acceptance criteria and enable the fresh read-only review before completion. After the normal verification gates pass, a separate Pi session reads the draft and gives a verdict for every criterion. Missing reads, inconclusive verdicts, changed criteria and failures block approval. Feedback returns to the builder. This uses the same underlying model with a fresh conversation and can take extra prefill time. Apply stays manual. The reviewer cannot run tests, so ask the builder for test evidence.

### Inspecting UI, SVG and 3D work

See [Work preview guide](STUDIO.md) for **Mark up**, **Visual review**, **Design inspector**, **Record a bug**, **Version history**, **Frame lab**, **Run & terminal** and the additional document, data, media, diagram and 3D viewers.

Open **Work → Preview** to inspect the review copy. Use the filename menu to switch between HTML/HTM pages, SVGs, images, Markdown, JSON and CSV/TSV tables. This tab remembers the selected file for each session. The first visit uses the configured web entry when available, then looks for index, popup, nested index and custom HTML pages before other artifacts. The **Files** inspector opens the same canvas.

- Choose **Fit**, **Phone**, **Tablet** or **Desktop**. Rotate switches the viewport dimensions. These are layout sizes, with your browser's existing input devices and user agent.
- Select **Point** and click an element or a spot on an image. Work adds a reference to the prompt, including the viewport and selector when available. Press Escape to cancel. **Ask Pi** adds the current view without picking a spot. Edit the prompt before sending or steering.
- Open the issue count for missing resources, blocked requests and JavaScript errors. **Add to prompt** includes up to five messages as untrusted text. Review them before sending. For visual feedback, open a browser capture and choose **Attach to prompt** while Pi is idle and native vision is enabled. In comparison view this uses the After image.
- **Live** follows Pi's draft writes. Pause it to keep a game or animation running across edits. Opening **Source** also pauses updates. Source edits stay in the canvas. Download them before leaving, or reset and resume live updates.

The static frame resolves local paths, including common root-relative tags, stylesheet URLs, module imports and string fetches. External CDNs remain blocked. Manifest V3 popups can use simulated extension APIs. For projects with a build step, server routes or package imports, choose **Run → Review launch**. Read the command and approve only trusted code. The process uses your OS account and can access files and the network. The managed browser uses a separate Chrome profile limited to the app origin.

Enable dynamic tests in Build. For reproducible views pass the optional browser_check field `query="seed=61&time=4"` separately from the HTML entry path. Ask Pi to use `browser_check` with locally bundled dependencies. Headless WebGL checks use software rendering. A camera helper must exist in the page if the test calls it. For example, a page exposing `window.setView` can request these actions in one check.

```json
[
  {"type":"screenshot","selector":"canvas","label":"front"},
  {"type":"eval","expression":"window.setView('side')"},
  {"type":"wait","ms":250},
  {"type":"screenshot","selector":"canvas","label":"side"}
]
```

Up to four labeled captures and a final full viewport are available. A selector clips to the visible part of an element. The report includes palette, dominant color, luminance span, flat tiles and changed pixels for comparable frames. A blank-looking render or repeated view merits inspection. Similar colors can also be intentional. Use Pillow in the server Python environment for these measurements.

### Local vision on Windows

Enable **Local vision** for a Build or Goal. On this machine Warp starts the CPU-only Qwen3.5-2B observer on demand and stops it after the task or Goal loop. The main model stays on WarpDrive. No model files are downloaded by the server.

| Setting | Default |
| --- | --- |
| `WARP_VISION_DIR` | `F:\AI Models\WarpDrive-Vision\Qwen3.5-2B` containing `Qwen3.5-2B-Q4_K_M.gguf` and `mmproj-F16.gguf` |
| `WARP_VISION_EXE` | `%USERPROFILE%\.lmstudio\llamacpp-runtime\bin-cpu\llama-server.exe` |
| `WARP_VISION_PORT` | 8790 on 127.0.0.1 |
| `WARP_VISION_MODEL` | Unset for managed startup. Set to an already running local OpenAI-compatible vision model ID to manage the service yourself. |

Each check sends up to five distinct JPEG views, 640 pixels on the long edge, to the optional external/sidecar vision endpoint. Images can contain project data. The observer receives numbered screenshots without the builder's captions or the design brief. Pi compares the observations to the goal. Look for contradictory observations and false positives. *(Note: On Qwen4 with `mmproj-F16.gguf`, native multimodal vision runs directly inside `qwen4_vision.py` + `warp-qwen4.exe` with 3D IMRoPE and multimodal SSD prefix caching, so the separate Qwen3.5-2B sidecar is only needed as an optional fallback or on text-only Cyber-Tiel.)*

Use `drag` or `wheel` actions with a selector and pixel offsets `dx`, `dy` for real pointer events. Short eval probes support expressions or statement bodies up to 4096 characters. The tool rejects oversized probes instead of cutting them off. Captures appear in a collapsible scrollable row. Click the last capture for the visual feedback. Open a specific session directly with `http://127.0.0.1:8787/#work/<session-id>`.

Vision-enabled Goals require fresh evidence for the current render files. A goal requesting both desktop and mobile must check both sizes after a render edit. Screenshots are session artifacts outside the draft. The reviewer gets the recorded observations, action outcomes, viewport sizes and change measurements. A browser smoke check alone cannot mark a Goal complete.

A fresh independent review must read a file and return exactly one result per criterion. Only an exact `PASS` counts. A single final JSON object may follow review notes. Rejected criteria reopen with their specific reasons. Malformed verdicts and repeated rejection of the same checks on unchanged files block the loop for inspection. Check the Goal panel for feedback before resuming. A blocked review does not apply the draft.

For cited research, request `research_search` with `source="crossref"` and a DOI or title. Only send public search terms. Check returned metadata and BibTeX against the publication before use.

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

- GET `/health` reports load state, context size, `nativeVision` status, queued request count (`queued`), and recent timing. GET `/v1/models` and `/v1/models/cyber-tiel` (or `/v1/models/qwen4`) expose discovery.
- POST `/v1/chat/completions` supports plain JSON and SSE, `stream_options.include_usage`, text messages, `stop`, `max_tokens` or `max_completion_tokens`, `parallel_tool_calls: false` (enforced via single strict retry or explicit error — never silently dropping calls), function tools, and (on Qwen4 when `mmproj-F16.gguf` is present) OpenAI `image_url` (`data:image/...;base64,...`) multimodal content parts in `user` and `tool` messages. The request body limit is 24 MiB.
- Pass tool definitions and return the assistant message with its tool calls followed by tool results using role `tool` and matching `tool_call_id`. Multi-call batches validate and reorder tool results strictly by `tool_call_id` (rejecting unknown, duplicate, or missing IDs with HTTP 400 while preserving legacy single-call and truncated history boundaries), and canonicalize `tool_calls` prior keys so re-serialized client payloads keep KV prefix reuse. The server converts model XML to structured calls and leaves execution to the client. Validate arguments and permissions before running a tool. Required or named tool choice uses prompting and validation, without constrained decoding.
- Send the full history each turn. A single worker serializes requests with bounded queue admission (`WARP_MAX_QUEUE`, default `6`; optional `WARP_QUEUE_TIMEOUT_S` and `X-Warp-No-Wait: 1` returning HTTP `503` with `Retry-After` without cancelling active turns). Plain `/v1` thinking turns also use bounded `HarnessHistory` and SSD prefix resume when a client omits `reasoning_content` on follow-up turns. The usage field `prompt_tokens_details.cached_tokens` reports reuse.
- Optional `enable_thinking: true` on Chat Completions opens the native thinking section. Read `reasoning_content` separately from `content` in messages or streaming deltas. Preserve it for prefix reuse (or rely on automatic server-side `HarnessHistory` recovery for exact continuations). Set `reasoning_budget` to `"auto"`, `"adaptive"`, or a positive integer up to 131072. Usage includes `completion_tokens_details.reasoning_tokens`, `reasoning_budget` and `reasoning_capped`. Add `warp_progress: true` to streaming chat requests for `delta.warp_progress` prompt counters. POST `/v1/token-count` with chat `messages` and `enable_thinking` counts a chat prompt without advancing model state. You can also include tool definitions. With `continue_final_message: true`, end the message array with a partial assistant answer and disable thinking and tools. The response contains only the new suffix.
- Coding profiles use `/reason/auto/v1`, `/reason/off/v1` or `/reason/384/v1` as their base URL. The server handles reasoning internally for those routes and sends the client the answer and tool calls.
- POST `/v1/responses` implements a stateless text subset for local coding clients. Send full input history including function calls and outputs. It returns text or calls as JSON or streamed events. There is no stored response retrieval, hosted tool execution or `previous_response_id` chaining.
- Greedy decoding only. Sampling options are ignored. No structured JSON mode (`response_format` must be omitted, `null`, or `{"type":"text"}`), embeddings or multiple choices. Input images are supported natively on Qwen4 (`mmproj-F16.gguf` via `qwen4_vision.py` + `warp-qwen4.exe` 3D IMRoPE) across Chat UI (file attach, drag-and-drop, clipboard paste), OpenAI `/v1/chat/completions`, and Work/Goal `browser_check`; Cyber-Tiel remains text-only. Chat rendering supports common inline Markdown, image thumbnails, and fenced code.

### Private WSL2 ↔ Windows Loopback Bridge (Windows 10 / NAT)

On Windows 10 (where WSL2 `networkingMode=mirrored` is unavailable) or any NAT WSL2 setup without `sshd`, run [`wsl_bridge.py`](wsl_bridge.py) inside WSL2 to expose Windows `127.0.0.1:8787` privately on WSL2 `127.0.0.1:8787` over a single persistent multiplexed WSL2-interop stdio pipe — with zero LAN exposure, zero firewall rules, and `Host: 127.0.0.1:8787` preserved natively:

```bash
python3 "/mnt/f/__Projects/_Research/Warp Drive 61/moe/wsl_bridge.py" --check
python3 "/mnt/f/__Projects/_Research/Warp Drive 61/moe/wsl_bridge.py" --port 8787
```

For one-command daily startup from Windows, run `start-pascal-qwen4-hermes.bat` (server + WSL2 bridge) or `start-warp61-sunna.bat` (server + Web Harness browser UI + WSL2 bridge [`start-warp61-bridge.sh`](start-warp61-bridge.sh) + WSL2 Hermes gateway [`start-warp61-gateway.sh`](start-warp61-gateway.sh)).

Run `python -B -m unittest test_chat test_hermes` in `moe` for the message, tool-format, OpenAI HTTP/SSE, and bridge tests. With Playwright for Python and Chrome installed, `python test_ui.py` checks the browser without loading the GPU.
