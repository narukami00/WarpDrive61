# Local chat and coding

Build the current Rust executable with `.\moe\build.bat` after updating the checkout. Python 3.10+ runs the web and API layer using its standard library. All inference runs in the Rust/CUDA worker. No inference service account is needed.

## Chat

Double-click `start-pascal-server.bat` at the repository root. It opens [the local chat](http://127.0.0.1:8787/) and keeps the model resident. Wait for the ready indicator. A cold load took roughly 65 seconds here. Reopening the launcher connects to the existing server. Closing the browser leaves it running. Use **Settings → Stop server** or Ctrl+C in its console to unload.

- Enter sends, Shift+Enter inserts a line, Escape stops generation and Ctrl+U starts a conversation. Stopping during prefill can take until the current batch finishes.
- Attach or drop UTF-8 text or code. File contents go into the prompt. The browser has no autonomous access to the filesystem or terminal.
- Set a per-chat system prompt and reply budget in Settings. The default maximum is 4,096 new tokens. Pause briefly while typing to see the token count including attachments and how many reply tokens fit. When an answer stops at the limit, select **Continue** to append from the last character without starting another reasoning pass. It needs free context space.
- Search by title, double-click a title to rename, edit the last question in a new branch, regenerate, copy code or export Markdown. Chat history including attachments lives in browser local storage. Avoid secrets. A different browser or port has its own history.

### Reasoning and canvas

- Select **Reason** before sending. Direct answers remain the default. The live panel opens as Cyber-Tiel emits reasoning and folds at the start of its answer. Click the heading to reopen it. Reasoning stays in browser history, counts toward context and is omitted from Markdown exports. The model line shows prompt processing, reasoning and writing progress. While another client uses the worker, chat shows its progress without displaying the client's text.
- Click the budget next to **Reason** or open Settings. Auto uses 1/32 of the context window, bounded to 64–2,048 tokens. The engine further limits any setting to one third of the available reply space, rounded down after reserving one token. The budget includes the closing token. For a fresh 32,768-token window this gives 158 thinking tokens for a 476-token reply or 1,024 for a 15,000-token reply. At the cap the engine inserts the closing token and continues decoding. Output can still reach the total reply limit.
- Click the context counter or **Compact context** after two exchanges. Review and edit the local summary or **Restore full history**. Recent messages stay verbatim and the original transcript remains visible. Automatic compaction checks actual token counts before sending from turn three, near 80% usage or sooner for large reply reservations. Toggle it per chat in Settings. Summaries can lose details and break prefix reuse. A single oversized attachment or very long recent exchange can still exceed the window.
- Fenced code blocks have **Copy**, **Save** and **Preview** or **Open**. The language tag determines the filename and view. Standalone SVG and HTML documents are also detected. Use the book icon under an answer to render the whole response as Markdown.
- Canvas opens beside chat on wide screens. Switch between Preview and Source, edit text, reset, rename downloads or expand the panel. Download edits before closing or opening another block. Changes stay in the canvas and do not alter the chat.
- SVG has checkerboard and dark backgrounds plus PNG export. Markdown handles headings, lists, tables, quotes, emphasis and fenced code. JSON gets formatted. CSV and TSV display as tables.
- HTML opens with scripts disabled. **Run scripts** starts an isolated frame after confirmation. Only run code you trust. External assets, forms and access to the parent page are restricted. Self-contained HTML works best.

The server defaults to 32,768 positions. For larger projects stop the old instance and run the following from the repo root.

```powershell
.\start-pascal-server.bat --ctx 102400
```

Also accepts `--model PATH` for the supported GGUF, `--no-browser`, `--expert-cache` and `--port N`. The coding launcher expects port 8787. Higher context limits leave less VRAM for resident experts.

## Work on a project

Double-click `start-pascal-code.bat` and select a trusted folder, or pass a folder from PowerShell. The launcher starts the server if needed and waits for readiness. It targets the Windows npm installations of Pi (@earendil-works/pi-coding-agent) and OpenCode (@opencode/cli). Both need Node and their corresponding command shims on PATH. Oh My Pi and Codex use omp.exe and codex.exe on PATH.

```powershell
.\start-pascal-code.bat "D:\projects\demo"
.\start-pascal-code.bat "D:\projects\demo" --opencode
.\start-pascal-code.bat "D:\projects\demo" --omp
.\start-pascal-code.bat "D:\projects\demo" --codex
.\start-pascal-code.bat "D:\projects\demo" --prompt "Read ranges.py and fix merging of adjacent ranges."
```

**The harness can directly change files.** Use a trusted project with a recoverable working tree and inspect the diff. The profiles are conveniences, not sandboxes. **Codex can run shell commands** under its workspace-write sandbox. The other compact profiles request file tools. Review the permissions in your client. Project configurations may still affect harness behavior.

Pi is the default. Its profile enables read, edit and write and skips extension, skill, MCP, template and context-file discovery. Add `--project-context` for Pi to load project instructions such as AGENTS.md. OpenCode runs standalone with a local provider and a restrictive permission list. Oh My Pi uses a short system prompt, read and write, with a five-minute cap on one-shot tasks. Codex uses the local Responses endpoint and an isolated CODEX_HOME. The CLI may warn about fallback model metadata. Runtime profiles use `moe/target` and process environment overrides. The launcher leaves existing global configuration files alone.

All four launcher profiles use automatic reasoning by default. Set `--reasoning-budget 384` to reduce time spent thinking on each request, or `--reasoning-budget off` for direct responses. These limits apply per generation. A multi-step agent can still fill its history, so use the harness's own session compaction when needed.

For a new single-page prototype, try Pi or OMP with `--html` in an existing project folder. This disables tools, checks for a complete HTML document and writes a new `index.html` without overwriting an existing file. If the document cuts off, the launcher requests one direct continuation of up to 2,048 tokens from the local server. Inspect generated code before running it. The check cannot verify behavior or safety.

```powershell
.\start-pascal-code.bat "D:\projects\demo" --omp --html --reasoning-budget 384 --prompt "Make an interactive piano with eight keys"
```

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
