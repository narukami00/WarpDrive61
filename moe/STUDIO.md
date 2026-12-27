# Work preview guide

Open **Work → Preview** on a project. Choose the file at the top. Use **Point** for a quick reference, **Mark up** for pictures or **Tools** for the inspector, recorder, history, Frame lab, review and server controls. On narrow screens the crosshair opens Mark up and the sliders open Tools. Press Esc to close a tool.

Start the local Qwen server with [start-pascal-qwen4-server.bat](../start-pascal-qwen4-server.bat). After a server upgrade, let active work finish before restarting, then refresh the page. A restart drops the in-memory inference cache. The browser uses the current process's control token. See [SERVER.md](SERVER.md) for setup and Work session management.

## Ask for a precise edit

1. Open the page, image or supported visual artifact. For a responsive site choose **Phone**, **Tablet** or **Desktop** first. Width and height change independently of the browser's user agent or touch hardware.
2. Select **Mark up**. The view freezes so a moving subject stays in place. Draw a rectangle or lasso, highlight with the brush, draw an arrow, or click to pin a detail. Choose a color and type a note for each region. The note menu switches between up to 12 numbered marks.
3. Use the move tool to drag a mark or resize a box at its corners. Zoom up to 400% and drag with the hand tool or middle mouse button to pan. With the canvas focused, arrow keys nudge the selected mark one image pixel, Shift nudges ten, Enter focuses its note and Delete removes it. Use Ctrl+Z and Ctrl+Shift+Z for undo and redo.
4. **Add to prompt** appends the filename, dimensions, scroll position when available, pixel coordinates, notes and relevant selectors. It uses two image slots for the marked overview and a clean close-up or numbered contact sheet. Read the prompt, add instructions and send when ready. **Text only** works without vision or spare image slots. Work supports up to four image references. While Pi is busy use text steering or wait to attach images.
5. Inspect the changes in the review copy. **Apply** is a separate action. Opening a tool, drawing or adding evidence never submits a Build.

**Keyboard controls.** Focus Tools and press the up or down arrow to move through the list. Enter opens a tool and Esc returns. Open Mark up with the keyboard and press Space on the frozen image to create a box. Use plus or minus to resize it, arrows to move it and Enter to type the note. Esc inside the managed app returns focus to the route field.

The default static capture copies the visible document, canvas and local image data. Complex effects, custom fonts, embedded frames and one-off GPU draws can differ. In supported desktop Chromium browsers **Capture tab** asks permission to share this Work tab once. The browser must crop to the preview element before any pixels are read. The stream stops after capture or failure. Exact tab pixels include whatever private details are visible. Always inspect screenshots before sharing.

## Pick the right runtime

| Project | How to preview |
| --- | --- |
| Standalone HTML, SVG, CSS and local scripts | Select the entry file. The static frame supports local modules, common root-relative paths, local fetches and images. Check the issue count for missing resources, runtime errors and blocked requests. |
| Manifest V3 popup or options page | Open the declared HTML page with its manifest in the draft. Selected Chrome APIs are simulated in memory. Test real permissions, background workers and browser integration in a dedicated extension environment. |
| Vite, React, Vue, Svelte, Next.js | Open a project file and choose **Run**, or **Tools → Run & terminal**. Review the detected profile. Install dependencies in the run copy if needed. Use **View app** when ready. |
| Node HTTP, npm dev/start | Choose a detected entry or package script. Custom servers must respect the supplied HOST and PORT and bind to the loopback address. |
| Python | Available profiles include Flask, ASGI/FastAPI, Streamlit, Gradio and Python notebooks. Use a compatible Python environment or the requirements setup profile. |
| API service | Use **API** to send a request to a local route. Check the method and JSON before confirming mutations. Responses are bounded. |
| Other trusted tools | Review the **Terminal** profile. The terminal starts in a run copy and accepts keyboard input. Stop it from Run & terminal. |

A page that expects JSX compilation, bare package imports, a backend or framework routing can be blank in a static frame. Start its framework profile instead. The managed viewer is an interactive stream of screenshots from a dedicated, credential-free Chrome profile. It limits requests and web sockets to the app origin. Keep dependencies local. Some external services, third-party sign-ins, popups, service workers, multiple backends and high-frame-rate interactions need separate testing. Use the static viewer for lower-latency canvas work.

**Trust boundary.** Review the actual command, working directory and project before approving. The server checks the reviewed file digest and requires a new approval if the draft changes. The process runs with your OS permissions. It can read files, make network requests, run package scripts and modify data outside its working directory. The disposable copy isolates normal edits only. A terminal or installation is never started merely by opening a preview.

- The run copy starts from the saved review tree. Unsaved Source edits and CSS experiments stay in the browser. Keep source changes you want by having Pi implement them or saving a download.
- Use **Sync latest idle draft** to refresh a running app. Automatic syncing of future edits requires opting in at launch. Keep it off for code you want to review first. A dependency change can require setup and a new launch. Node setup uses npm ci with a lock file or npm install otherwise and disables install scripts. Some packages need a trusted manual build. Python setup creates a virtual environment for the run copy.
- **Back to file** closes the viewer. The server can keep running. Use **Stop server** or **Stop** in the Run panel to end the process. Limits are one active process per project, three active projects and 30 minutes without contact. Setup and notebook jobs are capped at ten minutes. Removing the Work session removes its private copies.
- Project snapshots prioritize source files. Check the omitted-file count when assets are missing. See [file types and limits](projects.py). Existing projects may need a refresh to pick up newly supported files. A project that includes sensitive databases or credentials should be reduced to a safe demo first.

## Inspect, record and verify

**Design inspector** lets you pick an element, move it, sample the page palette and try typography, spacing, color, opacity and radius changes. Hover to see the selector and size. Undo or reset a trial, or send the CSS changes to your prompt. These are temporary page overrides. Reload restores the underlying document.

**Record a bug** captures up to 20 interactions or 120 seconds within one document. Record a short sequence, finish, inspect the steps, remove distractions and replay. Click, drag, wheel, key presses and optional form changes use selectors, target-relative positions, timing and viewport size. Static replay runs in fresh Chrome. Managed replay reloads the recorded route on the running app after confirmation and can change app data. **Save steps** exports JSON. **Load steps** expects the same entry and runtime. Start a fresh recording after a full navigation. Server state, random seeds, overlapping inputs and timing can affect reproduction.

Form values are excluded from actions by default. Use **Include text fields** for test values only. The recorder masks text fields in start, observed and replay captures. Error messages, page content and selectors can still include private data. Review the images and steps before using **Add bug report**. Only the three most recent recordings are held in page memory. Save steps separately to keep them across reloads.

**Version history** collects changed Build drafts and named checkpoints. Save a version while idle, pick Before and After, drag the split handle or inspect highlighted pixel changes. The percentage compares fitted frames and can reflect font, timing or viewport differences. HTML and SVG can be rendered again with Chrome from a static snapshot. Historical app servers are never started. The restore list compares Before to the current review draft. Choose files carefully. Restoring a file absent in Before removes it from the draft. The current state is checked before writing and the normal review and Apply process still applies. History is per session and independent of inference caches. Retention is capped at 18 versions and 160 MiB of deduplicated content.

**Visual review** runs local layout checks for visible text contrast, apparent clipping, small or overlapping controls, offscreen controls and missing accessible names. Some images also receive blank-frame checks. **Ask Qwen** requests a separate, bounded native-vision review of the frozen image. It requires an idle native-vision worker and can change the warm inference prefix. Only selected findings and their marked image go into the editable prompt. Boxes are estimates, especially on pictures and canvas scenes. Verify suggested fixes and repeat at the intended screen sizes. An empty scan does not prove usability or accessibility.

## Games and other artifacts

**Frame lab** offers pause, one-frame stepping at 60 Hz, playback speed, frame timing, draw counts, fullscreen and four-frame captures. Use **Camera tour** for a sequence of named views. The controls cover animation-frame callbacks, CSS animations and media. Timers, workers, physics clocks and the server can continue. Measurements reflect the preview runtime. Camera or debug controls appear only when supported. An optional project hook can expose them.

```js
window.__inspect = {
  views: () => ["Front", "Side"],
  setView: name => cameraRig.moveTo(name),
  setDebug: enabled => scene.showWireframe(enabled),
  setCollisions: enabled => physics.showShapes(enabled)
}
```

| File | Preview behavior |
| --- | --- |
| Images, SVG, Markdown, source | Inspect source, save files and mark rendered visual content. |
| JSON arrays, CSV and TSV | Sort, filter and plot data. Large tables are sampled or paginated. |
| SQLite, SQLite3, DB | Browse supported tables and pages from a read-only snapshot. There is no free-form SQL execution. A live database can have uncheckpointed WAL data outside the selected file. |
| PDF | Render one unencrypted page at a time with PyMuPDF. Mark a region with its page number. |
| IPYNB | Read Markdown, code and saved plain-text or PNG output. Rich HTML and scripts are omitted. Running a trusted notebook separately needs approval, a Python kernel and at most 100 cells. |
| Mermaid and Graphviz DOT | Render local diagram source with bundled viewers. |
| OBJ, STL, GLB and glTF | Orbit and zoom, pick camera presets, inspect wireframe and capture a tour. Include referenced buffers and textures. Complex external resources, compressed meshes and material features may need a dedicated viewer. |
| FRAG, FS and GLSL | Preview compatible WebGL 2 fragment shaders with common time, resolution and pointer uniforms. Multi-pass shaders and external channels need a host application. |
| Audio and video | Seek, slow playback, mark a time interval and ask about it. Select Mark up to capture a video frame. Waveform availability depends on browser decoding and clip length. |
| WOFF, WOFF2, TTF and OTF | Inspect local type specimens. |

## Local verification

Use Chrome, Node/npm and the server's Python environment. The optional tools use Playwright, Pillow, psutil, pywin32 and pywinpty on Windows, PyMuPDF for PDF, nbformat, nbclient and ipykernel for notebook execution, and the relevant framework dependencies. The test fixtures use FastAPI, uvicorn and FFmpeg for media generation. Run these commands from `moe`.

```powershell
python -B -X utf8 -m unittest discover -p "test_studio*.py"
python -B -X utf8 test_preview.py
python -B -X utf8 test_work_ui.py
node --test test_pi.mjs test_capture.mjs
```

- The ordinary Studio tests create temporary projects, spawn test processes and use isolated headless Chrome. They do not submit inference to a running model.
- `WARP_STUDIO_TAB_TEST=1` enables a synthetic self-tab capture test in a fresh headless Chrome process.
- `WARP_FRAMEWORK_TESTS=1` and `WARP_NODE_FIXTURES` enable [framework tests](test_studio_frameworks.py). Set the latter to a fixture folder containing installed Node dependencies. Use a Python environment with the matching demo packages.
- `WARP_STUDIO_LIVE=1` opts into [native Qwen plus Pi tests](test_studio_live.py). Use only with an idle Qwen server on 127.0.0.1 port 8787. This uses real inference and can evict the current warm prefix. Work sessions and review files for these tests live in disposable directories.

To reproduce the optional framework matrix, use a disposable fixture directory outside any selected project. The tested Python environment included Flask 3.1.3, Streamlit 1.69.0 and Gradio 6.34.0 alongside Playwright and psutil. These npm versions describe the test fixtures only. Your project uses its own dependencies.

```powershell
$env:WARP_NODE_FIXTURES = Join-Path (Get-Location) 'target\framework-deps'
New-Item -ItemType Directory -Force -Path $env:WARP_NODE_FIXTURES | Out-Null
Push-Location $env:WARP_NODE_FIXTURES
try {
    npm install --prefix $env:WARP_NODE_FIXTURES --ignore-scripts --no-audit --no-fund --save-exact vite@6.4.1 next@15.5.12 react@19.2.4 react-dom@19.2.4 vue@3.5.24 svelte@5.43.5 '@sveltejs/vite-plugin-svelte@5.1.1'
} finally {
    Pop-Location
}
$env:WARP_FRAMEWORK_TESTS = '1'
python -B -X utf8 -m unittest -v test_studio_frameworks
```

The optional browser libraries in [ui/assets](ui/assets) are already bundled and loaded on demand. To rebuild them from the lockfile, run `npm ci --ignore-scripts` and `node build.mjs` in [ui/studio-vendor](ui/studio-vendor). See [third-party notices](ui/assets/NOTICES.txt).

