# Browser inspection for Pi Work

Pass mode to browser_check. The existing Work permissions, temporary Chrome profile, draft-only routing and screenshot storage still apply.

| Mode | What runs |
|---|---|
| quick | One final PNG and layout/runtime checks. Explicit interactions still run. No automatic start, camera sweep, native image attachment or sidecar. Up to 55 seconds. |
| standard | Desktop and mobile in separate contexts unless viewport is specified. The same scripted actions run on each. Up to 75 seconds per viewport, 105 with screenshot actions. Native images when enabled. |
| deep | One viewport with up to three declared camera views, or up to four explicit screenshot actions with optional selector crops. Up to 120 seconds for Chrome. Includes configured visual review. |

Use quick during editing, then standard for responsive layout and deep for detailed review. With no mode specified, guided views, actions or enabled vision select deep. Otherwise the tool selects quick.

    {"entry":"index.html","mode":"quick"}
    {"entry":"index.html","mode":"standard","actions":[{"type":"click","selector":"#start"}]}
    {"entry":"index.html","mode":"deep","freeze":true,"auto_views":true}
    {"entry":"index.html","mode":"deep","actions":[{"type":"screenshot","selector":"canvas","label":"detail"}]}

Deep discovers window.__inspect.views() and setView(name). Set auto_views to false for a single angle. Repeated camera names and byte-identical automatic frames in one run are suppressed. Distinct poses can be visually identical, so check warnings before accepting coverage. Explicit screenshot requests are retained.

freeze holds requestAnimationFrame callbacks during capture and uses Playwright's disabled CSS animation mode. CSS transitions may fast-forward. Timers, physics workers, videos and randomness remain under app control. Use deterministic seed and time parameters where available.

SwiftShader stays the default for WebGL. To let Chrome choose hardware acceleration set WARP_CAPTURE_RENDERER=gpu in the launch environment before starting Work. Chrome may still choose software. Avoid this setting on a busy inference GPU.

The extension publishes saved frames as soon as they are available. The Python watchdog and optional critic have separate budgets. A failed or interrupted sweep can return an initial frame and partial captures, with a failed result. No automatic replay of arbitrary scripted actions. Inspect errors before retrying. Quick alone is insufficient for native visual approval.

Run python -B -m unittest test_capture test_visual_review test_workbench and node --test test_capture.mjs test_pi.mjs from moe. Tests use isolated fixtures. A hung camera is intentional.
