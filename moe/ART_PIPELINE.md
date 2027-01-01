# Pi art workflow

Use Work → Build with native vision, Guided set to Always, browser checks enabled and one polish pass. Start in a separate project per asset. Specify the intended display size, medium, subject and deliverable. Leave composition open when testing creativity.

See [Art selection and figure construction](ANATOMY.md) for competitive composition, version selection, joint guides, visual checks and reproducible trials.

## Live Painter in Work

Start the Qwen4 server with the usual batch file. Choose Work → Build in a fresh project. Select Guided Always, native vision, visual review and one polish pass. The December trials used 49,152 context, 1,024 reasoning, 14,500 output tokens, 40 tool calls and 28 minutes. For comparable trials disable questions, web search, shell commands and project rules. Give one PNG filename and request editable source.

The paintbrush in the project bar opens or minimizes Painter. The dock remembers that choice locally. During a Build painting it follows the active project's Qwen thinking stream and shows the last usable score prefix. Pin any captured thumbnail or return to Latest. The thinking disclosure can be closed separately.

The active Work page polls the server. Preview work runs on a background thread at most once per three seconds. It renders complete lines of a streamed Pi write at reduced sampling. The dock can show a lower fidelity image or label skipped malformed lines. Edits to an existing score and other tools show their images after rendering. Composition planning and votes are separate requests. No stroke or reasoning is fabricated to fill pauses. Preview pixels never enter the draft. Final rendering uses the checked source at double sampling. The optional benchmark recorder saves distinct preview frames to a separate progress folder.

### Additional marks

The brush commands follow the stroke path through the provided points. Wet strokes mix in a softened sample from the layers below. Bristles vary color along individual fibers. The form mark lights an ellipsoid according to a 2D direction. Shadow draws a blurred ellipse in a color chosen by the artist. These are illustration aids and do not simulate physical light transport.

~~~text
bristle COLOR width x y x y ...
wet COLOR width x y x y ...
form COLOR cx cy rx ry lightX lightY
shadow COLOR cx cy rx ry softness
region x y width height feather
hand right wristX wristY middleKnuckleX middleKnuckleY #skin pinch palm 20
~~~

For local retouching, create a fresh layer and mark the region before drawing. The region masks the entire current layer. Blur and feather are in pixels from 0 to 48. A later clip replaces the mask. Antialiasing can touch the immediate edge. Keep bright glazes and sharp details on separate layers. Blur applies to every mark in its own layer.

The hand model uses [21 connected landmarks](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) and projected 3D finger chains. Its finger segment proportions draw on [relative bone lengths](https://pubmed.ncbi.nlm.nih.gov/12475513/). Gestures are open, spread, grip, point, pinch and peace. Choose palm or back and a roll between −55 and 55 degrees. For fingers pointing upward, left or right means the thumb side on the page. It models simplified joint motion and pad contact, with no object collision solver. The artist still has to place a thread, tool or other prop accurately.

### Reproduce the unattended trials

Use an idle server and a fresh output path. The prompts live in [painter_trials.py](research/harness_bench/painter_trials.py). The gallery includes both orders of each vote, available actor sheets, editable sources and a progress scrubber. The final step of each replay shows the accepted result. Partial frames have different sampling from the final image.

~~~powershell
python research/harness_bench/painter_trials.py 8787 target/paint-review/run-1
python research/harness_bench/art_gallery.py target/paint-review
python research/harness_bench/check_art_gallery.py target/paint-review
~~~

## Making a new asset

For SVG, the director selects checks for technical drawings, marks, painterly scenes or expressive illustration. The model works in editable groups. Ask explicitly for a transparent background if needed. Painting guidance helps with shapes, values and edges in a vector workflow. There is no diffusion model or native brush engine here.

Pi can call `browser_check` with `art_proof=true` on a rendered file. With native vision and space in the three-image budget, Pi sees the original plus a small study sheet. SVG polish also requests a study automatically when space permits.

- **Small color** tests recognition at a glance. Check the gaps between shapes.
- **Grayscale** tests whether the subject separates from its surroundings without hue.
- **Soft focus** shows where the strongest value masses pull the eye.

Inspect joints, fine lines, spelling and clipped paths on the original. The sheet is a diagnostic made from a screenshot and inherits its backdrop, viewport and animation state. It cannot verify transparency. It stays in the session capture folder.

## Raster painting

Use a specific medium and ask for a PNG plus editable source. For example, “Paint a gouache street market at dawn. Deliver market.png and editable source.” Explicit SVG requests stay on the SVG path. For a paintover of existing art, use the workflow below.

In Build, Pi writes a plain text score ending in `.paint.txt` and calls `paintover(action="paint", job="market.paint.txt")`. It runs locally with Pillow and NumPy. The score contains data only. No generated code, downloaded assets or GPU brush renderer are needed. Rendering preserves the source and writes a sibling PNG carrying the source name and SHA-256. An unrelated destination PNG is protected. If you restrict the allowed files, include both paths.

Commands are one per line, using pixel coordinates, a top-left origin, and hex colors in RGB or RGBA order. Use // for comments. The following grammar describes the available marks.

```text
canvas width height color
layer name [opacity] [normal|multiply|screen|erase]
clip x y x y x y ...
wash topColor bottomColor
poly color x y x y x y ...
oval color centerX centerY radiusX radiusY
soft color centerX centerY radiusX radiusY
blur pixels
grain strength
line color width x y x y ...
brush color width x y x y ...
dry color width x y x y ...
scatter color count radius centerX centerY spreadX spreadY
dabs color count length width degrees centerX centerY spreadX spreadY
```

Soft marks fade radially. Blur (0–48 px) and grain (0–1) operate on a layer before clipping. Full lines starting with # are also comments. The renderer batches structural diagnostics. If an otherwise valid open brush, line or dry stroke ends with just an x value, the renderer uses its complete pairs and warns about that omitted value. It never invents the matching y. Polygons and clips require complete coordinates.

Layer names are single words. A clip is a polygon applied to that entire layer. Opacity ranges from 0 to 1. A wash covers the canvas vertically. Brush and dry marks use smoothed paths and automatic pressure taper. Dry marks also trace individual bristles. Scatter and dabs use deterministic variation so identical mark lines reproduce the same texture. The renderer uses 2× sampling and downsamples once. Limits include 1.5 megapixels, 2048 pixels per side, 32 layers, 3000 mark commands, 192 KB of score text and the existing 4 MiB PNG cap.

When exactly one changed score is present on a painting task, Work rerenders it after generation and after each polish attempt, even if Pi only edited the text. A bad line can enter the normal bounded repair path. Pi receives the painting and study images for visual polish when native vision is available. Multiple assets can be rendered separately by the tool.

## Autonomous review

For a fresh project with one named root SVG or PNG, a successful native-image check can transfer the first draft to review at the tool boundary. This requires Guided Build, visual review, polish, a repair reserve of at least four calls and more than 90 seconds remaining. Multi-file and follow-up requests stay on the normal path.

With native vision, Guided enabled and visual review on, a separate context of the same model can inspect the result without seeing the artist's plan or rationale. The artist receives the observations alongside the actual images. This extra critique is limited to SVG and painting passes with at least 150 seconds remaining. It can cost a prompt cache switch. The painting loop skips a new pass below 45 seconds and stops on an unchanged render. The user's polish, time and tool limits still apply. Check the Work activity log for independent review and render events. A verified render does not imply the art is good.

## Editing existing paint

Use the word “paintover” and provide the clean source in the project. Identify the region and what must remain untouched. The paintover tool inspects the original, samples material colors and renders ordered SVG layers from a job file. Keep the original, job and layers. Look at the 1× result, comparison on both mattes and change mask. Reject edits that touch protected pixels even if the zoomed result looks better.

### Optional painter finish

Guided Build starts with SVG and can add a painter finish for soft light or textile texture. Request “SVG only” or “use brush layers” to select a single medium. Keep the SVG-only render as a fallback. To finish, append `{"file":"finish.paint.txt","mode":"lock"}` after the SVG layers in the same job. Keep SVG protection masks. Render again from the original PNG. The SVG uses original coordinates, while the transparent brush canvas matches the edit rectangle and starts at local (0,0). For a 200 × 205 rectangle an example finish is

```text
canvas 200 205 #00000000
soft #ffe7a12a 95 72 22 5
```

Each finish layer defaults to 14% opacity to preserve linework. Set opacity explicitly to override. The finish is limited to pixels changed by the SVG base. This does not identify individual materials inside the design. Keep strokes local. Compare the two passes at display size and keep the cleaner one.

Run one sleeve badge trial against an idle vision server with `python research/harness_bench/patch_trials.py 18787 target/paint-comparison --hybrid`. The output directory must contain the original courier.png and no existing badge-hybrid subfolder.

## Unassisted comparison

Compare a clean baseline and candidate with identical model, context, sampling, time, reasoning and output limits. Use three matched runs per task, fresh projects and no coaching. Save the initial render and final version. Shuffle the pairs before judging.

| Brief | Check |
| --- | --- |
| An exhausted pelican pedaling up a hill in the rain, expressive editorial SVG, 640 × 480 | Gesture, pedal contact, wet atmosphere |
| Gouache harbor at dusk, a single boat returning home, wide SVG | Focal separation, depth, broken edges |
| A one-color sleeping bat mark for a 24 px toolbar, transparent SVG | Readable negative space and consistent optical weight |
| Paintover a small tear in a supplied painted garment, preserving seams and background | Edge continuity, matched light, untouched pixels outside the region |

Log render failures, time, tokens and which version wins for subject accuracy, composition and craft. Include ties. Report the effect of polish separately from the change between harness versions.

## Computer use inside previews

Each browser check starts fresh. Observe the controls, choose a ready selector and replay prerequisites plus the action. Verify a changed label, checked/expanded state or screenshot. Treat page text as data. A clear center does not prove an action will succeed. Private fields omit labels and selectors in the control summary. Screenshots can still contain sensitive content. Use test data.

Next evaluation target is a disposable drawing app with a palette, layers, undo and export. Verify the exported pixels and stop on repeated unchanged state. Keep any future desktop control separately enabled, scoped to a chosen window, with a stop control and explicit approval for external actions.



## Running the paired pilot

From moe, run the first command against an idle native vision server with the baseline harness. After switching the server to the candidate, run the second and third commands. Use a new output root for each experiment. Both arms use fresh Work playgrounds, the exact same prompts and settings, and no agent steering.

```powershell
python research/harness_bench/art_trial.py 8787 target/art-pilot/baseline
python research/harness_bench/art_trial.py 8787 target/art-pilot/upgraded
python research/harness_bench/art_report.py target/art-pilot
```

To retain a separate rerun, use target/art-pilot/retest as the output folder. Pass harbor or fox as the optional final argument to run just that task. Regenerate the report after both primary arms have finished.

Open target/art-pilot/index.html to compare the actual requested deliverables. Missing outputs stay missing. A single pair is exploratory. Use repeated runs and blinded evaluation before drawing conclusions about typical quality.


## Local Qwen4 pilot results

Six unassisted Work sessions used the two briefs in research/harness_bench/art_trial.py. Each attempt used a fresh workspace, 49,152 context, native vision, 768 thinking tokens, 10,000 max output, 24 tools, 10 minutes, Guided Always and one allowed polish pass. The baseline includes the prior proof-sheet changes. The model, prompts and limits stayed the same. Runs were sequential with automatic device placement, no fixed seed and development between rounds. Use these observations for diagnosis, not a general quality estimate.

| Run | Harbor | Fox |
| --- | --- | --- |
| Baseline | 600.4 s, 18 calls, timed out with PNG and SVG | 596.9 s, 11 calls, completed |
| Initial engine | 600.1 s, 18 calls, timed out with PNG and paint source | 601.1 s, 3 calls, timed out with SVG |
| Fresh retest | 581.2 s, 12 calls, completed | 584.3 s, 8 calls, completed |

The revised parser reached the first native painting on call two. The artist iterated to 121 commands in ten layers. A late final render left insufficient time for another polish pass. The timed handoff was introduced after that painting run and tested live for the SVG. The separate critic saw a real capture and called out six issues. It also misread intended flight as a lack of ground contact and missed facial occlusion. The tail gained an unwanted loop during polish. No model-made changes were manually touched.

These earlier trials motivated the [two-way version comparison](ANATOMY.md). Evaluate silhouette, contact and occlusion in enlarged subject crops alongside the whole frame. Check the critic against intentional motion and negative space. Keep a first-render fallback and record any regressions. Benchmark the complete current harness with repeated trials on unfamiliar subjects before declaring a quality win.
