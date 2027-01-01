"""Work-mode Director: task classification, Architect Blueprint, and visual/craft Polish synthesis."""

import base64
import http.client
import json
import os
import re
import time

import art_study
from pathlib import Path

VENDOR_IGNORE = re.compile(
    r"(?:^|/)(?:readme(?:\.\w+)?|agents\.md|warp\.md|claude\.md|license(?:\.\w+)?|.*\.min\.js)$",
    re.IGNORECASE,
)

CREATE_INTENT = re.compile(
    r"\b(?:create|build|design|generate|make|implement|overhaul|redesign|draw|paint|render|craft|compose|visualize|from scratch)\b",
    re.IGNORECASE,
)

DOMAIN_PATTERNS = [
    (
        "paintover",
        re.compile(
            r"\b(?:paintover|paint\s*over|rra-paintover|repaint|redraw\s+(?:local|part|the|this)|sprite\s+(?:cuff|sleeve|bracer|seam|anatomy|outfit|clothing)|match\s+shading\s+and\s+ink)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "3d",
        re.compile(
            r"\b(?:three\.?js|webgl|3d|orbitcontrols|mesh|instancedmesh|bonsai|sculpt|blender|gltf|babylon|shader|pbr|voxel|isometric 3d)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "svg",
        re.compile(
            r"\b(?:svg|vector|astrolabe|compass|emblem|crest|logo|diagram|illustration|infographic|icon set|schematic|blueprint drawing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "extension",
        re.compile(
            r"\b(?:chrome extension|manifest v3|mv3|browser extension|popup\.html|service worker extension)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "game",
        re.compile(
            r"\b(?:game|arcade|flappy|platformer|tetris|snake|pong|shooter|racing|car game|physics sim|sprite|level|gameplay)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "slides",
        re.compile(
            r"\b(?:pptx|powerpoint|slide deck|presentation deck|thesis defense|pitch deck|slides? with animations?|beamer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "latex",
        re.compile(
            r"\b(?:latex|\.tex\b|pdflatex|xelatex|bibtex|ieee paper|acm paper|tikz|pgfplots|overleaf)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "docx",
        re.compile(
            r"\b(?:docx|word doc(?:ument)?|lab report|tracked changes|margin comments?|thesis chapter|academic report)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "web_ui",
        re.compile(
            r"\b(?:dashboard|visualizer|landing page|website|web app|interactive page|html|css|ui|animation|portfolio|calculator|calendar|chart)\b",
            re.IGNORECASE,
        ),
    ),
]


def classify_prompt(prompt):
    """Classify craft domain purely from prompt text (None if generic/unspecified)."""
    text = str(prompt or "")
    # A requested output format outranks ambiguous words like "illustration".
    if (re.search(r"\b(?:png|gouache|watercolou?r|oil painting|raster painting|digital painting)\b", text, re.I)
            and re.search(r"\b(?:paint|painting|gouache|watercolou?r|illustration|painterly|sketch|draw)\b", text, re.I)
            and not re.search(r"\b(?:svg|vector|paintover|paint over|repaint|game|webgl|html|python|canvas app|website|3d)\b", text, re.I)):
        return "painting"
    for domain, pat in DOMAIN_PATTERNS:
        if pat.search(text):
            return domain
    if re.search(r"\b(?:painting|painterly|gouache|watercolou?r|ink wash|line art|paint (?:an?|the)|draw (?:an?|the))\b", text, re.I):
        return "svg"
    return None


def classify_task(prompt, files=None):
    """Classify the primary craft domain from user prompt and workspace files."""
    by_prompt = classify_prompt(prompt)
    if by_prompt:
        return by_prompt
    names = [str(f).replace("\\", "/") for f in (files or [])]
    lower_names = [n.lower() for n in names]
    if any(
        any(tok in n for tok in ("three", "scenesetup", "postprocessing", "orbitcontrols", "webgl", "shader"))
        and n.endswith((".js", ".mjs", ".ts"))
        for n in lower_names
    ):
        return "3d"
    if "manifest.json" in lower_names:
        return "extension"
    if lower_names and any(n.endswith(".paint.txt") for n in lower_names) and all(n.endswith((".paint.txt", ".png")) for n in lower_names):
        return "painting"
    if lower_names and all(n.endswith(".svg") for n in lower_names):
        return "svg"
    if any(n.endswith(".pptx") for n in lower_names):
        return "slides"
    if any(n.endswith(".tex") for n in lower_names):
        return "latex"
    if any(n.endswith(".docx") for n in lower_names):
        return "docx"
    if any(n.endswith((".html", ".htm", ".css")) for n in lower_names):
        return "web_ui"
    return "code"


def is_greenfield(files):
    """True when the workspace has no non-vendor source files yet."""
    meaningful = [
        f for f in (files or []) if not VENDOR_IGNORE.search(str(f).replace("\\", "/"))
    ]
    return len(meaningful) == 0


def single_art_target(prompt, domain, files=()):
    """Only hand off an unambiguous new, named deliverable to the polish stage."""
    if domain not in ("svg", "painting") or not is_greenfield(files):
        return ""
    names = set(re.findall(r"(?<![\w./\\-])([\w-]+\.(?:svg|png|html|jpg|jpeg|webp|gif|pdf|js|py|zip))\b",
                           prompt, re.I))
    if len(names) != 1:
        return ""
    target = names.pop()
    return target if target.endswith(".svg" if domain == "svg" else ".png") else ""


def should_guide(opt, prompt, files=None):
    """Decide whether the Director (Blueprint + Inspect/Polish) runs for this Build turn."""
    if opt.get("mode") != "build" or opt.get("critic"):
        return False
    mode = str(opt.get("guidedMode", "off")).lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    # "auto": skip narrow explicitly-scoped single-file surgical edits
    if opt.get("allowed"):
        return False
    if is_greenfield(files):
        return True
    prompt_domain = classify_prompt(prompt)
    text = str(prompt or "").strip()
    if prompt_domain in ("paintover", "painting", "svg", "3d", "game", "extension", "web_ui") and (
        prompt_domain == "paintover" or CREATE_INTENT.search(text)
    ):
        return True
    if len(text) >= 140 and CREATE_INTENT.search(text):
        return True
    return False


_SPEC_DETAIL = re.compile(
    r"(?:\n\s*(?:[-*•]|\d+[.)])\s+"
    r"|\b(?:palette|#[0-9a-f]{3,6}|rgb\(|hsl\(|wasd|arrow keys|mouse|spacebar|cubic-bezier|"
    r"keyframes?|spring|stiffness|damping|fps|viewbox|svg|three\.?js|canvas|flexbox|grid|"
    r"light theme|dark theme|minimalist|pixel art|isometric|top-?down|side-?scroll|endless|"
    r"flappy|tetris|snake|pong|breakout|chess|sudoku|asteroids|platformer|racing|racer|"
    r"must |should |include |featuring |with\s+\w+\s+and\s+\w+|requirements?:|specs?:)\b)",
    re.IGNORECASE,
)


def is_underspecified(prompt, domain, files=None):
    """True when a greenfield creative prompt leaves major design/mechanic choices genuinely open.

    Used to skip an upfront blind Architect Blueprint when `ask_user` is enabled so Pi can
    clarify core choices with the user once instead of inventing the wrong product first.
    """
    if domain not in ("game", "web_ui", "3d", "svg", "extension"):
        return False
    if not is_greenfield(files):
        return False
    text = str(prompt or "").strip()
    if not text or not CREATE_INTENT.search(text):
        return False
    words = text.split()
    if len(text) >= 150 or len(words) >= 26:
        return False
    if len(_SPEC_DETAIL.findall(text)) >= 2:
        return False
    # If the user already named a specific concrete game/widget genre, it's not underspecified.
    if re.search(
        r"\b(?:flappy|tetris|snake|pong|breakout|asteroids|chess|sudoku|2048|minesweeper|"
        r"calculator|pomodoro|kanban|markdown|astrolabe|bonsai|pelican|bicycle|sorting visualizer)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return True


def phase_reasoning_budget(opt_budget, phase, domain="code"):
    """Adaptive reasoning budget per phase while honoring explicit 'off' or higher user caps."""
    raw = str(opt_budget or "auto").strip().lower()
    if raw == "off":
        return "off"
    if raw == "adaptive":
        if phase == "blueprint":
            return "2048" if domain in ("paintover", "svg", "3d", "game") else "1536"
        return "adaptive"
    if raw == "auto":
        if phase == "blueprint":
            return "1024"
        if phase == "polish":
            return "1024" if domain in ("paintover", "svg", "3d", "game") else "512"
        return "512"
    if raw.isdigit():
        val = int(raw)
        if phase in ("blueprint", "polish"):
            return str(max(val, 512))
        return raw
    return "512"


def visual_craft_rubric(domain="3d"):
    """Adversarial 5-pillar visual quality rubric to prevent confirmation-bias self-approvals."""
    if domain == "paintover":
        return (
            "Adversarial 2D Paintover Art-Director Rubric (inspect compare.png 4x dark+light mattes, changes.png, AND 1x result.png ruthlessly):\n"
            "Score each pillar 1-10:\n"
            "  1. Registration & Scope Discipline — Did ONLY the intended region change (border=0, outsideRect=0, zero leaks onto protected foreground/face/hand/adjacent limbs)?\n"
            "  2. Form & Surface Continuity — Do contours flow through the join and match the local perspective, curvature and occlusion?\n"
            "  3. Observed Palette & Light Direction — Are EVERY base, shadow, highlight, and ink hex sampled from the source image and shaded for the ACTUAL light direction visible in the crop (NOT a guessed light side)?\n"
            "  4. Lineweight, Contact Shadows & Layering — Does outer silhouette ink match the source stroke width (measure a nearby unedited contour) with finer interior seams, clean cast shadow on skin/cloth underneath overhanging rims, and zero doubled outlines or matte halos?\n"
            "  5. Display-Scale Believability (1x Check) — At 1x full canvas, does the addition look hand-drawn by the original artist rather than pasted on?\n"
            "AUTOMATIC REJECT / MUST FIX if ANY pillar < 7 or ANY border cutoff, wrong shadow side, mismatched hue/ink weight, floating gap, or boxy silhouette is visible."
        )
    if domain == "svg":
        return (
            "Judge the rendered artwork against the requested style and reference. "
            "Check silhouette and gesture, focal hierarchy at thumbnail size, light and value grouping, "
            "edge quality and negative space, and intentional framing. Check labels only where present. "
            "Flat ink, asymmetry and full bleed can be deliberate. Name the location and visible effect of each defect."
        )
    if domain in ("3d", "game"):
        return (
            "Adversarial Art-Director Rubric (inspect the actual rendered PNG(s) ruthlessly — do NOT grade on 'zero JS errors'):\n"
            "Score each pillar 1-10:\n"
            "  1. Surface Materials & Textures — Are terrain, roads, bark, foliage, car bodies, and sky rich with procedural PBR detail (CanvasTexture/SVG diffuse + bump/normal + roughness + lane markings/grass/curbs)? REJECT flat untextured solid-color planes or clay/plastic slabs.\n"
            "  2. 3D Modeling & Silhouette Craft — Are hero objects, vehicles, trees, and landmarks sculpted multi-part silhouettes (Extrude/Lathe/Tube/CatmullRom + InstancedMesh foliage/grass/props)? REJECT bare BoxGeometry bricks or SphereGeometry-on-stick lollipop trees.\n"
            "  3. Joints, Grounding & Proportions — Do wheels touch the road, trunks enter soil cleanly, limbs join smoothly at forks, and moving parts connect with zero floating/clipping/reversed orientations across ALL angles?\n"
            "  4. Lighting, Shadows & Atmosphere — Crisp directional sun shadows, warm/cool fill-rim separation, atmospheric horizon fog, layered sky/clouds, and readable midtones (neither washed-out nor crushed dark)?\n"
            "  5. Composition, HUD & Game Feel — Clean framing across desktop & mobile, crisp legible unobtrusive HUD, dynamic motion/particles/feedback?\n"
            "AUTOMATIC REJECT / MUST FIX if ANY pillar < 7 or ANY flat untextured surface, crude primitive placeholder, or broken joint is visible."
        )
    if domain in ("slides", "latex", "docx"):
        return (
            "Adversarial Document & Slide Visual Rubric (inspect the actual rendered page/slide PNGs from render_document ruthlessly):\n"
            "Score 1-10: (1) Whitespace & Visual Hierarchy, (2) Typography & Legibility (zero tiny/cramped text), "
            "(3) Zero Overflow / Overlapping Shapes / Clipped Equations, (4) Figure, Table & Citation Integrity, (5) Cohesive Editorial Styling (zero box-slop/clutter).\n"
            "AUTOMATIC REJECT / MUST FIX if ANY text overlaps, overflows a box/margin, shows [?]/?? undefined refs, or looks cluttered."
        )
    return (
        "Adversarial Visual Rubric (inspect the actual rendered PNG(s) ruthlessly):\n"
        "Score 1-10: (1) Visual Hierarchy & Spacing, (2) Typography & Contrast, (3) Layout Alignment & Overflow, "
        "(4) Surface Polish & States, (5) Desktop + Mobile Responsiveness. Fix any pillar < 7."
    )


def hybrid_edit(prompt):
    return not re.search(r"\b(?:only svg|svg[- ]only|use svg layers|svg layers only)\b", str(prompt), re.I) or bool(re.search(r"hybrid|finish|painter", str(prompt), re.I))


def brush_edit(prompt):
    if re.search(r"\b(?:hybrid|svg)\b", str(prompt), re.I):
        return False
    return bool(re.search(r"\b(?:brush layers?|brush paintover|native painter|painter route|paint scores?|raster layers?)\b|\.paint\.txt\b",str(prompt),re.I))


def domain_build_guidance(domain, prompt=""):
    """Compact domain-specific craftsmanship and testability standards."""
    if domain == "painting":
        from paint_engine import GUIDE
        return GUIDE + "\n" + art_study.brief(prompt + " painting")
    if domain == "paintover" and brush_edit(prompt):
        import paint_patch
        import paint_engine
        return ("Inspect original with paintover(action='inspect',input=original) then inspect the target rect at native scale. "
                "Match edge quality and sampling to the original. "+paint_patch.GUIDE+"\nGrammar:\n"+
                paint_engine.GUIDE.partition("Grammar:")[2].partition("For a focal figure")[0])
    if domain == "paintover":
        import paint_patch
        return (
            "2D Paintover Craft Standards (use the native `paintover` tool — NEVER guess pixel coordinates blind):\n"
            "- Step 1: Call `paintover(action='inspect', input='<clean original path>')` (no rect) ONCE to see the full-canvas interior-labeled grid AND auto-detected source material swatches + alpha/background note.\n"
            "- Step 2: Call `paintover(action='inspect', input='<clean original path>', rect=[x,y,w,h])` ONCE on the target region with generous margin (e.g. 30-50px extra on all 4 sides so border=0 is guaranteed), plus one `paintover(action='palette', ...)` call ONLY for any extra exact material swatches not already listed. Read the ACTUAL light & shadow side directly from the zoomed grid (e.g. compare both sides of nearby forms — NEVER assume light direction!).\n"
            "- Step 3: Write `job.json` (`canvas: [W,H]`, `rect: [x,y,w,h]`, optional `protect` SVG, ordered `layers` using `lock`/`over`/`erase`) and clean self-contained layer SVG(s) with exact `width`/`height` matching `rect[2],rect[3]` and `viewBox=\"x y w h\"`. Protect untouched contours and backdrop with masks or `<clipPath>`. Match the source edge transitions and mark scale. Use crisp bands and tapered ink for cel work only when present. For soft paint, sample neighboring midtones and continue the direction and texture of existing strokes without outlining the patch.\n"
            "- Step 4: Call `paintover(action='render', input='<clean original path>', job='job.json')` to render `result.png`, `compare.png` (dark+light 4x matte comparison), and `changes.png` directly into Native Vision. Critically inspect every contour tangent, edge transition, ACTUAL light/shadow side, and cast shadow — iterate on the narrowest SVG layer and re-render until it genuinely matches the original artist at 1x.\n"
            "- NEVER overwrite or replace the clean original source image file during Build (keep the original untouched; deliver final results in `paintover/pass-NN/result.png` or a separate output filename so every subsequent critique/polish pass always renders cleanly from the untouched original)."
            + ("\n" + paint_patch.FINISH if hybrid_edit(prompt) else "")
        )
    if domain == "svg":
        return (
            "SVG Craft Standards. Honor the requested medium, aspect, palette, reference and output format. "
            "For new art with an open brief, choose between two distinct compositions before detailing one. "
            + art_study.brief(prompt)
            + " Work back to front in editable semantic groups with an explicit viewBox. "
            "When browser_check is available, check the actual file with mode='deep', art_proof=true. "
            "Use the small and blurred views to decide what needs simplifying. Verify fine details on the original."
        )
    if domain == "3d":
        return (
            "3D / WebGL Craft & Procedural Asset Standards:\n"
            "- Split into clean modular files (index.html, style.css, textures.js / procedural asset generator, scene/entity modules, main.js) rather than one giant inline file.\n"
            "- PROCEDURAL TEXTURE PIPELINE (mandatory for rich visuals): create a dedicated textures module generating offscreen CanvasTexture / SVG-to-Canvas PBR maps (`map` + `bumpMap`/`normalMap` + `roughnessMap` with repeat & anisotropy) for EVERY major surface — terrain/grass/sand/soil grain, asphalt with lane dashes & shoulders/curbs, ridged bark, alpha-cutout leaf/blossom cards, metallic/painted surfaces, and a gradient sky dome with layered clouds & subtle distance fog. NEVER leave ground, roads, or hero surfaces as flat untextured solid colors.\n"
            "- ANTI-PRIMITIVE SILHOUETTE RULE: sculpt hero subjects, vehicles, architecture, and nature from multi-part organic/beveled geometry (CatmullRomCurve3 + tapered TubeGeometry limbs with collar fillets at forks, ExtrudeGeometry/LatheGeometry sculpted bodies/windshields/wheel wells/headlights, hundreds-to-thousands of InstancedMesh grass blades/leaves/petals/props with color & scale jitter). NEVER ship bare BoxGeometry brick cars or single-SphereGeometry lollipop trees.\n"
            "- GROUNDING & CONTACT INTEGRITY: establish a clear y=0 coordinate system (or exact terrain height function sampled identically by props, roads, wheels, and camera) with zero floating gaps, subterranean sinking, or detached joints across every angle.\n"
            "- BALANCED LIGHTING RIG: hemisphere sky/ground light + warm directional sun with soft shadows (`castShadow`/`receiveShadow` on hero AND foliage/props) + cool rim/fill light + ACESFilmic tone mapping.\n"
            "- MULTI-ANGLE & MULTI-LOCATION INSPECTION: expose `window.__inspect = { views: () => ['hero','side','closeup'], setView: (name) => { /* snap camera & OrbitControls target, call controls.update(), then renderer.render(scene, camera) */ }, bounds: () => ({ /* part: { worldMinY, clipped, floatingGap } */ }) }` (for large worlds include distinct biome/landmark viewpoints) and inspect multiple angles before approving."
        )
    if domain == "game":
        return (
            "Interactive Game Craft & Visual Standards:\n"
            "- Separate structure, styles, procedural textures/assets, simulation/physics, and game loop cleanly (index.html, style.css, textures.js, game/world modules).\n"
            "- For 3D games, apply full Procedural PBR Textures (textured terrain/biomes, grained roads with lane markings & curbs, sculpted multi-part vehicles/trees/landmarks, instanced grass/foliage/roadside props, sky gradient + fog) — NEVER leave flat untextured solid-color ground, bare gray road strips, or boxy primitive placeholders.\n"
            "- For 2D canvas/SVG games, build layered parallax backdrops, crisp multi-stop shaded sprites/particles, clear figure-ground contrast, and tactile hit/drift/score feedback.\n"
            "- Keep HUD/minimap/score controls compact, high-contrast, and clear of the central playfield; support immediate start, pause/restart, responsive desktop + mobile touch controls, and exact terrain/collision grounding (zero sinking through ground or clipping).\n"
            "- Verify live gameplay via browser_check using real `hold` / `press` / `click` actions (capture before-action, mid-action, and multiple viewpoints/locations) plus core physics/state unit tests via run_test."
        )
    if domain == "extension":
        return (
            "Chrome Extension (MV3) Standards:\n"
            "- Valid manifest.json (manifest_version: 3), explicit iconUrl on notifications, clean popup layout without overflow, and graceful chrome.* API handling.\n"
            "- Verify via run_test(kind='extension_validate') and browser_check(entry='popup.html', mock_chrome=true)."
        )
    if domain == "slides":
        return (
            "Presentation & Slide Craft Standards:\n"
            "- Build with python-pptx + office_helpers.warp_pptx_anim (`animate_deck` / `add_slide_animations` for clean click-reveal animations, `audit_pptx` for layout QA) unless patching an existing deck.\n"
            "- Editorial restraint: clean canvas, crisp typography hierarchy, short presenter bullets (never pasted paragraphs), zero gratuitous boxes/pills around plain text, sequential Figure numbering on visuals.\n"
            "- Verify EVERY generated deck via render_document(path='your.pptx') to export real PowerPoint slide PNGs and visually inspect them with Native Vision before finishing."
        )
    if domain == "latex":
        return (
            "Academic LaTeX Standards:\n"
            "- Use clean modular LaTeX with amsmath, booktabs, graphicx, microtype/hyperref as appropriate, and verified BibTeX keys in references.bib (audit via office_helpers.warp_cite.audit_citations).\n"
            "- Verify EVERY build via render_document(path='main.tex') — fix all LaTeX errors, undefined refs/citations ([?]/??), and overfull hboxes, then visually inspect the rendered PDF pages with Native Vision."
        )
    if domain == "docx":
        return (
            "Word / Academic Report Standards:\n"
            "- For new docs use python-docx with clear heading hierarchy, crisp styled tables, and 300-DPI Matplotlib figures; when editing or reviewing an existing .docx, preserve styles and use office_helpers.warp_docx_review (`apply_tracked_changes`, `add_margin_comment`) when requested.\n"
            "- Verify EVERY build via render_document(path='your.docx') to export real Word pages and visually inspect them with Native Vision."
        )
    if domain == "web_ui":
        return (
            "Web UI Craft Standards:\n"
            "- Clean modular HTML/CSS/JS with intentional typography, clear visual hierarchy, high contrast, and zero horizontal overflow on desktop (1280x800) and mobile (390x844).\n"
            "- Verify rendered layout, interactive states, and absence of overlapping controls via browser_check."
        )
    return (
        "Engineering Standards:\n"
        "- Keep modules cohesive and focused, handle edge cases cleanly, avoid temporary scratch files, and verify behavior with run_test or run_command."
    )


def blueprint_messages(prompt, domain, files=None, apis=None):
    """Build messages for the zero-tool Architect Blueprint planning pass."""
    files = list(files or [])
    apis = dict(apis or {})
    system = (
        "You are the Lead Architect & Visual Director for a local autonomous coding agent. "
        "Your job is to produce a crisp, high-signal Execution Blueprint BEFORE any code is written. "
        "Do NOT call tools and do NOT write full implementation code. "
        "Be concrete about file breakdown, exact numeric proportions/coordinates, color hexes, lighting/layers, "
        "inspection hooks, and verification checks. Keep the blueprint tight (260-480 words) using these exact headings:\n"
        "1. Architecture & Files\n"
        "2. Visual & Spatial Spec\n"
        "3. Inspection & Verification Plan"
    )
    if domain in ("painting", "svg"):
        system = (
            "You are the visual development artist for an autonomous illustrator. Do not use tools. "
            "Consider two genuinely different staging ideas and select one based on the requested mood. "
            "Give a compact production plan (under 240 words) with a spatial map of major masses, "
            "focal contrast, contact points, palette, file format and two visual checks. "
            "Leave small details to the artist. Respect the requested medium. Do not write code."
        )
    user_parts = [
        f"Domain: {domain}",
        f"User Task:\n{prompt}",
        domain_build_guidance(domain, prompt),
    ]
    if files:
        user_parts.append(
            f"Existing workspace files ({len(files)}): " + ", ".join(files[:30])
        )
    else:
        user_parts.append("Existing workspace: empty project.")
    if apis:
        user_parts.append(
            "Available local JS bundle exports (use ONLY symbols present here): "
            + json.dumps(apis, separators=(",", ":"))[:1600]
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def request_blueprint(port, run_id, budget, model, messages, cancel_ev=None, max_tokens=2200, timeout_s=120):
    """Execute one streaming zero-tool Architect Blueprint call against the local server."""
    started = time.monotonic()
    if cancel_ev is not None and cancel_ev.is_set():
        return {"text": "", "thought": "", "seconds": 0.0, "error": "Stopped"}
    scope = f"/run/{run_id}" if run_id else ""
    path = f"/reason/{budget}{scope}/v1/chat/completions"
    eff_max = int(max_tokens)
    if str(budget).isdigit():
        eff_max = max(eff_max, int(budget) + 2200)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": eff_max,
        "stream": True,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + (os.getenv("WARP_API_KEY") or "local"),
    }
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=max(5, int(timeout_s)))
    content_parts = []
    thought_parts = []
    err = ""
    try:
        conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode("utf8"), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read(2048).decode("utf8", "replace")
            return {
                "text": "",
                "thought": "",
                "seconds": round(time.monotonic() - started, 1),
                "error": f"Blueprint HTTP {resp.status}: {body[:180]}",
            }
        ctype = (resp.getheader("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            while True:
                if cancel_ev is not None and cancel_ev.is_set():
                    err = "Stopped"
                    break
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("error"):
                    err = str(chunk["error"].get("message") or chunk["error"])[:240]
                    break
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        thought_parts.append(delta["reasoning_content"])
        else:
            raw = resp.read(65536).decode("utf8", "replace")
            data = json.loads(raw)
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            if msg.get("content"):
                content_parts.append(msg["content"])
            if msg.get("reasoning_content"):
                thought_parts.append(msg["reasoning_content"])
    except (OSError, http.client.HTTPException, ValueError) as exc:
        err = str(exc)[:240]
    finally:
        try:
            conn.close()
        except OSError:
            pass
    text = "".join(content_parts).strip()
    thought = "".join(thought_parts).strip()
    return {
        "text": text[:4500],
        "thought": thought[:2500],
        "seconds": round(time.monotonic() - started, 1),
        "error": err,
    }


def request_visual_critique(
    port,
    run_id,
    model_id,
    original_prompt,
    domain,
    image_paths,
    cancel_ev=None,
    timeout_s=90,
):
    """Ask native multimodal Qwen4 directly to inspect rendered PNG(s) and list concrete visual defects."""
    started = time.monotonic()
    content = []
    for label, path in list(image_paths)[:3]:
        p = Path(path)
        if not p.is_file():
            continue
        raw = p.read_bytes()
        if not raw or len(raw) > 8 * 1024 * 1024:
            continue
        b64 = base64.b64encode(raw).decode("ascii")
        if label:
            content.append({"type": "text", "text": f"View ({label}):"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )
    if not any(part.get("type") == "image_url" for part in content):
        return {"text": "", "seconds": 0.0, "error": "No readable screenshots"}

    domain_checks = {
        "painting": art_study.brief(original_prompt + " painting") + " Judge the main render. The small studies show value grouping only.",
        "svg": (
            art_study.brief(original_prompt) + " Identify only visible failures relative to the brief."
        ),
        "3d": (
            "Check framing/clipping at all edges, object orientation & proportions (e.g. upside-down or floating parts), "
            "mesh/particle geometry (e.g. blocky squares/spheres instead of organic shapes), contact seams, lighting/contrast, and HUD legibility."
        ),
        "game": (
            "Check sprite clarity/contrast against background, clipped HUD/overlays, alignment, and visual polish."
        ),
        "web_ui": (
            "Check layout alignment, clipped/overlapping text, contrast, spacing, and visual hierarchy."
        ),
    }.get(domain, "Check framing, alignment, legibility, contrast, and concrete visual defects.")

    content.append(
        {
            "type": "text",
            "text": (
                f"Task goal: {original_prompt[:500]}\n\n"
                f"Inspect the rendered image(s) carefully. {domain_checks}\n"
                "Only if present, check anatomy in the actual render. Trace visible joints to their attachments, "
                "inspect hand or paw contact, support and occlusion. Respect intentional flight, perspective and clothing. "
                "A joint diagram is intended geometry, not part of the picture. Do not count hidden limbs as missing.\n"
                "List ONLY concrete, directly visible visual or geometric defects as short numbered bullets "
                "(1-6 bullets, <= 220 words total), with exact element names and positions. "
                "If a part looks inverted, clipped, floating, overlapping, or overly crude/geometric, call it out bluntly. "
                "Do not invent problems you do not see, and do not write code."
            ),
        }
    )
    messages = [
        {
            "role": "system",
            "content": "You are a sharp visual QA art director inspecting rendered outputs. Be concise, concrete, and brutally honest about visible defects.",
        },
        {"role": "user", "content": content},
    ]
    return request_blueprint(
        port,
        run_id,
        "off",
        model_id,
        messages,
        cancel_ev=cancel_ev,
        max_tokens=360,
        timeout_s=timeout_s,
    )


def audit_visual_report(report, domain="web_ui"):
    """Turn a browser_check JSON report into deterministic visual issues and concise metrics."""
    issues = []
    metrics = []
    if not isinstance(report, dict):
        return {"issues": [], "metrics": [], "critique": "", "has_defects": False}

    for e in (report.get("errors") or [])[:4]:
        issues.append(f"Runtime error: {e}")

    v = report.get("visual") or {}
    if v.get("horizontalOverflow"):
        issues.append("Horizontal page overflow detected.")
    for li in (v.get("layoutIssues") or [])[:6]:
        if li not in issues:
            issues.append(str(li))

    # Regional & pixel hints on main viewport and captured sub-views
    vp_px = v.get("pixels") or {}
    for h in vp_px.get("hints") or []:
        if h not in issues:
            issues.append(str(h))
    reg = vp_px.get("regions") or {}
    if all(k in reg for k in ("top", "mid", "bot")):
        metrics.append(
            f"Viewport bands T/M/B luma={reg['top']['luma']:.0f}/{reg['mid']['luma']:.0f}/{reg['bot']['luma']:.0f}, "
            f"edge={reg['top']['edgePct']}/{reg['mid']['edgePct']}/{reg['bot']['edgePct']}%, "
            f"smoothTiles={vp_px.get('smoothTiles', '?')}/16"
        )

    for cap in (report.get("captures") or [])[:4]:
        cpx = cap.get("pixels") or {}
        lbl = cap.get("label") or "view"
        for h in cpx.get("hints") or []:
            msg = f"{lbl}: {h}"
            if msg not in issues:
                issues.append(msg)
        creg = cpx.get("regions") or {}
        if all(k in creg for k in ("top", "mid", "bot")):
            metrics.append(
                f"{lbl} T/M/B luma={creg['top']['luma']:.0f}/{creg['mid']['luma']:.0f}/{creg['bot']['luma']:.0f}, "
                f"edge={creg['top']['edgePct']}/{creg['mid']['edgePct']}/{creg['bot']['edgePct']}%"
            )

    # SVG geometric & craft audit
    for s in (v.get("svgs") or [])[:3]:
        sid = s.get("id") or "0"
        cov = s.get("coveragePct")
        m = s.get("marginsPct") or {}
        defs = s.get("defs") or {}
        shapes = s.get("shapes", 0)
        layers = s.get("layerCount", 0)
        ublk = s.get("unstyledBlack", 0)
        tov = s.get("textOverlaps", 0)
        metrics.append(
            f"SVG#{sid}: shapes={shapes}, coverage={cov}%, "
            f"margins=L{m.get('left')}/R{m.get('right')}/T{m.get('top')}/B{m.get('bottom')}%, "
            f"layers={layers}, grad={defs.get('gradients', 0)}, filters={defs.get('filters', 0)}"
        )
        if s.get("clipped"):
            issues.append(f"SVG#{sid} extends outside its viewBox; check whether the crop is intentional.")
        elif cov is not None and shapes >= 4:
            if cov < 25:
                issues.append(f"SVG#{sid} subject is small ({cov}% of viewBox); check legibility at the intended display size.")
        if domain == "svg" and shapes >= 6:
            if ublk >= 3 and not defs.get("gradients") and not defs.get("filters"):
                issues.append(f"SVG#{sid} has default black fills without gradients or filters. Verify the ink is intentional.")
            if layers < 3 and shapes >= 12:
                issues.append(f"SVG#{sid} has only {layers} named <g id> layer(s); structure into clean semantic layers.")
        if ublk >= 3:
            issues.append(f"SVG#{sid} has {ublk} unstyled default-black shapes; apply deliberate fills/strokes.")
        if tov > 0:
            pairs = s.get("textOverlapPairs") or []
            pstr = (": " + ", ".join(pairs[:5])) if pairs else ""
            issues.append(f"SVG#{sid} has {tov} overlapping text label(s){pstr}; space labels cleanly.")

    # 3D scene bounds audit
    sb = v.get("sceneBounds") or {}
    if sb:
        metrics.append("SceneBounds keys: " + ", ".join(list(sb.keys())[:8]))

    critique = str(report.get("critique") or "").strip()
    return {
        "issues": issues[:10],
        "metrics": metrics[:8],
        "critique": critique[:1000],
        "has_defects": bool(issues),
    }


def build_polish_prompt(original_prompt, blueprint, domain, reports, pass_num=1):
    """Synthesize a targeted art-directed Polish pass prompt from inspect reports & blueprint."""
    all_issues = []
    all_metrics = []
    critiques = []
    for label, rep in reports:
        audit = audit_visual_report(rep, domain)
        for iss in audit["issues"]:
            item = f"[{label}] {iss}" if len(reports) > 1 else iss
            if item not in all_issues:
                all_issues.append(item)
        for met in audit["metrics"]:
            all_metrics.append(f"[{label}] {met}" if len(reports) > 1 else met)
        if audit["critique"]:
            critiques.append(f"[{label}] {audit['critique']}")

    parts = [
        f"=== VISUAL & CRAFT POLISH PASS {pass_num} ===",
        f"Original task: {original_prompt}",
    ]
    if blueprint:
        parts.append("Reference Architect Blueprint (align craft & missing details):\n" + blueprint[:2000])

    if all_metrics:
        parts.append("Deterministic Render Measurements:\n- " + "\n- ".join(all_metrics[:8]))

    if all_issues:
        parts.append("Detected Structural / Visual Issues (fix these first):\n- " + "\n- ".join(all_issues[:10]))
    else:
        parts.append("Deterministic Checks: Zero runtime, clipping, or overflow errors detected.")

    if critiques:
        parts.append(
            "Visual Inspection Findings (from inspecting the actual rendered PNG(s) — fix every concrete defect listed):\n"
            + "\n".join(critiques[:3])
        )

    if domain == "painting":
        parts.extend([domain_build_guidance(domain, original_prompt),
            "Inspect the current painting at display size and in the value study. "
            "Identify a visible shortfall relative to the brief. If there is none, stop. "
            "For local corrections, append a new layer with region x y width height feather before the marks. Preserve unrelated areas. For global failures revise the responsible paint layers, re-render using paintover(action='paint') "
            "and compare to the initial frame. Keep successful areas intact. Report any remaining weakness."])
        return "\n\n".join(parts)
    if domain in ("svg", "paintover"):
        if domain == "svg":
            focus = art_study.brief(original_prompt)
            check = "Use browser_check on the edited file with art_proof=true and mode='deep' if available."
        else:
            focus = ("Compare the source, registered result, both mattes and difference map. "
                     "Preserve the original silhouette outside the edit, alpha, stroke weight and local light direction.")
            check = "Re-run paintover(action='render') with the original source after editing."
        parts.extend([visual_craft_rubric(domain), focus, (
            "Use only supplied views as evidence. State the strongest visible problem and where it occurs. "
            "If none is visible, stop without speculative edits. Otherwise repair the smallest responsible layer. "
            + check + " Compare against the previous render. Report any unverified details."
        )])
        return "\n\n".join(parts)

    craft_focus = {
        "3d": (
            "Upgrade 3D visual craft: verify hero silhouette richness across all angles (no bare sticks, flat blobs, or floating seams), "
            "ensure bright balanced lighting with readable midtones and ground surface detail, refine secondary foliage/details/materials, "
            "and verify HUD stays crisp and unobtrusive."
        ),
        "game": (
            "Upgrade visual polish and game feel: sharpen contrast between active sprites/hazards and backdrop, refine HUD legibility, "
            "and verify responsive controls and visual feedback."
        ),
        "web_ui": (
            "Upgrade UI polish: refine spacing, visual hierarchy, contrast, and responsive behavior across desktop and mobile."
        ),
    }.get(
        domain,
        "Perform a targeted quality pass: tighten visual hierarchy, edge cases, and presentation.",
    )

    parts.append(visual_craft_rubric(domain))

    verify_tool = "browser_check"
    edit_line = ("2. Use targeted edits and preserve working interactions. "
                 "Fix the most consequential visible defects first.")
    parts.append(
        "Polish Instructions:\n"
        "1. First state honest 1-10 scores for each rubric pillar and list every concrete visual/structural weakness you see in the rendered screenshot(s) — be brutally critical, NOT lenient.\n"
        f"{edit_line}\n"
        f"3. {craft_focus}\n"
        f"4. After your edits, run {verify_tool} to verify the upgraded render with zero defects.\n"
        "5. Only stop without edits if EVERY rubric pillar genuinely scores >= 8/10 with zero visible defects."
    )
    return "\n\n".join(parts)
