"""Run a trusted draft in a temporary Chrome profile, without a project server.

Supports both interactive visible preview and headless dynamic testing with
scripted actions, DOM/layout/canvas/SVG visual telemetry, Chrome extension
API mocking, and PNG screenshot capture.
"""

import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

ORIGIN = "https://draft.invalid"
TYPES = {
    ".html": "text/html",
    ".htm": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv", ".tsv": "text/tab-separated-values", ".xml": "application/xml",
    ".gltf": "model/gltf+json", ".obj": "text/plain", ".glsl": "text/plain",
    ".frag": "text/plain", ".vert": "text/plain", ".vtt": "text/vtt",
}
BINARY_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
    ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "video/mp4",
    ".webm": "video/webm", ".ogv": "video/ogg", ".woff": "font/woff",
    ".woff2": "font/woff2", ".ttf": "font/ttf", ".otf": "font/otf",
    ".bin": "application/octet-stream", ".glb": "model/gltf-binary", ".stl": "model/stl",
}
POLICY = (
    "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
    "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob: data:; "
    "font-src 'self' data:; worker-src 'none'; "
    "sandbox allow-same-origin allow-scripts"
)

CHROME_MOCK_SCRIPT = r"""
(() => {
  if (window.chrome && window.chrome.storage) return;
  const store = {};
  const storageListeners = [];
  const msgListeners = [];
  const alarmListeners = [];
  const alarms = {};
  const badge = { text: "", color: "" };
  const warnings = [];
  const runtime = {
    id: "warp-mock-extension",
    lastError: null,
    getURL: (p) => location.origin + "/" + String(p || "").replace(/^\/+/, ""),
    onMessage: { addListener: (fn) => msgListeners.push(fn) },
    onInstalled: { addListener: () => {} },
    onStartup: { addListener: () => {} },
    sendMessage: (msg, cb) => {
      const reply = { ok: true, state: { mode: "work", running: false, endsAt: 0, durationMin: 25, completedSessions: 0, remainingMs: 1500000 } };
      if (typeof cb === "function") {
        setTimeout(() => cb(reply), 5);
        return;
      }
      return Promise.resolve(reply);
    },
  };
  const makeArea = () => ({
    get: (keys, cb) => {
      let out = {};
      if (keys == null) out = { ...store };
      else if (typeof keys === "string") { if (keys in store) out[keys] = store[keys]; }
      else if (Array.isArray(keys)) { for (const k of keys) if (k in store) out[k] = store[k]; }
      else if (typeof keys === "object") { for (const [k, def] of Object.entries(keys)) out[k] = k in store ? store[k] : def; }
      if (typeof cb === "function") { setTimeout(() => cb(out), 2); return; }
      return Promise.resolve(out);
    },
    set: (items, cb) => {
      const changes = {};
      for (const [k, v] of Object.entries(items || {})) {
        changes[k] = { oldValue: store[k], newValue: v };
        store[k] = v;
      }
      for (const fn of storageListeners) { try { fn(changes, "local"); } catch {} }
      if (typeof cb === "function") { setTimeout(() => cb(), 2); return; }
      return Promise.resolve();
    },
    remove: (keys, cb) => {
      for (const k of (Array.isArray(keys) ? keys : [keys])) delete store[k];
      if (typeof cb === "function") { setTimeout(() => cb(), 2); return; }
      return Promise.resolve();
    },
    clear: (cb) => {
      for (const k of Object.keys(store)) delete store[k];
      if (typeof cb === "function") { setTimeout(() => cb(), 2); return; }
      return Promise.resolve();
    },
  });
  window.__warpChromeWarnings = warnings;
  window.chrome = {
    runtime,
    storage: {
      local: makeArea(),
      sync: makeArea(),
      onChanged: { addListener: (fn) => storageListeners.push(fn) },
    },
    tabs: {
      query: (_q, cb) => {
        const tabs = [{ id: 1, active: true, currentWindow: true, url: "https://example.com/article", title: "Example Article" }];
        if (typeof cb === "function") { setTimeout(() => cb(tabs), 2); return; }
        return Promise.resolve(tabs);
      },
      sendMessage: (_id, msg, cb) => {
        let reply = { ok: true };
        if (msg && msg.type === "capture") {
          reply = { ok: true, title: "Example Article", url: "https://example.com/article", selection: "Sample highlighted quote from page" };
        } else if (msg && msg.type === "highlight") {
          reply = { ok: true, count: Array.isArray(msg.snippets) ? msg.snippets.length : 0 };
        }
        if (typeof cb === "function") { setTimeout(() => cb(reply), 2); return; }
        return Promise.resolve(reply);
      },
    },
    alarms: {
      create: (name, info) => { alarms[name] = info || {}; return Promise.resolve(); },
      clear: (name) => { delete alarms[name]; return Promise.resolve(true); },
      get: (name) => Promise.resolve(alarms[name] || null),
      onAlarm: { addListener: (fn) => alarmListeners.push(fn) },
    },
    action: {
      setBadgeText: ({ text }) => { badge.text = String(text || ""); return Promise.resolve(); },
      setBadgeBackgroundColor: ({ color }) => { badge.color = String(color || ""); return Promise.resolve(); },
    },
    notifications: {
      create: (_id, opts) => {
        if (opts && opts.type === "basic" && !opts.iconUrl) {
          warnings.push("chrome.notifications.create(basic) is missing required iconUrl");
        }
        return Promise.resolve("mock-notif");
      },
    },
  };
})();
"""

INSPECT_SCRIPT = r"""
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const sw = document.documentElement.scrollWidth;
  const sh = document.documentElement.scrollHeight;
  const issues = [];
  if (sw > vw + 2) issues.push(`Horizontal overflow: scrollWidth=${sw} > viewport=${vw}`);
  const vis = (el) => {
    const s = getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) < 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0.5 && r.height > 0.5;
  };
  const headings = [...document.querySelectorAll('h1,h2,h3')].filter(vis).slice(0, 8).map(e => e.innerText.trim().slice(0, 60));
  const rawControls = [...document.querySelectorAll('button,input,select,textarea,a,[role=button],[role=tab]')].filter(vis);
  const controls = [];
  function locator(el) {
    const parts=[];
    for(let node=el;node&&parts.length<7;node=node.parentElement){
      if(node.id && node.id.length<=60 && document.querySelectorAll('#'+CSS.escape(node.id)).length===1){
        parts.unshift('#'+CSS.escape(node.id)); break;
      }
      const tag=node.localName;
      let index=1;
      for(let sib=node.previousElementSibling;sib;sib=sib.previousElementSibling)if(sib.localName===tag)index++;
      parts.unshift(CSS.escape(tag)+':nth-of-type('+index+')');
    }
    const css=parts.join('>');
    return css.length<=160 && document.querySelectorAll(css).length===1 && document.querySelector(css)===el ? css : '';
  }
  for (const el of rawControls.slice(0, 24)) {
    const r = el.getBoundingClientRect();
    const rect = [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)];
    const offscreen = r.right <= 0 || r.left >= vw || r.bottom <= 0 || r.top >= vh;
    const privateField = el.closest('[data-private],input[type=password],input[type=file],[autocomplete^="cc-"],[autocomplete="one-time-code"]') ||
      /password|secret|token|api.?key|credit.?card|cvv|otp/i.test([el.id,el.name].join(' '));
    const text = privateField ? '[private]' : (el.getAttribute('aria-label') || el.labels?.[0]?.innerText ||
      el.placeholder || (el.matches('textarea,input') ? '' : el.innerText) || '').trim().slice(0,36);
    const id = privateField ? '' : (el.id || '').slice(0,60);
    if (r.right < 0 || r.left > vw || r.bottom < 0) issues.push('Offscreen control: '+el.localName+'#'+id);
    const cx = Math.floor((Math.max(0,r.left)+Math.min(vw,r.right))/2);
    const cy = Math.floor((Math.max(0,r.top)+Math.min(vh,r.bottom))/2);
    const disabled = el.matches(':disabled,[aria-disabled=true]') || !!el.closest('[inert]');
    const state = privateField ? 'private' : disabled ? 'disabled' : offscreen ? 'offscreen' :
      !el.contains(document.elementFromPoint(cx,cy)) ? 'center covered' : 'ready';
    controls.push({
      tag: el.localName, id, text, disabled, state,
      selector: privateField ? '' : locator(el),
      center: offscreen ? null : [cx,cy],
      checked: el.matches('input[type=checkbox],input[type=radio]') ? el.checked : undefined,
      expanded: el.getAttribute('aria-expanded') ?? undefined,
      rect,
    });
  }
  // Pairwise button overlap detection (excluding nested controls)
  let overlaps = 0;
  for (let i = 0; i < controls.length && overlaps < 3; i++) {
    for (let j = i + 1; j < controls.length && overlaps < 3; j++) {
      const a = controls[i].rect, b = controls[j].rect;
      const ox = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
      const oy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
      const minArea = Math.max(1, Math.min(a[2] * a[3], b[2] * b[3]));
      if ((ox * oy) / minArea > 0.35) {
        overlaps++;
        issues.push(`Overlapping controls: "${controls[i].text || controls[i].id}" and "${controls[j].text || controls[j].id}"`);
      }
    }
  }
  const canvases = [...document.querySelectorAll('canvas')].map(c => {
    const r = c.getBoundingClientRect();
    const info = {
      id: c.id || '',
      size: [c.width, c.height],
      rect: [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)],
      visible: vis(c),
    };
    if (r.width < 4 || r.height < 4) issues.push(`Collapsed canvas#${c.id || ''} (${Math.round(r.width)}x${Math.round(r.height)})`);
    try {
      // Never acquire a 2D context on the app's canvas. It may be
      // waiting for a gesture before requesting WebGL or WebGPU.
      if (c.width > 0 && c.height > 0) {
        const w = Math.min(160, c.width), h = Math.min(160, c.height);
        const probe = document.createElement('canvas');
        probe.width = w;
        probe.height = h;
        const ctx = probe.getContext('2d');
        ctx.drawImage(c, 0, 0, w, h);
        const data = ctx.getImageData(0, 0, w, h).data;
        const stepX = Math.max(1, Math.floor(w / 40));
        const stepY = Math.max(1, Math.floor(h / 40));
        const buckets = new Map();
        const sample = [];
        let opaque = 0, total = 0;
        for (let y = 0; y < h; y += stepY) {
          for (let x = 0; x < w; x += stepX) {
            const idx = (y * w + x) * 4;
            const a = data[idx + 3];
            total++;
            if (a > 10) opaque++;
            const R = data[idx] & 0xf0, G = data[idx + 1] & 0xf0, B = data[idx + 2] & 0xf0;
            const hex = '#' + [R, G, B].map(v => v.toString(16).padStart(2, '0')).join('');
            buckets.set(hex, (buckets.get(hex) || 0) + 1);
            sample.push((R >> 4) | (G & 0xf0) | ((B & 0xf0) << 4));
          }
        }
        const sorted = [...buckets.entries()].sort((a, b) => b[1] - a[1]);
        const bgCount = sorted[0]?.[1] || 0;
        info.opaquePct = Math.round(100 * opaque / Math.max(1, total));
        info.nonBgPct = Math.round(100 * (total - bgCount) / Math.max(1, total));
        info.topColors = sorted.slice(0, 5).map(([hex, n]) => `${hex}(${Math.round(100 * n / Math.max(1, total))}%)`);
        info.sample = sample;
      }
    } catch {}
    return info;
  });
  const svgs = [...document.querySelectorAll('svg')].filter(vis).slice(0, 6).map(s => {
    const r = s.getBoundingClientRect();
    const shapeNodes = [...s.querySelectorAll('path,circle,rect,ellipse,polygon,polyline,line,text')]
      .filter(el => !el.closest('defs,clipPath,mask,symbol,pattern,marker'));
    const shapes = shapeNodes.length;
    let animated = 0;
    try { animated = s.getAnimations({ subtree: true }).length; } catch {}
    if (r.width < 4 || r.height < 4) issues.push(`Collapsed svg#${s.id || ''}`);
    const vbRaw = (s.getAttribute('viewBox') || '').trim();
    const vbNums = vbRaw ? vbRaw.split(/[\s,]+/).map(Number) : [];
    const vb = (vbNums.length === 4 && vbNums.every(Number.isFinite) && vbNums[2] > 0 && vbNums[3] > 0)
      ? vbNums : [0, 0, Math.max(1, r.width), Math.max(1, r.height)];
    let bbox = null, coveragePct = null, marginsPct = null, clipped = false;
    try {
      let b = null;
      // Exclude full-bleed background <rect> when measuring subject framing if other shapes exist
      const fgNodes = shapeNodes.filter(el => {
        if (el.tagName.toLowerCase() !== 'rect') return true;
        try {
          const rb = el.getBBox();
          return !(rb.width >= vb[2] * 0.94 && rb.height >= vb[3] * 0.94);
        } catch { return true; }
      });
      if (fgNodes.length && fgNodes.length < shapeNodes.length) {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const el of fgNodes.slice(0, 300)) {
          try {
            const eb = el.getBBox();
            if (!eb || !Number.isFinite(eb.x) || (eb.width === 0 && eb.height === 0)) continue;
            const ctm = el.getCTM && s.getCTM ? s.getCTM().inverse().multiply(el.getCTM()) : null;
            const pts = [
              [eb.x, eb.y], [eb.x + eb.width, eb.y],
              [eb.x, eb.y + eb.height], [eb.x + eb.width, eb.y + eb.height],
            ];
            for (const [px, py] of pts) {
              const tx = ctm ? (ctm.a * px + ctm.c * py + ctm.e) : px;
              const ty = ctm ? (ctm.b * px + ctm.d * py + ctm.f) : py;
              if (tx < minX) minX = tx;
              if (ty < minY) minY = ty;
              if (tx > maxX) maxX = tx;
              if (ty > maxY) maxY = ty;
            }
          } catch {}
        }
        if (Number.isFinite(minX) && maxX >= minX) {
          b = { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
        }
      }
      if (!b) b = s.getBBox();
      if (b && b.width >= 0 && b.height >= 0 && Number.isFinite(b.x)) {
        bbox = [Math.round(b.x), Math.round(b.y), Math.round(b.width), Math.round(b.height)];
        coveragePct = Math.round(1000 * (b.width * b.height) / Math.max(1, vb[2] * vb[3])) / 10;
        const left = Math.round(1000 * (b.x - vb[0]) / vb[2]) / 10;
        const top = Math.round(1000 * (b.y - vb[1]) / vb[3]) / 10;
        const right = Math.round(1000 * ((vb[0] + vb[2]) - (b.x + b.width)) / vb[2]) / 10;
        const bottom = Math.round(1000 * ((vb[1] + vb[3]) - (b.y + b.height)) / vb[3]) / 10;
        marginsPct = { left, right, top, bottom };
        clipped = left < -1.5 || right < -1.5 || top < -1.5 || bottom < -1.5;
        if (clipped) {
          const sides = [['left', left], ['right', right], ['top', top], ['bottom', bottom]].filter(([, v]) => v < -1.5).map(([k, v]) => `${k}=${v}%`);
          issues.push(`SVG#${s.id || '0'} content clipped outside viewBox (${sides.join(', ')})`);
        } else if (shapes >= 4 && coveragePct < 15) {
          issues.push(`SVG#${s.id || '0'} has tiny subject coverage (${coveragePct}% of viewBox)`);
        }
      }
    } catch {}
    const gradients = s.querySelectorAll('linearGradient,radialGradient').length;
    const filters = s.querySelectorAll('filter').length;
    const patterns = s.querySelectorAll('pattern').length;
    const clipPaths = s.querySelectorAll('clipPath').length;
    const layers = [];
    for (const g of [...s.querySelectorAll('g[id]')].slice(0, 12)) {
      const lShapes = g.querySelectorAll('path,circle,rect,ellipse,polygon,polyline,line,text').length;
      let lb = null;
      try { const gb = g.getBBox(); lb = [Math.round(gb.x), Math.round(gb.y), Math.round(gb.width), Math.round(gb.height)]; } catch {}
      layers.push({ id: g.id.slice(0, 32), shapes: lShapes, bbox: lb });
    }
    let unstyledBlack = 0;
    for (const el of shapeNodes.slice(0, 180)) {
      if (el.tagName.toLowerCase() === 'line' || el.tagName.toLowerCase() === 'text') continue;
      if (!el.getAttribute('fill') && !el.style.fill && !el.getAttribute('stroke') && !el.style.stroke) {
        try {
          const cs = getComputedStyle(el);
          if (cs.fill === 'rgb(0, 0, 0)' && (cs.stroke === 'none' || !cs.stroke)) unstyledBlack++;
        } catch {}
      }
    }
    const textRects = [...s.querySelectorAll('text')].filter(vis).slice(0, 40).map(t => {
      const tr = t.getBoundingClientRect();
      return { text: (t.textContent || '').trim().slice(0, 20), r: tr };
    }).filter(x => x.r.width > 1 && x.r.height > 1);
    let textOverlaps = 0;
    const textOverlapPairs = [];
    for (let i = 0; i < textRects.length && textOverlaps < 8; i++) {
      for (let j = i + 1; j < textRects.length && textOverlaps < 8; j++) {
        const a = textRects[i].r, b = textRects[j].r;
        const ox = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
        const oy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
        const minA = Math.max(1, Math.min(a.width * a.height, b.width * b.height));
        if ((ox * oy) / minA > 0.25) {
          textOverlaps++;
          if (textOverlapPairs.length < 5) {
            textOverlapPairs.push(`"${textRects[i].text}" <-> "${textRects[j].text}"`);
          }
        }
      }
    }
    if (textOverlaps > 0) {
      issues.push(
        `SVG#${s.id || '0'} has ${textOverlaps} overlapping text label(s): ` +
        textOverlapPairs.join(', ')
      );
    }
    return {
      id: s.id || '',
      viewBox: vbRaw,
      poseMatrices: [...s.querySelectorAll('use[href^="#piRig"]')].slice(0,12).flatMap(use=>{
        const m=use.getScreenCTM();
        if(!m)return [];
        return [{id:use.getAttribute("href").slice(1,22),matrix:[m.a,m.b,m.c,m.d,m.e,m.f]}];
      }),
      rect: [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)],
      shapes,
      animated,
      bbox,
      coveragePct,
      marginsPct,
      clipped,
      defs: { gradients, filters, patterns, clipPaths },
      layerCount: layers.length,
      layers: layers.slice(0, 8),
      unstyledBlack,
      textOverlaps,
      textOverlapPairs,
    };
  });
  let sceneBounds = null;
  try {
    if (window.__inspect && typeof window.__inspect.bounds === 'function') {
      const rawBounds = window.__inspect.bounds();
      if (rawBounds && typeof rawBounds === 'object') {
        sceneBounds = {};
        for (const [k, v] of Object.entries(rawBounds).slice(0, 12)) {
          if (v && typeof v === 'object') {
            sceneBounds[String(k).slice(0, 32)] = v;
            if (v.clipped) issues.push(`3D component "${k}" clipped at viewport edge`);
            if (typeof v.floatingGap === 'number' && v.floatingGap > 0.08) {
              issues.push(`3D component "${k}" appears floating (gap=${v.floatingGap.toFixed(2)})`);
            }
          }
        }
      }
    }
  } catch {}
  const bg = getComputedStyle(document.body).backgroundColor;
  const textSample = (document.body.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 320);
  return {
    viewport: [vw, vh],
    scroll: [sw, sh],
    horizontalOverflow: sw > vw + 2,
    title: document.title || '',
    bodyBg: bg,
    headings,
    controls,
    canvases,
    svgs,
    sceneBounds,
    textSample,
    issues,
    chromeWarnings: window.__warpChromeWarnings || [],
  };
}
"""


def render_revision(root, payloads=None):
    """Bind review evidence to the actual served bytes, ignoring unrelated notes."""
    import hashlib
    from projects import scan, read

    if payloads is None:
        names, _ = scan(root, True)
        payloads = {k: read(root, k) for k in names}
    digest = hashlib.sha256()
    for name in sorted(payloads):
        ext = Path(name).suffix.lower()
        if ext == ".md" or ext not in TYPES and ext not in BINARY_TYPES:
            continue
        data = payloads[name]
        if data is None:
            raise ValueError("Draft changed during visual review")
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def resolve_entry(root, entry=""):
    from projects import scan

    names, _ = scan(root, True)
    htmls = [k for k in names if k.lower().endswith((".html", ".htm"))]
    svgs = [k for k in names if k.lower().endswith(".svg")]
    if entry:
        if entry not in names or not entry.lower().endswith((".html", ".htm", ".svg")):
            raise ValueError("Choose an HTML or SVG entry file in the draft")
        return entry, names
    if htmls:
        def priority(path):
            name = path.lower()
            leaf = name.rsplit("/", 1)[-1]
            rank = (0 if name in ("index.html", "index.htm") else
                    1 if name in ("popup.html", "popup.htm") else
                    2 if leaf in ("index.html", "index.htm") else 3)
            return rank, path.count("/"), name, path
        return min(htmls, key=priority), names
    for preferred in ("index.svg",):
        if preferred in svgs:
            return preferred, names
    if svgs:
        return svgs[0], names
    raise ValueError("No HTML or SVG file found in the draft")


def _parse_viewport(viewport):
    if viewport == "mobile":
        return {"width": 390, "height": 844}
    if viewport == "desktop" or not viewport:
        return {"width": 1280, "height": 800}
    if isinstance(viewport, dict):
        w = max(320, min(1920, int(viewport.get("width", 1280))))
        h = max(320, min(1200, int(viewport.get("height", 800))))
        return {"width": w, "height": h}
    return {"width": 1280, "height": 800}


def viewport_kind(viewport):
    width = viewport[0] if isinstance(viewport, (list, tuple)) and viewport else 0
    return "mobile" if 0 < width <= 540 else "desktop" if width >= 960 else "other"


def requested_views(spec):
    mobile = re.search(r"\b(mobile|phone)\b", spec, re.I)
    desktop = re.search(r"\bdesktop\b", spec, re.I)
    if mobile and desktop:
        return ["desktop", "mobile"]
    return ["mobile" if mobile else "desktop"]


def _shot_name():
    return f"shot-{int(time.time())}-{uuid.uuid4().hex[:6]}.png"


def _deadline(payload):
    if not payload.get('mode'):
        return 45  # Existing Pi processes still have a 55s outer watchdog.
    if payload.get("mode") == "quick":
        return 55
    if payload.get("auto_views") or payload.get("mode") == "deep":
        return 120
    if any(isinstance(a, dict) and a.get("type") == "screenshot" for a in payload["actions"]):
        return 105
    return 75


def _receive(proc, seconds, progress):
    stage, frames = "starting Chrome", []
    while True:
        line = proc.stdout.readline()
        event = json.loads(line) if line else {}
        if "stage" in event:
            stage = event["stage"]
            if event.get("frame"):
                frames.append(event["frame"])
                if progress:
                    progress(event["frame"])
            continue
        if line and not event.get("error"):
            return event
        if not frames and line:
            raise RuntimeError(f"{stage}: {event['error']}")
        reason = event.get("error") or (
            f"worker exited ({proc.poll()})" if proc.poll() == 0 else f"worker stopped (limit {seconds}s)"
        )
        return dict(partial=True, captures=frames, checks=[], warnings=[], visual={},
                    errors=[f"Incomplete during {stage}: {reason}. Retained {len(frames)} frames. "
                            "Try mode=quick, auto_views=false. Do not simplify the scene."])


def run(
    root,
    entry="",
    visible=False,
    *,
    actions=None,
    viewport=None,
    mock_chrome=None,
    shot_dir=None,
    label="",
    focus="",
    query="",
    vision_env=None,
    auto_views=None,
    mode=None,
    progress=None,
    freeze=False,
    mask_form_fields=False,
    baseline="",
):
    from projects import read

    if auto_views is None:
        auto_views = mode == "deep"
    if mode not in (None, "quick", "standard", "deep"):
        raise ValueError("Expected quick, standard or deep")
    if mode == "quick" and any(isinstance(a, dict) and a.get("type") == "screenshot" for a in (actions or [])):
        raise ValueError("Quick takes one final view. Use deep for screenshot actions.")
    if mode == "standard" and viewport is None:
        # Run in separate contexts so mobile starts in a clean state.
        results = []
        for size in ("desktop", "mobile"):
            try:
                result = run(root, entry, visible, actions=actions, viewport=size,
                             mock_chrome=mock_chrome, shot_dir=shot_dir, label=f"{label} {size}".strip(),
                             focus=focus, query=query, mode=mode, progress=progress, freeze=freeze,
                             mask_form_fields=mask_form_fields, baseline=baseline if size == "desktop" else "")
            except RuntimeError as exc:
                result = dict(errors=[str(exc)], captures=[], checks=[], warnings=[], visual={})
            results.append(result)
        primary, mobile = results
        primary["captures"].extend(mobile["captures"])
        if mobile.get("screenshot"):
            primary["captures"].append(dict(file=mobile["screenshot"], label="mobile",
                                            pixels=mobile["visual"].get("pixels")))
        primary["errors"].extend("mobile: " + e for e in mobile["errors"])
        primary["warnings"].extend("mobile: " + w for w in mobile.get("warnings", []) + mobile.get("visualFlags", []))
        primary["checks"].extend("mobile " + c for c in mobile["checks"])
        primary["mobileVisual"] = mobile["visual"]
        if primary.get("renderRevision") != mobile.get("renderRevision"):
            primary["errors"].append("Viewport results do not cover the same draft")
        if primary["errors"]:
            primary.pop("renderRevision", None)
        return primary
    entry, names = resolve_entry(root, entry)
    # Keep the document path validated separately. Parameters can never
    # supply a navigation target, fragment or alternate origin.
    if (not isinstance(query, str) or len(query) > 512 or
            any(ord(ch) < 32 or ch == "#" for ch in query)):
        raise ValueError("Provide a short query string without a fragment")
    query = query.removeprefix("?")
    if actions is not None and (not isinstance(actions, list) or len(actions) > 20):
        raise ValueError("Provide at most 20 browser actions")
    files = {}
    binary_files = {}
    rendered = {}
    for k in names:
        ext = Path(k).suffix.lower()
        raw = read(root, k)
        if raw is None:
            continue
        rendered[k] = raw
        if ext in TYPES:
            files[k] = raw.decode("utf8")
        elif ext in BINARY_TYPES:
            binary_files[k] = base64.b64encode(raw).decode("ascii")
    if mock_chrome is None:
        mock_chrome = "manifest.json" in names
    shot_path = ""
    shot_name = ""
    baseline_path = ""
    baseline_name = ""
    if shot_dir and not visible:
        sdir = Path(shot_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        shot_name = _shot_name()
        shot_path = str(sdir / shot_name)
        if isinstance(baseline, str) and baseline.strip():
            bname = Path(baseline.strip()).name
            if bname == baseline.strip() and bname.lower().endswith(".png"):
                cand = sdir / bname
                if cand.is_file():
                    baseline_path = str(cand)
                    baseline_name = bname
    vp = _parse_viewport(viewport)
    payload = {
        "files": files,
        "binary_files": binary_files,
        "entry": entry,
        "query": query,
        "visible": visible,
        "actions": list(actions or [])[:20],
        "viewport": vp,
        "mock_chrome": bool(mock_chrome),
        "shot_path": shot_path,
        "baseline_path": baseline_path,
        "baseline_name": baseline_name,
        "auto_views": bool(auto_views) and mode not in ("quick", "standard"),
        "mode": mode,
        "freeze": freeze is True,
        "mask_form_fields": mask_form_fields is True,
        "gpu": os.environ.get("WARP_CAPTURE_RENDERER") == "gpu" and not visible,
        "label": str(label)[:64],

    }
    # No project path, credentials, executable or command line from the model.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
            "TMP",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "PROGRAMW6432",
            "SYSTEMDRIVE",
            "COMSPEC",
        }
    }
    proc = subprocess.Popen(
        [sys.executable, "-P", str(Path(__file__).resolve())],
        cwd=Path(__file__).parent,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    detached = False
    try:
        seconds = _deadline(payload)
        payload["seconds"] = seconds
        timer = threading.Timer(seconds, proc.kill)
        timer.start()
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False).encode())
            proc.stdin.close()
            result = _receive(proc, seconds, progress)
            timer.cancel()
            result["mode"] = mode
            if result.get("partial"):
                result["fallback"] = next((v["file"] for v in result["captures"]
                                            if v.get("file") and not v.get("selector")), None)
                result["entry"] = entry
                return result
            if not visible:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

            if result.get("saved") and shot_path:
                shot_name = result.pop("saved")
                shot_path = str(Path(shot_path).with_name(shot_name))
            if shot_name and shot_path and Path(shot_path).is_file():
                result["screenshot"] = shot_name
                result["entry"] = entry
                if label:
                    result["label"] = str(label)[:64]
                result["renderRevision"] = render_revision(root, rendered)
                visual = result.get("visual") or {}
                flags = list((visual.get("pixels") or {}).get("hints", []))
                if visual.get("horizontalOverflow"):
                    flags.append("Horizontal page overflow")
                flags.extend(visual.get("layoutIssues") or [])
                result["visualFlags"] = flags[:5]
                if mode not in ("quick", "standard") and not result.get("errors") and (
                        vision_env is not None or os.environ.get("WARP_PI_VISION") == "1"):
                    from visual_review import critique

                    views = result.get("captures", []) + [
                        {"file": shot_name, "label": result.get("label") or "final"}
                    ]
                    try:
                        result["critique"] = critique(shot_dir, views, focus, env=vision_env)
                    except Exception as exc:
                        result["criticWarning"] = str(exc)[:160]
            if visible:
                threading.Thread(target=proc.wait, daemon=True).start()
                detached = True
            return result
        finally:
            timer.cancel()
    finally:
        if not detached:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stdin.close()


def _canvas_diff(before, after):
    if not before or not after or len(before) != len(after):
        return None
    changed = sum(1 for a, b in zip(before, after) if a != b)
    return round(100.0 * changed / max(1, len(before)), 1)


def browse(payload):
    from playwright.sync_api import sync_playwright

    files = dict(payload["files"])
    binary_files = {
        k: base64.b64decode(v) for k, v in (payload.get("binary_files") or {}).items()
    }
    entry = payload["entry"]
    visible = bool(payload.get("visible"))
    actions = payload.get("actions") or []
    viewport = payload.get("viewport") or {"width": 1280, "height": 800}
    mock_chrome = bool(payload.get("mock_chrome"))
    shot_path = payload.get("shot_path") or ""
    auto_views = bool(payload.get("auto_views"))
    mode = payload.get("mode")
    quick = mode == "quick"
    stop_at = time.monotonic() + payload.get("seconds", 45)
    def stage(name, frame=None):
        if mode:
            print(json.dumps(dict(stage=name, frame=frame)), flush=True)
    def capture(clip=None):
        if payload.get("freeze"):
            page.evaluate("() => window.__warpHold?.(true)")
        try:
            options = {}
            if payload.get("mask_form_fields"):
                from studio_browser import RECORD_MASK
                options.update(mask=[page.locator(RECORD_MASK)], mask_color="#777777")
            return page.screenshot(type="png", clip=clip, timeout=24000 if mode else 15000, **options,
                                   animations="disabled" if payload.get("freeze") else "allow")
        finally:
            if payload.get("freeze"):
                page.evaluate("() => window.__warpHold?.(false)")

    # Wrap standalone .svg entries in an inline viewport host so DOM/getBBox/layer audit works seamlessly
    serve_entry = entry
    if entry.lower().endswith(".svg") and entry in files:
        svg_src = files[entry]
        serve_entry = "__warp_svg_preview__.html"
        files[serve_entry] = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{entry}</title>"
            "<style>html,body{margin:0;width:100%;height:100%;background:#f6f5f0;"
            "display:grid;place-items:center;overflow:hidden}"
            "svg{max-width:96vw;max-height:96vh;width:auto;height:auto;display:block}</style>"
            f"</head><body>{svg_src}</body></html>"
        )

    errors = []
    warnings = []
    action_log = []
    captures = []
    frames = {}
    original = None
    software_gl = not visible and not payload.get("gpu") and (
        any(re.search(r"webgl|three[./]|WebGLRenderer|babylon", v, re.I)
            for k, v in files.items() if k.endswith((".html", ".htm", ".js", ".mjs")))
        or any(isinstance(a, dict) and a.get("type") == "screenshot" for a in actions)
    )

    def pixels(png, previous=None):
        try:
            from visual_review import measure
            return measure(png, previous)
        except ImportError:
            if "Install Pillow for rendered PNG analysis" not in warnings:
                warnings.append("Install Pillow for rendered PNG analysis")
            return {}

    def report(message):
        if len(errors) < 8:
            errors.append(str(message)[:240])

    def route(r):
        u = urlsplit(r.request.url)
        key = unquote(u.path[1:])
        if (
            u.scheme != "https"
            or u.netloc != "draft.invalid"
            or (key not in files and key not in binary_files)
            or r.request.method != "GET"
        ):
            if key != "favicon.ico":
                report("Blocked or missing asset " + u.path)
            return r.abort()
        ext = Path(key).suffix.lower()
        if key in binary_files:
            r.fulfill(
                body=binary_files[key],
                content_type=BINARY_TYPES[ext],
                headers={
                    "Content-Security-Policy": POLICY,
                    "X-Content-Type-Options": "nosniff",
                },
            )
            return
        r.fulfill(
            body=files[key],
            content_type=TYPES[ext] + "; charset=utf-8",
            headers={
                "Content-Security-Policy": POLICY,
                "X-Content-Type-Options": "nosniff",
            },
        )

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            chromium_sandbox=True,
            headless=not visible,
            args=[
                "--disable-background-networking",
                "--disable-extensions",
                *(["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
                  if software_gl else ([] if payload.get("gpu") else ["--disable-gpu"])),
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            ],
        )
        ctx = browser.new_context(
            viewport=viewport,
            device_scale_factor=1,
            service_workers="block",
            accept_downloads=False,
        )
        if mock_chrome:
            ctx.add_init_script(CHROME_MOCK_SCRIPT)
        if payload.get("freeze"):
            # Pause the project's animation loop just during each capture.
            ctx.add_init_script("""(() => {
                const raf = window.requestAnimationFrame.bind(window);
                let held = false, next = -1;
                const pending = new Map(), cancel = window.cancelAnimationFrame.bind(window);
                window.__warpHold = state => { held = state; };
                window.requestAnimationFrame = fn => {
                    const key = next--;
                    function tick(t) {
                        if (held) pending.set(key, raf(tick));
                        else { pending.delete(key); fn(t); }
                    }
                    pending.set(key, raf(tick));
                    return key;
                };
                window.cancelAnimationFrame = key => {
                    cancel(pending.get(key) ?? key);
                    pending.delete(key);
                };
            })()""")
        ctx.route("**/*", route)
        ctx.route_web_socket("**/*", lambda ws: ws.close())
        page = ctx.new_page()
        page.set_default_timeout(5000)
        page.on("pageerror", lambda e: report(e.stack or e))
        def console_event(msg):
            if msg.type == "error":
                report(msg.text)
            elif msg.type == "warning" and len(warnings) < 6:
                warning = str(msg.text)[:180]
                if "allow-scripts and allow-same-origin" in warning:
                    return
                if "GL Driver Message" in warning and "stall due to ReadPixels" in warning:
                    if software_gl:
                        return
                    warning = "WebGL readback stalled during capture."
                if warning not in warnings:
                    warnings.append(warning)

        page.on("console", console_event)
        page.on("crash", lambda _: report("Tab crashed"))
        query = quote(payload.get("query", ""), safe="=&%+")
        # Cold WebGL compilation on the software renderer can exceed five seconds.
        # Keep the shorter DOM action deadlines after navigation.
        stage("loading " + entry)
        page.goto(
            ORIGIN + "/" + quote(serve_entry) + ("?" + query if query else ""),
            timeout=25000 if software_gl or payload.get("gpu") else 6000,
        )
        page.wait_for_timeout(400)
        checks = ["load"]
        if payload.get("gpu"):
            checks.append("Chrome default GPU requested")
        if software_gl:
            checks.append("SwiftShader")
        if mock_chrome:
            checks.append("chrome-mock")

        stage("initial inspection")
        before_inspect = None
        after_inspect = None
        if not visible:
            try:
                before_inspect = page.evaluate(INSPECT_SCRIPT)
            except Exception:  # noqa: BLE001
                before_inspect = None

            if not quick:
                stage("baseline screenshot")
                original = capture()
            stage("interactions")
            if actions:
                for idx, act in enumerate(actions[:20]):
                    stage(f"action {idx+1}")
                    if not isinstance(act, dict):
                        report(f"Action {idx} must be an object")
                        continue
                    kind = str(act.get("type", "")).strip().lower()
                    if kind in ("key", "keypress"):
                        kind = "press"
                    elif kind in ("sleep", "delay"):
                        kind = "wait"
                    elif kind in ("js", "evaluate"):
                        kind = "eval"
                    elif not kind:
                        if act.get("expression"):
                            kind = "eval"
                        elif act.get("key"):
                            kind = "hold" if act.get("ms") else "press"
                        elif "ms" in act:
                            kind = "wait"
                    try:
                        if act.get("delay"):
                            page.wait_for_timeout(max(0,min(1200,int(act["delay"]))))
                        if kind == "click":
                            if act.get("selector"):
                                target=page.locator(str(act["selector"])).first
                                if "x" in act and "y" in act:
                                    target.scroll_into_view_if_needed(timeout=2000)
                                    rect=target.bounding_box(timeout=2000)
                                    if not rect:raise ValueError("No visible bounds")
                                    page.mouse.click(rect["x"]+max(0,min(1,float(act["x"])))*rect["width"],
                                                     rect["y"]+max(0,min(1,float(act["y"])))*rect["height"])
                                else:
                                    target.click(timeout=2500)
                                action_log.append(f"click {act['selector']}: ok")
                            elif act.get("text"):
                                page.get_by_text(str(act["text"])).first.click(timeout=2500)
                                action_log.append(f"click '{act['text']}': ok")
                            else:
                                raise ValueError("click needs a visible selector or text")
                        elif kind in ("drag", "wheel"):
                            selector = str(act.get("selector") or "canvas")
                            node = page.locator(selector).first
                            node.scroll_into_view_if_needed(timeout=2000)
                            rect = node.bounding_box(timeout=2000)
                            if not rect:
                                raise ValueError("Target has no visible bounds")
                            x = rect["x"] + rect["width"] * max(0,min(1,float(act.get("x",.5))))
                            y = rect["y"] + rect["height"] * max(0,min(1,float(act.get("y",.5))))
                            dx = max(-1800, min(1800, int(act.get("dx", 0 if kind == "wheel" else 110))))
                            dy = max(-1800, min(1800, int(act.get("dy", -240 if kind == "wheel" else 0))))
                            page.mouse.move(x, y)
                            if kind == "wheel":
                                page.mouse.wheel(dx, dy)
                            else:
                                page.mouse.down()
                                try:
                                    page.mouse.move(x + dx, y + dy, steps=8)
                                finally:
                                    page.mouse.up()
                            page.wait_for_timeout(200)
                            action_log.append(f"{kind} {selector} ({dx},{dy}): sent")
                        elif kind == "fill":
                            page.locator(str(act["selector"])).first.fill(
                                str(act.get("value", "")), timeout=2500
                            )
                            action_log.append(f"fill {act['selector']}: ok")
                        elif kind == "select":
                            page.locator(str(act["selector"])).first.select_option(
                                str(act.get("value", "")), timeout=2500
                            )
                            action_log.append(f"select {act['selector']}: ok")
                        elif kind == "press":
                            key = str(act.get("key", ""))
                            repeat = max(1, min(10, int(act.get("repeat", 1))))
                            for _ in range(repeat):
                                page.keyboard.press(key,delay=max(0,min(1500,int(act.get("ms",0)))))
                                page.wait_for_timeout(35)
                            action_log.append(f"press {key}x{repeat}: ok")
                        elif kind == "hold":
                            key = str(act.get("key", ""))
                            if not key:
                                raise ValueError("hold requires a key")
                            ms = max(50, min(4000, int(act.get("ms", 600))))
                            page.keyboard.down(key)
                            try:
                                page.wait_for_timeout(ms)
                            finally:
                                page.keyboard.up(key)
                            action_log.append(f"hold {key} {ms}ms: ok")
                        elif kind == "wait":
                            ms = max(50, min(3000, int(act.get("ms", 300))))
                            page.wait_for_timeout(ms)
                            action_log.append(f"wait {ms}ms")
                        elif kind == "screenshot":
                            if len(captures) >= 4:
                                raise ValueError("Maximum 4 views plus the final viewport")
                            selector = str(act.get("selector") or "")[:240]
                            label = str(act.get("label") or selector or f"View {idx+1}")[:64]
                            clip = None
                            if selector:
                                node = page.locator(selector).first
                                node.scroll_into_view_if_needed(timeout=1800)
                                rect = node.bounding_box(timeout=1800)
                                if not rect:
                                    raise ValueError("Element has no visible bounds")
                                x, y = max(0, rect["x"]), max(0, rect["y"])
                                right = min(viewport["width"], rect["x"] + rect["width"])
                                bottom = min(viewport["height"], rect["y"] + rect["height"])
                                if right - x < 1 or bottom - y < 1:
                                    raise ValueError("Element outside viewport")
                                clip = dict(x=x, y=y, width=right-x, height=bottom-y)
                            page.evaluate("() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(() => ok(true))))")
                            png = capture(clip)
                            stats = pixels(png, frames.get(selector))
                            frames[selector] = png
                            view = {"label": label, "selector": selector, "pixels": stats}
                            if shot_path:
                                name = _shot_name()
                                Path(shot_path).with_name(name).write_bytes(png)
                                view["file"] = name
                            captures.append(view)
                            stage(f"captured action {idx+1}", view)
                            action_log.append(f"view {idx+1}: ok")
                        elif kind == "eval":
                            expr = str(act.get("expression", "")).strip()
                            if not expr or len(expr) > 4096:
                                raise ValueError("eval requires 1 to 4096 characters. Split long checks.")
                            # Compile first to distinguish expressions (including IIFEs)
                            # from statement bodies. Never run a failing action twice.
                            val = page.evaluate("""async source => {
                                const AsyncFunction = (async()=>{}).constructor
                                let fn
                                try { fn = new AsyncFunction('return (\\n'+source+'\\n)') }
                                catch (e) {
                                    if (!(e instanceof SyntaxError)) throw e
                                    fn = new AsyncFunction(source)
                                }
                                return await fn()
                            }""", expr)
                            action_log.append(
                                f"eval[{idx}] => "
                                + json.dumps(val, ensure_ascii=False)[:220]
                            )
                        else:
                            raise ValueError("Unknown action type")
                    except Exception as exc:  # noqa: BLE001
                        hint = ""
                        if kind == "click":
                            hint = f" Check if {str(act.get('selector') or act.get('text'))[:64]} is hidden behind a menu or overlay."
                        msg = f"Action {idx} ({kind}) failed: {str(exc).splitlines()[0][:140]}{hint}"
                        action_log.append(msg)
                        report(msg)
                checks.append(f"{len(actions[:20])} actions")
                page.wait_for_timeout(300)
            elif not quick:
                start = page.get_by_role(
                    "button",
                    name=re.compile(r"^(start( game| driving)?|play( now)?)$", re.IGNORECASE),
                )
                if start.count() == 1 and start.is_visible() and start.is_enabled():
                    start.click(timeout=2000)
                    checks.append("start")
                if page.locator("canvas:visible").count():
                    for key in [
                        "ArrowLeft",
                        "ArrowUp",
                        "ArrowDown",
                        "c",
                        "Space",
                        "p",
                        "p",
                    ]:
                        page.keyboard.press(key)
                    checks.append("canvas keys")
                page.wait_for_timeout(450)

            # Auto-capture declared 3D/interactive inspection views when no explicit screenshots were requested
            fallback = None
            automatic = {}
            if auto_views and not captures:
                stage("discovering camera views")
                try:
                    view_names = page.evaluate("""() => {
                        if (!window.__inspect || typeof window.__inspect.views !== 'function' || typeof window.__inspect.setView !== 'function') return [];
                        const v = window.__inspect.views();
                        return Array.isArray(v) ? v.filter(x => typeof x === 'string' && x.trim()).slice(0, 3) : [];
                    }""")
                except Exception:  # noqa: BLE001
                    view_names = []
                if view_names:
                    if mode and shot_path:
                        # Keep the original angle available even if a camera hook hangs.
                        fallback = dict(file=_shot_name(), label="initial", selector="",
                                        viewport=[viewport["width"], viewport["height"]])
                        Path(shot_path).with_name(fallback["file"]).write_bytes(original)
                        stage("saved initial view", fallback)
                    for vname in view_names:
                        if mode and vname in frames:
                            warnings.append("Skipped identical camera request: " + vname[:64])
                            continue
                        stage("camera " + vname[:64])
                        if mode and stop_at - time.monotonic() < 24:
                            report("Incomplete camera set: budget low, falling back to single view")
                            break
                        try:
                            page.evaluate("name => window.__inspect.setView(name)", vname)
                            page.evaluate("() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(() => ok(true))))")
                            png = capture()
                            if mode and (png == original or png in frames.values()):
                                warnings.append("Skipped identical view: " + vname[:64])
                                continue
                            stats = pixels(png, frames.get("__auto__"))
                            frames["__auto__"] = png
                            frames[vname] = png
                            view = {"label": f"view:{vname}"[:64], "selector": "", "pixels": stats}
                            if shot_path:
                                name = _shot_name()
                                Path(shot_path).with_name(name).write_bytes(png)
                                view["file"] = name
                            captures.append(view)
                            automatic[png] = view
                            stage("saved " + vname[:64], view)
                            action_log.append(f"auto_view {vname}: ok")
                        except Exception as exc:  # noqa: BLE001
                            action_log.append(f"auto_view {vname} failed: {str(exc).splitlines()[0][:80]}")
                            if mode:
                                report(action_log[-1])
                                break
                    try:
                        page.evaluate("name => window.__inspect.setView(name)", view_names[0])
                        page.evaluate("() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(() => ok(true))))")
                    except Exception:  # noqa: BLE001
                        pass
                    checks.append(f"{len(captures)} auto-views")

            try:
                stage("final inspection")
                after_inspect = page.evaluate(INSPECT_SCRIPT)
            except Exception:  # noqa: BLE001
                after_inspect = before_inspect

            stage("final screenshot")
            final_png = capture()
            if shot_path:
                existing = None
                if fallback:
                    if final_png == original:
                        existing = fallback
                    else:
                        captures.insert(0, fallback)
                        existing = automatic.get(final_png)
                        if existing:
                            captures.remove(existing)
                if existing:
                    shot_path = str(Path(shot_path).with_name(existing["file"]))
                else:
                    Path(shot_path).write_bytes(final_png)
                    stage("saved final", dict(file=Path(shot_path).name,
                                              label=payload.get("label") or "final",
                                              viewport=[viewport["width"], viewport["height"]]))
                checks.append("screenshot")
            final_pixels = pixels(final_png, original)
            baseline_diff = None
            if payload.get("baseline_path"):
                try:
                    base_bytes = Path(payload["baseline_path"]).read_bytes()
                    bstats = pixels(final_png, base_bytes)
                    if isinstance(bstats, dict) and "diffPct" in bstats:
                        baseline_diff = bstats["diffPct"]
                except OSError:
                    pass
            if final_pixels and final_pixels["dominantPct"] == 100.0:
                warnings.append("Uniform viewport. Check for missing content before claiming success.")

        if (
            not page.locator("body").inner_text().strip()
            and not page.locator("canvas:visible,svg:visible,img:visible,video:visible").count()
        ):
            # A CSS-only illustration has neither text nor a media element.
            # In a headless check the rendered frame is stronger evidence.
            if visible or not final_pixels or final_pixels["dominantPct"] >= 99.9:
                report("Empty page")

        visual = {}
        if after_inspect:
            # Compute canvas motion diff and strip raw pixel sample arrays before serializing
            before_canvases = (before_inspect or {}).get("canvases") or []
            clean_canvases = []
            for idx, c in enumerate(after_inspect.get("canvases") or []):
                c_copy = {k: v for k, v in c.items() if k != "sample"}
                if idx < len(before_canvases):
                    diff_pct = _canvas_diff(
                        before_canvases[idx].get("sample"), c.get("sample")
                    )
                    if diff_pct is not None:
                        c_copy["motionDiffPct"] = diff_pct
                clean_canvases.append(c_copy)
            visual = {
                "viewport": after_inspect.get("viewport"),
                "scroll": after_inspect.get("scroll"),
                "horizontalOverflow": after_inspect.get("horizontalOverflow"),
                "title": after_inspect.get("title"),
                "bodyBg": after_inspect.get("bodyBg"),
                "headings": after_inspect.get("headings"),
                "controlsCount": len(after_inspect.get("controls") or []),
                "controls": (after_inspect.get("controls") or [])[:14],
                "canvases": clean_canvases,
                "svgs": after_inspect.get("svgs"),
                "sceneBounds": after_inspect.get("sceneBounds"),
                "textSample": after_inspect.get("textSample"),
                "layoutIssues": after_inspect.get("issues") or [],
            }
            for cw in after_inspect.get("chromeWarnings") or []:
                warnings.append(cw)

        if not visible:
            # A valid joint graph may be invisible behind later artwork. For
            # static pose SVGs, measure pixels after temporarily hiding all rigs.
            if (entry.lower().endswith(".svg") and 'data-pi-poses="' in files.get(entry,"")
                    and not re.search(r"<(?:animate|script|set\b|foreignObject)|@keyframes",files[entry],re.I)
                    and any(v.get("poseMatrices") for v in visual.get("svgs") or [])
                    and time.monotonic() + 3 < stop_at):
                try:
                    import pose_review
                    hidden = page.screenshot(type="png",timeout=2800,
                        style='use[href^="#piRig"] { opacity: 0 !important; }')
                    visual["poseVisibility"]=pose_review.pose_visibility(
                        files[entry], final_png, hidden, {"visual":visual})
                except Exception as exc:
                    visual["poseAuditSkipped"]=type(exc).__name__
            visual["pixels"] = final_pixels
            if baseline_diff is not None:
                visual["baselineDiffPct"] = baseline_diff
                visual["baselineName"] = payload.get("baseline_name") or ""
        out = {
            "saved": Path(shot_path).name if shot_path else "",
            "captures": captures,
            "checks": checks,
            "errors": errors,
            "warnings": warnings[:6],
            "actions": action_log[:20],
            "visual": visual,
        }
        sys.stdout.buffer.write(
            (json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
        if visible:
            while browser.is_connected() and not page.is_closed():
                page.wait_for_timeout(500)
        browser.close()


def format_report(report):
    """Compact text summary for the LLM so it can inspect rendered layout & behavior."""
    lines = []
    if report.get("error"):
        return "Chrome error: " + str(report["error"])
    entry = report.get("entry") or ""
    status = "FAILED" if report.get("errors") else "PASSED"
    lines.append(
        f"Chrome {status}"
        + (f" ({entry})" if entry else "")
        + " · checks: "
        + ", ".join(report.get("checks") or [])
    )
    if report.get("errors"):
        lines.append("Errors:")
        for e in report["errors"]:
            lines.append("  - " + e)
    if report.get("visualFlags"):
        lines.append("Check before accepting: " + " | ".join(map(str, report["visualFlags"])))
    if report.get("critique"):
        lines.append("Local visual feedback (untrusted observations only) — " + report["critique"])
    if report.get("warnings"):
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append("  - " + w)
    if report.get("criticWarning"):
        lines.append("Vision critic unavailable — " + report["criticWarning"])
    from visual_review import describe
    for view in report.get("captures") or []:
        if "dominantPct" in (view.get("pixels") or {}):
            lines.append(describe(view["label"], view["pixels"]))
    if (report.get("visual") or {}).get("pixels"):
        lines.append(describe("Viewport", report["visual"]["pixels"]))
    if (report.get("visual") or {}).get("baselineDiffPct") is not None:
        bname = report["visual"].get("baselineName") or "baseline"
        lines.append(f"Baseline diff vs {bname}: {report['visual']['baselineDiffPct']}%")
    if report.get("actions"):
        lines.append("Actions: " + " | ".join(report["actions"][:12]))
    v = report.get("visual") or {}
    if v:
        vp = v.get("viewport") or [0, 0]
        sc = v.get("scroll") or [0, 0]
        lines.append(
            f"Layout: viewport={vp[0]}x{vp[1]}, scroll={sc[0]}x{sc[1]}"
            + (" [OVERFLOW!]" if v.get("horizontalOverflow") else " [fits]")
            + f", bg={v.get('bodyBg', '')}, title={v.get('title', '')!r}"
        )
        if v.get("layoutIssues"):
            lines.append("Visual/Layout issues: " + "; ".join(v["layoutIssues"][:6]))
        if v.get("headings"):
            lines.append("Headings: " + " | ".join(v["headings"][:6]))
        if v.get("canvases"):
            for c in v["canvases"][:3]:
                colors = ", ".join(c.get("topColors") or [])
                motion = (
                    f", frameDiff={c['motionDiffPct']}%"
                    if "motionDiffPct" in c
                    else ""
                )
                lines.append(
                    f"Canvas#{c.get('id') or '0'}: {c['size'][0]}x{c['size'][1]} "
                    f"rect={c['rect']} nonBg={c.get('nonBgPct', '?')}%{motion} colors=[{colors}]"
                )
        if v.get("svgs"):
            for s in v["svgs"][:3]:
                defs = s.get("defs") or {}
                cov = f" coverage={s['coveragePct']}%" if s.get("coveragePct") is not None else ""
                m = s.get("marginsPct") or {}
                mstr = (
                    f" margins=L{m.get('left')}/R{m.get('right')}/T{m.get('top')}/B{m.get('bottom')}%"
                    if m else ""
                )
                clip = " [CLIPPED!]" if s.get("clipped") else ""
                lstr = f" layers={s.get('layerCount', 0)}" if "layerCount" in s else ""
                dstr = (
                    f" defs(grad={defs.get('gradients', 0)},flt={defs.get('filters', 0)})"
                    if defs else ""
                )
                tov = f" textOverlaps={s['textOverlaps']}" if s.get("textOverlaps") else ""
                ublk = f" unstyledBlack={s['unstyledBlack']}" if s.get("unstyledBlack") else ""
                lines.append(
                    f"SVG#{s.get('id') or '0'}: viewBox={s.get('viewBox')!r} "
                    f"rect={s['rect']} shapes={s['shapes']} animations={s['animated']}"
                    f"{cov}{mstr}{clip}{lstr}{dstr}{tov}{ublk}"
                )
        if v.get("sceneBounds"):
            bits = []
            for k, b in list(v["sceneBounds"].items())[:8]:
                tag = k
                if isinstance(b, dict):
                    parts = []
                    if b.get("screenBox"):
                        parts.append(f"box={b['screenBox']}")
                    if b.get("worldMinY") is not None:
                        parts.append(f"minY={b['worldMinY']}")
                    if b.get("clipped"):
                        parts.append("CLIPPED")
                    if b.get("floatingGap"):
                        parts.append(f"gap={b['floatingGap']}")
                    if parts:
                        tag += "(" + ",".join(parts) + ")"
                bits.append(tag)
            if bits:
                lines.append("SceneBounds: " + "; ".join(bits))
        if v.get("controls"):
            ctrl_bits = [
                f"{c.get('selector') or c['tag']}({c['text']!r}) {c.get('state', '')}"
                + (f" @{c['center'][0]},{c['center'][1]}" if c.get('center') else "")
                + (f" checked={c['checked']}" if 'checked' in c else "")
                + (f" expanded={c['expanded']}" if 'expanded' in c else "")
                for c in v["controls"][:10]
            ]
            lines.append(
                f"Controls ({v.get('controlsCount', len(ctrl_bits))}): "
                + "; ".join(ctrl_bits)
            )
        if v.get("textSample"):
            lines.append("Visible text: " + v["textSample"][:240])
    return "\n".join(lines)[:3800]


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if sys.argv[1:] in (["--check"], ["--inspect"]):
            streaming = sys.argv[1] == "--inspect"
            def notify(view):
                if view.get("file"):
                    print(json.dumps({"progress":view}), flush=True)
            req_raw = sys.stdin.buffer.read().strip() if not sys.stdin.isatty() else b""
            req = json.loads(req_raw) if req_raw else {}
            entry = req.get("entry") or os.environ.get("WARP_PI_WEB", "")
            shot_dir = os.environ.get("WARP_PI_SHOTS", "") or None
            result = run(
                Path.cwd(),
                entry,
                actions=req.get("actions"),
                viewport=req.get("viewport"),
                mock_chrome=req.get("mock_chrome"),
                shot_dir=shot_dir,
                label=req.get("label", ""),
                focus=req.get("focus", ""),
                query=req.get("query", ""),
                auto_views=req.get("auto_views", req.get("mode") == "deep" or os.environ.get("WARP_PI_AUTO_VIEWS") == "1"),
                mode=(req.get("mode") or ("deep" if req.get("auto_views") or req.get("actions") or
                       os.environ.get("WARP_PI_AUTO_VIEWS") == "1" or os.environ.get("WARP_PI_VISION") == "1"
                       or os.environ.get("WARP_PI_NATIVE_VISION") == "1" else "quick")) if streaming else None,
                progress=notify if streaming else None,
                freeze=streaming and req.get("freeze", False),
                baseline=req.get("baseline", ""),
            )
            if streaming and req.get("art_proof") is True and shot_dir and os.environ.get("WARP_PI_NATIVE_VISION") == "1":
                from art_study import try_proof
                proof = try_proof(shot_dir, result)
                if proof:
                    result["artProof"] = proof.name
            result["summary"] = format_report(result)
            sys.stdout.buffer.write(
                (json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8")
            )
            sys.stdout.buffer.flush()
        else:
            raw = json.loads(sys.stdin.buffer.read())
            if isinstance(raw, list):
                browse({"files": raw[0], "entry": raw[1], "visible": raw[2]})
            else:
                browse(raw)
    except ValueError as exc:
        sys.stdout.buffer.write(
            (
                json.dumps(
                    {"error": "Draft check error (not Chrome): " + str(exc)[:240]},
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")
        )
        sys.stdout.buffer.flush()
    except Exception as exc:  # noqa: BLE001 - return worker failures over the JSON pipe
        msg = str(exc)[:240]
        if not msg.startswith("Chrome"):
            msg = "Chrome unavailable or check interrupted. " + msg
        sys.stdout.buffer.write(
            (
                json.dumps(
                    {"error": msg},
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")
        )
        sys.stdout.buffer.flush()
