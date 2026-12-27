/* WarpDrive61 Chat Mode Inline Visuals, Desmos Plotter, Graphviz/SVG, Rich Math & Python Lab
 * Zero external CDNs · Works in Browser (window.warpChatVisuals) & Node (module.exports)
 * XSS-safe DOM construction · Supports all 6 WarpDrive61 themes via CSS custom properties
 */
;(function (root) {
  'use strict'

  const LIGHT_THEMES = new Set(['paper', 'sage', 'clay'])
  const CHART_LANGS = new Set(['chart', 'plot'])
  const DOT_LANGS = new Set(['dot', 'graphviz'])
  const PY_LANGS = new Set(['python', 'py'])

  /* ---------- Utilities ---------- */

  function escapeXml(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;')
  }

  function escapeHtml(s) {
    return escapeXml(s)
  }

  function formatNum(v, precision = 3) {
    const n = Number(v)
    if (!Number.isFinite(n)) return '—'
    const abs = Math.abs(n)
    if (abs === 0) return '0'
    if (abs >= 1e6 || (abs < 1e-3 && abs > 0)) return n.toExponential(2)
    if (abs >= 1000) return n.toLocaleString('en-US', { maximumFractionDigits: 1 })
    if (Number.isInteger(n)) return String(n)
    const s = n.toFixed(precision)
    return s.replace(/(\.\d*?[1-9])0+$/, '$1').replace(/\.0+$/, '')
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v))
  }

  function niceTicks(minVal, maxVal, targetCount = 5) {
    let lo = Number(minVal)
    let hi = Number(maxVal)
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { min: 0, max: 1, step: 0.25, ticks: [0, 0.25, 0.5, 0.75, 1] }
    if (lo === hi) {
      const pad = lo === 0 ? 1 : Math.abs(lo) * 0.2
      lo -= pad
      hi += pad
    }
    if (lo > hi) { const t = lo; lo = hi; hi = t }
    const span = hi - lo
    const rawStep = span / Math.max(1, targetCount)
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)))
    const norm = rawStep / mag
    let step
    if (norm <= 1) step = 1 * mag
    else if (norm <= 2) step = 2 * mag
    else if (norm <= 2.5) step = 2.5 * mag
    else if (norm <= 5) step = 5 * mag
    else step = 10 * mag
    const tickMin = Math.floor(lo / step) * step
    const tickMax = Math.ceil(hi / step) * step
    const ticks = []
    for (let v = tickMin; v <= tickMax + step * 1e-9; v += step) {
      const cleaned = Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12))
      ticks.push(cleaned)
      if (ticks.length > 40) break
    }
    return { min: tickMin, max: tickMax, step, ticks }
  }

  function defaultSeriesPalette(themeColors) {
    const c = themeColors || readThemeColors()
    return [
      c.accent,
      c.link,
      c.series3,
      c.series4,
      c.series5,
      c.series6,
    ]
  }

  function readThemeColors() {
    const isLight = typeof document !== 'undefined' && LIGHT_THEMES.has(document.documentElement?.dataset?.theme || '')
    const fallback = isLight
      ? {
          base: '#f5f7fb',
          panel: '#ffffff',
          raised: '#ffffff',
          line: '#c9d4e3',
          ink: '#19293d',
          muted: '#50647a',
          accent: '#245ec5',
          link: '#6944bc',
          mono: 'Consolas, monospace',
          series3: '#0d7a5f',
          series4: '#b85c1b',
          series5: '#b5315d',
          series6: '#14728a',
          isLight: true,
        }
      : {
          base: '#101318',
          panel: '#181c22',
          raised: '#1c2128',
          line: '#292e35',
          ink: '#f2f4f6',
          muted: '#969da8',
          accent: '#78f5d0',
          link: '#a29bff',
          mono: 'Consolas, monospace',
          series3: '#68b7ff',
          series4: '#ffbe7b',
          series5: '#ff8da6',
          series6: '#a5e075',
          isLight: false,
        }
    if (typeof window === 'undefined' || typeof getComputedStyle !== 'function' || typeof document === 'undefined') {
      return fallback
    }
    try {
      const cs = getComputedStyle(document.documentElement)
      const pick = (names, fb) => {
        for (const n of names) {
          const val = cs.getPropertyValue(n).trim()
          if (val) return val
        }
        return fb
      }
      return {
        ...fallback,
        base: pick(['--base', '--theme-base'], fallback.base),
        panel: pick(['--panel', '--theme-panel'], fallback.panel),
        raised: pick(['--raised'], fallback.raised),
        line: pick(['--line', '--theme-line'], fallback.line),
        ink: pick(['--ink', '--theme-ink'], fallback.ink),
        muted: pick(['--muted', '--theme-muted'], fallback.muted),
        accent: pick(['--accent', '--theme-accent'], fallback.accent),
        link: pick(['--link', '--theme-link'], fallback.link),
        mono: pick(['--mono'], fallback.mono),
      }
    } catch {
      return fallback
    }
  }

  function hexToRgb(color) {
    const s = String(color || '').trim()
    const m3 = s.match(/^#([0-9a-f]{3})$/i)
    if (m3) {
      const h = m3[1]
      return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16)]
    }
    const m6 = s.match(/^#([0-9a-f]{6})$/i)
    if (m6) {
      const h = m6[1]
      return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]
    }
    const mr = s.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i)
    if (mr) return [Number(mr[1]), Number(mr[2]), Number(mr[3])]
    return [120, 245, 208]
  }

  function lerpColor(c1, c2, t) {
    const u = clamp(t, 0, 1)
    const a = hexToRgb(c1)
    const b = hexToRgb(c2)
    const r = Math.round(a[0] + (b[0] - a[0]) * u)
    const g = Math.round(a[1] + (b[1] - a[1]) * u)
    const bl = Math.round(a[2] + (b[2] - a[2]) * u)
    return `rgb(${r},${g},${bl})`
  }

  function luminance(color) {
    const [r, g, b] = hexToRgb(color)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255
  }

  function resolveSvgColorsForExport(svgEl) {
    const clone = svgEl.cloneNode(true)
    const colors = readThemeColors()
    if (!clone.getAttribute('xmlns')) clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
    let raw = new XMLSerializer().serializeToString(clone)
    const map = {
      'var(--accent)': colors.accent,
      'var(--link)': colors.link,
      'var(--ink)': colors.ink,
      'var(--muted)': colors.muted,
      'var(--line)': colors.line,
      'var(--panel)': colors.panel,
      'var(--raised)': colors.raised,
      'var(--base)': colors.base,
      'var(--mono)': colors.mono,
    }
    for (const [k, v] of Object.entries(map)) {
      const esc = k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      raw = raw.replace(new RegExp(esc.replace('\\)', '(?:,\\s*[^)]*)?\\)'), 'g'), v)
    }
    return raw
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    document.body.append(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  function safeFileSlug(title, fallback = 'visual') {
    const s = String(title || fallback).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
    return s.slice(0, 48) || fallback
  }

  function exportSvgAsFile(svgEl, title) {
    const svgStr = resolveSvgColorsForExport(svgEl)
    downloadBlob(new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' }), safeFileSlug(title) + '.svg')
  }

  function exportSvgAsPng(svgEl, title, scale = 2.5) {
    const svgStr = resolveSvgColorsForExport(svgEl)
    const colors = readThemeColors()
    const vb = svgEl.viewBox?.baseVal
    let w = vb && vb.width > 0 ? vb.width : Number(svgEl.getAttribute('width')) || svgEl.getBoundingClientRect().width || 640
    let h = vb && vb.height > 0 ? vb.height : Number(svgEl.getAttribute('height')) || svgEl.getBoundingClientRect().height || 360
    const blob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const img = new Image()
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas')
        canvas.width = Math.max(1, Math.round(w * scale))
        canvas.height = Math.max(1, Math.round(h * scale))
        const ctx = canvas.getContext('2d')
        ctx.fillStyle = colors.panel
        ctx.fillRect(0, 0, canvas.width, canvas.height)
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
        canvas.toBlob(pngBlob => {
          if (pngBlob) downloadBlob(pngBlob, safeFileSlug(title) + '.png')
          URL.revokeObjectURL(url)
        }, 'image/png')
      } catch {
        URL.revokeObjectURL(url)
      }
    }
    img.onerror = () => URL.revokeObjectURL(url)
    img.src = url
  }

  function tableToCsv(tableData) {
    if (!tableData || !Array.isArray(tableData.headers)) return ''
    const q = v => {
      const s = String(v ?? '')
      return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s
    }
    const lines = [tableData.headers.map(q).join(',')]
    for (const row of (tableData.rows || [])) {
      lines.push(row.map(q).join(','))
    }
    return lines.join('\n')
  }

  /* ---------- 1. Safe Recursive-Descent Math Expression Evaluator ---------- */

  const MATH_CONSTANTS = Object.assign(Object.create(null), {
    pi: Math.PI,
    PI: Math.PI,
    e: Math.E,
    E: Math.E,
    tau: Math.PI * 2,
    TAU: Math.PI * 2,
  })

  const MATH_FUNCTIONS = Object.assign(Object.create(null), {
    sin: x => Math.sin(x),
    cos: x => Math.cos(x),
    tan: x => Math.tan(x),
    asin: x => Math.asin(x),
    acos: x => Math.acos(x),
    atan: x => Math.atan(x),
    atan2: (y, x) => Math.atan2(y, x),
    sinh: x => Math.sinh(x),
    cosh: x => Math.cosh(x),
    tanh: x => Math.tanh(x),
    exp: x => Math.exp(x),
    log: x => Math.log(x),
    ln: x => Math.log(x),
    log10: x => Math.log10(x),
    log2: x => Math.log2(x),
    sqrt: x => Math.sqrt(x),
    cbrt: x => Math.cbrt(x),
    abs: x => Math.abs(x),
    floor: x => Math.floor(x),
    ceil: x => Math.ceil(x),
    round: x => Math.round(x),
    sign: x => Math.sign(x),
    min: (...args) => Math.min(...args),
    max: (...args) => Math.max(...args),
    pow: (a, b) => Math.pow(a, b),
  })

  const FORBIDDEN_EXPR_RE = /[;=`'"[\]{}\\|<>@#~!?$:&]/

  function tokenizeMath(expr) {
    if (typeof expr !== 'string') throw new Error('Expression must be a string')
    const raw = expr.trim()
    if (!raw) throw new Error('Empty expression')
    if (raw.length > 400) throw new Error('Expression too long')
    if (FORBIDDEN_EXPR_RE.test(raw)) throw new Error('Forbidden character in expression')
    if (raw.includes('.')) {
      // Allow decimal digits like 3.14, .5, 1.; reject identifier property access like a.b
      if (/[A-Za-z_]\s*\.|\.\s*[A-Za-z_]/.test(raw)) {
        throw new Error('Property access is not allowed')
      }
    }
    const tokens = []
    let i = 0
    while (i < raw.length) {
      const ch = raw[i]
      if (/\s/.test(ch)) { i++; continue }
      if (/[0-9.]/.test(ch)) {
        const m = raw.slice(i).match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/)
        if (!m) throw new Error('Invalid number near: ' + raw.slice(i, i + 10))
        tokens.push({ type: 'num', value: Number(m[0]) })
        i += m[0].length
        continue
      }
      if (/[A-Za-z_]/.test(ch)) {
        const m = raw.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/)
        const id = m[0]
        if (id === 'constructor' || id === 'prototype' || id === '__proto__' || id === 'eval' || id === 'Function' || id === 'window' || id === 'globalThis' || id === 'process') {
          throw new Error('Disallowed identifier: ' + id)
        }
        tokens.push({ type: 'id', value: id })
        i += id.length
        continue
      }
      if ('+-*/^(),'.includes(ch)) {
        tokens.push({ type: ch, value: ch })
        i++
        continue
      }
      throw new Error('Unexpected character: ' + ch)
    }
    return tokens
  }

  function parseMathExpr(expr) {
    const tokens = tokenizeMath(expr)
    let pos = 0

    const peek = () => tokens[pos] || null
    const consume = () => tokens[pos++]

    function parseAddSub(depth) {
      if (depth > 24) throw new Error('Expression nesting too deep')
      let node = parseMulDiv(depth + 1)
      while (peek() && (peek().type === '+' || peek().type === '-')) {
        const op = consume().type
        const right = parseMulDiv(depth + 1)
        node = { kind: 'bin', op, left: node, right }
      }
      return node
    }

    function startsImplicitFactor(tok) {
      if (!tok) return false
      return tok.type === 'id' || tok.type === '(' || tok.type === 'num'
    }

    function parseMulDiv(depth) {
      if (depth > 24) throw new Error('Expression nesting too deep')
      let node = parseUnary(depth + 1)
      while (peek()) {
        const tok = peek()
        if (tok.type === '*' || tok.type === '/') {
          consume()
          const right = parseUnary(depth + 1)
          node = { kind: 'bin', op: tok.type, left: node, right }
        } else if (startsImplicitFactor(tok)) {
          // Implicit multiplication e.g. 2x, 3sin(x), (x+1)(x-1)
          const right = parseUnary(depth + 1)
          node = { kind: 'bin', op: '*', left: node, right }
        } else {
          break
        }
      }
      return node
    }

    function parseUnary(depth) {
      if (depth > 24) throw new Error('Expression nesting too deep')
      if (peek() && (peek().type === '+' || peek().type === '-')) {
        const op = consume().type
        const arg = parseUnary(depth + 1)
        return op === '-' ? { kind: 'neg', arg } : arg
      }
      return parsePower(depth + 1)
    }

    function parsePower(depth) {
      if (depth > 24) throw new Error('Expression nesting too deep')
      const base = parseAtom(depth + 1)
      if (peek() && peek().type === '^') {
        consume()
        const exp = parseUnary(depth + 1)
        return { kind: 'bin', op: '^', left: base, right: exp }
      }
      return base
    }

    function parseAtom(depth) {
      if (depth > 24) throw new Error('Expression nesting too deep')
      const tok = peek()
      if (!tok) throw new Error('Unexpected end of expression')
      if (tok.type === 'num') {
        consume()
        return { kind: 'num', value: tok.value }
      }
      if (tok.type === 'id') {
        consume()
        if (peek() && peek().type === '(') {
          if (!Object.prototype.hasOwnProperty.call(MATH_FUNCTIONS, tok.value)) {
            throw new Error('Unknown function: ' + tok.value)
          }
          consume() // '('
          const args = []
          if (peek() && peek().type !== ')') {
            args.push(parseAddSub(depth + 1))
            while (peek() && peek().type === ',') {
              consume()
              args.push(parseAddSub(depth + 1))
              if (args.length > 8) throw new Error('Too many function arguments')
            }
          }
          if (!peek() || peek().type !== ')') throw new Error('Missing closing parenthesis')
          consume()
          return { kind: 'call', fn: tok.value, args }
        }
        return { kind: 'var', name: tok.value }
      }
      if (tok.type === '(') {
        consume()
        const inner = parseAddSub(depth + 1)
        if (!peek() || peek().type !== ')') throw new Error('Missing closing parenthesis')
        consume()
        return inner
      }
      throw new Error('Unexpected token: ' + tok.value)
    }

    const ast = parseAddSub(0)
    if (pos < tokens.length) {
      throw new Error('Unexpected trailing token: ' + tokens[pos].value)
    }
    return ast
  }

  function evalAst(node, scope) {
    switch (node.kind) {
      case 'num':
        return node.value
      case 'var':
        if (scope && Object.prototype.hasOwnProperty.call(scope, node.name)) {
          return Number(scope[node.name])
        }
        if (Object.prototype.hasOwnProperty.call(MATH_CONSTANTS, node.name)) {
          return MATH_CONSTANTS[node.name]
        }
        throw new Error('Unknown variable: ' + node.name)
      case 'neg':
        return -evalAst(node.arg, scope)
      case 'bin': {
        const l = evalAst(node.left, scope)
        const r = evalAst(node.right, scope)
        if (node.op === '+') return l + r
        if (node.op === '-') return l - r
        if (node.op === '*') return l * r
        if (node.op === '/') return l / r
        if (node.op === '^') return Math.pow(l, r)
        return NaN
      }
      case 'call': {
        const fn = MATH_FUNCTIONS[node.fn]
        if (!fn) throw new Error('Unknown function: ' + node.fn)
        const vals = node.args.map(a => evalAst(a, scope))
        return fn(...vals)
      }
      default:
        return NaN
    }
  }

  function compileMathExpr(expr) {
    const ast = parseMathExpr(expr)
    return scope => evalAst(ast, scope)
  }

  function evalMathExpr(expr, scope = {}) {
    return evalAst(parseMathExpr(expr), scope)
  }

  /* ---------- 2. Safe SVG Sanitizer ---------- */

  const FORBIDDEN_SVG_TAGS = new Set([
    'script', 'foreignobject', 'iframe', 'object', 'embed', 'link', 'meta', 'base', 'audio', 'video', 'form', 'input', 'textarea', 'button',
  ])

  function isSafeHref(val) {
    const s = String(val || '').trim()
    if (!s) return true
    if (s.startsWith('#')) return true
    if (/^data:image\/(png|jpe?g|webp|gif);base64,[A-Za-z0-9+/=\s]+$/i.test(s)) return true
    return false
  }

  function sanitizeStyleValue(val) {
    return String(val || '')
      .replace(/expression\s*\([^)]*\)/gi, '')
      .replace(/url\s*\(\s*['"]?\s*(?!#)[^)]*\)/gi, '')
      .replace(/@import[^;]*;?/gi, '')
  }

  function sanitizeSvgNode(rootNode) {
    if (!rootNode) return null
    const walk = node => {
      if (!node || !node.children) return
      const kids = Array.from(node.children)
      for (const el of kids) {
        const tag = String(el.tagName || '').toLowerCase()
        if (FORBIDDEN_SVG_TAGS.has(tag)) {
          el.remove()
          continue
        }
        const attrs = Array.from(el.attributes || [])
        for (const attr of attrs) {
          const name = String(attr.name || '').toLowerCase()
          const val = String(attr.value || '')
          if (name.startsWith('on')) {
            el.removeAttribute(attr.name)
            continue
          }
          if (name === 'href' || name === 'xlink:href' || name === 'formaction' || name === 'action') {
            if (!isSafeHref(val)) el.removeAttribute(attr.name)
            continue
          }
          if (name === 'attributename' && /^on/i.test(val.trim())) {
            el.remove()
            break
          }
          if (name === 'values' || name === 'to' || name === 'from') {
            if (/javascript:|vbscript:|data:text\/html/i.test(val)) {
              el.removeAttribute(attr.name)
            }
          }
          if (name === 'style') {
            const clean = sanitizeStyleValue(val)
            if (clean !== val) el.setAttribute(attr.name, clean)
          }
        }
        if (el.parentNode) walk(el)
      }
    }
    const rootTag = String(rootNode.tagName || '').toLowerCase()
    if (FORBIDDEN_SVG_TAGS.has(rootTag)) return null
    // Also clean root attributes
    for (const attr of Array.from(rootNode.attributes || [])) {
      const name = String(attr.name || '').toLowerCase()
      if (name.startsWith('on')) rootNode.removeAttribute(attr.name)
      if ((name === 'href' || name === 'xlink:href') && !isSafeHref(attr.value)) {
        rootNode.removeAttribute(attr.name)
      }
      if (name === 'style') {
        rootNode.setAttribute(attr.name, sanitizeStyleValue(attr.value))
      }
    }
    walk(rootNode)
    return rootNode
  }

  function ensureSvgXmlns(raw) {
    const s = String(raw || '').trim()
    if (!s) return ''
    return s.replace(/^<svg\b([^>]*)>/i, (full, attrs) => {
      if (/\bxmlns\s*=/i.test(attrs)) return full
      return `<svg xmlns="http://www.w3.org/2000/svg"${attrs}>`
    })
  }

  function sanitizeSvgString(svgText) {
    const raw = ensureSvgXmlns(svgText)
    if (!raw) return ''
    if (typeof DOMParser !== 'undefined') {
      try {
        const doc = new DOMParser().parseFromString(raw, 'image/svg+xml')
        const svgEl = doc.documentElement
        if (!svgEl || svgEl.tagName.toLowerCase() === 'parsererror' || doc.querySelector('parsererror')) {
          return ''
        }
        if (svgEl.tagName.toLowerCase() !== 'svg') return ''
        const clean = sanitizeSvgNode(svgEl)
        if (!clean) return ''
        return new XMLSerializer().serializeToString(clean)
      } catch {
        return ''
      }
    }
    // Pure deterministic fallback for Node unit tests (no DOMParser)
    let out = raw
    for (const tag of FORBIDDEN_SVG_TAGS) {
      out = out.replace(new RegExp(`<${tag}\\b[^>]*>[\\s\\S]*?<\\/${tag}>`, 'gi'), '')
      out = out.replace(new RegExp(`<${tag}\\b[^>]*\\/?>`, 'gi'), '')
    }
    out = out.replace(/\s+on[a-z0-9_-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    out = out.replace(/\s+(?:xlink:)?href\s*=\s*(?:"\s*(?:javascript|vbscript|data:text\/html|data:image\/svg)[^"]*"|'\s*(?:javascript|vbscript|data:text\/html|data:image\/svg)[^']*')/gi, '')
    out = out.replace(/javascript\s*:/gi, '')
    return out
  }

  function parseSvgElementSafe(svgText) {
    if (typeof DOMParser === 'undefined') return null
    const raw = ensureSvgXmlns(svgText)
    if (!raw) return null
    try {
      const doc = new DOMParser().parseFromString(raw, 'image/svg+xml')
      const el = doc.documentElement
      if (!el || el.tagName.toLowerCase() !== 'svg' || doc.querySelector('parsererror')) return null
      const clean = sanitizeSvgNode(el)
      if (!clean) return null
      return document.importNode(clean, true)
    } catch {
      return null
    }
  }

  /* ---------- 3. Zero-CDN Interactive Inline Chart Engine ---------- */

  function normalizeChartType(rawType) {
    const t = String(rawType || 'line').trim().toLowerCase().replace(/[\s-]+/g, '_')
    const aliases = {
      groupedbar: 'grouped_bar',
      stackedbar: 'stacked_bar',
      error_bar: 'errorbar',
      errorbars: 'errorbar',
      spider: 'radar',
      matrix: 'heatmap',
      heat_map: 'heatmap',
      func: 'function',
      fn: 'function',
      math: 'function',
      desmos: 'function',
      curve: 'function',
    }
    return aliases[t] || t
  }

  function normalizeChartSpec(input) {
    const spec = typeof input === 'string' ? JSON.parse(input) : input
    if (!spec || typeof spec !== 'object') throw new Error('Chart spec must be a JSON object')
    return spec
  }

  function normalizeSeriesList(spec, palette) {
    if (Array.isArray(spec.series) && spec.series.length) {
      return spec.series.map((s, i) => ({
        label: String(s.label || s.name || `Series ${i + 1}`),
        values: Array.isArray(s.values) ? s.values : (Array.isArray(s.data) ? s.data : (Array.isArray(s.y) ? s.y : [])),
        x: Array.isArray(s.x) ? s.x : null,
        y: Array.isArray(s.y) ? s.y : null,
        yErr: s.yErr ?? s.yerr ?? s.err ?? s.error ?? null,
        expr: s.expr || s.fn || s.formula || null,
        color: s.color || palette[i % palette.length],
        dashed: !!s.dashed,
      }))
    }
    if (spec.expr || spec.fn || spec.formula) {
      return [{
        label: String(spec.label || spec.expr || spec.fn || spec.formula),
        expr: spec.expr || spec.fn || spec.formula,
        color: spec.color || palette[0],
        dashed: !!spec.dashed,
        values: [],
      }]
    }
    if (Array.isArray(spec.values) || Array.isArray(spec.data) || Array.isArray(spec.y)) {
      return [{
        label: String(spec.yLabel || spec.label || 'Value'),
        values: Array.isArray(spec.values) ? spec.values : (Array.isArray(spec.data) ? spec.data : spec.y),
        x: Array.isArray(spec.x) ? spec.x : null,
        y: Array.isArray(spec.y) ? spec.y : null,
        yErr: spec.yErr ?? spec.yerr ?? spec.err ?? spec.error ?? null,
        color: spec.color || palette[0],
        dashed: false,
      }]
    }
    return []
  }

  function parseNumericPairList(s, fallbackX) {
    const pts = []
    const vals = s.values || []
    for (let i = 0; i < vals.length; i++) {
      const item = vals[i]
      if (item && typeof item === 'object' && !Array.isArray(item)) {
        const xv = Number(item.x ?? (fallbackX ? fallbackX[i] : i))
        const yv = Number(item.y ?? item.value ?? item.v)
        const err = item.yErr ?? item.err ?? (Array.isArray(s.yErr) ? s.yErr[i] : (typeof s.yErr === 'number' ? s.yErr : null))
        if (Number.isFinite(xv) && Number.isFinite(yv)) pts.push({ x: xv, y: yv, err, rawX: item.x ?? (fallbackX ? fallbackX[i] : i) })
      } else if (Array.isArray(item) && item.length >= 2) {
        const xv = Number(item[0])
        const yv = Number(item[1])
        if (Number.isFinite(xv) && Number.isFinite(yv)) pts.push({ x: xv, y: yv, err: null, rawX: item[0] })
      } else {
        const xv = s.x ? Number(s.x[i]) : (fallbackX && Number.isFinite(Number(fallbackX[i])) ? Number(fallbackX[i]) : i)
        const yv = Number(item)
        const err = Array.isArray(s.yErr) ? s.yErr[i] : (typeof s.yErr === 'number' ? s.yErr : null)
        if (Number.isFinite(yv)) pts.push({ x: Number.isFinite(xv) ? xv : i, y: yv, err, rawX: fallbackX ? fallbackX[i] : i })
      }
    }
    return pts
  }

  function buildChartSvg(specInput, opts = {}) {
    const spec = normalizeChartSpec(specInput)
    const type = normalizeChartType(spec.type)
    const colors = opts.colors || readThemeColors()
    const palette = defaultSeriesPalette(colors)
    const title = spec.title ? String(spec.title) : ''
    const subtitle = spec.subtitle ? String(spec.subtitle) : ''
    const xLabel = spec.xLabel ? String(spec.xLabel) : ''
    const yLabel = spec.yLabel ? String(spec.yLabel) : ''
    const W = clamp(Number(spec.width) || 640, 320, 960)
    const H = clamp(Number(spec.height) || (type === 'radar' ? 370 : type === 'heatmap' ? 340 : 320), 220, 620)
    const warnings = []
    const hoverItems = []
    let tableData = null

    const pad = { top: 24, right: 24, bottom: xLabel ? 50 : 36, left: yLabel ? 64 : 52 }
    const innerW = W - pad.left - pad.right
    const innerH = H - pad.top - pad.bottom

    const svgStyle = `font-family: 'Segoe UI', system-ui, sans-serif; color: ${escapeXml(colors.ink)};`
    const parts = []
    let legend = []

    const pushAxisLabels = () => {
      if (xLabel) {
        parts.push(`<text x="${pad.left + innerW / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(xLabel)}</text>`)
      }
      if (yLabel) {
        parts.push(`<text x="16" y="${pad.top + innerH / 2}" text-anchor="middle" font-size="11.5" fill="var(--muted, ${escapeXml(colors.muted)})" transform="rotate(-90 16 ${pad.top + innerH / 2})">${escapeXml(yLabel)}</text>`)
      }
    }

    if (type === 'function') {
      const domain = Array.isArray(spec.domain) && spec.domain.length === 2 ? [Number(spec.domain[0]), Number(spec.domain[1])] : [-10, 10]
      const xmin = Number.isFinite(domain[0]) ? domain[0] : -10
      const xmax = Number.isFinite(domain[1]) && domain[1] > xmin ? domain[1] : xmin + 10
      const samples = clamp(Math.round(Number(spec.samples) || 260), 40, 800)
      const paramsList = Array.isArray(spec.params)
        ? spec.params.map((p, idx) => ({
            name: String(p.name || `p${idx + 1}`).replace(/[^A-Za-z0-9_]/g, '') || `p${idx + 1}`,
            label: String(p.label || p.name || `p${idx + 1}`),
            min: Number.isFinite(Number(p.min)) ? Number(p.min) : -5,
            max: Number.isFinite(Number(p.max)) ? Number(p.max) : 5,
            step: Number.isFinite(Number(p.step)) && Number(p.step) > 0 ? Number(p.step) : 0.1,
            value: Number.isFinite(Number(p.value)) ? Number(p.value) : 1,
          }))
        : []

      const scopeBase = Object.create(null)
      for (const p of paramsList) {
        scopeBase[p.name] = opts.params && Object.prototype.hasOwnProperty.call(opts.params, p.name)
          ? Number(opts.params[p.name])
          : p.value
      }

      const seriesList = normalizeSeriesList(spec, palette).filter(s => s.expr)
      if (!seriesList.length) throw new Error('Function chart requires "expr" or "series[].expr"')

      const sampled = seriesList.map(s => {
        let fn
        try {
          fn = compileMathExpr(s.expr)
        } catch (err) {
          warnings.push(`${s.label}: ${err.message}`)
          return { ...s, pts: [] }
        }
        const pts = []
        for (let i = 0; i <= samples; i++) {
          const xv = xmin + ((xmax - xmin) * i) / samples
          let yv = NaN
          try {
            yv = fn({ ...scopeBase, x: xv })
          } catch {
            yv = NaN
          }
          if (typeof yv === 'number' && Number.isFinite(yv) && Math.abs(yv) < 1e9) {
            pts.push({ x: xv, y: yv })
          } else {
            pts.push({ x: xv, y: NaN })
          }
        }
        return { ...s, pts }
      })

      let ylo = Infinity
      let yhi = -Infinity
      for (const s of sampled) {
        for (const p of s.pts) {
          if (Number.isFinite(p.y)) {
            if (p.y < ylo) ylo = p.y
            if (p.y > yhi) yhi = p.y
          }
        }
      }
      if (Array.isArray(spec.yDomain) && spec.yDomain.length === 2 && Number.isFinite(Number(spec.yDomain[0])) && Number.isFinite(Number(spec.yDomain[1]))) {
        ylo = Number(spec.yDomain[0])
        yhi = Number(spec.yDomain[1])
      } else if (!Number.isFinite(ylo) || !Number.isFinite(yhi)) {
        ylo = -5
        yhi = 5
      } else {
        const ypad = (yhi - ylo || 2) * 0.08
        ylo -= ypad
        yhi += ypad
      }

      const xT = niceTicks(xmin, xmax, 6)
      const yT = niceTicks(ylo, yhi, 5)
      const sx = v => pad.left + ((v - xmin) / (xmax - xmin)) * innerW
      const sy = v => pad.top + innerH - ((v - yT.min) / (yT.max - yT.min)) * innerH

      // Grid & ticks
      for (const t of xT.ticks) {
        if (t < xmin - 1e-9 || t > xmax + 1e-9) continue
        const px = sx(t)
        parts.push(`<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + innerH}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.45" stroke-width="1"/>`)
        parts.push(`<text x="${px.toFixed(1)}" y="${pad.top + innerH + 17}" text-anchor="middle" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(t))}</text>`)
      }
      for (const t of yT.ticks) {
        const py = sy(t)
        parts.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${pad.left + innerW}" y2="${py.toFixed(1)}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.45" stroke-width="1"/>`)
        parts.push(`<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(t))}</text>`)
      }

      // Principal axes (x=0, y=0)
      if (xmin <= 0 && xmax >= 0) {
        const zx = sx(0)
        parts.push(`<line x1="${zx.toFixed(1)}" y1="${pad.top}" x2="${zx.toFixed(1)}" y2="${pad.top + innerH}" stroke="var(--muted, ${escapeXml(colors.muted)})" stroke-opacity="0.7" stroke-width="1.25"/>`)
      }
      if (yT.min <= 0 && yT.max >= 0) {
        const zy = sy(0)
        parts.push(`<line x1="${pad.left}" y1="${zy.toFixed(1)}" x2="${pad.left + innerW}" y2="${zy.toFixed(1)}" stroke="var(--muted, ${escapeXml(colors.muted)})" stroke-opacity="0.7" stroke-width="1.25"/>`)
      }

      // Clip path so curves stay inside plot frame
      const clipId = 'warp-clip-' + Math.random().toString(36).slice(2, 8)
      parts.push(`<defs><clipPath id="${clipId}"><rect x="${pad.left}" y="${pad.top}" width="${innerW}" height="${innerH}"/></clipPath></defs>`)
      parts.push(`<g clip-path="url(#${clipId})">`)

      const yJumpMax = (yT.max - yT.min) * 1.4
      sampled.forEach(s => {
        let d = ''
        let prevY = null
        let open = false
        for (const p of s.pts) {
          if (!Number.isFinite(p.y) || (prevY !== null && Math.abs(p.y - prevY) > yJumpMax)) {
            open = false
            prevY = Number.isFinite(p.y) ? p.y : null
            continue
          }
          const px = sx(p.x).toFixed(2)
          const py = sy(p.y).toFixed(2)
          d += (open ? ' L ' : 'M ') + px + ' ' + py
          open = true
          prevY = p.y
        }
        if (d) {
          parts.push(`<path class="warp-fn-path" d="${d}" fill="none" stroke="${escapeXml(s.color)}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"${s.dashed ? ' stroke-dasharray="6 4"' : ''}/>`)
        }
        legend.push({ label: s.label, color: s.color, kind: 'line' })
      })
      parts.push('</g>')
      parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${innerW}" height="${innerH}" fill="none" stroke="var(--line, ${escapeXml(colors.line)})" stroke-width="1"/>`)
      pushAxisLabels()

      // Table sample (~21 evenly spaced points)
      const stepIdx = Math.max(1, Math.floor(samples / 20))
      const tRows = []
      for (let i = 0; i <= samples; i += stepIdx) {
        const xv = xmin + ((xmax - xmin) * i) / samples
        tRows.push([formatNum(xv, 3), ...sampled.map(s => formatNum(s.pts[i]?.y, 4))])
      }
      tableData = { headers: ['x', ...sampled.map(s => s.label)], rows: tRows }

      // Interactive hover descriptor (exact continuous lookup)
      for (let i = 0; i <= samples; i += 2) {
        const xv = xmin + ((xmax - xmin) * i) / samples
        hoverItems.push({
          mode: 'x',
          px: sx(xv),
          title: `x = ${formatNum(xv, 3)}`,
          entries: sampled.map(s => ({ label: s.label, value: formatNum(s.pts[i]?.y, 4), color: s.color, py: Number.isFinite(s.pts[i]?.y) ? sy(s.pts[i].y) : null })),
        })
      }

      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(title || 'Function plot')}" style="${svgStyle}">${parts.join('')}</svg>`
      return {
        svg,
        type,
        title,
        subtitle,
        legend,
        tableData,
        csv: tableToCsv(tableData),
        hasSliders: paramsList.length > 0,
        params: paramsList,
        hoverItems,
        plotBox: { left: pad.left, top: pad.top, width: innerW, height: innerH, W, H },
        warnings,
      }
    }

    if (type === 'radar') {
      const labels = Array.isArray(spec.labels) ? spec.labels.map(String) : []
      const seriesList = normalizeSeriesList(spec, palette)
      if (!labels.length || !seriesList.length) throw new Error('Radar chart requires "labels" and "series"')
      const n = labels.length
      let maxVal = Number(spec.max)
      if (!Number.isFinite(maxVal) || maxVal <= 0) {
        maxVal = 0
        for (const s of seriesList) {
          for (const v of s.values) {
            const num = Number(v)
            if (Number.isFinite(num) && num > maxVal) maxVal = num
          }
        }
        maxVal = maxVal > 0 ? niceTicks(0, maxVal, 4).max : 100
      }
      const cx = W / 2
      const cy = H / 2 + 4
      const R = Math.min(W, H) * 0.34
      const rings = 4
      for (let r = 1; r <= rings; r++) {
        const rr = (R * r) / rings
        const ringPts = []
        for (let i = 0; i < n; i++) {
          const ang = -Math.PI / 2 + (2 * Math.PI * i) / n
          ringPts.push(`${(cx + rr * Math.cos(ang)).toFixed(1)},${(cy + rr * Math.sin(ang)).toFixed(1)}`)
        }
        parts.push(`<polygon points="${ringPts.join(' ')}" fill="none" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.6" stroke-width="1"/>`)
        parts.push(`<text x="${(cx + 4).toFixed(1)}" y="${(cy - rr - 3).toFixed(1)}" font-size="10" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum((maxVal * r) / rings, 2))}</text>`)
      }
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / n
        const x2 = cx + R * Math.cos(ang)
        const y2 = cy + R * Math.sin(ang)
        const lx = cx + (R + 22) * Math.cos(ang)
        const ly = cy + (R + 18) * Math.sin(ang) + 4
        const anchor = Math.abs(Math.cos(ang)) < 0.2 ? 'middle' : (Math.cos(ang) > 0 ? 'start' : 'end')
        parts.push(`<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.6" stroke-width="1"/>`)
        parts.push(`<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="11.5" fill="var(--ink, ${escapeXml(colors.ink)})">${escapeXml(labels[i])}</text>`)
      }
      seriesList.forEach(s => {
        const pts = []
        for (let i = 0; i < n; i++) {
          const val = clamp(Number(s.values[i]) || 0, 0, maxVal)
          const rr = (R * val) / maxVal
          const ang = -Math.PI / 2 + (2 * Math.PI * i) / n
          pts.push([cx + rr * Math.cos(ang), cy + rr * Math.sin(ang), val])
        }
        parts.push(`<polygon points="${pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ')}" fill="${escapeXml(s.color)}" fill-opacity="0.16" stroke="${escapeXml(s.color)}" stroke-width="2" stroke-linejoin="round"/>`)
        pts.forEach((p, idx) => {
          parts.push(`<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.2" fill="${escapeXml(s.color)}"/>`)
        })
        legend.push({ label: s.label, color: s.color, kind: 'box' })
      })
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / n
        hoverItems.push({
          mode: 'pt',
          px: cx + (R * 0.72) * Math.cos(ang),
          py: cy + (R * 0.72) * Math.sin(ang),
          title: labels[i],
          entries: seriesList.map(s => ({ label: s.label, value: formatNum(s.values[i], 3), color: s.color })),
        })
      }
      tableData = {
        headers: ['Metric', ...seriesList.map(s => s.label)],
        rows: labels.map((lbl, i) => [lbl, ...seriesList.map(s => formatNum(s.values[i], 3))]),
      }
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(title || 'Radar chart')}" style="${svgStyle}">${parts.join('')}</svg>`
      return { svg, type, title, subtitle, legend, tableData, csv: tableToCsv(tableData), hasSliders: false, params: [], hoverItems, plotBox: { left: 0, top: 0, width: W, height: H, W, H }, warnings }
    }

    if (type === 'heatmap') {
      const z = Array.isArray(spec.z) ? spec.z : (Array.isArray(spec.matrix) ? spec.matrix : (Array.isArray(spec.data) ? spec.data : []))
      if (!z.length || !Array.isArray(z[0])) throw new Error('Heatmap requires a 2D array "z" or "matrix"')
      const rows = z.length
      const cols = Math.max(...z.map(r => (Array.isArray(r) ? r.length : 0)))
      const xLabels = Array.isArray(spec.xLabels) ? spec.xLabels.map(String) : (Array.isArray(spec.labels) ? spec.labels.map(String) : Array.from({ length: cols }, (_, i) => String(i + 1)))
      const yLabels = Array.isArray(spec.yLabels) ? spec.yLabels.map(String) : Array.from({ length: rows }, (_, i) => String(i + 1))

      let vmin = Infinity
      let vmax = -Infinity
      for (const r of z) {
        for (const v of r) {
          const num = Number(v)
          if (Number.isFinite(num)) {
            if (num < vmin) vmin = num
            if (num > vmax) vmax = num
          }
        }
      }
      if (!Number.isFinite(vmin)) { vmin = 0; vmax = 1 }
      if (vmin === vmax) vmax = vmin + 1
      const hPad = { top: 20, right: 64, bottom: 42, left: Math.min(115, Math.max(54, Math.max(...yLabels.map(s => s.length)) * 7 + 16)) }
      const gridW = W - hPad.left - hPad.right
      const gridH = H - hPad.top - hPad.bottom
      const cw = gridW / cols
      const ch = gridH / rows
      const lowColor = colors.isLight ? '#eef3fa' : colors.panel
      const highColor = colors.accent

      for (let r = 0; r < rows; r++) {
        parts.push(`<text x="${hPad.left - 8}" y="${(hPad.top + r * ch + ch / 2 + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(yLabels[r] ?? r)}</text>`)
        for (let c = 0; c < cols; c++) {
          const val = Number(z[r]?.[c])
          const t = Number.isFinite(val) ? (val - vmin) / (vmax - vmin) : 0
          const bg = Number.isFinite(val) ? lerpColor(lowColor, highColor, t) : colors.line
          const textFill = luminance(bg) > 0.56 ? '#111827' : '#f8fafc'
          const x = hPad.left + c * cw
          const y = hPad.top + r * ch
          parts.push(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, cw - 1.5).toFixed(1)}" height="${Math.max(1, ch - 1.5).toFixed(1)}" rx="3" fill="${bg}"/>`)
          if (spec.showValues !== false && cw >= 28 && ch >= 18 && Number.isFinite(val)) {
            parts.push(`<text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4).toFixed(1)}" text-anchor="middle" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="${textFill}">${escapeXml(formatNum(val, 2))}</text>`)
          }
          hoverItems.push({
            mode: 'pt',
            px: x + cw / 2,
            py: y + ch / 2,
            title: `${yLabels[r] ?? r} × ${xLabels[c] ?? c}`,
            entries: [{ label: 'value', value: formatNum(val, 4), color: bg }],
          })
        }
      }
      for (let c = 0; c < cols; c++) {
        parts.push(`<text x="${(hPad.left + c * cw + cw / 2).toFixed(1)}" y="${(hPad.top + gridH + 17).toFixed(1)}" text-anchor="middle" font-size="11" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(xLabels[c] ?? c)}</text>`)
      }
      // Color bar legend
      const gradId = 'warp-hm-' + Math.random().toString(36).slice(2, 8)
      parts.push(`<defs><linearGradient id="${gradId}" x1="0" y1="1" x2="0" y2="0"><stop offset="0%" stop-color="${lowColor}"/><stop offset="100%" stop-color="${highColor}"/></linearGradient></defs>`)
      const bx = hPad.left + gridW + 16
      parts.push(`<rect x="${bx}" y="${hPad.top}" width="12" height="${gridH}" rx="3" fill="url(#${gradId})" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.5"/>`)
      parts.push(`<text x="${bx + 17}" y="${hPad.top + 9}" font-size="10.5" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(vmax, 2))}</text>`)
      parts.push(`<text x="${bx + 17}" y="${hPad.top + gridH}" font-size="10.5" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(vmin, 2))}</text>`)

      tableData = {
        headers: ['', ...xLabels.slice(0, cols)],
        rows: z.map((r, ri) => [yLabels[ri] ?? String(ri), ...Array.from({ length: cols }, (_, ci) => formatNum(r[ci], 4))]),
      }
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(title || 'Heatmap')}" style="${svgStyle}">${parts.join('')}</svg>`
      return { svg, type, title, subtitle, legend: [], tableData, csv: tableToCsv(tableData), hasSliders: false, params: [], hoverItems, plotBox: { left: hPad.left, top: hPad.top, width: gridW, height: gridH, W, H }, warnings }
    }

    // Categorical bar / grouped_bar / stacked_bar
    if (type === 'bar' || type === 'grouped_bar' || type === 'stacked_bar') {
      const seriesList = normalizeSeriesList(spec, palette)
      if (!seriesList.length) throw new Error('Bar chart requires "series" or "values"')
      const labels = Array.isArray(spec.labels)
        ? spec.labels.map(String)
        : (Array.isArray(spec.x) ? spec.x.map(String) : Array.from({ length: Math.max(...seriesList.map(s => s.values.length)) }, (_, i) => String(i + 1)))
      const n = labels.length
      if (!n) throw new Error('Bar chart requires at least one category')

      let ymin = 0
      let ymax = 0
      if (type === 'stacked_bar') {
        for (let i = 0; i < n; i++) {
          let pos = 0
          let neg = 0
          for (const s of seriesList) {
            const v = Number(s.values[i]) || 0
            if (v >= 0) pos += v
            else neg += v
          }
          if (pos > ymax) ymax = pos
          if (neg < ymin) ymin = neg
        }
      } else {
        for (const s of seriesList) {
          for (let i = 0; i < n; i++) {
            const v = Number(s.values[i])
            if (!Number.isFinite(v)) continue
            if (v > ymax) ymax = v
            if (v < ymin) ymin = v
          }
        }
      }
      if (ymin === ymax) ymax = ymin + 1
      const yT = niceTicks(ymin, ymax, 5)
      const sy = v => pad.top + innerH - ((v - yT.min) / (yT.max - yT.min)) * innerH
      const y0 = sy(0)

      for (const t of yT.ticks) {
        const py = sy(t)
        parts.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${pad.left + innerW}" y2="${py.toFixed(1)}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.5" stroke-width="1"/>`)
        parts.push(`<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(t))}</text>`)
      }
      parts.push(`<line x1="${pad.left}" y1="${y0.toFixed(1)}" x2="${pad.left + innerW}" y2="${y0.toFixed(1)}" stroke="var(--muted, ${escapeXml(colors.muted)})" stroke-opacity="0.6" stroke-width="1"/>`)

      const slotW = innerW / n
      if (type === 'stacked_bar') {
        const bw = Math.max(6, slotW * 0.62)
        for (let i = 0; i < n; i++) {
          let accPos = 0
          let accNeg = 0
          const bx = pad.left + i * slotW + (slotW - bw) / 2
          seriesList.forEach(s => {
            const v = Number(s.values[i]) || 0
            if (v >= 0) {
              const yTop = sy(accPos + v)
              const yBot = sy(accPos)
              parts.push(`<rect x="${bx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0.5, yBot - yTop).toFixed(1)}" rx="2" fill="${escapeXml(s.color)}" fill-opacity="0.9"/>`)
              accPos += v
            } else {
              const yTop = sy(accNeg)
              const yBot = sy(accNeg + v)
              parts.push(`<rect x="${bx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0.5, yBot - yTop).toFixed(1)}" rx="2" fill="${escapeXml(s.color)}" fill-opacity="0.9"/>`)
              accNeg += v
            }
          })
          parts.push(`<text x="${(pad.left + i * slotW + slotW / 2).toFixed(1)}" y="${pad.top + innerH + 17}" text-anchor="middle" font-size="11" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(labels[i])}</text>`)
          hoverItems.push({
            mode: 'x',
            px: pad.left + i * slotW + slotW / 2,
            title: labels[i],
            entries: seriesList.map(s => ({ label: s.label, value: formatNum(s.values[i], 3), color: s.color })),
          })
        }
      } else {
        const m = seriesList.length
        const groupW = slotW * 0.72
        const bw = Math.max(4, (groupW - Math.max(0, m - 1) * 3) / m)
        for (let i = 0; i < n; i++) {
          const gx = pad.left + i * slotW + (slotW - groupW) / 2
          seriesList.forEach((s, si) => {
            const v = Number(s.values[i]) || 0
            const yTop = Math.min(sy(v), y0)
            const bh = Math.max(0.5, Math.abs(sy(v) - y0))
            const bx = gx + si * (bw + 3)
            parts.push(`<rect x="${bx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${escapeXml(s.color)}" fill-opacity="0.88"/>`)
          })
          parts.push(`<text x="${(pad.left + i * slotW + slotW / 2).toFixed(1)}" y="${pad.top + innerH + 17}" text-anchor="middle" font-size="11" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(labels[i])}</text>`)
          hoverItems.push({
            mode: 'x',
            px: pad.left + i * slotW + slotW / 2,
            title: labels[i],
            entries: seriesList.map(s => ({ label: s.label, value: formatNum(s.values[i], 3), color: s.color })),
          })
        }
      }
      seriesList.forEach(s => legend.push({ label: s.label, color: s.color, kind: 'box' }))
      pushAxisLabels()
      tableData = {
        headers: [xLabel || 'Category', ...seriesList.map(s => s.label)],
        rows: labels.map((lbl, i) => [lbl, ...seriesList.map(s => formatNum(s.values[i], 4))]),
      }
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(title || 'Bar chart')}" style="${svgStyle}">${parts.join('')}</svg>`
      return { svg, type, title, subtitle, legend: seriesList.length > 1 ? legend : [], tableData, csv: tableToCsv(tableData), hasSliders: false, params: [], hoverItems, plotBox: { left: pad.left, top: pad.top, width: innerW, height: innerH, W, H }, warnings }
    }

    // Default family: line, area, scatter, errorbar
    const seriesList = normalizeSeriesList(spec, palette)
    if (!seriesList.length) throw new Error('Chart spec requires "series" or "values"')
    const catLabels = Array.isArray(spec.labels) ? spec.labels.map(String) : (Array.isArray(spec.x) ? spec.x : null)
    const parsedSeries = seriesList.map(s => ({ ...s, pts: parseNumericPairList(s, catLabels) }))
    const allPts = parsedSeries.flatMap(s => s.pts)
    if (!allPts.length) throw new Error('Chart has no finite numeric data points')

    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity
    for (const p of allPts) {
      if (p.x < xmin) xmin = p.x
      if (p.x > xmax) xmax = p.x
      let lo = p.y
      let hi = p.y
      if (Array.isArray(p.err) && p.err.length === 2) {
        lo = Number(p.err[0])
        hi = Number(p.err[1])
      } else if (Number.isFinite(Number(p.err)) && p.err !== null) {
        lo = p.y - Number(p.err)
        hi = p.y + Number(p.err)
      }
      if (lo < ymin) ymin = lo
      if (hi > ymax) ymax = hi
    }
    if (type === 'area' && ymin > 0) ymin = 0
    if (xmin === xmax) { xmin -= 1; xmax += 1 }
    if (ymin === ymax) { ymin -= 1; ymax += 1 }
    const xT = niceTicks(xmin, xmax, 6)
    const yT = niceTicks(ymin, ymax, 5)
    const useCatX = !!catLabels && catLabels.length > 0 && catLabels.some(l => !Number.isFinite(Number(l)))
    const sx = v => useCatX
      ? pad.left + (v / Math.max(1, catLabels.length - 1)) * innerW
      : pad.left + ((v - xT.min) / (xT.max - xT.min)) * innerW
    const sy = v => pad.top + innerH - ((v - yT.min) / (yT.max - yT.min)) * innerH

    for (const t of yT.ticks) {
      const py = sy(t)
      parts.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${pad.left + innerW}" y2="${py.toFixed(1)}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.5" stroke-width="1"/>`)
      parts.push(`<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(t))}</text>`)
    }
    if (useCatX) {
      const step = Math.max(1, Math.ceil(catLabels.length / 8))
      for (let i = 0; i < catLabels.length; i += step) {
        const px = sx(i)
        parts.push(`<text x="${px.toFixed(1)}" y="${pad.top + innerH + 17}" text-anchor="middle" font-size="11" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(catLabels[i])}</text>`)
      }
    } else {
      for (const t of xT.ticks) {
        const px = sx(t)
        parts.push(`<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + innerH}" stroke="var(--line, ${escapeXml(colors.line)})" stroke-opacity="0.32" stroke-width="1"/>`)
        parts.push(`<text x="${px.toFixed(1)}" y="${pad.top + innerH + 17}" text-anchor="middle" font-size="11" font-family="var(--mono, Consolas, monospace)" fill="var(--muted, ${escapeXml(colors.muted)})">${escapeXml(formatNum(t))}</text>`)
      }
    }

    parsedSeries.forEach((s, si) => {
      const sorted = type === 'scatter' ? s.pts : [...s.pts].sort((a, b) => a.x - b.x)
      if (type === 'area' && sorted.length > 1) {
        const baseY = sy(Math.max(yT.min, Math.min(yT.max, 0)))
        const areaD = `M ${sx(sorted[0].x).toFixed(1)} ${baseY.toFixed(1)} ` +
          sorted.map(p => `L ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ') +
          ` L ${sx(sorted[sorted.length - 1].x).toFixed(1)} ${baseY.toFixed(1)} Z`
        parts.push(`<path d="${areaD}" fill="${escapeXml(s.color)}" fill-opacity="0.16"/>`)
      }
      if (type === 'line' || type === 'area' || type === 'errorbar') {
        const lineD = sorted.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ')
        parts.push(`<path d="${lineD}" fill="none" stroke="${escapeXml(s.color)}" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"${s.dashed ? ' stroke-dasharray="6 4"' : ''}/>`)
      }
      sorted.forEach(p => {
        const px = sx(p.x)
        const py = sy(p.y)
        if (p.err !== null && p.err !== undefined) {
          let lo, hi
          if (Array.isArray(p.err) && p.err.length === 2) {
            lo = Number(p.err[0]); hi = Number(p.err[1])
          } else {
            const ev = Number(p.err)
            lo = p.y - ev; hi = p.y + ev
          }
          if (Number.isFinite(lo) && Number.isFinite(hi)) {
            const pyLo = sy(lo)
            const pyHi = sy(hi)
            parts.push(`<line x1="${px.toFixed(1)}" y1="${pyHi.toFixed(1)}" x2="${px.toFixed(1)}" y2="${pyLo.toFixed(1)}" stroke="${escapeXml(s.color)}" stroke-opacity="0.75" stroke-width="1.4"/>`)
            parts.push(`<line x1="${(px - 4).toFixed(1)}" y1="${pyHi.toFixed(1)}" x2="${(px + 4).toFixed(1)}" y2="${pyHi.toFixed(1)}" stroke="${escapeXml(s.color)}" stroke-opacity="0.75" stroke-width="1.4"/>`)
            parts.push(`<line x1="${(px - 4).toFixed(1)}" y1="${pyLo.toFixed(1)}" x2="${(px + 4).toFixed(1)}" y2="${pyLo.toFixed(1)}" stroke="${escapeXml(s.color)}" stroke-opacity="0.75" stroke-width="1.4"/>`)
          }
        }
        parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${type === 'scatter' ? 4 : 2.8}" fill="${escapeXml(s.color)}"/>`)
      })
      legend.push({ label: s.label, color: s.color, kind: type === 'scatter' ? 'box' : 'line' })
    })

    // Hover descriptors
    if (type === 'scatter') {
      parsedSeries.forEach(s => {
        s.pts.forEach(p => {
          hoverItems.push({
            mode: 'pt',
            px: sx(p.x),
            py: sy(p.y),
            title: s.label,
            entries: [
              { label: xLabel || 'x', value: formatNum(p.x, 3), color: s.color },
              { label: yLabel || 'y', value: formatNum(p.y, 4), color: s.color },
            ],
          })
        })
      })
    } else {
      const xKeys = []
      const seen = new Set()
      parsedSeries.forEach(s => s.pts.forEach(p => {
        if (!seen.has(p.x)) { seen.add(p.x); xKeys.push(p.x) }
      }))
      xKeys.sort((a, b) => a - b)
      xKeys.forEach(xk => {
        const rawLbl = useCatX && catLabels[xk] !== undefined ? catLabels[xk] : formatNum(xk, 3)
        const entries = parsedSeries.map(s => {
          const hit = s.pts.find(p => p.x === xk)
          if (!hit) return null
          const errStr = hit.err !== null && hit.err !== undefined && !Array.isArray(hit.err)
            ? ` ± ${formatNum(hit.err, 3)}` : ''
          return { label: s.label, value: formatNum(hit.y, 4) + errStr, color: s.color, py: sy(hit.y) }
        }).filter(Boolean)
        hoverItems.push({ mode: 'x', px: sx(xk), title: `${xLabel || 'x'} = ${rawLbl}`, entries })
      })
    }

    pushAxisLabels()
    const maxLen = Math.max(...parsedSeries.map(s => s.pts.length))
    tableData = {
      headers: [xLabel || (useCatX ? 'Category' : 'x'), ...parsedSeries.map(s => s.label)],
      rows: Array.from({ length: maxLen }, (_, i) => {
        const xVal = useCatX && catLabels[i] !== undefined ? catLabels[i] : formatNum(parsedSeries[0].pts[i]?.x ?? i, 4)
        return [xVal, ...parsedSeries.map(s => formatNum(s.pts[i]?.y, 4))]
      }),
    }

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(title || 'Chart')}" style="${svgStyle}">${parts.join('')}</svg>`
    return { svg, type, title, subtitle, legend: parsedSeries.length > 1 || type === 'scatter' ? legend : [], tableData, csv: tableToCsv(tableData), hasSliders: false, params: [], hoverItems, plotBox: { left: pad.left, top: pad.top, width: innerW, height: innerH, W, H }, warnings }
  }

  /* ---------- 4. Chart Card DOM Builder (Interactive Hover, Sliders, Exports) ---------- */

  function makeToolbarButton(label, title, onClick) {
    const b = document.createElement('button')
    b.type = 'button'
    b.className = 'warp-vis-btn'
    b.textContent = label
    b.title = title
    b.onclick = onClick
    return b
  }

  function buildTableElement(tableData) {
    const wrap = document.createElement('div')
    wrap.className = 'warp-vis-table-wrap'
    const tbl = document.createElement('table')
    tbl.className = 'warp-vis-table'
    const thead = document.createElement('thead')
    const hrow = document.createElement('tr')
    for (const h of tableData.headers) {
      const th = document.createElement('th')
      th.textContent = h
      hrow.append(th)
    }
    thead.append(hrow)
    const tbody = document.createElement('tbody')
    for (const row of tableData.rows) {
      const tr = document.createElement('tr')
      for (const cell of row) {
        const td = document.createElement('td')
        td.textContent = cell
        tr.append(td)
      }
      tbody.append(tr)
    }
    tbl.append(thead, tbody)
    wrap.append(tbl)
    return wrap
  }

  function attachChartHover(stage, svgEl, tooltip, built) {
    if (!built.hoverItems || !built.hoverItems.length || !svgEl) return
    const ns = 'http://www.w3.org/2000/svg'
    const crosshair = document.createElementNS(ns, 'line')
    crosshair.setAttribute('stroke', 'var(--accent, #78f5d0)')
    crosshair.setAttribute('stroke-opacity', '0.55')
    crosshair.setAttribute('stroke-dasharray', '3 3')
    crosshair.setAttribute('stroke-width', '1')
    crosshair.style.display = 'none'
    crosshair.style.pointerEvents = 'none'
    svgEl.append(crosshair)

    const focusDot = document.createElementNS(ns, 'circle')
    focusDot.setAttribute('r', '4.2')
    focusDot.setAttribute('fill', 'var(--accent, #78f5d0)')
    focusDot.setAttribute('stroke', 'var(--panel, #181c22)')
    focusDot.setAttribute('stroke-width', '1.5')
    focusDot.style.display = 'none'
    focusDot.style.pointerEvents = 'none'
    svgEl.append(focusDot)

    const pb = built.plotBox
    stage.onmousemove = e => {
      const rect = svgEl.getBoundingClientRect()
      if (!rect.width || !rect.height) return
      const mx = ((e.clientX - rect.left) / rect.width) * pb.W
      const my = ((e.clientY - rect.top) / rect.height) * pb.H
      let best = null
      let bestDist = Infinity
      for (const item of built.hoverItems) {
        const d = item.mode === 'x' ? Math.abs(mx - item.px) : Math.hypot(mx - item.px, my - item.py)
        if (d < bestDist) {
          bestDist = d
          best = item
        }
      }
      if (!best || bestDist > Math.max(48, pb.W * 0.14)) {
        tooltip.hidden = true
        crosshair.style.display = 'none'
        focusDot.style.display = 'none'
        return
      }
      if (best.mode === 'x') {
        crosshair.setAttribute('x1', String(best.px))
        crosshair.setAttribute('x2', String(best.px))
        crosshair.setAttribute('y1', String(pb.top))
        crosshair.setAttribute('y2', String(pb.top + pb.height))
        crosshair.style.display = ''
        const firstPy = best.entries.find(en => Number.isFinite(en.py))?.py
        if (Number.isFinite(firstPy)) {
          focusDot.setAttribute('cx', String(best.px))
          focusDot.setAttribute('cy', String(firstPy))
          focusDot.style.display = ''
        } else {
          focusDot.style.display = 'none'
        }
      } else {
        crosshair.style.display = 'none'
        focusDot.setAttribute('cx', String(best.px))
        focusDot.setAttribute('cy', String(best.py))
        focusDot.style.display = ''
      }
      tooltip.replaceChildren()
      const head = document.createElement('div')
      head.className = 'tt-head'
      head.textContent = best.title
      tooltip.append(head)
      for (const en of best.entries) {
        const row = document.createElement('div')
        row.className = 'tt-row'
        const lbl = document.createElement('span')
        lbl.className = 'tt-label'
        const dot = document.createElement('span')
        dot.className = 'tt-dot'
        dot.style.background = en.color || 'var(--accent)'
        lbl.append(dot, document.createTextNode(en.label))
        const val = document.createElement('span')
        val.textContent = en.value
        row.append(lbl, val)
        tooltip.append(row)
      }
      tooltip.hidden = false
      const localX = (best.px / pb.W) * rect.width
      const localY = clamp((best.mode === 'x' ? (my / pb.H) : (best.py / pb.H)) * rect.height, 26, Math.max(26, rect.height - 26))
      tooltip.style.top = localY + 'px'
      if (localX > rect.width * 0.62) {
        tooltip.style.left = Math.max(6, localX - 150) + 'px'
        tooltip.style.transform = 'translate(-12px, -50%)'
      } else {
        tooltip.style.left = localX + 'px'
        tooltip.style.transform = 'translate(12px, -50%)'
      }
    }
    stage.onmouseleave = () => {
      tooltip.hidden = true
      crosshair.style.display = 'none'
      focusDot.style.display = 'none'
    }
  }

  function renderChartCard(specJson, opts = {}) {
    const rawStr = typeof specJson === 'string' ? specJson : JSON.stringify(specJson, null, 2)
    const card = document.createElement('div')
    card.className = 'warp-vis-card warp-chart-card'
    card.dataset.view = 'visual'

    let spec
    try {
      spec = normalizeChartSpec(specJson)
    } catch (err) {
      const msg = document.createElement('div')
      msg.className = 'warp-vis-error'
      msg.textContent = 'Chart parse error: ' + (err?.message || 'invalid JSON')
      const pre = document.createElement('pre')
      pre.className = 'warp-vis-code'
      pre.textContent = rawStr
      card.append(msg, pre)
      return card
    }

    const paramState = Object.create(null)
    let built
    try {
      built = buildChartSvg(spec, { ...opts, params: paramState })
    } catch (err) {
      const msg = document.createElement('div')
      msg.className = 'warp-vis-error'
      msg.textContent = 'Chart error: ' + (err?.message || 'unsupported spec')
      const pre = document.createElement('pre')
      pre.className = 'warp-vis-code'
      pre.textContent = rawStr
      card.append(msg, pre)
      return card
    }
    for (const p of built.params || []) paramState[p.name] = p.value

    const head = document.createElement('div')
    head.className = 'warp-vis-head'
    const titleWrap = document.createElement('div')
    titleWrap.className = 'warp-vis-title'
    titleWrap.textContent = built.title || (built.type === 'function' ? 'Function plot' : 'Chart')
    if (built.subtitle) {
      const sub = document.createElement('span')
      sub.className = 'warp-vis-sub'
      sub.textContent = built.subtitle
      titleWrap.append(sub)
    }
    head.append(titleWrap)

    const toolbar = document.createElement('div')
    toolbar.className = 'warp-vis-toolbar'

    const seg = document.createElement('div')
    seg.className = 'warp-seg'
    const btnVis = document.createElement('button')
    btnVis.type = 'button'; btnVis.textContent = 'Visual'; btnVis.setAttribute('aria-pressed', 'true')
    const btnTbl = document.createElement('button')
    btnTbl.type = 'button'; btnTbl.textContent = 'Table'; btnTbl.setAttribute('aria-pressed', 'false')
    const btnCode = document.createElement('button')
    btnCode.type = 'button'; btnCode.textContent = 'Code'; btnCode.setAttribute('aria-pressed', 'false')
    seg.append(btnVis, btnTbl, btnCode)
    toolbar.append(seg)

    let currentSvgEl = null
    const btnPng = makeToolbarButton('PNG', 'Download PNG', () => { if (currentSvgEl) exportSvgAsPng(currentSvgEl, built.title || built.type) })
    const btnSvg = makeToolbarButton('SVG', 'Download SVG', () => { if (currentSvgEl) exportSvgAsFile(currentSvgEl, built.title || built.type) })
    toolbar.append(btnPng, btnSvg)
    if (built.csv) {
      toolbar.append(makeToolbarButton('CSV', 'Download CSV data', () => {
        downloadBlob(new Blob([built.csv], { type: 'text/csv;charset=utf-8' }), safeFileSlug(built.title || built.type) + '.csv')
      }))
    }
    head.append(toolbar)

    const stage = document.createElement('div')
    stage.className = 'warp-chart-stage'
    const tooltip = document.createElement('div')
    tooltip.className = 'warp-chart-tooltip'
    tooltip.hidden = true

    const legendEl = document.createElement('div')
    legendEl.className = 'warp-chart-legend'
    if (built.legend && built.legend.length) {
      for (const item of built.legend) {
        const li = document.createElement('span')
        li.className = 'warp-legend-item'
        const sw = document.createElement('span')
        sw.className = 'warp-legend-swatch' + (item.kind === 'line' ? ' line' : '')
        sw.style.background = item.color
        li.append(sw, document.createTextNode(item.label))
        legendEl.append(li)
      }
    } else {
      legendEl.hidden = true
    }

    const slidersWrap = document.createElement('div')
    slidersWrap.className = 'warp-fn-sliders'
    slidersWrap.hidden = !built.hasSliders

    const tableHost = document.createElement('div')
    tableHost.hidden = true
    const codeHost = document.createElement('pre')
    codeHost.className = 'warp-vis-code'
    codeHost.textContent = rawStr
    codeHost.hidden = true

    const mountSvg = nextBuilt => {
      stage.replaceChildren()
      const svgEl = parseSvgElementSafe(nextBuilt.svg)
      if (svgEl) {
        currentSvgEl = svgEl
        stage.append(svgEl, tooltip)
        attachChartHover(stage, svgEl, tooltip, nextBuilt)
      }
      if (nextBuilt.tableData) {
        tableHost.replaceChildren(buildTableElement(nextBuilt.tableData))
      }
    }
    mountSvg(built)

    if (built.hasSliders) {
      const inputs = []
      for (const p of built.params) {
        const row = document.createElement('div')
        row.className = 'warp-slider-row'
        const nm = document.createElement('span')
        nm.className = 'warp-slider-name'
        nm.textContent = p.label
        const slider = document.createElement('input')
        slider.type = 'range'
        slider.min = String(p.min)
        slider.max = String(p.max)
        slider.step = String(p.step)
        slider.value = String(p.value)
        slider.dataset.param = p.name
        slider.setAttribute('aria-label', p.label)
        const valEl = document.createElement('span')
        valEl.className = 'warp-slider-val'
        valEl.textContent = formatNum(p.value, 3)

        slider.addEventListener('input', () => {
          const v = Number(slider.value)
          paramState[p.name] = v
          valEl.textContent = formatNum(v, 3)
          try {
            const updated = buildChartSvg(spec, { ...opts, params: paramState })
            mountSvg(updated)
          } catch {}
        })
        row.append(nm, slider, valEl)
        slidersWrap.append(row)
        inputs.push({ p, slider, valEl })
      }
      const resetBtn = makeToolbarButton('Reset', 'Reset parameter sliders', () => {
        for (const it of inputs) {
          paramState[it.p.name] = it.p.value
          it.slider.value = String(it.p.value)
          it.valEl.textContent = formatNum(it.p.value, 3)
        }
        try { mountSvg(buildChartSvg(spec, { ...opts, params: paramState })) } catch {}
      })
      resetBtn.classList.add('warp-slider-reset')
      slidersWrap.append(resetBtn)
    }

    const setView = mode => {
      card.dataset.view = mode
      btnVis.setAttribute('aria-pressed', String(mode === 'visual'))
      btnTbl.setAttribute('aria-pressed', String(mode === 'table'))
      btnCode.setAttribute('aria-pressed', String(mode === 'code'))
      stage.hidden = mode !== 'visual'
      legendEl.hidden = mode !== 'visual' || !(built.legend && built.legend.length)
      slidersWrap.hidden = mode !== 'visual' || !built.hasSliders
      tableHost.hidden = mode !== 'table'
      codeHost.hidden = mode !== 'code'
    }
    btnVis.onclick = () => setView('visual')
    btnTbl.onclick = () => setView('table')
    btnCode.onclick = () => setView('code')

    card.append(head, stage, legendEl, slidersWrap, tableHost, codeHost)
    return card
  }

  /* ---------- 5. Graphviz DOT & Inline SVG Cards ---------- */

  let vizLoadPromise = null
  function loadGraphviz() {
    if (typeof globalThis.loadViz === 'function') {
      return Promise.resolve(globalThis.loadViz())
    }
    if (vizLoadPromise) return vizLoadPromise
    vizLoadPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = '/studio-assets/graph.js'
      script.async = true
      script.onload = () => {
        if (typeof globalThis.loadViz === 'function') {
          Promise.resolve(globalThis.loadViz()).then(resolve, reject)
        } else {
          vizLoadPromise = null
          reject(new Error('Graphviz script loaded without loadViz()'))
        }
      }
      script.onerror = () => {
        vizLoadPromise = null
        reject(new Error('Graphviz renderer unavailable'))
      }
      document.head.append(script)
    })
    return vizLoadPromise
  }

  function createDiagramCard({ kind, title, code, enableGrid = false }) {
    const card = document.createElement('div')
    card.className = `warp-vis-card warp-${kind}-card`
    card.dataset.view = 'visual'

    let zoom = 1
    let currentSvgEl = null

    const head = document.createElement('div')
    head.className = 'warp-vis-head'
    const titleEl = document.createElement('div')
    titleEl.className = 'warp-vis-title'
    titleEl.textContent = title
    head.append(titleEl)

    const toolbar = document.createElement('div')
    toolbar.className = 'warp-vis-toolbar'

    const zoomBox = document.createElement('div')
    zoomBox.className = 'warp-diagram-zoom'
    const readout = document.createElement('span')
    readout.className = 'warp-zoom-readout'
    readout.textContent = '100%'
    const applyZoom = next => {
      zoom = clamp(next, 0.4, 3.0)
      readout.textContent = Math.round(zoom * 100) + '%'
      if (currentSvgEl) currentSvgEl.style.transform = zoom === 1 ? '' : `scale(${zoom})`
    }
    zoomBox.append(
      makeToolbarButton('−', 'Zoom out', () => applyZoom(zoom - 0.2)),
      makeToolbarButton('100%', 'Reset zoom', () => applyZoom(1)),
      readout,
      makeToolbarButton('+', 'Zoom in', () => applyZoom(zoom + 0.2)),
    )
    // Hide duplicate readout text inside 100% button -> use clean label
    zoomBox.children[1].textContent = 'Reset'
    toolbar.append(zoomBox)

    const stage = document.createElement('div')
    stage.className = 'warp-diagram-stage'

    const backdropBtn = makeToolbarButton(enableGrid ? 'Grid' : 'Backdrop', 'Toggle backdrop', () => {
      if (enableGrid) {
        const on = stage.classList.toggle('backdrop-grid')
        stage.classList.remove('backdrop-light', 'backdrop-dark')
        backdropBtn.setAttribute('aria-pressed', String(on))
      } else {
        if (stage.classList.contains('backdrop-light')) {
          stage.classList.remove('backdrop-light')
          stage.classList.add('backdrop-dark')
          backdropBtn.textContent = 'Dark'
        } else if (stage.classList.contains('backdrop-dark')) {
          stage.classList.remove('backdrop-dark')
          backdropBtn.textContent = 'Backdrop'
        } else {
          stage.classList.add('backdrop-light')
          backdropBtn.textContent = 'Light'
        }
      }
    })
    toolbar.append(backdropBtn)

    const seg = document.createElement('div')
    seg.className = 'warp-seg'
    const btnVis = document.createElement('button')
    btnVis.type = 'button'; btnVis.textContent = 'Visual'; btnVis.setAttribute('aria-pressed', 'true')
    const btnCode = document.createElement('button')
    btnCode.type = 'button'; btnCode.textContent = 'Code'; btnCode.setAttribute('aria-pressed', 'false')
    seg.append(btnVis, btnCode)
    toolbar.append(seg)

    toolbar.append(
      makeToolbarButton('PNG', 'Download PNG', () => { if (currentSvgEl) exportSvgAsPng(currentSvgEl, title) }),
      makeToolbarButton('SVG', 'Download SVG', () => { if (currentSvgEl) exportSvgAsFile(currentSvgEl, title) }),
    )
    head.append(toolbar)

    const codeHost = document.createElement('pre')
    codeHost.className = 'warp-vis-code'
    codeHost.textContent = code
    codeHost.hidden = true

    const setView = mode => {
      card.dataset.view = mode
      btnVis.setAttribute('aria-pressed', String(mode === 'visual'))
      btnCode.setAttribute('aria-pressed', String(mode === 'code'))
      stage.hidden = mode !== 'visual'
      codeHost.hidden = mode !== 'code'
    }
    btnVis.onclick = () => setView('visual')
    btnCode.onclick = () => setView('code')

    card.append(head, stage, codeHost)

    return {
      card,
      stage,
      setSvg(svgEl) {
        stage.replaceChildren()
        if (!svgEl) {
          const err = document.createElement('div')
          err.className = 'warp-vis-error'
          err.textContent = 'Invalid or empty SVG.'
          stage.append(err)
          currentSvgEl = null
          return
        }
        const safe = sanitizeSvgNode(svgEl)
        if (!safe) {
          const err = document.createElement('div')
          err.className = 'warp-vis-error'
          err.textContent = 'SVG blocked by sanitizer.'
          stage.append(err)
          currentSvgEl = null
          return
        }
        currentSvgEl = safe
        stage.append(safe)
        applyZoom(zoom)
      },
      setError(msg) {
        stage.replaceChildren()
        const err = document.createElement('div')
        err.className = 'warp-vis-error'
        err.textContent = msg
        stage.append(err)
      },
    }
  }

  function renderSvgCard(svgCode) {
    const ui = createDiagramCard({ kind: 'svg', title: 'SVG illustration', code: svgCode, enableGrid: true })
    const el = parseSvgElementSafe(svgCode)
    if (el) ui.setSvg(el)
    else ui.setError('Could not parse SVG markup.')
    return ui.card
  }

  function renderDotCard(dotCode) {
    const ui = createDiagramCard({ kind: 'dot', title: 'Graphviz diagram', code: dotCode, enableGrid: false })
    const loading = document.createElement('div')
    loading.className = 'warp-vis-loading'
    loading.textContent = 'Rendering Graphviz diagram…'
    ui.stage.append(loading)
    loadGraphviz()
      .then(viz => {
        const rawSvg = viz.renderSVGElement(dotCode)
        const imported = document.importNode(rawSvg, true)
        ui.setSvg(imported)
      })
      .catch(err => {
        ui.setError('Graphviz render error: ' + (err?.message || 'syntax error'))
      })
    return ui.card
  }

  /* ---------- 6. Upgraded Academic LaTeX Math Renderer ---------- */

  const GREEK_MAP = {
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε',
    zeta: 'ζ', eta: 'η', theta: 'θ', vartheta: 'ϑ', iota: 'ι', kappa: 'κ',
    lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ', omicron: 'ο', pi: 'π', varpi: 'ϖ',
    rho: 'ρ', varrho: 'ϱ', sigma: 'σ', varsigma: 'ς', tau: 'τ', upsilon: 'υ',
    phi: 'φ', varphi: 'ϕ', chi: 'χ', psi: 'ψ', omega: 'ω',
    Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π',
    Sigma: 'Σ', Upsilon: 'Υ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
  }

  const SYMBOL_MAP = {
    le: '≤', leq: '≤', ge: '≥', geq: '≥', ne: '≠', neq: '≠',
    approx: '≈', equiv: '≡', sim: '∼', simeq: '≃', cong: '≅', propto: '∝',
    ll: '≪', gg: '≫', asymp: '≍', doteq: '≐',
    to: '→', rightarrow: '→', leftarrow: '←', leftrightarrow: '↔',
    Rightarrow: '⇒', Leftarrow: '⇐', Leftrightarrow: '⇔', mapsto: '↦',
    implies: '⟹', iff: '⟺', longrightarrow: '⟶', longleftarrow: '⟵',
    uparrow: '↑', downarrow: '↓', nearrow: '↗', searrow: '↘',
    infty: '∞', times: '×', cdot: '·', div: '÷', pm: '±', mp: '∓',
    partial: '∂', nabla: '∇', in: '∈', notin: '∉', ni: '∋',
    subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇',
    cup: '∪', cap: '∩', setminus: '∖', emptyset: '∅', varnothing: '∅',
    forall: '∀', exists: '∃', nexists: '∄', neg: '¬', lnot: '¬',
    land: '∧', wedge: '∧', lor: '∨', vee: '∨',
    oplus: '⊕', otimes: '⊗', odot: '⊙', perp: '⊥', parallel: '∥', angle: '∠',
    degree: '°', circ: '∘', bullet: '•', star: '⋆', ast: '∗',
    dots: '…', ldots: '…', cdots: '⋯', vdots: '⋮', ddots: '⋱',
    therefore: '∴', because: '∵', langle: '⟨', rangle: '⟩',
    lfloor: '⌊', rfloor: '⌋', lceil: '⌈', rceil: '⌉', mid: '∣',
    hbar: 'ℏ', ell: 'ℓ', aleph: 'ℵ', prime: '′', wp: '℘', Re: 'ℜ', Im: 'ℑ',
    checkmark: '✓', triangle: '△', square: '□',
    quad: '\u2003', qquad: '\u2003\u2003',
  }

  const INLINE_OPS = new Set([
    'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'arcsin', 'arccos', 'arctan',
    'sinh', 'cosh', 'tanh', 'log', 'ln', 'exp', 'arg', 'deg', 'det', 'dim',
    'gcd', 'hom', 'ker', 'mod', 'Pr', 'rank', 'tr', 'diag', 'var', 'cov', 'sgn',
  ])

  const BIG_OPS = {
    sum: { sym: '∑', word: false },
    prod: { sym: '∏', word: false },
    coprod: { sym: '∐', word: false },
    int: { sym: '∫', word: false },
    iint: { sym: '∬', word: false },
    iiint: { sym: '∭', word: false },
    oint: { sym: '∮', word: false },
    bigcup: { sym: '⋃', word: false },
    bigcap: { sym: '⋂', word: false },
    lim: { sym: 'lim', word: true },
    limsup: { sym: 'lim sup', word: true },
    liminf: { sym: 'lim inf', word: true },
    max: { sym: 'max', word: true },
    min: { sym: 'min', word: true },
    sup: { sym: 'sup', word: true },
    inf: { sym: 'inf', word: true },
    argmax: { sym: 'arg max', word: true },
    argmin: { sym: 'arg min', word: true },
  }

  const BB_MAP = {
    R: 'ℝ', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', C: 'ℂ', F: '𝔽', P: 'ℙ', E: '𝔼', H: 'ℍ', '1': '𝟙',
  }

  const ACCENT_MAP = {
    hat: '^', widehat: '^', vec: '→', overrightarrow: '→', tilde: '˜', widetilde: '˜',
    dot: '˙', ddot: '¨', check: 'ˇ', breve: '˘', acute: '´',
  }

  function readGroup(src, pos) {
    while (pos < src.length && /\s/.test(src[pos])) pos++
    if (pos >= src.length) return { content: '', end: pos }
    if (src[pos] === '{') {
      let depth = 0
      const start = pos + 1
      for (let i = pos; i < src.length; i++) {
        if (src[i] === '\\' && i + 1 < src.length) { i++; continue }
        if (src[i] === '{') depth++
        else if (src[i] === '}') {
          depth--
          if (depth === 0) return { content: src.slice(start, i), end: i + 1 }
        }
      }
      return { content: src.slice(start), end: src.length }
    }
    if (src[pos] === '\\') {
      const m = src.slice(pos + 1).match(/^[a-zA-Z]+/)
      if (m) return { content: '\\' + m[0], end: pos + 1 + m[0].length }
      return { content: src.slice(pos, pos + 2), end: Math.min(src.length, pos + 2) }
    }
    return { content: src[pos], end: pos + 1 }
  }

  function readBracket(src, pos) {
    while (pos < src.length && /\s/.test(src[pos])) pos++
    if (src[pos] !== '[') return null
    let depth = 0
    const start = pos + 1
    for (let i = pos; i < src.length; i++) {
      if (src[i] === '[') depth++
      else if (src[i] === ']') {
        depth--
        if (depth === 0) return { content: src.slice(start, i), end: i + 1 }
      }
    }
    return null
  }

  function readSubSup(src, pos) {
    let sub = null
    let sup = null
    let i = pos
    while (i < src.length) {
      let j = i
      while (j < src.length && /\s/.test(src[j])) j++
      if (src[j] === '_' && sub === null) {
        const g = readGroup(src, j + 1)
        sub = g.content
        i = g.end
      } else if (src[j] === '^' && sup === null) {
        const g = readGroup(src, j + 1)
        sup = g.content
        i = g.end
      } else {
        break
      }
    }
    return { sub, sup, end: i }
  }

  function splitEnvRows(body) {
    const rows = []
    let cur = ''
    let depth = 0
    for (let i = 0; i < body.length; i++) {
      if (body[i] === '\\' && body[i + 1] === '\\' && depth === 0) {
        rows.push(cur)
        cur = ''
        i++
        continue
      }
      if (body.startsWith('\\begin{', i)) depth++
      else if (body.startsWith('\\end{', i) && depth > 0) depth--
      cur += body[i]
    }
    if (cur.trim()) rows.push(cur)
    return rows
  }

  function splitEnvCells(row) {
    const cells = []
    let cur = ''
    let depth = 0
    for (let i = 0; i < row.length; i++) {
      if (row[i] === '\\' && i + 1 < row.length) {
        cur += row[i] + row[i + 1]
        i++
        continue
      }
      if (row[i] === '{') depth++
      else if (row[i] === '}' && depth > 0) depth--
      if (row[i] === '&' && depth === 0) {
        cells.push(cur)
        cur = ''
      } else {
        cur += row[i]
      }
    }
    cells.push(cur)
    return cells
  }

  function compileRichLatex(src, depth = 0) {
    if (depth > 14) return escapeHtml(src)
    let out = ''
    let i = 0
    while (i < src.length) {
      const ch = src[i]
      if (ch === '\\') {
        const next = src[i + 1]
        if (!next) { out += '\\'; i++; continue }
        if (next === ',' || next === ';' || next === ':') { out += '&#8239;'; i += 2; continue }
        if (next === '!') { i += 2; continue }
        if (next === ' ') { out += '&nbsp;'; i += 2; continue }
        if ('{}$%_&#'.includes(next)) { out += escapeHtml(next); i += 2; continue }
        if (next === '\\') { out += '<br>'; i += 2; continue }

        const m = src.slice(i + 1).match(/^[a-zA-Z]+/)
        if (!m) { out += escapeHtml(next); i += 2; continue }
        const cmd = m[0]
        i += 1 + cmd.length

        if (cmd === 'left' || cmd === 'right' || cmd === 'big' || cmd === 'Big' || cmd === 'bigg' || cmd === 'Bigg') {
          continue
        }
        if (cmd === 'begin') {
          const envG = readGroup(src, i)
          const envName = envG.content.trim()
          const endToken = `\\end{${envName}}`
          let depthEnv = 1
          let search = envG.end
          let endIdx = -1
          while (search < src.length) {
            const nextBegin = src.indexOf(`\\begin{${envName}}`, search)
            const nextEnd = src.indexOf(endToken, search)
            if (nextEnd === -1) break
            if (nextBegin !== -1 && nextBegin < nextEnd) {
              depthEnv++
              search = nextBegin + envName.length + 8
            } else {
              depthEnv--
              if (depthEnv === 0) { endIdx = nextEnd; break }
              search = nextEnd + endToken.length
            }
          }
          if (endIdx === -1) {
            out += escapeHtml(`\\begin{${envName}}`)
            i = envG.end
            continue
          }
          const body = src.slice(envG.end, endIdx)
          i = endIdx + endToken.length
          const rows = splitEnvRows(body)
          if (envName === 'aligned' || envName === 'align' || envName === 'align*' || envName === 'gathered' || envName === 'split') {
            out += '<span class="mAligned">' + rows.map(r => {
              const cells = splitEnvCells(r)
              return '<span class="mAlignedRow">' + cells.map((c, ci) =>
                `<span class="mAlignedCell${ci === 0 && cells.length > 1 ? ' lhs' : ''}">${compileRichLatex(c.trim(), depth + 1)}</span>`
              ).join('') + '</span>'
            }).join('') + '</span>'
          } else if (envName === 'cases') {
            out += '<span class="mMatWrap"><span class="mMatDelim l-case" aria-hidden="true"></span><table class="mMat mCases"><tbody>' +
              rows.map(r => '<tr>' + splitEnvCells(r).map(c => `<td>${compileRichLatex(c.trim(), depth + 1)}</td>`).join('') + '</tr>').join('') +
              '</tbody></table></span>'
          } else {
            const delimMap = {
              bmatrix: ['l-b', 'r-b'],
              pmatrix: ['l-p', 'r-p'],
              vmatrix: ['l-v', 'r-v'],
              Vmatrix: ['l-V', 'r-V'],
            }
            const pair = delimMap[envName]
            out += '<span class="mMatWrap">' +
              (pair ? `<span class="mMatDelim ${pair[0]}" aria-hidden="true"></span>` : '') +
              '<table class="mMat"><tbody>' +
              rows.map(r => '<tr>' + splitEnvCells(r).map(c => `<td>${compileRichLatex(c.trim(), depth + 1)}</td>`).join('') + '</tr>').join('') +
              '</tbody></table>' +
              (pair ? `<span class="mMatDelim ${pair[1]}" aria-hidden="true"></span>` : '') +
              '</span>'
          }
          continue
        }
        if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac') {
          const num = readGroup(src, i)
          const den = readGroup(src, num.end)
          i = den.end
          out += `<span class="mFrac"><span class="mNum">${compileRichLatex(num.content, depth + 1)}</span><span class="mDen">${compileRichLatex(den.content, depth + 1)}</span></span>`
          continue
        }
        if (cmd === 'binom' || cmd === 'dbinom') {
          const n = readGroup(src, i)
          const k = readGroup(src, n.end)
          i = k.end
          out += `<span class="mMatWrap"><span class="mMatDelim l-p"></span><span class="mFrac"><span class="mNum" style="border-bottom:0">${compileRichLatex(n.content, depth + 1)}</span><span class="mDen">${compileRichLatex(k.content, depth + 1)}</span></span><span class="mMatDelim r-p"></span></span>`
          continue
        }
        if (cmd === 'sqrt') {
          const opt = readBracket(src, i)
          const arg = readGroup(src, opt ? opt.end : i)
          i = arg.end
          const idx = opt ? `<span class="mRootIdx">${compileRichLatex(opt.content, depth + 1)}</span>` : ''
          out += `<span class="mSqrt">${idx}<span class="mRadical">√</span><span class="mRadicand">${compileRichLatex(arg.content, depth + 1)}</span></span>`
          continue
        }
        if (Object.prototype.hasOwnProperty.call(BIG_OPS, cmd)) {
          const info = BIG_OPS[cmd]
          const lims = readSubSup(src, i)
          i = lims.end
          out += '<span class="mBigOp">' +
            (lims.sup !== null ? `<span class="mOpLimTop">${compileRichLatex(lims.sup, depth + 1)}</span>` : '') +
            `<span class="mOpSym${info.word ? ' isWord' : ''}">${info.sym}</span>` +
            (lims.sub !== null ? `<span class="mOpLimBot">${compileRichLatex(lims.sub, depth + 1)}</span>` : '') +
            '</span>'
          continue
        }
        if (cmd === 'text' || cmd === 'textrm' || cmd === 'mathrm' || cmd === 'operatorname' || cmd === 'mathsf' || cmd === 'mathtt') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mText">${escapeHtml(arg.content)}</span>`
          continue
        }
        if (cmd === 'mathbb') {
          const arg = readGroup(src, i)
          i = arg.end
          const mapped = Array.from(arg.content.trim()).map(c => BB_MAP[c] || escapeHtml(c)).join('')
          out += `<span class="mBB">${mapped}</span>`
          continue
        }
        if (cmd === 'mathcal' || cmd === 'mathfrak') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mCal">${escapeHtml(arg.content)}</span>`
          continue
        }
        if (cmd === 'mathbf' || cmd === 'textbf' || cmd === 'boldsymbol' || cmd === 'bm') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mBold">${compileRichLatex(arg.content, depth + 1)}</span>`
          continue
        }
        if (cmd === 'mathit' || cmd === 'textit') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mVar">${compileRichLatex(arg.content, depth + 1)}</span>`
          continue
        }
        if (cmd === 'bar' || cmd === 'overline') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mOverline">${compileRichLatex(arg.content, depth + 1)}</span>`
          continue
        }
        if (cmd === 'underline') {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mUnderline">${compileRichLatex(arg.content, depth + 1)}</span>`
          continue
        }
        if (Object.prototype.hasOwnProperty.call(ACCENT_MAP, cmd)) {
          const arg = readGroup(src, i)
          i = arg.end
          out += `<span class="mAccent"><span class="mAccentMark" aria-hidden="true">${ACCENT_MAP[cmd]}</span><span>${compileRichLatex(arg.content, depth + 1)}</span></span>`
          continue
        }
        if (Object.prototype.hasOwnProperty.call(GREEK_MAP, cmd)) {
          out += `<span class="mVar">${GREEK_MAP[cmd]}</span>`
          continue
        }
        if (INLINE_OPS.has(cmd)) {
          out += `<span class="mOp">${cmd}</span>`
          continue
        }
        if (Object.prototype.hasOwnProperty.call(SYMBOL_MAP, cmd)) {
          out += `<span class="mOp">${SYMBOL_MAP[cmd]}</span>`
          continue
        }
        out += `<span class="mOp">${escapeHtml(cmd)}</span>`
        continue
      }
      if (ch === '{') {
        const g = readGroup(src, i)
        i = g.end
        out += compileRichLatex(g.content, depth + 1)
        continue
      }
      if (ch === '^') {
        const g = readGroup(src, i + 1)
        i = g.end
        out += `<sup>${compileRichLatex(g.content, depth + 1)}</sup>`
        continue
      }
      if (ch === '_') {
        const g = readGroup(src, i + 1)
        i = g.end
        out += `<sub>${compileRichLatex(g.content, depth + 1)}</sub>`
        continue
      }
      if (ch === "'") {
        out += '′'
        i++
        continue
      }
      if (ch === '-') {
        out += '−'
        i++
        continue
      }
      if (/[a-zA-Z]/.test(ch)) {
        out += `<span class="mVar">${ch}</span>`
        i++
        continue
      }
      if (/\s/.test(ch)) {
        out += ' '
        while (i < src.length && /\s/.test(src[i])) i++
        continue
      }
      out += escapeHtml(ch)
      i++
    }
    return out
  }

  function renderRichMathHtml(latex, display = false) {
    const clean = String(latex ?? '').trim()
    const inner = compileRichLatex(clean, 0)
    const cls = display ? 'mRoot mDisplay' : 'mRoot mInline'
    return `<${display ? 'div' : 'span'} class="${cls}" role="math" aria-label="${escapeHtml(clean)}" data-latex="${escapeHtml(clean)}">${inner}</${display ? 'div' : 'span'}>`
  }

  function renderRichMath(latex, display = false) {
    const clean = String(latex ?? '').trim()
    const html = renderRichMathHtml(clean, display)
    const tpl = document.createElement('template')
    tpl.innerHTML = html
    const el = tpl.content.firstElementChild
    if (display && el) {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'mCopyBtn'
      btn.textContent = 'Copy LaTeX'
      btn.title = 'Copy raw LaTeX source'
      btn.onclick = e => {
        e.stopPropagation()
        const onDone = () => {
          btn.textContent = 'Copied'
          setTimeout(() => { btn.textContent = 'Copy LaTeX' }, 1400)
        }
        if (navigator.clipboard?.writeText) {
          navigator.clipboard.writeText(clean).then(onDone, () => {})
        } else {
          const ta = document.createElement('textarea')
          ta.value = clean
          document.body.append(ta)
          ta.select()
          try { document.execCommand('copy'); onDone() } catch {}
          ta.remove()
        }
      }
      el.append(btn)
    }
    return el
  }

  /* ---------- 7. Export Core API (Node & Browser) ---------- */

  const coreApi = {
    parseMathExpr,
    compileMathExpr,
    evalMathExpr,
    sanitizeSvgString,
    buildChartSvg,
    tableToCsv,
    renderRichMathHtml,
    escapeXml,
    escapeHtml,
    formatNum,
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = coreApi
  }

  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return
  }

  /* ---------- 8. Browser Integration (Python Lab, Auto-Enhance & Tools Popover) ---------- */

  const PY_LAB_STORAGE_KEY = 'warpPythonLab'
  const getCurrentChat = () => { try { return typeof current !== 'undefined' ? current : null } catch { return null } }
  const callPersist = () => { try { if (typeof persist === 'function') persist() } catch {} }
  const callUpdate = () => { try { if (typeof update === 'function') update() } catch {} }
  const isBusyNow = () => { try { return typeof busy !== 'undefined' && !!busy } catch { return false } }

  function isPythonLabEnabled() {
    const c = getCurrentChat()
    if (c && typeof c.pythonLab === 'boolean') return c.pythonLab
    try { return localStorage.getItem(PY_LAB_STORAGE_KEY) === '1' } catch { return false }
  }

  function setPythonLabEnabled(on) {
    const flag = !!on
    const c = getCurrentChat()
    if (c) { c.pythonLab = flag; callPersist() }
    try { localStorage.setItem(PY_LAB_STORAGE_KEY, flag ? '1' : '0') } catch {}
    document.body.classList.toggle('warp-python-lab-on', flag)
    syncToolsPopoverState()
  }

  function formatBytes(n) {
    const b = Number(n) || 0
    if (b < 1024) return b + ' B'
    if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB'
    return (b / (1024 * 1024)).toFixed(2) + ' MB'
  }

  function buildAuthHeaders() {
    const hdrs = { 'Content-Type': 'application/json' }
    if (window.__warpControlToken) hdrs['X-Warp-Control'] = String(window.__warpControlToken)
    try {
      const key = typeof sessionStorage !== 'undefined' ? (sessionStorage.warpKey || 'local') : 'local'
      hdrs['Authorization'] = 'Bearer ' + key
    } catch {}
    return hdrs
  }

  async function runPythonLabBlock(block, runBtn) {
    const pre = block.querySelector('pre')
    const code = pre ? pre.textContent : ''
    if (!code.trim()) return

    let details = block.nextElementSibling
    if (!details || !details.classList.contains('warp-py-result')) {
      details = document.createElement('details')
      details.className = 'warp-py-result'
      block.after(details)
    }
    details.open = true
    details.classList.remove('is-ok', 'is-err')
    const summary = document.createElement('summary')
    const dot = document.createElement('span')
    dot.className = 'py-status-dot'
    const label = document.createElement('span')
    label.textContent = 'Running Python…'
    summary.append(dot, label)
    details.replaceChildren(summary)
    if (runBtn) { runBtn.disabled = true; runBtn.textContent = 'Running…' }

    const t0 = performance.now()
    try {
      let data
      if (typeof window !== 'undefined' && typeof window.__warpAsk === 'function') {
        data = await window.__warpAsk('chat_python', { code, timeout_s: 20 })
      } else {
        const resp = await fetch('/control/chat_python', {
          method: 'POST',
          headers: buildAuthHeaders(),
          body: JSON.stringify({ code, timeout_s: 20 }),
        })
        data = await resp.json().catch(() => ({}))
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`)
      }

      const elapsed = Number(data.elapsed ?? ((performance.now() - t0) / 1000))
      const ok = !!data.ok
      details.classList.add(ok ? 'is-ok' : 'is-err')
      label.textContent = data.timedOut
        ? `Timed out · ${elapsed.toFixed(1)}s`
        : (ok ? `Ran Python · ${elapsed.toFixed(1)}s` : `Python failed (exit ${data.exitCode ?? 1}) · ${elapsed.toFixed(1)}s`)

      const body = document.createElement('div')
      body.className = 'warp-py-body'

      if (data.stdout) {
        const out = document.createElement('pre')
        out.className = 'warp-py-out'
        out.textContent = data.stdout + (data.stdoutTruncated ? '\n…[output truncated]' : '')
        body.append(out)
      }
      if (data.stderr) {
        const err = document.createElement('pre')
        err.className = 'warp-py-out is-stderr'
        err.textContent = data.stderr + (data.stderrTruncated ? '\n…[stderr truncated]' : '')
        body.append(err)
      }
      if (Array.isArray(data.images) && data.images.length) {
        const imgGrid = document.createElement('div')
        imgGrid.className = 'warp-py-images'
        for (const im of data.images) {
          if (!im?.dataUrl || !/^data:image\/(png|svg\+xml);base64,/i.test(im.dataUrl)) continue
          const img = document.createElement('img')
          img.src = im.dataUrl
          img.alt = im.name || 'Python plot'
          img.title = im.name || 'Click to open full image'
          img.onclick = () => {
            if (window.warpShotInspector?.openSingle) {
              window.warpShotInspector.openSingle({
                url: im.dataUrl,
                title: im.name || 'Python Lab figure',
                meta: 'Rendered locally in Python Lab',
              })
              return
            }
            const dlg = document.getElementById('shotDialog')
            const imgEl = document.getElementById('shotImg')
            if (dlg && imgEl) {
              const strip = document.getElementById('captureStrip')
              if (strip) { strip.replaceChildren(); strip.hidden = true }
              const ch = dlg.querySelector('.shotChoices'); if (ch) ch.hidden = true
              const sl = dlg.querySelector('.shotSlider'); if (sl) sl.hidden = true
              const ov = document.getElementById('shotOverlay'); if (ov) ov.hidden = true
              const tit = document.getElementById('shotTitle'); if (tit) tit.textContent = im.name || 'Python Lab figure'
              const meta = document.getElementById('shotMeta'); if (meta) meta.textContent = 'Rendered locally in Python Lab'
              imgEl.src = im.dataUrl
              dlg.showModal()
              return
            }
            const w = window.open()
            if (w) {
              const big = w.document.createElement('img')
              big.src = im.dataUrl
              big.style.maxWidth = '100%'
              w.document.body.style.background = '#111'
              w.document.body.append(big)
            }
          }
          imgGrid.append(img)
        }
        body.append(imgGrid)
      }
      if (Array.isArray(data.artifacts) && data.artifacts.length) {
        const artRow = document.createElement('div')
        artRow.className = 'warp-py-artifacts'
        for (const art of data.artifacts) {
          if (!art?.url || !String(art.url).startsWith('/control/chat_lab_file/')) continue
          const a = document.createElement('a')
          a.className = 'warp-artifact-chip'
          a.href = art.url
          a.download = art.name || 'artifact'
          const nm = document.createElement('span')
          nm.textContent = art.name || 'artifact'
          const sz = document.createElement('small')
          sz.textContent = formatBytes(art.size)
          a.append(nm, sz)
          artRow.append(a)
        }
        body.append(artRow)
      }
      if (!body.children.length) {
        const empty = document.createElement('div')
        empty.style.fontSize = '12px'
        empty.textContent = '(no stdout or files produced)'
        body.append(empty)
      }
      details.append(body)
    } catch (ex) {
      details.classList.add('is-err')
      label.textContent = 'Python Lab unavailable'
      const body = document.createElement('div')
      body.className = 'warp-py-body'
      const err = document.createElement('pre')
      err.className = 'warp-py-out is-stderr'
      err.textContent = String(ex?.message || ex)
      body.append(err)
      details.append(body)
    } finally {
      if (runBtn) { runBtn.disabled = false; runBtn.textContent = '▶ Run in Python Lab' }
    }
  }

  function enhanceRichMathInElement(containerEl) {
    if (!containerEl) return
    // 1. Upgrade any existing .warp-math / .warp-math-block elements from chat_ext.js
    const existing = containerEl.querySelectorAll('.warp-math:not([data-warp-rich]), .warp-math-block:not([data-warp-rich])')
    existing.forEach(node => {
      const raw = node.getAttribute('aria-label') || node.dataset.latex || ''
      if (!raw.trim()) return
      node.dataset.warpRich = '1'
      const display = node.classList.contains('warp-math-block')
      const rich = renderRichMath(raw, display)
      if (rich) {
        rich.dataset.warpRich = '1'
        node.replaceWith(rich)
      }
    })
    // 2. Also handle raw text delimiters if chat_ext.js hasn't transformed them yet
    if (typeof document.createTreeWalker !== 'function') return
    const answers = containerEl.classList?.contains('answer')
      ? [containerEl]
      : Array.from(containerEl.querySelectorAll('.answer'))
    for (const ans of answers) {
      const walker = document.createTreeWalker(ans, NodeFilter.SHOW_TEXT, {
        acceptNode(node) {
          const parent = node.parentElement
          if (!parent) return NodeFilter.FILTER_REJECT
          if (parent.closest('code, pre, script, style, .block, .mRoot, .warp-vis-card, .warp-py-result')) {
            return NodeFilter.FILTER_REJECT
          }
          const v = node.nodeValue || ''
          if (!v.includes('$$') && !v.includes('\\[') && !v.includes('\\(')) {
            return NodeFilter.FILTER_REJECT
          }
          return NodeFilter.FILTER_ACCEPT
        },
      })
      const nodes = []
      while (walker.nextNode()) nodes.push(walker.currentNode)
      for (const textNode of nodes) {
        const src = textNode.nodeValue || ''
        const re = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\))/g
        if (!re.test(src)) continue
        re.lastIndex = 0
        const frag = document.createDocumentFragment()
        let last = 0
        let m
        while ((m = re.exec(src)) !== null) {
          if (m.index > last) frag.append(document.createTextNode(src.slice(last, m.index)))
          const tok = m[0]
          const isDisplay = tok.startsWith('$$') || tok.startsWith('\\[')
          const inner = tok.slice(2, -2).trim()
          const rich = renderRichMath(inner, isDisplay)
          if (rich) frag.append(rich)
          last = m.index + tok.length
        }
        if (last < src.length) frag.append(document.createTextNode(src.slice(last)))
        textNode.replaceWith(frag)
      }
    }
  }

  function enhanceContainer(containerEl) {
    const target = containerEl || document.getElementById('messages')
    if (!target) return
    const busyNow = isBusyNow()

    const blocks = target.querySelectorAll('.block')
    blocks.forEach(block => {
      const lang = String(block.dataset.language || '').trim().toLowerCase()
      const pre = block.querySelector('pre')
      if (!pre) return
      const code = pre.textContent || ''

      if (CHART_LANGS.has(lang) && block.dataset.warpVisual !== '1') {
        // Avoid parsing partial JSON while streaming
        if (busyNow) {
          try { JSON.parse(code) } catch { return }
        }
        block.dataset.warpVisual = '1'
        const card = renderChartCard(code)
        block.hidden = true
        block.after(card)
        return
      }

      if (DOT_LANGS.has(lang) && block.dataset.warpVisual !== '1') {
        if (busyNow) return
        block.dataset.warpVisual = '1'
        const card = renderDotCard(code)
        block.hidden = true
        block.after(card)
        return
      }

      if (lang === 'svg' && block.dataset.warpVisual !== '1') {
        if (busyNow && !/<\/svg>\s*$/i.test(code)) return
        block.dataset.warpVisual = '1'
        const card = renderSvgCard(code)
        block.hidden = true
        block.after(card)
        return
      }

      if (PY_LANGS.has(lang) && block.dataset.warpPyWired !== '1') {
        block.dataset.warpPyWired = '1'
        const header = block.querySelector('div')
        if (header) {
          const runBtn = document.createElement('button')
          runBtn.type = 'button'
          runBtn.className = 'warp-py-run'
          runBtn.textContent = '▶ Run in Python Lab'
          runBtn.title = 'Run snippet in local sandboxed Python Lab'
          runBtn.onclick = e => {
            e.stopPropagation()
            runPythonLabBlock(block, runBtn)
          }
          header.insertBefore(runBtn, header.querySelector('.saveCode') || header.querySelector('.copyCode') || null)
        }
      }
    })

    enhanceRichMathInElement(target)
  }

  function autoRunLatestReply() {
    if (!isPythonLabEnabled() || typeof document === 'undefined') return
    const answers = document.querySelectorAll('#messages .answer')
    const latest = answers[answers.length - 1]
    if (!latest) return
    enhanceContainer(latest)
    const blocks = Array.from(latest.querySelectorAll('.block'))
      .filter(b => PY_LANGS.has(String(b.dataset.language || '').trim().toLowerCase()))
    let ran = 0
    for (const block of blocks) {
      if (ran >= 2) break
      if (block.dataset.warpAutoRan === '1') continue
      const code = (block.querySelector('pre')?.textContent || '').trim()
      if (!code) continue
      const lines = code.split('\n').filter(l => l.trim() && !l.trim().startsWith('#'))
      const looksRunnable = lines.length >= 3 || /\b(plt\.|matplotlib|numpy|scipy|sympy|pandas|PIL|openpyxl|docx|pptx|print\(|savefig\()\b/.test(code)
      if (!looksRunnable) continue
      block.dataset.warpAutoRan = '1'
      const runBtn = block.querySelector('.warp-py-run')
      ran++
      runPythonLabBlock(block, runBtn)
    }
  }

  /* ---------- 9. Chat Tools ⊞ Popover ---------- */

  function syncToolsPopoverState() {
    const c = getCurrentChat()
    const webOn = !!(c?.webSearch || document.getElementById('chatWeb')?.getAttribute('aria-pressed') === 'true')
    const pyOn = isPythonLabEnabled()
    document.body.classList.toggle('warp-python-lab-on', pyOn)

    const webToggle = document.getElementById('warpToolWeb')
    if (webToggle) webToggle.setAttribute('aria-pressed', String(webOn))
    const pyToggle = document.getElementById('warpToolPython')
    if (pyToggle) pyToggle.setAttribute('aria-pressed', String(pyOn))

    const dot = document.querySelector('#chatToolsBtn .warp-tools-dot')
    if (dot) dot.hidden = !(webOn || pyOn)
  }

  function initToolsPopover() {
    const composer = document.getElementById('composer')
    const tools = composer?.querySelector('.tools')
    if (!tools) return null

    if (document.getElementById('chatToolsBtn')) {
      const existingPy = document.getElementById('warpToolPython')
      if (existingPy && !existingPy.dataset.warpPyBound) {
        existingPy.dataset.warpPyBound = '1'
        existingPy.addEventListener('click', () => setPythonLabEnabled(!isPythonLabEnabled()))
      }
      const existingWeb = document.getElementById('chatWeb')
      if (existingWeb && !existingWeb.dataset.warpWebObs) {
        existingWeb.dataset.warpWebObs = '1'
        new MutationObserver(syncToolsPopoverState).observe(existingWeb, { attributes: true, attributeFilter: ['aria-pressed'] })
      }
      syncToolsPopoverState()
      return document.getElementById('chatToolsBtn')
    }

    const btn = document.createElement('button')
    btn.type = 'button'
    btn.id = 'chatToolsBtn'
    btn.className = 'trayButton'
    btn.setAttribute('popovertarget', 'chatToolsMenu')
    btn.setAttribute('aria-label', 'Chat tools')
    btn.title = 'Chat tools (Web search, Python Lab)'
    const iconSpan = document.createElement('span')
    iconSpan.setAttribute('aria-hidden', 'true')
    iconSpan.textContent = '⊞'
    iconSpan.style.fontSize = '15px'
    const dot = document.createElement('span')
    dot.className = 'warp-tools-dot'
    dot.hidden = true
    btn.append(iconSpan, dot)

    const menu = document.createElement('div')
    menu.id = 'chatToolsMenu'
    menu.className = 'composerMenu'
    menu.setAttribute('popover', '')
    menu.setAttribute('aria-label', 'Chat tools')

    const makeToggle = (id, titleText, descText, svgPath, onToggle) => {
      const t = document.createElement('button')
      t.type = 'button'
      t.id = id
      t.className = 'warp-tool-toggle'
      t.setAttribute('aria-pressed', 'false')
      const ns = 'http://www.w3.org/2000/svg'
      const svg = document.createElementNS(ns, 'svg')
      svg.setAttribute('viewBox', '0 0 24 24')
      svg.setAttribute('aria-hidden', 'true')
      const p = document.createElementNS(ns, 'path')
      p.setAttribute('d', svgPath)
      svg.append(p)
      const meta = document.createElement('span')
      meta.className = 'tool-meta'
      const ttl = document.createElement('span')
      ttl.textContent = titleText
      const sm = document.createElement('small')
      sm.textContent = descText
      meta.append(ttl, sm)
      t.append(svg, meta)
      t.onclick = () => onToggle()
      return t
    }

    const webToggle = makeToggle(
      'warpToolWeb',
      'Web search',
      'Ground replies with live web results',
      'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm-9 9h18M12 3c2.8 2.6 4.2 5.6 4.2 9s-1.4 6.4-4.2 9c-2.8-2.6-4.2-5.6-4.2-9s1.4-6.4 4.2-9Z',
      () => {
        const legacy = document.getElementById('chatWeb')
        if (legacy) {
          legacy.click()
        } else {
          const c = getCurrentChat()
          if (c) { c.webSearch = !c.webSearch; callPersist(); callUpdate() }
        }
        syncToolsPopoverState()
      },
    )

    const pyToggle = makeToggle(
      'warpToolPython',
      'Python Lab',
      'Highlight sandboxed Run buttons for Python',
      'M8 6h8a4 4 0 0 1 4 4v2h-8v2h8v0a4 4 0 0 1-4 4H8a4 4 0 0 1-4-4v-4a4 4 0 0 1 4-4Zm2 2.5h.01M14 15.5h.01',
      () => setPythonLabEnabled(!isPythonLabEnabled()),
    )

    menu.append(webToggle, pyToggle)
    menu.addEventListener('toggle', () => {
      if (menu.matches?.(':popover-open')) {
        syncToolsPopoverState()
        const r = btn.getBoundingClientRect()
        menu.style.left = Math.max(12, Math.min(r.left, window.innerWidth - menu.offsetWidth - 12)) + 'px'
        menu.style.top = Math.max(8, r.top - menu.offsetHeight - 10) + 'px'
      }
    })

    const rawAnchor = document.getElementById('chatWeb') || document.getElementById('chatSettingsButton') || null
    const anchor = rawAnchor && rawAnchor.parentElement === tools ? rawAnchor : (document.getElementById('chatSettingsButton')?.parentElement === tools ? document.getElementById('chatSettingsButton') : null)
    tools.insertBefore(btn, anchor)
    tools.insertBefore(menu, btn.nextSibling)

    // Watch #chatWeb aria-pressed if present so dot stays synced when toggled elsewhere
    const legacyWeb = document.getElementById('chatWeb')
    if (legacyWeb) {
      new MutationObserver(syncToolsPopoverState).observe(legacyWeb, { attributes: true, attributeFilter: ['aria-pressed'] })
    }

    syncToolsPopoverState()
    return btn
  }

  /* ---------- 10. Auto-Mount & Export Browser API ---------- */

  function mount() {
    const messagesEl = document.getElementById('messages')
    if (messagesEl && !messagesEl.dataset.warpVisualsWired) {
      messagesEl.dataset.warpVisualsWired = '1'
      let pending = false
      const mo = new MutationObserver(() => {
        if (pending) return
        pending = true
        requestAnimationFrame(() => {
          pending = false
          enhanceContainer(messagesEl)
        })
      })
      mo.observe(messagesEl, { childList: true, subtree: true })
      enhanceContainer(messagesEl)
    }
    initToolsPopover()
  }

  window.warpChatVisuals = {
    ...coreApi,
    renderChartCard,
    renderSvgCard,
    renderDotCard,
    renderRichMath,
    enhanceContainer,
    enhanceRichMathInElement,
    initToolsPopover,
    syncToolsPopoverState,
    setPythonLabEnabled,
    isPythonLabEnabled,
    loadGraphviz,
    sanitizeSvgNode,
    runPythonLabBlock,
    autoRunLatestReply,
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mount)
  } else {
    mount()
  }
})(typeof window !== 'undefined' ? window : globalThis)
