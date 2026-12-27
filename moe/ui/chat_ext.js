/* WarpDrive61 Chat Mode Feature Pack (modular, zero external deps, strict CSP & XSS-safe) */
;(function (root) {
  'use strict'

  const PRESET_STORE_KEY = 'warpChatPresets'
  const LIGHT_THEMES = new Set(['paper', 'sage', 'clay'])

  const BUILTIN_PRESETS = [
    {
      id: 'default',
      name: 'Default',
      description: 'Standard WarpDrive61 assistant',
      system: '',
      builtin: true,
    },
    {
      id: 'code-reviewer',
      name: 'Code Reviewer',
      description: 'Severity-ranked bugs, security & single minimal patch',
      system:
        'You are a principal software engineer performing a high-signal code review. Prioritize correctness bugs, security vulnerabilities, concurrency/TOCTOU races, resource/DoS risks, and edge-case failures; skip trivial style nitpicks. Structure every review cleanly as: (1) a 2-3 line Verdict & Severity Summary (Critical / High / Medium), (2) numbered Findings grouped by severity with exact line citations, concrete failure/exploit trigger, and why it breaks, and (3) one single unified minimal fixed version of the code without repeating fixes twice.',
      builtin: true,
    },
    {
      id: 'deep-researcher',
      name: 'Deep Researcher',
      description: 'Dense thesis, math, comparison table & epistemic tags',
      system:
        'You are a rigorous technical researcher producing dense, decision-grade briefs. Lead with a 3-bullet Executive Verdict, then organize into tight thematic sections with concrete quantitative math/formulas, at least one compact side-by-side comparison table, and explicit epistemic tags ([Verified], [Estimate], [Open/Empirical]) distinguishing established facts from first-principles estimates and uncertainties. Surface concrete failure modes and boundary conditions. Aim for high information density (typically 700-1,300 words): zero padding, zero repetition across sections.',
      builtin: true,
    },
    {
      id: 'ui-svg-craft',
      name: 'UI & SVG Craft',
      description: 'Coherent 2.5D/isometric vector craft & editorial HTML/CSS UIs',
      system:
        'You are a senior design engineer and vector illustrator crafting clean, studio-grade standalone SVGs and vanilla HTML/CSS/JS interfaces with zero external dependencies.\n\n' +
        'For SVG illustrations (especially 2.5D, isometric, or 3/4 perspective scenes):\n' +
        '- NEVER draw a flat 2D side silhouette when 2.5D, isometric, or 3/4 view is requested. Show all three visible planes clearly (brightest sunlit top plane, mid-tone front face, darker shaded side face) aligned to one consistent 2:1 isometric diagonal (slope ±1/2) and one consistent sun direction.\n' +
        '- Stay in ONE single direct viewBox coordinate system (e.g. 0 0 800 600) — do NOT mix affine matrix() sub-transforms with raw screen coordinates, which causes detached floating parts.\n' +
        '- Keep every sub-part physically attached by reusing the exact same shared corner (x,y) coordinates between adjacent faces (e.g. cabin base polygon strictly INSIDE the top deck polygon; headlights and grille strictly INSIDE the front face polygon; wheels and dark wheel-arch recesses centered directly along the lower side-panel edge, never detached below it).\n' +
        '- Layer cleanly back-to-front in <g> groups: (1) sky/backdrop & isometric street corner (use a clean <pattern> for repeating textures like cobblestones/bricks instead of hundreds of individual shapes, plus raised sidewalk & curb with top+riser face), (2) tight dark ground contact shadow under the subject footprint, (3) crisp 3-plane main body with rich contrasting metallic/matte <defs> linear gradients, (4) flush-seated cabin/greenhouse with angled glass windows and diagonal sky reflection strips, (5) tilted elliptical wheels (tire, alloy rim, radial spokes, center cap) tucked cleanly inside dark wheel arches, (6) grille, headlights, bumpers, trim, and specular edge highlights.\n' +
        '- Frame cleanly so the hero fills ~55-70% of the viewBox with high figure-ground contrast and zero clipping.\n\n' +
        'For HTML/CSS/JS UIs:\n' +
        '- Follow Apple HIG / Linear editorial standards: generous whitespace, crisp typography with tabular-nums, calm surface hierarchy, theme-aware CSS variables (light & dark), keyboard accessibility, and zero neon AI-slop clutter.\n\n' +
        'Output hygiene: emit ONE single clean fenced code block (never double-nested fences like ```svg inside ```svg).',
      builtin: true,
    },
    {
      id: 'concise-direct',
      name: 'Concise Direct',
      description: 'One optimal direct answer, zero filler or extra variants',
      system:
        'Give the single best direct answer immediately with zero preamble, filler, or sign-off. Lead straight with the exact command, code, or answer. Do NOT dump multiple redundant alternatives—provide ONE optimal solution (plus at most one short caveat line if critical). Keep total non-code prose under 35 words unless asked to elaborate.',
      builtin: true,
    },
  ]

  const SLASH_COMMANDS = [
    { name: '/off', usage: '/off', desc: 'Disable thinking (direct reply)', args: false, level: 0 },
    { name: '/auto', usage: '/auto', desc: 'Auto+ adaptive thinking per prompt', args: false, level: 'adaptive' },
    { name: '/low', usage: '/low', desc: 'Thinking budget: 512 tokens', args: false, level: 512 },
    { name: '/medium', usage: '/medium', desc: 'Thinking budget: 2,048 tokens', args: false, level: 2048 },
    { name: '/high', usage: '/high', desc: 'Thinking budget: 4,096 tokens', args: false, level: 4096 },
    { name: '/max', usage: '/max', desc: 'Thinking budget: 8,192 tokens', args: false, level: 8192 },
    { name: '/compact', usage: '/compact', desc: 'Compact older conversation turns', args: false },
    { name: '/branch', usage: '/branch', desc: 'Fork conversation from latest turn', args: false },
    { name: '/search', usage: '/search <query>', desc: 'Search the live web with query', args: true },
    { name: '/preset', usage: '/preset <name>', desc: 'Switch system prompt preset', args: true },
    { name: '/clear', usage: '/clear', desc: 'Start a new chat', args: false },
  ]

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
    sum: '∑', int: '∫', iint: '∬', iiint: '∭', oint: '∮', prod: '∏', coprod: '∐',
    le: '≤', leq: '≤', ge: '≥', geq: '≥', neq: '≠', ne: '≠',
    approx: '≈', equiv: '≡', sim: '∼', simeq: '≃', cong: '≅', propto: '∝',
    to: '→', rightarrow: '→', leftarrow: '←', leftrightarrow: '↔',
    Rightarrow: '⇒', Leftarrow: '⇐', Leftrightarrow: '⇔', mapsto: '↦',
    infty: '∞', times: '×', cdot: '·', div: '÷', pm: '±', mp: '∓',
    partial: '∂', nabla: '∇', in: '∈', notin: '∉', ni: '∋',
    subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇',
    cup: '∪', cap: '∩', setminus: '∖', emptyset: '∅', varnothing: '∅',
    forall: '∀', exists: '∃', nexists: '∄', neg: '¬', lnot: '¬',
    land: '∧', wedge: '∧', lor: '∨', vee: '∨',
    oplus: '⊕', otimes: '⊗', perp: '⊥', parallel: '∥', angle: '∠',
    degree: '°', circ: '∘', dots: '…', ldots: '…', cdots: '⋯', vdots: '⋮',
    therefore: '∴', because: '∵', langle: '⟨', rangle: '⟩',
    hbar: 'ℏ', ell: 'ℓ', aleph: 'ℵ', prime: '′',
    quad: ' ', qquad: '  ',
    sin: 'sin', cos: 'cos', tan: 'tan', cot: 'cot', sec: 'sec', csc: 'csc',
    log: 'log', ln: 'ln', exp: 'exp', lim: 'lim', max: 'max', min: 'min',
    sup: 'sup', inf: 'inf', det: 'det', dim: 'dim', arg: 'arg', mod: 'mod',
  }

  const BB_MAP = {
    R: 'ℝ', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', C: 'ℂ', F: '𝔽', P: 'ℙ', E: '𝔼',
  }

  const OP_COMMANDS = new Set([
    'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'log', 'ln', 'exp',
    'lim', 'max', 'min', 'sup', 'inf', 'det', 'dim', 'arg', 'mod',
  ])

  function escapeHtml(s) {
    return String(s ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;')
  }

  function safeHttpUrl(url) {
    try {
      const s = String(url || '').trim()
      if (!/^https?:\/\//i.test(s)) return null
      const u = new URL(s)
      return (u.protocol === 'http:' || u.protocol === 'https:') ? u.href : null
    } catch {
      return null
    }
  }

  function makeId() {
    try {
      if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
        return crypto.randomUUID()
      }
    } catch {}
    return 'id-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10)
  }

  function cloneValue(v) {
    try {
      if (typeof structuredClone === 'function') return structuredClone(v)
    } catch {}
    return JSON.parse(JSON.stringify(v))
  }

  /* ---------- Pure-JS Lightweight LaTeX Math Formatter ---------- */

  function readBalancedGroup(src, pos) {
    while (pos < src.length && src[pos] === ' ') pos++
    if (pos >= src.length) return { content: '', end: pos }
    if (src[pos] === '{') {
      let depth = 0
      const start = pos + 1
      for (let i = pos; i < src.length; i++) {
        if (src[i] === '\\' && i + 1 < src.length) {
          i++
          continue
        }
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

  function readOptionalBracket(src, pos) {
    while (pos < src.length && src[pos] === ' ') pos++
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

  function compileLatexInner(src, depth = 0) {
    if (depth > 8) return escapeHtml(src)
    let out = ''
    let i = 0
    while (i < src.length) {
      const ch = src[i]
      if (ch === '\\') {
        const next = src[i + 1]
        if (!next) {
          out += '\\'
          i++
          continue
        }
        if (next === ',' || next === ';' || next === ':') {
          out += '&#8239;'
          i += 2
          continue
        }
        if (next === ' ') {
          out += '&nbsp;'
          i += 2
          continue
        }
        if (next === '{' || next === '}' || next === '$' || next === '%' || next === '_' || next === '&' || next === '#') {
          out += escapeHtml(next)
          i += 2
          continue
        }
        if (next === '\\') {
          out += '<br>'
          i += 2
          continue
        }
        const m = src.slice(i + 1).match(/^[a-zA-Z]+/)
        if (!m) {
          out += escapeHtml(next)
          i += 2
          continue
        }
        const cmd = m[0]
        i += 1 + cmd.length
        if (cmd === 'left' || cmd === 'right' || cmd === 'big' || cmd === 'Big' || cmd === 'bigg' || cmd === 'Bigg') {
          continue
        }
        if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac') {
          const num = readBalancedGroup(src, i)
          const den = readBalancedGroup(src, num.end)
          i = den.end
          out += '<span class="warp-frac"><span class="warp-num">' +
            compileLatexInner(num.content, depth + 1) +
            '</span><span class="warp-den">' +
            compileLatexInner(den.content, depth + 1) +
            '</span></span>'
          continue
        }
        if (cmd === 'sqrt') {
          const opt = readOptionalBracket(src, i)
          const arg = readBalancedGroup(src, opt ? opt.end : i)
          i = arg.end
          const rootSup = opt ? '<sup>' + compileLatexInner(opt.content, depth + 1) + '</sup>' : ''
          out += '<span class="warp-sqrt">' + rootSup + '<span class="warp-radical">√</span><span class="warp-radicand">' +
            compileLatexInner(arg.content, depth + 1) +
            '</span></span>'
          continue
        }
        if (cmd === 'mathbb') {
          const arg = readBalancedGroup(src, i)
          i = arg.end
          const mapped = [...arg.content.trim()].map(c => BB_MAP[c] || escapeHtml(c)).join('')
          out += '<span class="warp-op">' + mapped + '</span>'
          continue
        }
        if (cmd === 'text' || cmd === 'textrm' || cmd === 'mathrm' || cmd === 'operatorname') {
          const arg = readBalancedGroup(src, i)
          i = arg.end
          out += '<span class="warp-text">' + escapeHtml(arg.content) + '</span>'
          continue
        }
        if (cmd === 'mathbf' || cmd === 'textbf' || cmd === 'boldsymbol') {
          const arg = readBalancedGroup(src, i)
          i = arg.end
          out += '<strong>' + compileLatexInner(arg.content, depth + 1) + '</strong>'
          continue
        }
        if (cmd === 'mathit' || cmd === 'textit') {
          const arg = readBalancedGroup(src, i)
          i = arg.end
          out += '<em>' + compileLatexInner(arg.content, depth + 1) + '</em>'
          continue
        }
        if (cmd === 'overline' || cmd === 'bar') {
          const arg = readBalancedGroup(src, i)
          i = arg.end
          out += '<span style="text-decoration:overline">' + compileLatexInner(arg.content, depth + 1) + '</span>'
          continue
        }
        if (Object.hasOwn(GREEK_MAP, cmd)) {
          out += GREEK_MAP[cmd]
          continue
        }
        if (Object.hasOwn(SYMBOL_MAP, cmd)) {
          const sym = SYMBOL_MAP[cmd]
          out += OP_COMMANDS.has(cmd)
            ? '<span class="warp-op">' + sym + '</span>'
            : '<span class="warp-op">' + sym + '</span>'
          continue
        }
        out += '<span class="warp-op">\\' + escapeHtml(cmd) + '</span>'
        continue
      }
      if (ch === '^') {
        const arg = readBalancedGroup(src, i + 1)
        i = arg.end
        out += '<sup>' + compileLatexInner(arg.content, depth + 1) + '</sup>'
        continue
      }
      if (ch === '_') {
        const arg = readBalancedGroup(src, i + 1)
        i = arg.end
        out += '<sub>' + compileLatexInner(arg.content, depth + 1) + '</sub>'
        continue
      }
      if (ch === '{' || ch === '}') {
        i++
        continue
      }
      if (ch === '-' && depth >= 0) {
        out += '<span class="warp-op">−</span>'
        i++
        continue
      }
      out += escapeHtml(ch)
      i++
    }
    return out
  }

  function formatLatex(expr, isBlock = false) {
    const clean = String(expr ?? '').trim()
    if (!clean) return ''
    const inner = compileLatexInner(clean, 0)
    return isBlock
      ? '<div class="warp-math-block" role="math" aria-label="' + escapeHtml(clean) + '">' + inner + '</div>'
      : '<span class="warp-math" role="math" aria-label="' + escapeHtml(clean) + '">' + inner + '</span>'
  }

  function isValidInlineDollarExpr(expr) {
    if (!expr || expr.length > 200 || expr.includes('\n')) return false
    // Reject leading/trailing whitespace (e.g. "$ 5 or 10 $")
    if (/^\s|\s$/.test(expr)) return false
    // Reject pure numeric/price tokens like "$100$", "$19.99$"
    if (/^[\d.,]+$/.test(expr)) return false
    return true
  }

  function splitMathSegments(text) {
    const parts = []
    // Order: display $$...$$, display \[...\], inline \(...\), inline $...$
    const re = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([^\n]+?)\\\)|(?<!\\)\$(?!\s)([^\n$]{1,200}?)(?<!\s)\$(?!\d)/g
    let last = 0
    for (const m of text.matchAll(re)) {
      const start = m.index
      const raw = m[0]
      if (start > last) parts.push({ type: 'text', value: text.slice(last, start) })
      if (m[1] !== undefined) {
        parts.push({ type: 'block', value: m[1] })
      } else if (m[2] !== undefined) {
        parts.push({ type: 'block', value: m[2] })
      } else if (m[3] !== undefined) {
        parts.push({ type: 'inline', value: m[3] })
      } else if (m[4] !== undefined) {
        if (isValidInlineDollarExpr(m[4])) {
          parts.push({ type: 'inline', value: m[4] })
        } else {
          parts.push({ type: 'text', value: raw })
        }
      }
      last = start + raw.length
    }
    if (last < text.length) parts.push({ type: 'text', value: text.slice(last) })
    return parts
  }

  function renderMathText(plainText) {
    const segs = splitMathSegments(String(plainText ?? ''))
    if (!segs.some(s => s.type !== 'text')) return null
    return segs.map(s => {
      if (s.type === 'block') return formatLatex(s.value, true)
      if (s.type === 'inline') return formatLatex(s.value, false)
      return escapeHtml(s.value)
    }).join('')
  }

  function renderMathInHtml(html) {
    // Splits HTML into tags vs text outside <code>/<pre>/<script>/<style>
    const input = String(html ?? '')
    const tokenRe = /(<\/?(?:code|pre|script|style)\b[^>]*>|<[^>]+>)/gi
    let out = ''
    let skipDepth = 0
    let last = 0
    for (const m of input.matchAll(tokenRe)) {
      const text = input.slice(last, m.index)
      if (text) {
        if (skipDepth === 0) {
          const rendered = renderMathText(text)
          out += rendered !== null ? rendered : text
        } else {
          out += text
        }
      }
      const tag = m[0]
      if (/^<(?:code|pre|script|style)\b/i.test(tag) && !/\/>$/.test(tag)) skipDepth++
      else if (/^<\/(?:code|pre|script|style)\s*>/i.test(tag) && skipDepth > 0) skipDepth--
      out += tag
      last = m.index + tag.length
    }
    const tail = input.slice(last)
    if (tail) {
      if (skipDepth === 0) {
        const rendered = renderMathText(tail)
        out += rendered !== null ? rendered : tail
      } else {
        out += tail
      }
    }
    return out
  }

  /* ---------- Preset Helpers (Pure + localStorage) ---------- */

  function readCustomPresets(storage) {
    const st = storage || (typeof localStorage !== 'undefined' ? localStorage : null)
    if (!st) return []
    try {
      const raw = JSON.parse(st.getItem(PRESET_STORE_KEY) || '[]')
      if (!Array.isArray(raw)) return []
      return raw
        .filter(p => p && typeof p.name === 'string' && p.name.trim() && typeof p.system === 'string')
        .map(p => ({
          id: String(p.id || 'custom-' + p.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')),
          name: p.name.trim().slice(0, 48),
          description: String(p.description || 'Custom preset').slice(0, 120),
          system: p.system,
          builtin: false,
        }))
    } catch {
      return []
    }
  }

  function writeCustomPresets(list, storage) {
    const st = storage || (typeof localStorage !== 'undefined' ? localStorage : null)
    if (!st) return false
    try {
      st.setItem(PRESET_STORE_KEY, JSON.stringify(list))
      return true
    } catch {
      return false
    }
  }

  function getPresets(storage) {
    return [...BUILTIN_PRESETS, ...readCustomPresets(storage)]
  }

  function findPreset(query, storage) {
    const q = String(query || '').trim().toLowerCase()
    if (!q) return null
    const all = getPresets(storage)
    return (
      all.find(p => p.id.toLowerCase() === q || p.name.toLowerCase() === q) ||
      all.find(p => p.name.toLowerCase().startsWith(q) || p.id.toLowerCase().startsWith(q)) ||
      all.find(p => p.name.toLowerCase().includes(q)) ||
      null
    )
  }

  function saveCustomPreset(name, system, description = 'Custom preset', storage, editId = null) {
    const cleanName = String(name || '').trim().slice(0, 48)
    if (!cleanName) throw new Error('Preset name is required')
    if (BUILTIN_PRESETS.some(p => p.name.toLowerCase() === cleanName.toLowerCase())) {
      throw new Error('Cannot overwrite a built-in preset')
    }
    const cleanSys = String(system ?? '')
    const existing = readCustomPresets(storage).filter(p =>
      p.name.toLowerCase() !== cleanName.toLowerCase() && (!editId || p.id !== editId)
    )
    const entry = {
      id: editId || ('custom-' + cleanName.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '-' + Date.now().toString(36).slice(-4)),
      name: cleanName,
      description: String(description || 'Custom profile').slice(0, 120),
      system: cleanSys,
      builtin: false,
    }
    existing.push(entry)
    writeCustomPresets(existing, storage)
    return entry
  }

  function deleteCustomPreset(nameOrId, storage) {
    const target = String(nameOrId || '').trim().toLowerCase()
    const current = readCustomPresets(storage)
    const next = current.filter(p => p.name.toLowerCase() !== target && p.id.toLowerCase() !== target)
    if (next.length === current.length) return false
    writeCustomPresets(next, storage)
    return true
  }

  /* ---------- Slash Command Parsing ---------- */

  function parseSlashCommand(input) {
    const raw = String(input ?? '')
    if (!raw.startsWith('/') || raw.includes('\n')) return null
    const m = raw.match(/^\/([a-zA-Z]*)(?:\s+(.*))?$/)
    if (!m) return null
    const name = '/' + m[1].toLowerCase()
    const arg = (m[2] ?? '').trim()
    const exact = SLASH_COMMANDS.find(c => c.name === name) || null
    const matches = SLASH_COMMANDS.filter(c => c.name.startsWith(name))
    return { raw, name, arg, exact, matches }
  }

  /* ---------- Pure Queue & Branch Logic (testable standalone) ---------- */

  function createQueueController() {
    let items = []
    let paused = false
    return {
      enqueue(text, opts = {}) {
        const clean = String(text ?? '')
        const images = Array.isArray(opts.images) ? opts.images.slice() : []
        const files = Array.isArray(opts.files) ? opts.files.slice() : []
        if (!clean.trim() && !images.length && !files.length) return null
        const entry = {
          id: opts.id || makeId(),
          text: clean,
          images,
          files,
          createdAt: Date.now(),
        }
        items.push(entry)
        return entry
      },
      getAll() {
        return items.slice()
      },
      remove(id) {
        const idx = items.findIndex(x => x.id === id)
        if (idx === -1) return null
        return items.splice(idx, 1)[0]
      },
      popNext() {
        if (!items.length) return null
        return items.shift()
      },
      clear() {
        items = []
        paused = false
      },
      size() {
        return items.length
      },
      isPaused() {
        return paused
      },
      setPaused(v) {
        paused = !!v
      },
    }
  }

  function getSiblingBranches(chatList, activeChat) {
    const group = activeChat?.branchGroup
    if (!group) return activeChat ? [activeChat] : []
    const seen = new Set()
    const out = []
    const pool = Array.isArray(chatList) ? chatList.slice() : []
    if (activeChat && !pool.some(c => c && c.id === activeChat.id)) {
      pool.push(activeChat)
    }
    for (const c of pool) {
      if (!c || c.branchGroup !== group || seen.has(c.id)) continue
      seen.add(c.id)
      out.push(c)
    }
    out.sort((a, b) => {
      const aRoot = a.parentId ? 1 : 0
      const bRoot = b.parentId ? 1 : 0
      if (aRoot !== bRoot) return aRoot - bRoot
      const at = Number(a.branchCreatedAt || a.touched || 0)
      const bt = Number(b.branchCreatedAt || b.touched || 0)
      if (at !== bt) return at - bt
      return String(a.id).localeCompare(String(b.id))
    })
    return out
  }

  function buildForkChat(sourceChat, turnIdx) {
    if (!sourceChat || !Array.isArray(sourceChat.messages)) return null
    const idx = Number(turnIdx)
    if (!Number.isInteger(idx) || idx < 0 || idx >= sourceChat.messages.length) return null
    if (!sourceChat.branchGroup) sourceChat.branchGroup = makeId()
    const branch = cloneValue(sourceChat)
    branch.id = makeId()
    branch.parentId = sourceChat.id
    branch.branchAt = idx
    branch.branchGroup = sourceChat.branchGroup
    branch.branchCreatedAt = Date.now()
    branch.pinned = false
    branch.touched = Date.now()
    const baseTitle = String(sourceChat.title || 'Chat').replace(/^Branch · /, '')
    branch.title = 'Branch · ' + baseTitle
    branch.messages = branch.messages.slice(0, idx + 1)
    if (branch.memory && branch.memory.until > idx + 1) delete branch.memory
    branch.used = 0
    return branch
  }

  /* ---------- Exported Core API (works in Node & Browser) ---------- */

  const coreApi = {
    BUILTIN_PRESETS,
    SLASH_COMMANDS,
    escapeHtml,
    safeHttpUrl,
    formatLatex,
    renderMathInHtml,
    splitMathSegments,
    getPresets,
    findPreset,
    saveCustomPreset,
    deleteCustomPreset,
    parseSlashCommand,
    createQueueController,
    getSiblingBranches,
    buildForkChat,
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = coreApi
  }

  // Stop here when loaded outside a browser (e.g. Node unit tests)
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return
  }

  /* ---------- Browser Runtime ---------- */

  const $ = id => document.getElementById(id)
  const isWorking = () => document.body.classList.contains('working')
  const isBusyNow = () => {
    try { return typeof busy !== 'undefined' && !!busy } catch { return false }
  }
  const getCurrentChat = () => {
    try { return typeof current !== 'undefined' ? current : null } catch { return null }
  }
  const getChatsList = () => {
    try { return typeof chats !== 'undefined' && Array.isArray(chats) ? chats : [] } catch { return [] }
  }
  const notify = msg => {
    try {
      if (typeof toast === 'function') { toast(msg); return }
    } catch {}
    const n = $('notice')
    if (n) { n.textContent = msg; n.hidden = false }
  }
  const callUpdate = () => {
    try { if (typeof update === 'function') update() } catch {}
  }
  const callPersist = () => {
    try { if (typeof persist === 'function') persist() } catch {}
  }
  const callResize = () => {
    try { if (typeof resize === 'function') resize() } catch {}
  }
  const callShowFiles = () => {
    try { if (typeof showFiles === 'function') showFiles() } catch {}
  }
  const callOpenChat = c => {
    try { if (typeof openChat === 'function') openChat(c) } catch {}
  }
  const callSubmit = () => {
    try { if (typeof submit === 'function') return submit() } catch {}
  }
  const callCloseStudio = () => {
    try { if (typeof closeStudio === 'function') closeStudio() } catch {}
  }

  const queueCtrl = createQueueController()
  let mermaidLoadPromise = null
  let mermaidRenderSeq = 0
  let slashActiveIdx = 0
  let slashVisible = false
  let prevBusy = false
  let dispatchingQueue = false
  let queueReplyHandledForLen = -1

  /* ---------- Feature 1: Follow-up Message Queue ---------- */

  function readDraftPayload() {
    const p = $('prompt')
    const text = p ? p.value : ''
    let images = []
    let files = []
    try {
      if (typeof attachments !== 'undefined' && Array.isArray(attachments)) {
        images = attachments.filter(a => a && a.kind === 'image').map(a => cloneValue(a))
        files = attachments.filter(a => a && a.kind !== 'image').map(a => cloneValue(a))
      }
    } catch {}
    return { text, images, files }
  }

  function clearComposerDraft() {
    const p = $('prompt')
    if (p) p.value = ''
    try {
      if (typeof attachments !== 'undefined' && Array.isArray(attachments)) {
        attachments.length = 0
      }
    } catch {}
    callResize()
    callShowFiles()
    callUpdate()
  }

  function applyPayloadToComposer(entry) {
    const p = $('prompt')
    if (p) p.value = entry.text || ''
    try {
      if (typeof attachments !== 'undefined' && Array.isArray(attachments)) {
        attachments.length = 0
        for (const f of (entry.files || [])) attachments.push(cloneValue(f))
        for (const im of (entry.images || [])) attachments.push(cloneValue(im))
      }
    } catch {}
    callResize()
    callShowFiles()
    callUpdate()
  }

  function renderQueueBar() {
    const bar = $('chatQueueBar')
    if (!bar) return
    const items = queueCtrl.getAll()
    bar.replaceChildren()
    if (!items.length || isWorking()) {
      bar.hidden = true
      return
    }
    bar.hidden = false
    const header = document.createElement('div')
    header.className = 'chat-queue-header'
    const label = document.createElement('span')
    label.textContent = queueCtrl.isPaused()
      ? 'Queued (' + items.length + ') · paused after stop/error'
      : 'Queued follow-ups (' + items.length + ')'
    const clearBtn = document.createElement('button')
    clearBtn.type = 'button'
    clearBtn.textContent = 'Clear all'
    clearBtn.onclick = () => { queueCtrl.clear(); renderQueueBar() }
    header.append(label, clearBtn)

    const list = document.createElement('div')
    list.className = 'chat-queue-list'
    items.forEach((item, idx) => {
      const chip = document.createElement('div')
      chip.className = 'chat-queue-chip'
      chip.dataset.queueId = item.id

      const txtBtn = document.createElement('button')
      txtBtn.type = 'button'
      txtBtn.className = 'chat-queue-text'
      txtBtn.title = 'Click to edit in prompt'
      const preview = (item.text || '').trim().replace(/\s+/g, ' ') || '[attachments]'
      txtBtn.textContent = preview.length > 64 ? preview.slice(0, 61) + '…' : preview
      txtBtn.onclick = () => editQueued(item.id)
      chip.append(txtBtn)

      const attCount = (item.images?.length || 0) + (item.files?.length || 0)
      if (attCount > 0) {
        const badge = document.createElement('span')
        badge.className = 'chat-queue-badge'
        badge.textContent = '+' + attCount
        chip.append(badge)
      }

      if (idx === 0 && (queueCtrl.isPaused() || (!isBusyNow() && items.length > 0))) {
        const sendBtn = document.createElement('button')
        sendBtn.type = 'button'
        sendBtn.className = 'chat-queue-send'
        sendBtn.textContent = 'Send next'
        sendBtn.onclick = () => dispatchNextQueued(true)
        chip.append(sendBtn)
      }

      const rmBtn = document.createElement('button')
      rmBtn.type = 'button'
      rmBtn.className = 'chat-queue-rm'
      rmBtn.title = 'Remove from queue'
      rmBtn.setAttribute('aria-label', 'Remove queued message')
      rmBtn.textContent = '×'
      rmBtn.onclick = () => removeQueued(item.id)
      chip.append(rmBtn)

      list.append(chip)
    })
    bar.append(header, list)
  }

  function queueMessage(text, opts = {}) {
    const entry = queueCtrl.enqueue(text, opts)
    if (!entry) return null
    renderQueueBar()
    return entry
  }

  function removeQueued(id) {
    const removed = queueCtrl.remove(id)
    if (!queueCtrl.size()) queueCtrl.setPaused(false)
    renderQueueBar()
    return removed
  }

  function editQueued(id) {
    const item = queueCtrl.remove(id)
    if (!item) return null
    if (!queueCtrl.size()) queueCtrl.setPaused(false)
    applyPayloadToComposer(item)
    const p = $('prompt')
    if (p) p.focus()
    renderQueueBar()
    return item
  }

  function detectLastReplyFailed(statusInfo) {
    if (statusInfo && typeof statusInfo === 'object') {
      if (statusInfo.stopped || statusInfo.failed || statusInfo.error) return true
      if (statusInfo.ok === true) return false
    }
    const c = getCurrentChat()
    const last = c?.messages?.at(-1)
    if (!last || last.role !== 'assistant') return false
    const stats = String(last.stats || '')
    if (/^Stopped\b|Connection interrupted|failed|error/i.test(stats)) return true
    if (last.truncated && !String(last.content || '').trim()) return true
    return false
  }

  function dispatchNextQueued(force = false) {
    if (dispatchingQueue || isWorking() || isBusyNow()) return false
    if (!force && queueCtrl.isPaused()) return false
    const next = queueCtrl.popNext()
    if (!next) { renderQueueBar(); return false }
    queueCtrl.setPaused(false)
    dispatchingQueue = true
    try {
      applyPayloadToComposer(next)
      renderQueueBar()
      Promise.resolve().then(() => {
        try { callSubmit() } finally { dispatchingQueue = false }
      })
      return true
    } catch {
      dispatchingQueue = false
      return false
    }
  }

  function onReplyDone(statusInfo) {
    if (isWorking()) return
    const c = getCurrentChat()
    const msgLen = c?.messages?.length ?? -1
    if (msgLen === queueReplyHandledForLen && !statusInfo) return
    queueReplyHandledForLen = msgLen
    if (!queueCtrl.size()) { renderQueueBar(); return }
    if (detectLastReplyFailed(statusInfo)) {
      queueCtrl.setPaused(true)
      renderQueueBar()
      return
    }
    dispatchNextQueued(false)
  }

  function queueCurrentDraft() {
    const payload = readDraftPayload()
    if (!payload.text.trim() && !payload.images.length && !payload.files.length) return false
    queueMessage(payload.text, { images: payload.images, files: payload.files })
    clearComposerDraft()
    notify('Queued follow-up message')
    return true
  }

  function syncQueueControls() {
    const busy = isBusyNow()
    const working = isWorking()
    const qBtn = $('chatQueueBtn')
    if (qBtn) {
      qBtn.hidden = !(busy && !working)
    }
    const p = $('prompt')
    if (p && busy && !working) {
      // Keep prompt editable while generating in Chat mode
      if (p.readOnly) p.readOnly = false
      if (p.disabled) p.disabled = false
    }
    if (prevBusy && !busy && !working) {
      onReplyDone()
    }
    prevBusy = busy
    renderQueueBar()
  }

  /* ---------- Feature 2: Enhanced Branching & Sibling Switcher ---------- */

  function forkFromTurn(turnIdx) {
    if (isBusyNow()) { notify('Stop generation first'); return null }
    const c = getCurrentChat()
    if (!c) return null
    const idx = turnIdx === undefined ? c.messages.length - 1 : Number(turnIdx)
    const branch = buildForkChat(c, idx)
    if (!branch) return null
    callPersist()
    callOpenChat(branch)
    callPersist()
    renderBranchBar()
    notify('Branched from turn ' + (idx + 1))
    return branch
  }

  function switchSibling(delta) {
    if (isBusyNow()) { notify('Stop generation first'); return false }
    const c = getCurrentChat()
    if (!c) return false
    const sibs = getSiblingBranches(getChatsList(), c)
    if (sibs.length < 2) return false
    const idx = sibs.findIndex(s => s.id === c.id)
    if (idx === -1) return false
    const targetIdx = (idx + delta + sibs.length) % sibs.length
    callOpenChat(sibs[targetIdx])
    renderBranchBar()
    return true
  }

  function renderBranchBar() {
    const bar = $('chatBranchBar')
    if (!bar) return
    const c = getCurrentChat()
    if (!c || isWorking() || !c.messages?.length) {
      bar.hidden = true
      return
    }
    const sibs = getSiblingBranches(getChatsList(), c)
    if (sibs.length < 2) {
      bar.hidden = true
      return
    }
    const idx = Math.max(0, sibs.findIndex(s => s.id === c.id))
    bar.hidden = false
    bar.replaceChildren()

    const prevBtn = document.createElement('button')
    prevBtn.type = 'button'
    prevBtn.textContent = '‹'
    prevBtn.title = 'Previous branch'
    prevBtn.setAttribute('aria-label', 'Previous branch')
    prevBtn.onclick = () => switchSibling(-1)

    const label = document.createElement('span')
    label.className = 'branch-label'
    label.textContent = 'Branch ' + (idx + 1) + ' / ' + sibs.length
    label.title = c.title || ''

    const nextBtn = document.createElement('button')
    nextBtn.type = 'button'
    nextBtn.textContent = '›'
    nextBtn.title = 'Next branch'
    nextBtn.setAttribute('aria-label', 'Next branch')
    nextBtn.onclick = () => switchSibling(1)

    const forkBtn = document.createElement('button')
    forkBtn.type = 'button'
    forkBtn.className = 'branch-fork'
    forkBtn.textContent = 'Fork'
    forkBtn.title = 'Create another branch from the last message'
    forkBtn.onclick = () => forkFromTurn(c.messages.length - 1)

    bar.append(prevBtn, label, nextBtn, forkBtn)
  }

  function injectUserForkButtons(container) {
    if (!container || isBusyNow()) return
    const wraps = container.querySelectorAll('.userWrap')
    wraps.forEach(wrap => {
      const actions = wrap.querySelector('.userActions')
      const msgEl = wrap.querySelector('.user[data-msg]')
      if (!actions || !msgEl) return
      if (actions.querySelector('.chatForkUser')) return
      const turnIdx = msgEl.dataset.msg
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'chatForkUser'
      btn.dataset.forkTurn = turnIdx
      btn.title = 'Fork conversation from this prompt'
      btn.setAttribute('aria-label', 'Fork conversation from this prompt')
      btn.innerHTML = (typeof icon === 'function' ? icon('reuse') : '⑂')
      btn.onclick = e => {
        e.stopPropagation()
        forkFromTurn(Number(turnIdx))
      }
      actions.append(btn)
    })
  }

  /* ---------- Feature 3: Iterative Web + Research Fetch ---------- */

  function normalizeResearchPayload(data) {
    const rawResults = Array.isArray(data?.results) ? data.results : []
    const results = rawResults
      .map(r => {
        const url = safeHttpUrl(r?.url)
        if (!url) return null
        return {
          title: String(r?.title || url).slice(0, 200),
          url,
          snippet: String(r?.snippet || '').slice(0, 800),
        }
      })
      .filter(Boolean)
    const rawExcerpts = Array.isArray(data?.excerpts) ? data.excerpts : []
    const excerpts = rawExcerpts
      .map(x => {
        const url = safeHttpUrl(x?.url)
        if (!url) return null
        return {
          url,
          title: String(x?.title || url).slice(0, 200),
          text: String(x?.text || x?.excerpt || '').slice(0, 4000),
        }
      })
      .filter(Boolean)
    return { results, excerpts }
  }

  async function fetchResearch(query, signal) {
    const q = String(query || '').trim().slice(0, 300)
    if (!q) return { results: [], excerpts: [] }

    // 1. Prefer window.__warpAsk if exposed
    if (typeof window.__warpAsk === 'function') {
      try {
        const res = await window.__warpAsk('chat_research', { query: q }, signal)
        return normalizeResearchPayload(res)
      } catch (err) {
        if (err?.name === 'AbortError') throw err
      }
    }

    // 2. Direct POST to /control/chat_research
    const hdrs = { 'Content-Type': 'application/json' }
    if (window.__warpControlToken) {
      hdrs['X-Warp-Control'] = String(window.__warpControlToken)
    }
    try {
      const key = typeof sessionStorage !== 'undefined' ? (sessionStorage.warpKey || 'local') : 'local'
      hdrs['Authorization'] = 'Bearer ' + key
    } catch {}

    try {
      const resp = await fetch('/control/chat_research', {
        method: 'POST',
        headers: hdrs,
        signal,
        body: JSON.stringify({ query: q }),
      })
      if (resp.ok) {
        const data = await resp.json()
        return normalizeResearchPayload(data)
      }
    } catch (err) {
      if (err?.name === 'AbortError') throw err
    }

    // 3. Fallback cleanly to window.__warpSearch
    if (typeof window.__warpSearch === 'function') {
      const sr = await window.__warpSearch(q, 5, signal)
      return normalizeResearchPayload({ results: sr?.results || [], excerpts: [] })
    }

    return { results: [], excerpts: [] }
  }

  /* ---------- Feature 4: Inline Math + Mermaid + Canvas Round-Trip ---------- */

  function enhanceMathInElement(containerEl) {
    if (!containerEl || typeof document.createTreeWalker !== 'function') return
    const answers = containerEl.classList?.contains('answer')
      ? [containerEl]
      : [...containerEl.querySelectorAll('.answer')]
    for (const ans of answers) {
      const walker = document.createTreeWalker(ans, NodeFilter.SHOW_TEXT, {
        acceptNode(node) {
          const parent = node.parentElement
          if (!parent) return NodeFilter.FILTER_REJECT
          if (parent.closest('code, pre, script, style, .block, .warp-math, .warp-math-block, .warp-mermaid-wrap')) {
            return NodeFilter.FILTER_REJECT
          }
          const val = node.nodeValue || ''
          if (!val.includes('$') && !val.includes('\\(') && !val.includes('\\[')) {
            return NodeFilter.FILTER_REJECT
          }
          return NodeFilter.FILTER_ACCEPT
        },
      })
      const nodes = []
      while (walker.nextNode()) nodes.push(walker.currentNode)
      for (const textNode of nodes) {
        const rendered = renderMathText(textNode.nodeValue || '')
        if (rendered === null) continue
        const tpl = document.createElement('template')
        tpl.innerHTML = rendered
        textNode.replaceWith(tpl.content)
      }
    }
  }

  function loadMermaid() {
    if (window.mermaid && typeof window.mermaid.render === 'function') {
      return Promise.resolve(window.mermaid)
    }
    if (mermaidLoadPromise) return mermaidLoadPromise
    mermaidLoadPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = '/studio-assets/mermaid.js'
      script.async = true
      script.onload = () => {
        if (window.mermaid && typeof window.mermaid.render === 'function') {
          resolve(window.mermaid)
        } else {
          reject(new Error('Mermaid script loaded without mermaid API'))
        }
      }
      script.onerror = () => {
        mermaidLoadPromise = null
        reject(new Error('Mermaid renderer unavailable'))
      }
      document.head.append(script)
    })
    return mermaidLoadPromise
  }

  function getMermaidTheme() {
    const t = document.documentElement.dataset.theme || 'mint'
    return LIGHT_THEMES.has(t) ? 'default' : 'dark'
  }

  async function renderMermaidBlock(block, previewEl, toggleBtn) {
    const pre = block.querySelector('pre')
    const code = pre ? pre.textContent.trim() : ''
    if (!code) return
    previewEl.textContent = 'Rendering diagram…'
    previewEl.hidden = false
    if (pre) pre.hidden = true
    if (toggleBtn) { toggleBtn.textContent = 'Source'; toggleBtn.classList.add('active') }
    try {
      const mermaid = await loadMermaid()
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: getMermaidTheme(),
      })
      const id = 'warp-mmd-' + (++mermaidRenderSeq)
      const result = await mermaid.render(id, code)
      previewEl.innerHTML = result?.svg || ''
      previewEl.classList.remove('warp-mermaid-error')
    } catch (err) {
      previewEl.classList.add('warp-mermaid-error')
      previewEl.textContent = 'Diagram preview unavailable: ' + (err?.message || 'syntax error')
      if (pre) pre.hidden = false
      if (toggleBtn) { toggleBtn.textContent = 'Diagram'; toggleBtn.classList.remove('active') }
    }
  }

  function enhanceMermaidInElement(containerEl) {
    if (!containerEl) return
    const blocks = containerEl.querySelectorAll('.block[data-language="mermaid"]')
    blocks.forEach(block => {
      if (block.dataset.warpMermaid === '1') return
      block.dataset.warpMermaid = '1'
      const header = block.querySelector('div')
      const pre = block.querySelector('pre')
      if (!header || !pre) return

      const previewEl = document.createElement('div')
      previewEl.className = 'warp-mermaid-wrap'
      previewEl.hidden = true
      block.insertBefore(previewEl, pre)

      const toggleBtn = document.createElement('button')
      toggleBtn.type = 'button'
      toggleBtn.className = 'warp-mermaid-toggle'
      toggleBtn.textContent = 'Diagram'
      toggleBtn.title = 'Toggle rendered Mermaid diagram'
      toggleBtn.onclick = e => {
        e.stopPropagation()
        if (!previewEl.hidden) {
          previewEl.hidden = true
          pre.hidden = false
          toggleBtn.textContent = 'Diagram'
          toggleBtn.classList.remove('active')
        } else if (previewEl.querySelector('svg')) {
          previewEl.hidden = false
          pre.hidden = true
          toggleBtn.textContent = 'Source'
          toggleBtn.classList.add('active')
        } else {
          renderMermaidBlock(block, previewEl, toggleBtn)
        }
      }
      header.insertBefore(toggleBtn, header.querySelector('.saveCode') || null)
      if (!isBusyNow() && codeLooksCompleteMermaid(pre.textContent || '')) {
        renderMermaidBlock(block, previewEl, toggleBtn)
      }
    })
  }

  function codeLooksCompleteMermaid(src) {
    const s = String(src || '').trim()
    return s.length >= 12 && /^(?:graph|flowchart|sequenceDiagram|classDiagram|stateDiagram|erDiagram|gantt|pie|gitGraph|mindmap|timeline|quadrantChart|xychart-beta)\b/i.test(s)
  }

  function enhanceMessage(containerEl) {
    const target = containerEl || $('messages')
    if (!target) return
    enhanceMathInElement(target)
    enhanceMermaidInElement(target)
    injectUserForkButtons(target)
  }

  function sendStudioEditsToChat() {
    let art = null
    try { art = typeof artifact !== 'undefined' ? artifact : null } catch {}
    if (!art || art.binary || isWorking()) return
    const srcEl = $('source')
    const p = $('prompt')
    if (!srcEl || !p) return
    const fname = $('filename')?.value || ('artifact.' + (art.type || 'txt'))
    const edited = srcEl.value
    const changed = edited !== art.source
    const fence = '`'.repeat(3)
    const lang = art.type && art.type !== 'code' ? art.type : ''
    const header = changed
      ? 'I edited `' + fname + '` in Canvas. Please review and continue from this updated version:'
      : 'Regarding `' + fname + '` from Canvas:'
    const snippet = header + '\n\n' + fence + lang + '\n' + edited + '\n' + fence + '\n'
    p.value = p.value.trim() ? p.value.trimEnd() + '\n\n' + snippet : snippet
    callCloseStudio()
    callResize()
    callUpdate()
    p.focus()
    notify('Sent Canvas edits to chat')
  }

  function syncStudioButton() {
    const btn = $('studioSendToChat')
    if (!btn) return
    let art = null
    try { art = typeof artifact !== 'undefined' ? artifact : null } catch {}
    const studioHidden = $('studio')?.hidden !== false
    btn.hidden = studioHidden || isWorking() || !art || !!art.binary
  }

  /* ---------- Feature 5: Presets & Slash Commands ---------- */

  function applyPreset(nameOrId) {
    const preset = findPreset(nameOrId)
    if (!preset) { notify('Preset not found: ' + nameOrId); return null }
    const c = getCurrentChat()
    if (c) {
      c.system = preset.system
      c.presetId = preset.id
      if (c.messages?.length) callPersist()
    }
    const sysEl = $('sys')
    if (sysEl) sysEl.value = preset.system
    syncPresetButton()
    notify('Preset → ' + preset.name)
    return preset
  }

  function getActivePreset() {
    const c = getCurrentChat()
    const sys = c?.system ?? ''
    const all = getPresets()
    if (c?.presetId) {
      const byId = all.find(p => p.id === c.presetId && p.system === sys)
      if (byId) return byId
    }
    return all.find(p => p.system === sys) || null
  }

  function syncPresetButton() {
    const btn = $('chatPresetBtn')
    if (!btn) return
    const c = getCurrentChat()
    const sys = (c?.system ?? '').trim()
    const active = getActivePreset()
    const label = active ? active.name : (sys ? 'Custom' : 'Default')
    const span = btn.querySelector('span')
    if (span) span.textContent = label
    btn.dataset.active = String(!!sys || (!!active && active.id !== 'default'))
    const preview = sys ? (' · ' + sys.replace(/\s+/g, ' ').slice(0, 90) + (sys.length > 90 ? '…' : '')) : ''
    btn.title = 'Persona / system prompt: ' + label + preview
  }

  function ensurePresetDialog() {
    let dlg = $('chatPresetDialog')
    if (dlg) return dlg
    dlg = document.createElement('dialog')
    dlg.id = 'chatPresetDialog'
    dlg.className = 'preset-dialog'
    dlg.setAttribute('aria-labelledby', 'presetDlgTitle')

    const form = document.createElement('form')
    form.id = 'presetDlgForm'

    const head = document.createElement('div')
    head.className = 'preset-dlg-head'
    const h2 = document.createElement('h2')
    h2.id = 'presetDlgTitle'
    h2.textContent = 'New custom profile'
    const closeX = document.createElement('button')
    closeX.type = 'button'
    closeX.className = 'preset-dlg-close'
    closeX.setAttribute('aria-label', 'Close')
    closeX.textContent = '✕'
    closeX.onclick = () => dlg.close()
    head.append(h2, closeX)

    const nameLbl = document.createElement('label')
    nameLbl.htmlFor = 'presetNameInput'
    nameLbl.textContent = 'Profile name'
    const nameIn = document.createElement('input')
    nameIn.id = 'presetNameInput'
    nameIn.required = true
    nameIn.maxLength = 48
    nameIn.placeholder = 'e.g. Strict Socratic Tutor, Vulkan Shader Coach…'

    const descLbl = document.createElement('label')
    descLbl.htmlFor = 'presetDescInput'
    descLbl.textContent = 'Short description (optional)'
    const descIn = document.createElement('input')
    descIn.id = 'presetDescInput'
    descIn.maxLength = 120
    descIn.placeholder = 'One-line reminder shown in the profile picker'

    const sysRow = document.createElement('div')
    sysRow.className = 'preset-sys-row'
    const sysLbl = document.createElement('label')
    sysLbl.htmlFor = 'presetSystemInput'
    sysLbl.textContent = 'System prompt'
    const pullBtn = document.createElement('button')
    pullBtn.type = 'button'
    pullBtn.id = 'presetPullDraft'
    pullBtn.className = 'preset-pull-btn'
    pullBtn.textContent = '↓ Use text from chat box'
    pullBtn.hidden = true
    pullBtn.onclick = () => {
      const pEl = $('prompt')
      const txt = pEl?.value?.trim() || ''
      if (!txt) return
      sysIn.value = txt
      updateSysMeta()
      sysIn.focus()
      notify('Pulled text from chat box into System prompt')
    }
    sysRow.append(sysLbl, pullBtn)

    const sysIn = document.createElement('textarea')
    sysIn.id = 'presetSystemInput'
    sysIn.rows = 7
    sysIn.required = true
    sysIn.placeholder = 'Instructions sent as the system prompt for every turn under this profile…'

    const meta = document.createElement('div')
    meta.id = 'presetSysMeta'
    meta.className = 'preset-sys-meta'

    const err = document.createElement('p')
    err.id = 'presetDlgErr'
    err.className = 'preset-dlg-err'
    err.hidden = true

    const updateSysMeta = () => {
      const chars = sysIn.value.trim().length
      meta.textContent = chars
        ? `${chars.toLocaleString()} chars (~${Math.max(1, Math.round(chars / 4)).toLocaleString()} tokens) · applied immediately on save`
        : 'Enter a system prompt so this profile shapes how the model responds.'
      err.hidden = true
    }
    sysIn.addEventListener('input', updateSysMeta)

    const clearChatWrap = document.createElement('label')
    clearChatWrap.id = 'presetClearDraftWrap'
    clearChatWrap.className = 'preset-check'
    clearChatWrap.hidden = true
    const clearChatCb = document.createElement('input')
    clearChatCb.type = 'checkbox'
    clearChatCb.id = 'presetClearDraftCb'
    clearChatWrap.append(clearChatCb, document.createTextNode(' Clear chat box text after saving'))

    const foot = document.createElement('footer')
    const cancelBtn = document.createElement('button')
    cancelBtn.type = 'button'
    cancelBtn.textContent = 'Cancel'
    cancelBtn.onclick = () => dlg.close()
    const saveBtn = document.createElement('button')
    saveBtn.type = 'submit'
    saveBtn.id = 'presetDlgSave'
    saveBtn.className = 'primary'
    saveBtn.textContent = 'Save & apply'
    foot.append(cancelBtn, saveBtn)

    form.onsubmit = e => {
      e.preventDefault()
      const nm = nameIn.value.trim()
      const sys = sysIn.value.trim()
      const desc = descIn.value.trim() || sys.replace(/\s+/g, ' ').slice(0, 72)
      const editId = dlg.dataset.editId || null
      if (!nm) { err.textContent = 'Enter a profile name.'; err.hidden = false; nameIn.focus(); return }
      if (!sys) { err.textContent = 'System prompt cannot be empty.'; err.hidden = false; sysIn.focus(); return }
      try {
        const saved = saveCustomPreset(nm, sys, desc, null, editId)
        applyPreset(saved.id)
        if (clearChatCb.checked && $('prompt')) {
          $('prompt').value = ''
          callResize()
          callUpdate()
        }
        dlg.close()
        renderPresetMenu()
        syncPresetButton()
        notify((editId ? 'Updated profile: ' : 'Saved & applied profile: ') + saved.name)
      } catch (ex) {
        err.textContent = ex.message || 'Could not save profile'
        err.hidden = false
      }
    }

    form.append(head, nameLbl, nameIn, descLbl, descIn, sysRow, sysIn, meta, clearChatWrap, err, foot)
    dlg.append(form)
    document.body.append(dlg)
    dlg._updateMeta = updateSysMeta
    return dlg
  }

  function openPresetDialog(opts = {}) {
    const dlg = ensurePresetDialog()
    const h2 = $('presetDlgTitle')
    const nameIn = $('presetNameInput')
    const descIn = $('presetDescInput')
    const sysIn = $('presetSystemInput')
    const pullBtn = $('presetPullDraft')
    const clearWrap = $('presetClearDraftWrap')
    const clearCb = $('presetClearDraftCb')
    const err = $('presetDlgErr')

    const editPreset = opts.edit || null
    const clonePreset = opts.clone || null
    const draftText = $('prompt')?.value?.trim() || ''
    const currentSys = (getCurrentChat()?.system ?? ($('sys')?.value || '')).trim()

    dlg.dataset.editId = editPreset ? editPreset.id : ''
    err.hidden = true

    if (editPreset) {
      h2.textContent = 'Edit profile'
      nameIn.value = editPreset.name
      descIn.value = editPreset.description || ''
      sysIn.value = editPreset.system || ''
    } else if (clonePreset) {
      h2.textContent = 'Customize "' + clonePreset.name + '"'
      nameIn.value = clonePreset.name + ' (Custom)'
      descIn.value = clonePreset.description || ''
      sysIn.value = clonePreset.system || ''
    } else {
      h2.textContent = 'New custom profile'
      nameIn.value = opts.initialName || ''
      descIn.value = ''
      if (opts.fromDraft && draftText) {
        sysIn.value = draftText
      } else if (currentSys && !BUILTIN_PRESETS.some(b => b.system === currentSys)) {
        sysIn.value = currentSys
      } else {
        sysIn.value = draftText || ''
      }
    }

    const hasDraft = !!draftText
    pullBtn.hidden = !hasDraft || sysIn.value.trim() === draftText
    clearWrap.hidden = !hasDraft
    clearCb.checked = !!opts.fromDraft || (hasDraft && sysIn.value.trim() === draftText)

    dlg._updateMeta?.()
    try { $('chatPresetMenu')?.hidePopover?.() } catch {}
    if (!dlg.open) dlg.showModal()
    ;(nameIn.value ? sysIn : nameIn).focus()
  }

  function renderPresetMenu() {
    const menu = $('chatPresetMenu')
    if (!menu) return
    menu.replaceChildren()
    const header = document.createElement('header')
    header.textContent = 'Profiles & personas'
    menu.append(header)

    const active = getActivePreset()
    for (const p of getPresets()) {
      const row = document.createElement('div')
      row.className = 'preset-item'
      const sel = document.createElement('button')
      sel.type = 'button'
      sel.className = 'preset-select'
      sel.setAttribute('aria-pressed', String(active?.id === p.id))
      if (p.system) sel.title = p.system.slice(0, 240) + (p.system.length > 240 ? '…' : '')
      const nm = document.createElement('span')
      nm.textContent = p.name
      const desc = document.createElement('small')
      desc.textContent = p.description || (p.system ? p.system.replace(/\s+/g, ' ').slice(0, 64) : '')
      sel.append(nm, desc)
      sel.onclick = () => {
        applyPreset(p.id)
        try { menu.hidePopover() } catch { menu.hidden = true }
      }
      row.append(sel)

      if (p.builtin && p.id !== 'default') {
        const cloneBtn = document.createElement('button')
        cloneBtn.type = 'button'
        cloneBtn.className = 'preset-act'
        cloneBtn.title = 'Inspect or duplicate into a custom profile'
        cloneBtn.setAttribute('aria-label', 'Customize ' + p.name)
        cloneBtn.textContent = '✎'
        cloneBtn.onclick = e => {
          e.stopPropagation()
          openPresetDialog({ clone: p })
        }
        row.append(cloneBtn)
      } else if (!p.builtin) {
        const editBtn = document.createElement('button')
        editBtn.type = 'button'
        editBtn.className = 'preset-act'
        editBtn.title = 'Edit custom profile'
        editBtn.setAttribute('aria-label', 'Edit ' + p.name)
        editBtn.textContent = '✎'
        editBtn.onclick = e => {
          e.stopPropagation()
          openPresetDialog({ edit: p })
        }
        const del = document.createElement('button')
        del.type = 'button'
        del.className = 'preset-del'
        del.title = 'Delete profile'
        del.setAttribute('aria-label', 'Delete ' + p.name)
        del.textContent = '×'
        del.onclick = e => {
          e.stopPropagation()
          deleteCustomPreset(p.id)
          if (getCurrentChat()?.presetId === p.id) applyPreset('default')
          renderPresetMenu()
          syncPresetButton()
        }
        row.append(editBtn, del)
      }
      menu.append(row)
    }

    const actions = document.createElement('div')
    actions.className = 'preset-create'
    const draftText = $('prompt')?.value?.trim() || ''
    if (draftText) {
      const fromDraftBtn = document.createElement('button')
      fromDraftBtn.type = 'button'
      fromDraftBtn.className = 'preset-new-btn preset-from-draft'
      fromDraftBtn.textContent = 'Save chat box text as profile…'
      fromDraftBtn.onclick = () => openPresetDialog({ fromDraft: true })
      actions.append(fromDraftBtn)
    }
    const newBtn = document.createElement('button')
    newBtn.type = 'button'
    newBtn.className = 'preset-new-btn'
    newBtn.textContent = '+ New custom profile…'
    newBtn.onclick = () => openPresetDialog()
    actions.append(newBtn)
    menu.append(actions)
  }

  function applyThinkingLevel(level) {
    const c = getCurrentChat()
    if (!c) return
    if (level === 'adaptive') {
      Object.assign(c, { thinking: true, budget: 'adaptive', limit: 19096, customLevel: false })
      callPersist()
      callUpdate()
      notify('Thinking → Auto+ (Adaptive)')
      return
    }
    const n = Number(level) || 0
    Object.assign(c, { thinking: n > 0, budget: n || null, limit: 15000 + n, customLevel: false })
    callPersist()
    callUpdate()
    notify('Thinking → ' + (n ? n.toLocaleString() : 'Off'))
  }

  async function executeSlashCommand(input) {
    const parsed = parseSlashCommand(input)
    if (!parsed || !parsed.exact) return false
    const cmd = parsed.exact
    if (cmd.level !== undefined) {
      applyThinkingLevel(cmd.level)
      return true
    }
    if (cmd.name === '/compact') {
      const btn = $('memoryBtn')
      if (btn) btn.click()
      return true
    }
    if (cmd.name === '/branch') {
      const c = getCurrentChat()
      if (!c?.messages?.length) { notify('No turns to branch yet'); return true }
      forkFromTurn(c.messages.length - 1)
      return true
    }
    if (cmd.name === '/clear') {
      const btn = $('newChat')
      if (btn) btn.click()
      else callOpenChat()
      return true
    }
    if (cmd.name === '/preset') {
      if (!parsed.arg) {
        const btn = $('chatPresetBtn')
        if (btn) btn.click()
        return true
      }
      applyPreset(parsed.arg)
      return true
    }
    if (cmd.name === '/search') {
      const q = parsed.arg
      if (!q) { notify('Usage: /search <query>'); return true }
      const c = getCurrentChat()
      if (c) { c.webSearch = true; callUpdate() }
      const p = $('prompt')
      if (p) { p.value = q; callResize(); callUpdate(); p.focus() }
      notify('Web search enabled · Press Enter to send')
      return true
    }
    return false
  }

  function hideSlashMenu() {
    const menu = $('chatSlashMenu')
    if (menu) menu.hidden = true
    slashVisible = false
  }

  function renderSlashMenu() {
    const menu = $('chatSlashMenu')
    const p = $('prompt')
    if (!menu || !p || isWorking()) { hideSlashMenu(); return }
    const parsed = parseSlashCommand(p.value)
    if (!parsed || !parsed.matches.length || (parsed.exact && parsed.exact.args && p.value.includes(' '))) {
      hideSlashMenu()
      return
    }
    const matches = parsed.matches
    if (slashActiveIdx >= matches.length) slashActiveIdx = 0
    if (slashActiveIdx < 0) slashActiveIdx = matches.length - 1
    menu.replaceChildren()
    matches.forEach((cmd, idx) => {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'chat-slash-item' + (idx === slashActiveIdx ? ' active' : '')
      btn.setAttribute('role', 'option')
      btn.setAttribute('aria-selected', String(idx === slashActiveIdx))
      const cSpan = document.createElement('span')
      cSpan.className = 'slash-cmd'
      cSpan.textContent = cmd.usage
      const dSpan = document.createElement('span')
      dSpan.className = 'slash-desc'
      dSpan.textContent = cmd.desc
      btn.append(cSpan, dSpan)
      btn.onmousedown = e => {
        e.preventDefault()
        if (cmd.args) {
          p.value = cmd.name + ' '
          hideSlashMenu()
          callResize()
          p.focus()
        } else {
          p.value = ''
          hideSlashMenu()
          callResize()
          callUpdate()
          executeSlashCommand(cmd.name)
        }
      }
      menu.append(btn)
    })
    menu.hidden = false
    slashVisible = true
  }

  /* ---------- DOM Mount & Observers ---------- */

  function mountUi() {
    const composer = $('composer')
    const tools = composer?.querySelector('.tools')
    const promptEl = $('prompt')
    const feedEl = $('feed')
    const messagesEl = $('messages')

    if (composer && !composer.parentElement?.id) {
      const anchor = document.createElement('div')
      anchor.id = 'composer-ext-anchor'
      composer.before(anchor)
      anchor.append(composer)
    }

    if (composer && !$('chatQueueBar')) {
      const bar = document.createElement('div')
      bar.id = 'chatQueueBar'
      bar.hidden = true
      bar.setAttribute('aria-label', 'Queued follow-up messages')
      composer.before(bar)
    }

    if (composer && !$('chatSlashMenu')) {
      const slash = document.createElement('div')
      slash.id = 'chatSlashMenu'
      slash.hidden = true
      slash.setAttribute('role', 'listbox')
      slash.setAttribute('aria-label', 'Slash commands')
      composer.before(slash)
    }

    if (tools && !$('chatQueueBtn')) {
      const qBtn = document.createElement('button')
      qBtn.type = 'button'
      qBtn.id = 'chatQueueBtn'
      qBtn.hidden = true
      qBtn.textContent = 'Queue'
      qBtn.title = 'Queue this follow-up message for when the reply finishes'
      qBtn.onclick = () => { queueCurrentDraft(); promptEl?.focus() }
      tools.insertBefore(qBtn, $('send') || null)
    }

    if (tools && !$('chatPresetBtn')) {
      const pBtn = document.createElement('button')
      pBtn.type = 'button'
      pBtn.id = 'chatPresetBtn'
      pBtn.className = 'trayButton'
      pBtn.setAttribute('popovertarget', 'chatPresetMenu')
      pBtn.setAttribute('aria-label', 'Persona presets')
      pBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm-7 8a7 7 0 0 1 14 0"/></svg><span>Default</span>'

      const pMenu = document.createElement('div')
      pMenu.id = 'chatPresetMenu'
      pMenu.className = 'composerMenu'
      pMenu.setAttribute('popover', '')
      pMenu.setAttribute('aria-label', 'Persona presets')
      pMenu.addEventListener('toggle', () => {
        if (pMenu.matches?.(':popover-open')) {
          renderPresetMenu()
          const r = pBtn.getBoundingClientRect()
          pMenu.style.left = Math.max(12, Math.min(r.left, window.innerWidth - pMenu.offsetWidth - 12)) + 'px'
          pMenu.style.top = Math.max(8, r.top - pMenu.offsetHeight - 10) + 'px'
        }
      })
      const webAnchor = $('chatToolsBtn') || ($('chatWeb')?.parentElement === tools ? $('chatWeb') : null)
      tools.insertBefore(pBtn, webAnchor || $('chatSettingsButton') || null)
      tools.insertBefore(pMenu, pBtn.nextSibling)
      syncPresetButton()
    }

    if (feedEl && messagesEl && !$('chatBranchBar')) {
      const bBar = document.createElement('div')
      bBar.id = 'chatBranchBar'
      bBar.hidden = true
      bBar.setAttribute('aria-label', 'Conversation branches')
      feedEl.insertBefore(bBar, messagesEl)
    }

    const studioFooter = $('studioNote')?.parentElement || $('studio')?.querySelector('footer')
    if (studioFooter && !$('studioSendToChat')) {
      const sBtn = document.createElement('button')
      sBtn.type = 'button'
      sBtn.id = 'studioSendToChat'
      sBtn.hidden = true
      sBtn.textContent = 'Send edits to chat'
      sBtn.title = 'Insert edited Canvas source into Chat prompt'
      sBtn.onclick = sendStudioEditsToChat
      studioFooter.append(sBtn)
    }

    if (promptEl && !promptEl.dataset.warpExtWired) {
      promptEl.dataset.warpExtWired = '1'
      promptEl.addEventListener('input', () => {
        slashActiveIdx = 0
        renderSlashMenu()
      })
      promptEl.addEventListener('blur', () => {
        setTimeout(hideSlashMenu, 120)
      })
      // Capture Enter/Arrow/Tab before index.html keydown handler
      promptEl.addEventListener('keydown', e => {
        if (isWorking()) return
        if (slashVisible) {
          const parsed = parseSlashCommand(promptEl.value)
          const matches = parsed?.matches || []
          if (e.key === 'ArrowDown') {
            e.preventDefault(); e.stopPropagation()
            slashActiveIdx = (slashActiveIdx + 1) % Math.max(1, matches.length)
            renderSlashMenu(); return
          }
          if (e.key === 'ArrowUp') {
            e.preventDefault(); e.stopPropagation()
            slashActiveIdx = (slashActiveIdx - 1 + matches.length) % Math.max(1, matches.length)
            renderSlashMenu(); return
          }
          if (e.key === 'Tab' && matches[slashActiveIdx]) {
            e.preventDefault(); e.stopPropagation()
            const cmd = matches[slashActiveIdx]
            promptEl.value = cmd.args ? cmd.name + ' ' : cmd.name
            callResize()
            renderSlashMenu(); return
          }
          if (e.key === 'Escape') {
            e.preventDefault(); e.stopPropagation()
            hideSlashMenu(); return
          }
          if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && matches[slashActiveIdx]) {
            e.preventDefault(); e.stopPropagation()
            const cmd = matches[slashActiveIdx]
            if (cmd.args && !parsed.arg) {
              promptEl.value = cmd.name + ' '
              callResize(); renderSlashMenu(); return
            }
            const rawCmd = promptEl.value
            promptEl.value = ''
            hideSlashMenu(); callResize(); callUpdate()
            executeSlashCommand(cmd.args ? rawCmd : cmd.name)
            return
          }
        }
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
          const parsed = parseSlashCommand(promptEl.value)
          if (parsed?.exact) {
            e.preventDefault(); e.stopPropagation()
            const rawCmd = promptEl.value
            promptEl.value = ''
            hideSlashMenu(); callResize(); callUpdate()
            executeSlashCommand(rawCmd)
            return
          }
          if (isBusyNow()) {
            e.preventDefault(); e.stopPropagation()
            queueCurrentDraft()
          }
        }
      }, true)
    }

    if (messagesEl && !messagesEl.dataset.warpExtWired) {
      messagesEl.dataset.warpExtWired = '1'
      // Intercept assistant [data-branch] buttons in capture phase to preserve branchGroup
      messagesEl.addEventListener('click', e => {
        const b = e.target.closest?.('button[data-branch]')
        if (!b || isBusyNow()) return
        e.preventDefault()
        e.stopPropagation()
        forkFromTurn(Number(b.dataset.branch))
      }, true)

      let rafPending = false
      const mo = new MutationObserver(() => {
        if (rafPending) return
        rafPending = true
        requestAnimationFrame(() => {
          rafPending = false
          if (!isBusyNow()) enhanceMessage(messagesEl)
          else injectUserForkButtons(messagesEl)
          renderBranchBar()
          syncPresetButton()
          syncQueueControls()
        })
      })
      mo.observe(messagesEl, { childList: true, subtree: true })
    }

    const studioEl = $('studio')
    if (studioEl) {
      new MutationObserver(syncStudioButton).observe(studioEl, { attributes: true, attributeFilter: ['hidden', 'class'] })
    }
    new MutationObserver(() => {
      syncStudioButton()
      syncQueueControls()
      renderBranchBar()
    }).observe(document.body, { attributes: true, attributeFilter: ['class'] })

    const sendEl = $('send')
    if (sendEl) {
      new MutationObserver(syncQueueControls).observe(sendEl, { attributes: true, childList: true, attributeFilter: ['title', 'disabled'] })
    }

    if (messagesEl) enhanceMessage(messagesEl)
    renderBranchBar()
    syncStudioButton()
    syncPresetButton()
    syncQueueControls()
  }

  /* ---------- Export Browser API ---------- */

  window.__warpChatExt = {
    ...coreApi,
    // Queue
    queueMessage,
    getQueue: () => queueCtrl.getAll(),
    removeQueued,
    editQueued,
    popNextQueue: () => queueCtrl.popNext(),
    clearQueue: () => { queueCtrl.clear(); renderQueueBar() },
    onReplyDone,
    // Branching
    forkFromTurn,
    getSiblings: c => getSiblingBranches(getChatsList(), c || getCurrentChat()),
    switchSibling,
    renderBranchBar,
    // Research
    fetchResearch,
    // Math / Mermaid / Canvas
    enhanceMessage,
    sendStudioEditsToChat,
    // Presets & Slash
    applyPreset,
    getActivePreset,
    openPresetDialog,
    executeSlashCommand,
    // Manual refresh
    refresh: () => {
      renderQueueBar()
      renderBranchBar()
      syncPresetButton()
      syncStudioButton()
      const m = $('messages')
      if (m) enhanceMessage(m)
    },
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mountUi)
  } else {
    mountUi()
  }
})(typeof window !== 'undefined' ? window : globalThis)
