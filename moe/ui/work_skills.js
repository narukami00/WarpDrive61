/* WarpDrive61 Work Mode — Skills, Starter Templates & Document Artifacts
 * Calm, editorial extension exporting window.warpSkillsUi.
 * Zero external dependencies; strictly XSS-safe DOM construction.
 */
;(() => {
  'use strict'

  const MAX_ACTIVE_SKILLS = 2
  const ARTIFACT_EXT_RE = /\.(pptx|docx|pdf|xlsx)$/i
  const STYLE_EXT_RE = /\.(pptx|docx|tex)$/i
  const SLASH_QUERY_RE = /(?:^|\s)\/([a-zA-Z0-9._-]{0,40})$/

  const DEFAULT_TEMPLATES = [
    { id: 'ieee-paper', title: 'IEEE Paper', subtitle: 'Two-column LaTeX draft with figures & bibliography', kind: 'paper', defaultSkills: [] },
    { id: 'animated-deck', title: 'Animated Deck', subtitle: 'Editorial PPTX presentation scaffold', kind: 'deck', defaultSkills: ['rrra-slides'] },
    { id: 'lab-report', title: 'Lab Report', subtitle: 'Structured CS lab report & study guide', kind: 'report', defaultSkills: ['cs-lab-report-writer'] },
    { id: 'data-analysis', title: 'Data Analysis', subtitle: 'Python notebook/script & summary workbook', kind: 'data', defaultSkills: [] },
  ]

  const ICONS = {
    close: 'M6 6l12 12M18 6 6 18',
    diamond: 'M12 3l8 9-8 9-8-9z',
    file: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6',
    slides: 'M3 4h18v12H3zM8 20h8M12 16v4',
    doc: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 13h8M8 17h6',
    sheet: 'M3 4h18v16H3zM3 10h18M9 10v10M15 10v10',
    pdf: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M9 15h6',
    eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7ZM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
    external: 'M14 4h6v6m0-6-9 9M10 6H6a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4',
    download: 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
    plus: 'M12 5v14M5 12h14',
    trash: 'M4 7h16m-10 4v6m4-6v6M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13M9 7V4h6v3',
  }

  const state = {
    initialized: false,
    host: null,
    project: null,
    activeId: null,
    skills: [],
    pinned: [],
    styleRef: '',
    templates: [],
    activeSkills: [],
    skillsLoaded: false,
    skillsLoading: false,
    templatesLoaded: false,
    // Autocomplete state
    menuOpen: false,
    menuMatches: [],
    menuIndex: 0,
    menuQueryStart: -1,
    menuQueryEnd: -1,
    // Manager UI state
    searchQuery: '',
    sourceFilter: 'all',
    selectedSlug: null,
    inspectedSkill: null,
    editorMode: null, // null | 'create' | 'edit'
    managerStatus: '',
    managerError: '',
    drawerObserver: null,
  }

  /* ── DOM helpers (strictly XSS-safe) ── */
  const q = (id) => document.getElementById(id)

  function el(tag, text, className) {
    const node = document.createElement(tag)
    if (text !== undefined && text !== null) node.textContent = String(text)
    if (className) node.className = className
    return node
  }

  function svgIcon(name, className) {
    const ns = 'http://www.w3.org/2000/svg'
    const svg = document.createElementNS(ns, 'svg')
    svg.setAttribute('viewBox', '0 0 24 24')
    svg.setAttribute('aria-hidden', 'true')
    svg.setAttribute('fill', 'none')
    svg.setAttribute('stroke', 'currentColor')
    svg.setAttribute('stroke-width', '1.7')
    svg.setAttribute('stroke-linecap', 'round')
    svg.setAttribute('stroke-linejoin', 'round')
    if (className) svg.setAttribute('class', className)
    const path = document.createElementNS(ns, 'path')
    path.setAttribute('d', ICONS[name] || ICONS.file)
    svg.append(path)
    return svg
  }

  function sourceLabel(src) {
    const s = String(src || '').toLowerCase()
    if (s === 'builtin' || s === 'built-in') return 'Built-in'
    if (s === 'external' || s === 'imported') return 'Imported'
    if (s === 'project') return 'Project'
    return 'Custom'
  }

  function sourceBucket(src) {
    const s = String(src || '').toLowerCase()
    if (s === 'builtin' || s === 'built-in') return 'builtin'
    if (s === 'external' || s === 'imported') return 'external'
    if (s === 'project') return 'project'
    return 'custom'
  }

  function extIcon(ext) {
    if (ext === 'pptx') return 'slides'
    if (ext === 'docx') return 'doc'
    if (ext === 'xlsx') return 'sheet'
    if (ext === 'pdf') return 'pdf'
    return 'file'
  }

  function baseName(rel) {
    const parts = String(rel || '').replace(/\\/g, '/').split('/')
    return parts[parts.length - 1] || rel
  }

  /* ── Host API helpers ── */
  async function apiAsk(action, body = {}) {
    const fn = state.host?.ask || window.__warpAsk
    if (typeof fn !== 'function') {
      throw new Error('Control API unavailable.')
    }
    return fn(action, body)
  }

  function getProject() {
    return state.host?.getProject?.() || state.project || null
  }

  function getProjectId(proj) {
    const p = proj || getProject()
    return p?.id || state.activeId || null
  }

  function notify(msg) {
    if (typeof state.host?.toast === 'function') state.host.toast(msg)
  }

  function previewUrl(pid, rel) {
    if (typeof state.host?.previewUrlFor === 'function' && pid === getProjectId()) {
      return state.host.previewUrlFor(rel)
    }
    const encoded = String(rel || '').split('/').map(encodeURIComponent).join('/')
    const rev = getProject()?.revision || 0
    return `/preview/${pid}/${encoded}?v=${rev}`
  }

  /* ── Data loading ── */
  async function fetchSkills(force = false) {
    if (state.skillsLoading && !force) return state.skills
    state.skillsLoading = true
    try {
      const pid = getProjectId()
      const res = await apiAsk('skills_list', pid ? { id: pid } : {})
      if (Array.isArray(res?.skills)) state.skills = res.skills
      if (Array.isArray(res?.pinned)) state.pinned = res.pinned
      if (typeof res?.styleRef === 'string') state.styleRef = res.styleRef
      state.skillsLoaded = true
    } catch {
      // Quietly keep cached state if endpoint is unavailable
    } finally {
      state.skillsLoading = false
    }
    return state.skills
  }

  async function fetchTemplates() {
    if (state.templatesLoaded) return state.templates
    try {
      const res = await apiAsk('templates_list', {})
      if (Array.isArray(res?.templates) && res.templates.length) {
        state.templates = res.templates
      }
      state.templatesLoaded = true
    } catch {
      // Fall back quietly to defaults
    }
    return state.templates.length ? state.templates : DEFAULT_TEMPLATES
  }

  /* ── 1. Composer skill ghost chip bar (#workSkillBar) ── */
  function ensureSkillBar() {
    let bar = q('workSkillBar')
    if (bar) return bar
    const composer = q('workComposer')
    if (!composer) return null
    bar = document.createElement('div')
    bar.id = 'workSkillBar'
    bar.hidden = true
    bar.setAttribute('aria-label', 'Active skills')
    const refs = q('workRefs')
    if (refs && refs.parentNode === composer) {
      refs.after(bar)
    } else {
      composer.prepend(bar)
    }
    return bar
  }

  function renderSkillBar() {
    const bar = ensureSkillBar()
    if (!bar) return
    bar.replaceChildren()
    if (!state.activeSkills.length) {
      bar.hidden = true
      return
    }
    for (const slug of state.activeSkills) {
      const chip = el('span', null, 'skillChip')
      chip.dataset.skillSlug = slug
      chip.append(el('span', '◇', 'skillChipDiamond'))
      const label = el('span', slug, 'skillChipLabel')
      const skill = state.skills.find((s) => s.slug === slug)
      chip.title = skill?.name ? `${skill.name} (/${slug})` : `/${slug}`
      const removeBtn = el('button', '×', 'skillChipRemove')
      removeBtn.type = 'button'
      removeBtn.setAttribute('aria-label', `Remove skill ${slug}`)
      removeBtn.addEventListener('click', (e) => {
        e.preventDefault()
        e.stopPropagation()
        removeActiveSkill(slug)
      })
      chip.append(label, removeBtn)
      bar.append(chip)
    }
    bar.hidden = false
  }

  function addActiveSkill(slug) {
    const clean = String(slug || '').trim()
    if (!clean) return false
    if (state.activeSkills.includes(clean)) return true
    if (state.activeSkills.length >= MAX_ACTIVE_SKILLS) {
      notify(`Up to ${MAX_ACTIVE_SKILLS} skills per prompt. Remove one first.`)
      return false
    }
    state.activeSkills.push(clean)
    renderSkillBar()
    return true
  }

  function removeActiveSkill(slug) {
    const next = state.activeSkills.filter((s) => s !== slug)
    if (next.length !== state.activeSkills.length) {
      state.activeSkills = next
      renderSkillBar()
    }
  }

  function getActiveSkills() {
    return [...state.activeSkills]
  }

  function clearActiveSkills() {
    if (!state.activeSkills.length) return
    state.activeSkills = []
    renderSkillBar()
  }

  /* ── 2. `/` Skill autocomplete popover (#skillMenu) ── */
  function ensureSkillMenu() {
    let menu = q('skillMenu')
    if (menu) return menu
    const dock = q('workDock')
    const composer = q('workComposer')
    if (!dock || !composer) return null
    menu = document.createElement('div')
    menu.id = 'skillMenu'
    menu.hidden = true
    menu.setAttribute('role', 'listbox')
    menu.setAttribute('aria-label', 'Select skill')
    dock.insertBefore(menu, composer)
    return menu
  }

  function closeSkillMenu() {
    const menu = q('skillMenu')
    if (menu) menu.hidden = true
    state.menuOpen = false
    state.menuMatches = []
    state.menuIndex = 0
    state.menuQueryStart = -1
    state.menuQueryEnd = -1
  }

  function matchSlashQuery(ta) {
    if (!ta) return null
    const pos = typeof ta.selectionStart === 'number' ? ta.selectionStart : ta.value.length
    const before = ta.value.slice(0, pos)
    const m = SLASH_QUERY_RE.exec(before)
    if (!m) return null
    const full = m[0]
    const query = m[1] || ''
    const slashOffset = full.indexOf('/')
    const start = m.index + slashOffset
    // Ignore file-like paths or URLs immediately before '/'
    if (start > 0 && !/\s/.test(before[start - 1])) return null
    return { query: query.toLowerCase(), start, end: pos }
  }

  function renderSkillMenu() {
    const menu = ensureSkillMenu()
    if (!menu) return
    menu.replaceChildren()
    const head = el('div', null, 'skillMenuHead')
    head.append(el('span', 'Skills'), el('span', `${state.activeSkills.length}/${MAX_ACTIVE_SKILLS} active`))
    menu.append(head)

    if (!state.menuMatches.length) {
      menu.append(el('div', 'No matching skills', 'skillMenuEmpty'))
      menu.hidden = false
      state.menuOpen = true
      return
    }

    state.menuMatches.forEach((skill, idx) => {
      const btn = el('button', null, 'skillMenuItem' + (idx === state.menuIndex ? ' active' : ''))
      btn.type = 'button'
      btn.setAttribute('role', 'option')
      btn.setAttribute('aria-selected', String(idx === state.menuIndex))
      btn.dataset.slug = skill.slug

      const main = el('div', null, 'skillMenuItemMain')
      const top = el('div', null, 'skillMenuTop')
      top.append(el('span', '/' + skill.slug, 'skillMenuSlug'))
      if (skill.name) top.append(el('span', skill.name, 'skillMenuName'))
      main.append(top)
      if (skill.description) {
        main.append(el('div', skill.description, 'skillMenuDesc'))
      }

      const tag = el('span', sourceLabel(skill.source), 'skillSourceTag')
      tag.dataset.source = sourceBucket(skill.source)

      btn.append(main, tag)
      btn.addEventListener('mousedown', (e) => {
        // Prevent textarea blur before selection completes
        e.preventDefault()
      })
      btn.addEventListener('click', () => {
        pickSkill(skill.slug)
      })
      btn.addEventListener('mouseenter', () => {
        if (state.menuIndex !== idx) {
          state.menuIndex = idx
          updateSkillMenuHighlight(menu)
        }
      })
      menu.append(btn)
    })

    menu.hidden = false
    state.menuOpen = true
  }

  function updateSkillMenuHighlight(menu) {
    const items = menu.querySelectorAll('.skillMenuItem')
    items.forEach((item, idx) => {
      const active = idx === state.menuIndex
      item.classList.toggle('active', active)
      item.setAttribute('aria-selected', String(active))
      if (active) item.scrollIntoView({ block: 'nearest' })
    })
  }

  function updateSkillMenu() {
    const ta = q('workPrompt')
    const mentionMenu = q('mentionMenu')
    if (!ta || (mentionMenu && !mentionMenu.hidden)) {
      closeSkillMenu()
      return
    }
    const hit = matchSlashQuery(ta)
    if (!hit) {
      closeSkillMenu()
      return
    }
    if (!state.skillsLoaded && !state.skillsLoading) {
      fetchSkills().then(() => {
        if (document.activeElement === ta) updateSkillMenu()
      })
    }
    const query = hit.query
    const matches = state.skills.filter((s) => {
      if (!query) return true
      const hay = `${s.slug || ''} ${s.name || ''} ${s.description || ''} ${(s.tags || []).join(' ')}`.toLowerCase()
      return hay.includes(query)
    }).slice(0, 10)

    state.menuQueryStart = hit.start
    state.menuQueryEnd = hit.end
    state.menuMatches = matches
    state.menuIndex = matches.length ? Math.min(state.menuIndex, matches.length - 1) : 0
    renderSkillMenu()
  }

  function pickSkill(slug) {
    const ta = q('workPrompt')
    if (!ta) return
    const start = state.menuQueryStart
    const end = state.menuQueryEnd
    const added = addActiveSkill(slug)
    if (added && start >= 0 && end >= start) {
      const before = ta.value.slice(0, start)
      const after = ta.value.slice(end).replace(/^\s+/, '')
      ta.value = before + after
      ta.selectionStart = ta.selectionEnd = before.length
      ta.dispatchEvent(new Event('input', { bubbles: true }))
    }
    closeSkillMenu()
    ta.focus()
  }

  function bindComposer() {
    const ta = q('workPrompt')
    if (!ta || ta.dataset.skillsBound) return
    ta.dataset.skillsBound = '1'
    ensureSkillBar()
    ensureSkillMenu()

    ta.addEventListener('input', () => {
      updateSkillMenu()
    })

    ta.addEventListener('keydown', (e) => {
      if (!state.menuOpen) return
      const mentionMenu = q('mentionMenu')
      if (mentionMenu && !mentionMenu.hidden) {
        closeSkillMenu()
        return
      }
      if (e.key === 'ArrowDown' && state.menuMatches.length) {
        e.preventDefault()
        e.stopImmediatePropagation()
        state.menuIndex = (state.menuIndex + 1) % state.menuMatches.length
        const menu = q('skillMenu')
        if (menu) updateSkillMenuHighlight(menu)
        return
      }
      if (e.key === 'ArrowUp' && state.menuMatches.length) {
        e.preventDefault()
        e.stopImmediatePropagation()
        state.menuIndex = (state.menuIndex - 1 + state.menuMatches.length) % state.menuMatches.length
        const menu = q('skillMenu')
        if (menu) updateSkillMenuHighlight(menu)
        return
      }
      if ((e.key === 'Enter' || e.key === 'Tab') && state.menuMatches.length) {
        e.preventDefault()
        e.stopImmediatePropagation()
        const picked = state.menuMatches[state.menuIndex]
        if (picked) pickSkill(picked.slug)
        return
      }
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopImmediatePropagation()
        closeSkillMenu()
      }
    }, true)

    ta.addEventListener('blur', () => {
      // Allow click events on menu buttons to fire before hiding
      setTimeout(() => {
        if (document.activeElement !== ta) closeSkillMenu()
      }, 140)
    })
  }

  /* ── 3. Subtle "Skills…" item inside #workToolsMenu ── */
  function injectToolsMenuItem() {
    const menu = q('workToolsMenu')
    if (!menu || q('workToolsSkillsBtn')) return
    const divider = el('div', null, 'skillToolsDivider')
    divider.setAttribute('role', 'separator')
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.id = 'workToolsSkillsBtn'
    btn.className = 'skillToolsItem'
    btn.append(svgIcon('diamond'), el('span', 'Skills…'))
    btn.addEventListener('click', () => {
      try {
        if (typeof menu.hidePopover === 'function') menu.hidePopover()
      } catch {
        // Ignore if popover not currently open
      }
      openSkillsManager()
    })
    menu.append(divider, btn)
  }

  /* ── 4. Quiet Starter Templates strip on Work Landing (#landing) ── */
  async function createFromTemplate(tpl, chipEl) {
    if (!tpl?.id) return
    if (chipEl) chipEl.disabled = true
    try {
      const data = await apiAsk('template_create', { templateId: tpl.id })
      if (typeof state.host?.onState === 'function') {
        state.host.onState(data)
      }
      notify(`Created ${tpl.title} sandbox`)
    } catch (err) {
      notify(err?.message || 'Could not create template')
    } finally {
      if (chipEl) chipEl.disabled = false
    }
  }

  const TEMPLATE_ICONS = {
    paper: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 13h8M8 17h5M8 9h2',
    deck: 'M3 4h18v12H3zM8 20h8M12 16v4M7 12l3-3 2 2 5-4',
    report: 'M9 3h6l1 2h4v15a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5h4l1-2zM9 12h6M9 16h4',
    data: 'M3 3v18h18M7 15v3M12 11v7M17 7v11',
  }

  const TEMPLATE_SHORT_SUBTITLES = {
    'ieee-paper': 'Two-column LaTeX draft',
    'animated-deck': 'Visual slide presentation',
    'lab-report': 'Structured CS lab study',
    'data-analysis': 'Charts & Python notebook',
  }

  function templateIconName(tpl) {
    const k = String(tpl?.kind || tpl?.id || '').toLowerCase()
    if (k.includes('paper') || k.includes('ieee') || k.includes('tex')) return 'paper'
    if (k.includes('deck') || k.includes('slide') || k.includes('pptx')) return 'deck'
    if (k.includes('report') || k.includes('lab')) return 'report'
    if (k.includes('data') || k.includes('analysis') || k.includes('chart')) return 'data'
    return 'paper'
  }

  function templateSvgIcon(name) {
    const ns = 'http://www.w3.org/2000/svg'
    const svg = document.createElementNS(ns, 'svg')
    svg.setAttribute('viewBox', '0 0 24 24')
    svg.setAttribute('aria-hidden', 'true')
    svg.setAttribute('fill', 'none')
    svg.setAttribute('stroke', 'currentColor')
    svg.setAttribute('stroke-width', '1.75')
    svg.setAttribute('stroke-linecap', 'round')
    svg.setAttribute('stroke-linejoin', 'round')
    const path = document.createElementNS(ns, 'path')
    path.setAttribute('d', TEMPLATE_ICONS[name] || TEMPLATE_ICONS.paper)
    svg.append(path)
    return svg
  }

  function templateShortSubtitle(tpl) {
    if (TEMPLATE_SHORT_SUBTITLES[tpl?.id]) return TEMPLATE_SHORT_SUBTITLES[tpl.id]
    const raw = String(tpl?.subtitle || '').trim()
    if (!raw) return 'Ready-to-edit sandbox'
    const words = raw.split(/\s+/)
    return words.length > 4 ? words.slice(0, 4).join(' ') : raw
  }

  async function renderLandingTemplates() {
    const landing = q('landing')
    if (!landing) return
    let strip = q('landingTemplates')
    if (!strip) {
      strip = el('div', null, 'landingTemplates')
      strip.id = 'landingTemplates'
      const pickStart = q('pickStart')
      const btnRow = pickStart?.closest('div')
      if (btnRow && btnRow.parentNode === landing) {
        btnRow.after(strip)
      } else {
        const recent = q('recentWork')
        if (recent && recent.parentNode === landing) landing.insertBefore(strip, recent)
        else landing.append(strip)
      }
    }

    const list = (state.templates && state.templates.length ? state.templates : DEFAULT_TEMPLATES).slice(0, 6)
    strip.replaceChildren()
    strip.append(el('div', 'Start from a template', 'templateStripLabel'))

    const grid = el('div', null, 'templateGrid')
    for (const tpl of list) {
      const chip = document.createElement('button')
      chip.type = 'button'
      chip.className = 'templateChip'
      chip.dataset.templateId = tpl.id
      const shortSub = templateShortSubtitle(tpl)
      if (tpl.subtitle) chip.title = tpl.subtitle
      else chip.title = shortSub
      chip.setAttribute('aria-description', shortSub)

      const iconWrap = el('span', null, 'templateChipIcon')
      iconWrap.append(templateSvgIcon(templateIconName(tpl)))

      const body = el('span', null, 'templateChipBody')
      body.dataset.subtitle = shortSub
      body.append(el('span', tpl.title || tpl.id, 'templateChipTitle'))

      chip.append(iconWrap, body)
      chip.addEventListener('click', () => createFromTemplate(tpl, chip))
      grid.append(chip)
    }
    strip.append(grid)
  }

  /* ── 5. Skills & Style Manager (#projectDrawer tab + #skillsModal fallback) ── */
  function projectStyleCandidates(proj) {
    const p = proj || getProject()
    if (!p) return []
    const files = Array.isArray(p.files) ? p.files : []
    const changes = Array.isArray(p.changes) ? p.changes.map((c) => c.path).filter(Boolean) : []
    const seen = new Set()
    const out = []
    for (const raw of [...files, ...changes]) {
      const path = typeof raw === 'string' ? raw : raw?.path
      if (!path || seen.has(path)) continue
      if (STYLE_EXT_RE.test(path)) {
        seen.add(path)
        out.push(path)
      }
    }
    return out.sort()
  }

  function filteredLibrarySkills() {
    const qStr = state.searchQuery.trim().toLowerCase()
    return state.skills.filter((s) => {
      if (state.sourceFilter !== 'all' && sourceBucket(s.source) !== state.sourceFilter) {
        return false
      }
      if (!qStr) return true
      const hay = `${s.slug || ''} ${s.name || ''} ${s.description || ''} ${(s.tags || []).join(' ')}`.toLowerCase()
      return hay.includes(qStr)
    })
  }

  function setManagerFeedback(statusText, errorText) {
    state.managerStatus = statusText || ''
    state.managerError = errorText || ''
  }

  async function togglePinnedSkill(slug, container) {
    const pid = getProjectId()
    if (!pid) {
      setManagerFeedback('', 'Open a project to pin default skills.')
      renderSkillsPane(container)
      return
    }
    const next = state.pinned.includes(slug)
      ? state.pinned.filter((s) => s !== slug)
      : [...state.pinned, slug]
    try {
      const data = await apiAsk('project_skills_set', { id: pid, pinned: next, styleRef: state.styleRef })
      state.pinned = next
      if (data && typeof state.host?.onState === 'function') state.host.onState(data)
      setManagerFeedback('Pinned skills saved.', '')
    } catch (err) {
      setManagerFeedback('', err?.message || 'Failed to save pinned skills.')
    }
    renderSkillsPane(container)
  }

  async function saveStyleRef(value, container) {
    const pid = getProjectId()
    if (!pid) return
    try {
      const data = await apiAsk('project_skills_set', { id: pid, pinned: state.pinned, styleRef: value })
      state.styleRef = value
      if (data && typeof state.host?.onState === 'function') state.host.onState(data)
      setManagerFeedback(value ? `Style template set to ${baseName(value)}.` : 'Style template cleared.', '')
    } catch (err) {
      setManagerFeedback('', err?.message || 'Failed to save style reference.')
    }
    renderSkillsPane(container)
  }

  async function inspectSkill(slug, container) {
    state.selectedSlug = slug
    state.editorMode = null
    setManagerFeedback('', '')
    renderSkillsPane(container)
    try {
      const pid = getProjectId()
      const res = await apiAsk('skill_get', pid ? { slug, id: pid } : { slug })
      if (res?.skill) {
        state.inspectedSkill = res.skill
        renderSkillsPane(container)
      }
    } catch (err) {
      setManagerFeedback('', err?.message || 'Could not load SKILL.md.')
      renderSkillsPane(container)
    }
  }

  function renderSkillsPane(container) {
    if (!container) return
    container.replaceChildren()
    const root = el('div', null, 'skillsPaneRoot')

    if (state.managerError) root.append(el('div', state.managerError, 'skillsError'))
    if (state.managerStatus) root.append(el('div', state.managerStatus, 'skillsStatus'))

    const proj = getProject()
    const pid = getProjectId(proj)

    // Section A: Pinned project skills
    if (pid) {
      const pinSec = el('div', null, 'skillsSection')
      pinSec.append(el('h3', 'Project Pinned Skills', 'skillsSectionTitle'))
      pinSec.append(el('p', 'Toggle skills to include by default for tasks in this project.', 'skillsSectionHint'))
      const pinGrid = el('div', null, 'skillPinGrid')
      if (!state.skills.length) {
        pinGrid.append(el('span', 'No skills discovered yet.', 'skillsSectionHint'))
      } else {
        for (const s of state.skills) {
          const isPinned = state.pinned.includes(s.slug)
          const chip = el('button', null, 'skillPinChip' + (isPinned ? ' isPinned' : ''))
          chip.type = 'button'
          chip.dataset.slug = s.slug
          chip.setAttribute('aria-pressed', String(isPinned))
          chip.title = s.description || s.name || s.slug
          chip.append(el('span', isPinned ? '◆' : '◇'), el('span', s.slug))
          chip.addEventListener('click', () => togglePinnedSkill(s.slug, container))
          pinGrid.append(chip)
        }
      }
      pinSec.append(pinGrid)
      root.append(pinSec)

      // Section B: Style / Template Reference
      const styleSec = el('div', null, 'skillsSection')
      styleSec.append(el('h3', 'Template / Style Reference', 'skillsSectionTitle'))
      styleSec.append(el('p', 'Choose an existing .pptx, .docx, or .tex file as this project’s visual reference.', 'skillsSectionHint'))
      const styleRow = el('div', null, 'skillsStyleRow')
      const select = document.createElement('select')
      select.id = 'skillStyleRef'
      select.className = 'skillsSelect'
      select.setAttribute('aria-label', 'Template or style reference file')
      const noneOpt = document.createElement('option')
      noneOpt.value = ''
      noneOpt.textContent = 'None (use skill defaults)'
      select.append(noneOpt)

      const candidates = projectStyleCandidates(proj)
      if (state.styleRef && !candidates.includes(state.styleRef)) {
        candidates.unshift(state.styleRef)
      }
      for (const path of candidates) {
        const opt = document.createElement('option')
        opt.value = path
        opt.textContent = path
        select.append(opt)
      }
      select.value = state.styleRef || ''
      select.addEventListener('change', () => saveStyleRef(select.value, container))
      styleRow.append(select)
      styleSec.append(styleRow)
      root.append(styleSec)
    }

    // Section C: Skills Library
    const libSec = el('div', null, 'skillsSection')
    const libHead = el('div', null, 'skillsSectionHead')
    libHead.append(el('h3', 'Skills Library', 'skillsSectionTitle'))
    const newBtn = document.createElement('button')
    newBtn.type = 'button'
    newBtn.id = 'newCustomSkillBtn'
    newBtn.className = 'skillsBtn'
    newBtn.append(svgIcon('plus'), el('span', 'New Custom Skill'))
    newBtn.addEventListener('click', () => {
      state.editorMode = 'create'
      state.selectedSlug = null
      state.inspectedSkill = null
      setManagerFeedback('', '')
      renderSkillsPane(container)
    })
    libHead.append(newBtn)
    libSec.append(libHead)

    const search = document.createElement('input')
    search.type = 'search'
    search.id = 'skillsSearchInput'
    search.className = 'skillsInput'
    search.placeholder = 'Search skills by name, slug, or tag…'
    search.value = state.searchQuery
    search.addEventListener('input', () => {
      state.searchQuery = search.value
      renderSkillsListRows(listEl, container)
    })
    libSec.append(search)

    const filterRow = el('div', null, 'skillsFilterRow')
    const filterDefs = [
      ['all', 'All'],
      ['builtin', 'Built-in'],
      ['external', 'Imported'],
      ['custom', 'Custom'],
      ['project', 'Project'],
    ]
    for (const [id, label] of filterDefs) {
      const pill = el('button', label, 'skillsFilterPill' + (state.sourceFilter === id ? ' active' : ''))
      pill.type = 'button'
      pill.dataset.filter = id
      pill.addEventListener('click', () => {
        state.sourceFilter = id
        filterRow.querySelectorAll('.skillsFilterPill').forEach((p) => {
          p.classList.toggle('active', p.dataset.filter === id)
        })
        renderSkillsListRows(listEl, container)
      })
      filterRow.append(pill)
    }
    libSec.append(filterRow)

    const listEl = el('div', null, 'skillsList')
    listEl.id = 'skillsLibraryList'
    renderSkillsListRows(listEl, container)
    libSec.append(listEl)
    root.append(libSec)

    // Section D: Inspector or Custom Skill Editor
    if (state.editorMode === 'create' || state.editorMode === 'edit') {
      root.append(buildSkillEditorCard(container))
    } else if (state.selectedSlug) {
      root.append(buildSkillDetailCard(container))
    }

    container.append(root)
  }

  function renderSkillsListRows(listEl, container) {
    if (!listEl) return
    listEl.replaceChildren()
    const items = filteredLibrarySkills()
    if (!items.length) {
      listEl.append(el('div', 'No matching skills found.', 'skillMenuEmpty'))
      return
    }
    for (const s of items) {
      const row = document.createElement('button')
      row.type = 'button'
      row.className = 'skillsListRow' + (state.selectedSlug === s.slug ? ' selected' : '')
      row.dataset.slug = s.slug

      const meta = el('div', null, 'skillsListMeta')
      const top = el('div', null, 'skillsListTop')
      top.append(el('span', s.slug, 'skillsListSlug'))
      if (s.name) top.append(el('span', s.name, 'skillsListName'))
      meta.append(top)
      if (s.description) meta.append(el('div', s.description, 'skillsListDesc'))

      const right = el('div', null, 'skillsListRight')
      const tag = el('span', sourceLabel(s.source), 'skillSourceTag')
      tag.dataset.source = sourceBucket(s.source)
      right.append(tag)

      row.append(meta, right)
      row.addEventListener('click', () => inspectSkill(s.slug, container))
      listEl.append(row)
    }
  }

  function buildSkillDetailCard(container) {
    const card = el('div', null, 'skillsDetailCard')
    const sk = state.inspectedSkill
    const summary = state.skills.find((s) => s.slug === state.selectedSlug)
    const active = sk || summary || { slug: state.selectedSlug }

    const head = el('div', null, 'skillsDetailHead')
    const title = el('h4', `${active.name || active.slug} (/${active.slug})`, 'skillsDetailTitle')
    const tag = el('span', sourceLabel(active.source), 'skillSourceTag')
    tag.dataset.source = sourceBucket(active.source)
    head.append(title, tag)
    card.append(head)

    if (active.description) card.append(el('p', active.description, 'skillsSectionHint'))

    if (sk) {
      if (Array.isArray(sk.scripts) && sk.scripts.length) {
        card.append(el('div', `Scripts: ${sk.scripts.join(', ')}`, 'skillsAssetLine'))
      }
      if (Array.isArray(sk.references) && sk.references.length) {
        card.append(el('div', `References: ${sk.references.join(', ')}`, 'skillsAssetLine'))
      }
      card.append(el('pre', sk.body || '(Empty SKILL.md body)', 'skillsDetailBodyPre'))
    } else {
      card.append(el('div', 'Loading SKILL.md…', 'skillsSectionHint'))
    }

    const actions = el('div', null, 'skillsBtnRow')
    const useBtn = el('button', 'Use in prompt', 'skillsBtn')
    useBtn.type = 'button'
    useBtn.addEventListener('click', () => {
      if (addActiveSkill(active.slug)) {
        notify(`Added /${active.slug} to composer`)
      }
    })
    actions.append(useBtn)

    if (active.editable) {
      const editBtn = el('button', 'Edit', 'skillsBtn')
      editBtn.type = 'button'
      editBtn.addEventListener('click', () => {
        state.editorMode = 'edit'
        renderSkillsPane(container)
      })
      actions.append(editBtn)

      const delBtn = el('button', 'Delete', 'skillsBtn danger')
      delBtn.type = 'button'
      delBtn.addEventListener('click', async () => {
        try {
          const res = await apiAsk('skill_delete', { slug: active.slug })
          if (Array.isArray(res?.skills)) state.skills = res.skills
          else state.skills = state.skills.filter((s) => s.slug !== active.slug)
          removeActiveSkill(active.slug)
          state.selectedSlug = null
          state.inspectedSkill = null
          setManagerFeedback(`Deleted ${active.slug}.`, '')
        } catch (err) {
          setManagerFeedback('', err?.message || 'Could not delete skill.')
        }
        renderSkillsPane(container)
      })
      actions.append(delBtn)
    }

    const closeBtn = el('button', 'Close', 'skillsBtn')
    closeBtn.type = 'button'
    closeBtn.addEventListener('click', () => {
      state.selectedSlug = null
      state.inspectedSkill = null
      renderSkillsPane(container)
    })
    actions.append(closeBtn)
    card.append(actions)
    return card
  }

  function buildSkillEditorCard(container) {
    const isEdit = state.editorMode === 'edit' && state.inspectedSkill
    const existing = isEdit ? state.inspectedSkill : {}
    const form = document.createElement('form')
    form.className = 'skillsDetailCard'
    form.id = 'skillEditorForm'

    form.append(el('h4', isEdit ? `Edit /${existing.slug}` : 'New Custom Skill', 'skillsDetailTitle'))

    const grid = el('div', null, 'skillsFormGrid')
    const slugField = el('div', null, 'skillsField')
    slugField.append(el('label', 'Slug'))
    const slugInput = document.createElement('input')
    slugInput.type = 'text'
    slugInput.id = 'skillEditSlug'
    slugInput.className = 'skillsInput'
    slugInput.placeholder = 'my-paper-style'
    slugInput.required = true
    slugInput.value = existing.slug || ''
    if (isEdit) slugInput.readOnly = true
    slugField.append(slugInput)

    const nameField = el('div', null, 'skillsField')
    nameField.append(el('label', 'Name'))
    const nameInput = document.createElement('input')
    nameInput.type = 'text'
    nameInput.id = 'skillEditName'
    nameInput.className = 'skillsInput'
    nameInput.placeholder = 'My Paper Style'
    nameInput.required = true
    nameInput.value = existing.name || ''
    nameField.append(nameInput)
    grid.append(slugField, nameField)
    form.append(grid)

    const descField = el('div', null, 'skillsField')
    descField.append(el('label', 'Description'))
    const descInput = document.createElement('input')
    descInput.type = 'text'
    descInput.id = 'skillEditDesc'
    descInput.className = 'skillsInput'
    descInput.placeholder = 'Short one-line description shown in / autocomplete'
    descInput.value = existing.description || ''
    descField.append(descInput)
    form.append(descField)

    const bodyField = el('div', null, 'skillsField')
    bodyField.append(el('label', 'SKILL.md Instructions (Markdown)'))
    const bodyInput = document.createElement('textarea')
    bodyInput.id = 'skillEditBody'
    bodyInput.className = 'skillsTextarea'
    bodyInput.placeholder = '# Instructions\nDescribe the workflow, conventions, and output format…'
    bodyInput.required = true
    bodyInput.value = existing.body || ''
    bodyField.append(bodyInput)
    form.append(bodyField)

    const actions = el('div', null, 'skillsBtnRow')
    const cancelBtn = el('button', 'Cancel', 'skillsBtn')
    cancelBtn.type = 'button'
    cancelBtn.addEventListener('click', () => {
      state.editorMode = null
      renderSkillsPane(container)
    })
    const saveBtn = el('button', 'Save Skill', 'skillsBtn primary')
    saveBtn.type = 'submit'
    actions.append(cancelBtn, saveBtn)
    form.append(actions)

    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const slug = slugInput.value.trim().toLowerCase().replace(/[^a-z0-9-_]+/g, '-')
      const name = nameInput.value.trim()
      const description = descInput.value.trim()
      const body = bodyInput.value
      if (!slug || !name) {
        setManagerFeedback('', 'Slug and name are required.')
        renderSkillsPane(container)
        return
      }
      saveBtn.disabled = true
      try {
        const res = await apiAsk('skill_save', { slug, name, description, body })
        if (Array.isArray(res?.skills)) state.skills = res.skills
        state.inspectedSkill = res?.skill || { slug, name, description, body, source: 'custom', editable: true }
        state.selectedSlug = slug
        state.editorMode = null
        setManagerFeedback(`Saved /${slug}.`, '')
      } catch (err) {
        setManagerFeedback('', err?.message || 'Could not save skill.')
      } finally {
        saveBtn.disabled = false
      }
      renderSkillsPane(container)
    })

    return form
  }

  /* Drawer tab injection (non-invasive to project_hub.js) */
  function activateDrawerSkillsTab() {
    const drawer = q('projectDrawer')
    if (!drawer) return
    const tabBtns = drawer.querySelectorAll('.hubTab')
    const panes = drawer.querySelectorAll('.hubTabPane')
    tabBtns.forEach((tb) => {
      const isSkills = tb.id === 'hubTab-skills'
      tb.setAttribute('aria-selected', String(isSkills))
    })
    panes.forEach((pane) => {
      pane.hidden = pane.id !== 'hubPane-skills'
    })
    const skillsPane = q('hubPane-skills')
    if (skillsPane) {
      fetchSkills(true).then(() => renderSkillsPane(skillsPane))
      renderSkillsPane(skillsPane)
    }
  }

  function ensureDrawerSkillsTab() {
    const drawer = q('projectDrawer')
    if (!drawer) return null
    const tabList = drawer.querySelector('.hubTabs')
    const body = q('hubDrawerBody') || drawer.querySelector('.hubBody')
    if (!tabList || !body) return null

    let tb = q('hubTab-skills')
    let pane = q('hubPane-skills')
    if (!tb) {
      tb = el('button', 'Skills', 'hubTab')
      tb.type = 'button'
      tb.id = 'hubTab-skills'
      tb.setAttribute('role', 'tab')
      tb.dataset.hubTab = 'skills'
      tb.setAttribute('aria-selected', 'false')
      tb.addEventListener('click', () => activateDrawerSkillsTab())
      tabList.append(tb)

      // When user clicks any sibling tab (Overview/Memory/Permissions), deactivate Skills tab
      tabList.addEventListener('click', (e) => {
        const clicked = e.target.closest?.('.hubTab')
        if (clicked && clicked.id !== 'hubTab-skills') {
          const skillsTab = q('hubTab-skills')
          const skillsPane = q('hubPane-skills')
          if (skillsTab) skillsTab.setAttribute('aria-selected', 'false')
          if (skillsPane) skillsPane.hidden = true
        }
      })
    }
    if (!pane) {
      pane = el('div', null, 'hubTabPane')
      pane.id = 'hubPane-skills'
      pane.setAttribute('role', 'tabpanel')
      pane.hidden = true
      body.append(pane)
    }
    return pane
  }

  function ensureSkillsModal() {
    let dlg = q('skillsModal')
    if (dlg) return dlg
    dlg = document.createElement('dialog')
    dlg.id = 'skillsModal'
    dlg.setAttribute('aria-labelledby', 'skillsModalTitle')
    dlg.addEventListener('click', (e) => {
      if (e.target === dlg) dlg.close()
    })

    const head = el('div', null, 'skillsModalHead')
    const title = el('h2', 'Skills & Style')
    title.id = 'skillsModalTitle'
    const close = document.createElement('button')
    close.type = 'button'
    close.className = 'hubClose'
    close.title = 'Close'
    close.setAttribute('aria-label', 'Close')
    close.append(svgIcon('close'))
    close.addEventListener('click', () => {
      if (dlg.open) dlg.close()
    })
    head.append(title, close)

    const body = el('div', null, 'skillsModalBody')
    body.id = 'skillsModalBody'
    dlg.append(head, body)
    document.body.append(dlg)
    return dlg
  }

  function openSkillsManager() {
    setManagerFeedback('', '')
    const drawer = q('projectDrawer')
    if (drawer) {
      const pane = ensureDrawerSkillsTab()
      if (pane) {
        if (!drawer.open) {
          if (typeof window.warpProjectHub?.openDrawer === 'function') {
            window.warpProjectHub.openDrawer(getProject(), 'overview')
          } else {
            drawer.showModal()
          }
        }
        activateDrawerSkillsTab()
        return
      }
    }
    const dlg = ensureSkillsModal()
    const body = q('skillsModalBody')
    fetchSkills(true).then(() => renderSkillsPane(body))
    renderSkillsPane(body)
    if (!dlg.open) dlg.showModal()
  }

  function watchForProjectDrawer() {
    if (state.drawerObserver || typeof MutationObserver === 'undefined') return
    if (q('projectDrawer')) {
      ensureDrawerSkillsTab()
      return
    }
    state.drawerObserver = new MutationObserver(() => {
      if (q('projectDrawer')) {
        ensureDrawerSkillsTab()
        state.drawerObserver.disconnect()
        state.drawerObserver = null
      }
    })
    state.drawerObserver.observe(document.body, { childList: true, subtree: false })
  }

  /* ── 6. Calm Document Artifact Output Row & Whisper Turn Badge ── */
  function collectTurnArtifacts(turn, project) {
    const found = new Map()
    const addPath = (raw) => {
      if (typeof raw !== 'string') return
      const clean = raw.replace(/\\/g, '/').replace(/^\.\//, '').trim()
      if (!clean || !ARTIFACT_EXT_RE.test(clean)) return
      const m = ARTIFACT_EXT_RE.exec(clean)
      found.set(clean, { path: clean, name: baseName(clean), ext: m[1].toLowerCase() })
    }

    if (Array.isArray(turn?.artifacts)) {
      for (const a of turn.artifacts) addPath(typeof a === 'string' ? a : a?.path)
    }
    if (Array.isArray(turn?.files)) {
      for (const f of turn.files) addPath(typeof f === 'string' ? f : f?.path)
    }
    if (Array.isArray(turn?.changedFiles)) {
      for (const f of turn.changedFiles) addPath(typeof f === 'string' ? f : f?.path)
    }
    if (Array.isArray(turn?.events)) {
      for (const ev of turn.events) {
        if (!ev || typeof ev !== 'object') continue
        addPath(ev.path)
        addPath(ev.file)
        if (ev.args && typeof ev.args === 'object') {
          addPath(ev.args.path)
          addPath(ev.args.output)
          addPath(ev.args.out_path)
        }
      }
    }
    // If nothing explicitly listed on the turn, check project.changes only when passed
    if (!found.size && Array.isArray(project?.changes)) {
      for (const ch of project.changes) {
        if (ch && ch.status !== 'deleted') addPath(ch.path)
      }
    }
    return [...found.values()]
  }

  function triggerDownload(pid, rel) {
    const a = document.createElement('a')
    a.href = previewUrl(pid, rel)
    a.download = baseName(rel)
    a.rel = 'noopener'
    document.body.append(a)
    a.click()
    a.remove()
  }

  async function openNativeApp(pid, rel) {
    if (!pid || !rel) return
    try {
      await apiAsk('open_artifact', { id: pid, path: rel })
      notify(`Opening ${baseName(rel)}…`)
    } catch (err) {
      notify(err?.message || `Could not open ${baseName(rel)}`)
    }
  }

  function renderTurnArtifacts(turn, articleEl, project) {
    if (!articleEl) return
    const proj = project || getProject()
    const pid = getProjectId(proj)

    // 1. Subtle whisper badge in .byline if turn used skills
    const turnSkills = Array.isArray(turn?.settings?.skills) ? turn.settings.skills.filter(Boolean) : []
    const byline = articleEl.querySelector('.byline')
    if (byline) {
      let badge = byline.querySelector('.turnSkillBadge')
      if (turnSkills.length) {
        const text = `Skill · ${turnSkills.join(', ')}`
        if (!badge) {
          badge = el('span', text, 'turnSkillBadge')
          const stats = byline.querySelector('small')
          if (stats) byline.insertBefore(badge, stats)
          else byline.append(badge)
        } else if (badge.textContent !== text) {
          badge.textContent = text
        }
      } else if (badge) {
        badge.remove()
      }
    }

    // 2. Document artifact output row above .piActions
    const artifacts = collectTurnArtifacts(turn, proj)
    const sig = artifacts.map((a) => a.path).join('|')
    let row = articleEl.querySelector('.artifactRow')
    if (!artifacts.length) {
      if (row) row.remove()
      return
    }
    if (row && row.dataset.artifactSig === sig) return
    if (!row) {
      row = el('div', null, 'artifactRow')
      const actions = articleEl.querySelector('.piActions')
      if (actions) articleEl.insertBefore(row, actions)
      else articleEl.append(row)
    }
    row.dataset.artifactSig = sig
    row.replaceChildren()

    for (const art of artifacts) {
      const item = el('div', null, 'artifactItem')
      item.dataset.artifactPath = art.path

      const info = el('div', null, 'artifactInfo')
      info.append(svgIcon(extIcon(art.ext), 'artifactIcon'))
      const nameEl = el('span', art.name, 'artifactName')
      nameEl.title = art.path
      const badge = el('span', art.ext.toUpperCase(), 'artifactExtBadge')
      info.append(nameEl, badge)

      const actWrap = el('div', null, 'artifactActions')

      const prevBtn = document.createElement('button')
      prevBtn.type = 'button'
      prevBtn.className = 'artifactBtn'
      prevBtn.append(svgIcon('eye'), el('span', 'Preview'))
      prevBtn.addEventListener('click', () => {
        if (typeof state.host?.openDraft === 'function') state.host.openDraft(art.path)
      })

      const openBtn = document.createElement('button')
      openBtn.type = 'button'
      openBtn.className = 'artifactBtn accent'
      openBtn.append(el('span', 'Open app ↗'))
      openBtn.addEventListener('click', () => openNativeApp(pid, art.path))

      const dlBtn = document.createElement('button')
      dlBtn.type = 'button'
      dlBtn.className = 'artifactBtn'
      dlBtn.append(svgIcon('download'), el('span', 'Download'))
      dlBtn.addEventListener('click', () => triggerDownload(pid, art.path))

      actWrap.append(prevBtn, openBtn, dlBtn)
      item.append(info, actWrap)
      row.append(item)
    }
  }

  /* ── Public Lifecycle API ── */
  function init(api = {}) {
    state.host = { ...(state.host || {}), ...api }
    bindComposer()
    injectToolsMenuItem()
    renderLandingTemplates()
    watchForProjectDrawer()

    if (!state.initialized) {
      state.initialized = true
      renderSkillBar()
    }
  }

  function onState(project, active) {
    const prevId = state.project?.id || null
    state.project = project || null
    state.activeId = active || project?.id || null
    const nextId = state.project?.id || null

    if (nextId && nextId !== prevId) {
      state.skillsLoaded = false
      state.pinned = Array.isArray(project?.pinnedSkills) ? [...project.pinnedSkills] : []
      state.styleRef = String(project?.styleRef || '')
    } else if (!nextId) {
      state.pinned = []
      state.styleRef = ''
    }

    ensureDrawerSkillsTab()
    const pane = q('hubPane-skills')
    if (pane && !pane.hidden && q('projectDrawer')?.open) {
      renderSkillsPane(pane)
    }
  }

  window.warpSkillsUi = {
    init,
    onState,
    getActiveSkills,
    clearActiveSkills,
    renderTurnArtifacts,
    openSkillsManager,
  }
})()
