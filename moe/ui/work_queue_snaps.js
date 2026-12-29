/* WarpDrive61 Work Mode Extras: Next-Turn Prompt Queue & Golden Snapshots / Visual Diff */
;(() => {
  'use strict'

  const QUEUE_PREFIX = 'warpQueue-'
  const MAX_QUEUE = 20
  const DIFF_URL_RE = /^\/preview\/([^/]+)\/\.(shot|snapshots)\/[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.png$/i

  const state = {
    configured: false,
    projectId: null,
    project: null,
    activeId: null,
    pausedByProject: new Map(),
    memoryQueues: new Map(),
    snapshots: [],
    snapshotsProjectId: null,
    allGalleryActive: false,
    lastOpenShots: null,
    fallbackShots: [],
    diffCache: new Map(),
    diffReqSeq: 0,
    diffTimer: 0,
    lastDiffKey: '',
    pinFeedbackTimer: 0,
    shotObserversBound: false,
    fallbackBound: false,
    handlers: {
      ask: null,
      getProject: () => state.project,
      getActive: () => state.activeId,
      getMode: () => document.getElementById('workKind')?.value || 'build',
      getReferences: () => [],
      clearReferences: () => {},
      dispatch: null,
      openShot: null,
      onState: null,
      toast: (msg) => {
        const el = document.getElementById('workHint')
        if (el) el.textContent = String(msg || '')
      },
    },
  }

  function makeEl(tag, text, className) {
    const node = document.createElement(tag)
    if (text !== undefined && text !== null) node.textContent = String(text)
    if (className) node.className = className
    return node
  }

  function makeBtn(text, onClick, className, title) {
    const b = makeEl('button', text, className)
    b.type = 'button'
    if (title) b.title = title
    if (typeof onClick === 'function') b.addEventListener('click', onClick)
    return b
  }

  function readQueue(pid) {
    if (!pid) return []
    try {
      const raw = sessionStorage.getItem(QUEUE_PREFIX + pid)
      if (!raw) return state.memoryQueues.get(pid)?.slice() || []
      const arr = JSON.parse(raw)
      return Array.isArray(arr) ? arr.filter((x) => x && typeof x.prompt === 'string' && x.prompt.trim()) : []
    } catch {
      return state.memoryQueues.get(pid)?.slice() || []
    }
  }

  function writeQueue(pid, list) {
    if (!pid) return
    const trimmed = list.slice(0, MAX_QUEUE)
    if (!trimmed.length) state.memoryQueues.delete(pid)
    else state.memoryQueues.set(pid, trimmed)
    try {
      if (!trimmed.length) sessionStorage.removeItem(QUEUE_PREFIX + pid)
      else sessionStorage.setItem(QUEUE_PREFIX + pid, JSON.stringify(trimmed))
    } catch {
      // sessionStorage quota / unavailable; memoryQueues fallback stays active
    }
  }

  function currentProject() {
    return state.handlers.getProject?.() || state.project || null
  }

  function currentProjectId() {
    return currentProject()?.id || state.projectId || null
  }

  function isRunningSelected() {
    const pid = currentProjectId()
    const active = state.handlers.getActive ? state.handlers.getActive() : state.activeId
    return Boolean(pid && active && active === pid)
  }

  async function apiAsk(action, body = {}) {
    if (typeof state.handlers.ask === 'function') {
      return state.handlers.ask(action, body)
    }
    const res = await fetch('/control/' + action, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    const data = await res.json().catch(() => ({}))
    if (!res.ok) throw new Error(data?.error?.message || data?.error || 'Request failed')
    return data
  }

  function formatTime(ts) {
    if (!ts) return ''
    try {
      const d = new Date(ts * 1000)
      return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
    } catch {
      return ''
    }
  }

  function enqueue(item, explicitProjectId) {
    const pid = explicitProjectId || currentProjectId()
    if (!pid) return null
    const prompt = String(item?.prompt || '').trim()
    if (!prompt) return null
    const list = readQueue(pid)
    if (list.length >= MAX_QUEUE) {
      state.handlers.toast?.(`Queue is full (${MAX_QUEUE} items max).`)
      return null
    }
    const entry = {
      id: item?.id || 'q-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6),
      prompt,
      mode: item?.mode || state.handlers.getMode?.() || 'build',
      references: Array.isArray(item?.references) ? item.references.slice(0, 4) : [],
    }
    list.push(entry)
    writeQueue(pid, list)
    renderQueueBar(pid)
    updateQueueButton()
    return entry
  }

  function removeQueueItem(pid, id) {
    const list = readQueue(pid).filter((x) => x.id !== id)
    writeQueue(pid, list)
    if (!list.length) state.pausedByProject.delete(pid)
    renderQueueBar(pid)
  }

  function editQueueItem(pid, id) {
    const list = readQueue(pid)
    const idx = list.findIndex((x) => x.id === id)
    if (idx === -1) return
    const item = list[idx]
    const ta = document.getElementById('workPrompt')
    if (ta) {
      ta.value = item.prompt
      ta.dispatchEvent(new Event('input', { bubbles: true }))
      ta.focus()
    }
    list.splice(idx, 1)
    writeQueue(pid, list)
    renderQueueBar(pid)
    state.handlers.toast?.('Moved queued prompt back into composer for editing.')
  }

  function clearQueue(pid) {
    const target = pid || currentProjectId()
    if (!target) return
    writeQueue(target, [])
    state.pausedByProject.delete(target)
    renderQueueBar(target)
  }

  function resumeQueue(pid, dispatchFn) {
    const target = pid || currentProjectId()
    if (!target || isRunningSelected()) return null
    state.pausedByProject.delete(target)
    const list = readQueue(target)
    if (!list.length) {
      renderQueueBar(target)
      return null
    }
    const next = list.shift()
    writeQueue(target, list)
    renderQueueBar(target)
    const fn = dispatchFn || state.handlers.dispatch
    if (typeof fn === 'function') fn(next)
    return next
  }

  function onIdle(projectId, lastTurnState, dispatchFn) {
    const pid = projectId || currentProjectId()
    if (!pid) return null
    const list = readQueue(pid)
    if (!list.length) {
      state.pausedByProject.delete(pid)
      renderQueueBar(pid)
      return null
    }
    if (lastTurnState === 'error' || lastTurnState === 'stopped') {
      state.pausedByProject.set(pid, lastTurnState)
      renderQueueBar(pid)
      return null
    }
    if (lastTurnState === 'done') {
      state.pausedByProject.delete(pid)
      const next = list.shift()
      writeQueue(pid, list)
      renderQueueBar(pid)
      const fn = dispatchFn || state.handlers.dispatch
      if (typeof fn === 'function') fn(next)
      return next
    }
    renderQueueBar(pid)
    return null
  }

  function updateQueueButton() {
    const btn = document.getElementById('workQueueBtn')
    if (!btn) return
    const running = isRunningSelected()
    btn.hidden = !running
    if (running) {
      const ta = document.getElementById('workPrompt')
      btn.disabled = !ta || !ta.value.trim()
    }
  }

  function renderQueueBar(explicitPid) {
    const bar = ensureQueueBar()
    if (!bar) return
    const pid = explicitPid || currentProjectId()
    const list = readQueue(pid)
    if (!pid || !list.length) {
      bar.hidden = true
      bar.replaceChildren()
      return
    }
    bar.hidden = false
    bar.replaceChildren()
    bar.append(makeEl('span', `Queue (${list.length})`, 'wqLabel'))

    const chips = makeEl('div', undefined, 'wqChips')
    list.forEach((item, idx) => {
      const chip = makeEl('div', undefined, 'wqChip')
      chip.append(makeEl('span', `${idx + 1}.`, 'wqChipNum'))
      const snippet = item.prompt.length > 52 ? item.prompt.slice(0, 51) + '…' : item.prompt
      const textEl = makeEl('span', snippet, 'wqChipText')
      textEl.title = item.prompt
      chip.append(textEl)
      if (item.mode && item.mode !== 'build') {
        chip.append(makeEl('span', item.mode, 'wqChipMode'))
      }
      chip.append(
        makeBtn('edit', () => editQueueItem(pid, item.id), 'wqChipBtn', 'Edit queued prompt'),
        makeBtn('×', () => removeQueueItem(pid, item.id), 'wqChipBtn', 'Remove from queue'),
      )
      chips.append(chip)
    })
    bar.append(chips)

    const pausedReason = state.pausedByProject.get(pid)
    const running = isRunningSelected()
    if (!running) {
      const resumeBtn = makeBtn(
        `Run queued (${list.length})`,
        () => resumeQueue(pid),
        'wqResumeBtn',
        'Run the next queued prompt',
      )
      bar.append(resumeBtn)
    }
    if (pausedReason) {
      const reasonText = pausedReason === 'stopped' ? 'Paused (stopped)' : 'Paused (error)'
      bar.append(makeEl('span', reasonText, 'wqPausedNote'))
    }
  }

  function enqueueFromComposer() {
    if (!isRunningSelected()) return false
    const ta = document.getElementById('workPrompt')
    const prompt = ta?.value.trim() || ''
    if (!prompt) return false
    const refs = state.handlers.getReferences?.() || []
    const entry = enqueue({
      prompt,
      mode: state.handlers.getMode?.() || 'build',
      references: refs.map((r) => (r && r.name && r.base64 ? { name: r.name, base64: r.base64 } : r)),
    })
    if (!entry) return false
    if (ta) {
      ta.value = ''
      const pid = currentProjectId()
      if (pid) {
        try { sessionStorage.removeItem('warpDraft-' + pid) } catch {}
      }
      ta.dispatchEvent(new Event('input', { bubbles: true }))
    }
    state.handlers.clearReferences?.()
    updateQueueButton()
    state.handlers.toast?.('Prompt queued for the next turn.')
    return true
  }

  function ensureQueueButton() {
    let btn = document.getElementById('workQueueBtn')
    if (btn) return btn
    const steer = document.getElementById('workSteer')
    if (!steer || !steer.parentElement) return null
    btn = makeBtn('Queue', enqueueFromComposer, '', 'Queue prompt for next turn (Ctrl+Enter)')
    btn.id = 'workQueueBtn'
    btn.hidden = true
    steer.after(btn)
    return btn
  }

  function ensureQueueBar() {
    let bar = document.getElementById('workQueueBar')
    if (bar) return bar
    const composer = document.getElementById('workComposer')
    if (!composer || !composer.parentElement) return null
    bar = makeEl('div')
    bar.id = 'workQueueBar'
    bar.hidden = true
    bar.setAttribute('aria-label', 'Queued prompts')
    composer.before(bar)
    return bar
  }

  function bindPromptShortcuts() {
    const ta = document.getElementById('workPrompt')
    if (!ta || ta.dataset.wqBound === '1') return
    ta.dataset.wqBound = '1'
    ta.addEventListener('input', updateQueueButton)
    ta.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.isComposing) {
        if (isRunningSelected() && ta.value.trim()) {
          e.preventDefault()
          e.stopPropagation()
          enqueueFromComposer()
        }
      }
    })
  }

  function collectAllShots() {
    const proj = currentProject()
    const shots = []
    const seen = new Set()

    const turns = proj?.turns || []
    turns.forEach((turn, tIdx) => {
      const turnShots = turn?.shots || []
      turnShots.forEach((s) => {
        if (!s || !s.url || seen.has(s.url)) return
        seen.add(s.url)
        shots.push({
          ...s,
          _source: 'turn',
          label: `T${tIdx + 1} · ${s.label || s.entry || 'Capture'}`,
        })
      })
    })

    const snaps = state.snapshotsProjectId === proj?.id ? state.snapshots : []
    snaps.forEach((snap) => {
      if (!snap || !snap.shotUrl || seen.has(snap.shotUrl)) return
      seen.add(snap.shotUrl)
      shots.push({
        url: snap.shotUrl,
        _source: 'golden',
        label: `★ ${snap.name}`,
        entry: snap.fileCount ? `${snap.fileCount} files` : '',
        viewport: [],
        errors: [],
        observation: snap.note || '',
      })
    })

    return shots
  }

  function applyFallbackPair() {
    const shots = state.fallbackShots || []
    if (!shots.length) return
    const beforeSel = document.getElementById('shotBefore')
    const afterSel = document.getElementById('shotAfter')
    const beforeImg = document.getElementById('shotImg')
    const afterImg = document.getElementById('shotAfterImg')
    const overlay = document.getElementById('shotOverlay')
    const compare = document.getElementById('shotCompare')
    const slider = document.querySelector('#shotDialog .shotSlider')
    const splitInput = document.getElementById('shotSplit')
    const title = document.getElementById('shotTitle')
    const meta = document.getElementById('shotMeta')
    const strip = document.getElementById('captureStrip')

    const bIdx = Math.max(0, Math.min(shots.length - 1, Number(beforeSel?.value || 0)))
    const aIdx = Math.max(0, Math.min(shots.length - 1, Number(afterSel?.value || 0)))
    const bItem = shots[bIdx]
    const aItem = shots[aIdx]
    if (beforeImg && bItem) beforeImg.src = bItem.url
    if (afterImg && aItem) afterImg.src = aItem.url
    if (title && aItem) title.textContent = aItem.label || 'Browser capture'
    if (meta && aItem) meta.textContent = aItem.observation || aItem.entry || ''
    if (strip) {
      Array.from(strip.children).forEach((btn, i) => btn.setAttribute('aria-pressed', String(i === aIdx)))
    }
    const diff = Boolean(bItem && aItem && bItem.url !== aItem.url)
    const split = Math.min(100, Math.max(0, Number(splitInput?.value ?? 50) || 0))
    if (overlay) {
      overlay.hidden = !diff
      overlay.style.clipPath = diff ? `inset(0 0 0 ${split}%)` : 'none'
    }
    if (compare) compare.style.setProperty('--split', `${split}%`)
    if (slider) slider.hidden = !diff
    window.warpShotInspector?.sync?.({})
    scheduleDiffMetrics()
  }

  function bindFallbackControls() {
    if (state.fallbackBound || typeof state.handlers.openShot === 'function') return
    const beforeSel = document.getElementById('shotBefore')
    const afterSel = document.getElementById('shotAfter')
    const splitInput = document.getElementById('shotSplit')
    if (!beforeSel || !afterSel) return
    state.fallbackBound = true
    beforeSel.addEventListener('change', () => {
      if (typeof state.handlers.openShot === 'function') return
      if (splitInput) splitInput.value = '50'
      applyFallbackPair()
    })
    afterSel.addEventListener('change', () => {
      if (typeof state.handlers.openShot === 'function') return
      if (splitInput) splitInput.value = '50'
      applyFallbackPair()
    })
    splitInput?.addEventListener('input', () => {
      if (typeof state.handlers.openShot === 'function') return
      applyFallbackPair()
    })
  }

  function fallbackOpenShotDialog(selected, shots) {
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return
    state.fallbackShots = shots
    bindFallbackControls()
    const strip = document.getElementById('captureStrip')
    const beforeSel = document.getElementById('shotBefore')
    const afterSel = document.getElementById('shotAfter')
    const splitInput = document.getElementById('shotSplit')
    const choices = dialog.querySelector('.shotChoices')
    if (choices) choices.hidden = shots.length < 2
    if (strip) {
      strip.replaceChildren()
      strip.hidden = shots.length < 2
      shots.forEach((item, i) => {
        const thumb = makeBtn('', () => fallbackOpenShotDialog(item, shots))
        thumb.title = item.label || 'Capture ' + (i + 1)
        thumb.setAttribute('aria-pressed', String(item === selected))
        const img = document.createElement('img')
        img.alt = thumb.title
        img.src = item.url
        img.loading = 'lazy'
        thumb.append(img)
        strip.append(thumb)
      })
    }
    const selIdx = Math.max(0, shots.indexOf(selected))
    const prevIdx = Math.max(0, selIdx - 1)
    for (const [el, val] of [[beforeSel, prevIdx], [afterSel, selIdx]]) {
      if (!el) continue
      el.replaceChildren()
      shots.forEach((item, i) => {
        const opt = document.createElement('option')
        opt.value = String(i)
        opt.textContent = (item.label || item.entry || 'Capture') + ' · ' + (i + 1)
        el.append(opt)
      })
      el.value = String(val)
    }
    if (splitInput) splitInput.value = '50'
    applyFallbackPair()
    if (!dialog.open && typeof dialog.showModal === 'function') dialog.showModal()
    ensureShotEnhancements()
  }

  function extractShotUrlPath(rawUrl) {
    const raw = String(rawUrl || '').trim()
    if (!raw) return ''
    try {
      const parsed = new URL(raw, window.location?.href || 'http://127.0.0.1/')
      return parsed.pathname || ''
    } catch {
      return raw.split('?', 1)[0].split('#', 1)[0]
    }
  }

  function isProjectShotUrl(rawUrl) {
    const path = extractShotUrlPath(rawUrl)
    const m = DIFF_URL_RE.exec(path)
    if (!m) return false
    const pid = currentProjectId()
    if (pid && m[1] !== pid) return false
    return true
  }

  function formatSigned(val, suffix = '') {
    const n = Number(val || 0)
    const sign = n > 0 ? '+' : ''
    return `${sign}${n.toFixed(1)}${suffix}`
  }

  function renderDiffPill(metrics) {
    const pill = ensureDiffMetricsPill()
    if (!pill) return
    if (!metrics || typeof metrics !== 'object') {
      pill.hidden = true
      pill.textContent = ''
      pill.title = ''
      pill.classList.remove('is-warning', 'is-identical', 'is-loading')
      return
    }
    const flatAfter = Number(metrics.flatTilesAfter || 0)
    const changedPct = Number(metrics.changedPct || 0)
    const fallbackVerdict = flatAfter >= 10
      ? `Warning: ${flatAfter}/16 flat tiles — check textures & shading`
      : changedPct < 1.0
        ? `Nearly identical (Δ ${changedPct.toFixed(1)}%)`
        : `Δ ${changedPct.toFixed(1)}% changed · Detail ${formatSigned(metrics.detailDelta, '%')} · ${flatAfter} flat tile${flatAfter === 1 ? '' : 's'}`
    pill.textContent = String(metrics.verdict || fallbackVerdict)
    pill.classList.remove('is-loading')
    pill.classList.toggle('is-warning', flatAfter >= 10)
    pill.classList.toggle('is-identical', flatAfter < 10 && changedPct < 1.0)
    pill.title = [
      `Mean Δ: ${Number(metrics.meanDelta || 0).toFixed(1)}/255`,
      `Luma: ${Number(metrics.lumaBefore || 0).toFixed(1)} → ${Number(metrics.lumaAfter || 0).toFixed(1)} (${formatSigned(metrics.lumaDelta)})`,
      `Detail: ${Number(metrics.detailBefore || 0).toFixed(1)}% → ${Number(metrics.detailAfter || 0).toFixed(1)}% (${formatSigned(metrics.detailDelta, '%')})`,
      `Flat tiles: ${Number(metrics.flatTilesBefore || 0)}/16 → ${flatAfter}/16`,
    ].join(' · ')
    pill.hidden = false
  }

  async function updateDiffMetrics(force = false) {
    const dialog = document.getElementById('shotDialog')
    const pill = ensureDiffMetricsPill()
    if (!dialog || !pill) return
    if (!dialog.open) {
      pill.hidden = true
      return
    }
    const overlay = document.getElementById('shotOverlay')
    const beforeImg = document.getElementById('shotImg')
    const afterImg = document.getElementById('shotAfterImg')
    const siMode = dialog.dataset.siMode
    const comparing = Boolean(
      overlay && !overlay.hidden && (!siMode || siMode === 'compare' || siMode === 'split')
    )
    const beforeUrl = beforeImg?.getAttribute('src') || ''
    const afterUrl = afterImg?.getAttribute('src') || ''
    const beforePath = extractShotUrlPath(beforeUrl)
    const afterPath = extractShotUrlPath(afterUrl)

    if (!comparing || !beforePath || !afterPath || beforePath === afterPath || !isProjectShotUrl(beforeUrl) || !isProjectShotUrl(afterUrl)) {
      state.lastDiffKey = ''
      renderDiffPill(null)
      return
    }

    const pid = currentProjectId()
    if (!pid) {
      renderDiffPill(null)
      return
    }

    const key = `${pid}|${beforePath}|${afterPath}`
    if (!force && state.lastDiffKey === key && !pill.hidden && !pill.classList.contains('is-loading')) {
      return
    }
    state.lastDiffKey = key

    if (state.diffCache.has(key)) {
      renderDiffPill(state.diffCache.get(key))
      return
    }

    const seq = ++state.diffReqSeq
    pill.textContent = 'Measuring diff…'
    pill.classList.remove('is-warning', 'is-identical')
    pill.classList.add('is-loading')
    pill.hidden = false

    try {
      const data = await apiAsk('shot_diff', { id: pid, beforeUrl: beforePath, afterUrl: afterPath })
      if (seq !== state.diffReqSeq) return
      if (!data || typeof data.changedPct !== 'number') {
        renderDiffPill(null)
        return
      }
      state.diffCache.set(key, data)
      if (state.diffCache.size > 60) {
        const firstKey = state.diffCache.keys().next().value
        state.diffCache.delete(firstKey)
      }
      renderDiffPill(data)
    } catch {
      if (seq !== state.diffReqSeq) return
      // Silent graceful fallback when offline or mocked
      renderDiffPill(null)
    }
  }

  function scheduleDiffMetrics(delay = 40) {
    if (state.diffTimer) window.clearTimeout(state.diffTimer)
    state.diffTimer = window.setTimeout(() => {
      state.diffTimer = 0
      updateDiffMetrics()
    }, delay)
  }

  function suggestPinName() {
    const rawTitle = document.getElementById('shotTitle')?.textContent || ''
    const cleaned = rawTitle
      .replace(/^T\d+\s*·\s*/i, '')
      .replace(/^★\s*/, '')
      .split(' · ')[0]
      .trim()
      .slice(0, 80)
    if (cleaned && cleaned.toLowerCase() !== 'browser capture' && cleaned.toLowerCase() !== 'image preview') {
      return cleaned
    }
    const turnCount = (currentProject()?.turns || []).length
    return turnCount ? `Milestone T${turnCount}` : 'Golden milestone'
  }

  function closePinPopover() {
    const pop = document.getElementById('shotPinPopover')
    if (pop) pop.hidden = true
    const btn = document.getElementById('shotPinGoldenBtn')
    if (btn) btn.setAttribute('aria-expanded', 'false')
  }

  function togglePinPopover() {
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return
    const pop = ensurePinPopover()
    if (!pop) return
    const willOpen = pop.hidden
    if (!willOpen) {
      closePinPopover()
      return
    }
    const nameInput = document.getElementById('shotPinNameInput')
    const noteInput = document.getElementById('shotPinNoteInput')
    const errEl = document.getElementById('shotPinError')
    if (nameInput) nameInput.value = suggestPinName()
    if (noteInput) noteInput.value = ''
    if (errEl) errEl.textContent = ''
    pop.hidden = false
    const btn = document.getElementById('shotPinGoldenBtn')
    if (btn) btn.setAttribute('aria-expanded', 'true')
    if (nameInput) {
      nameInput.focus()
      nameInput.select()
    }
  }

  function ensurePinPopover() {
    let pop = document.getElementById('shotPinPopover')
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return null
    if (pop) {
      if (pop.parentElement !== dialog) dialog.append(pop)
      return pop
    }
    pop = makeEl('div', undefined, 'shotPinPopover')
    pop.id = 'shotPinPopover'
    pop.hidden = true
    pop.setAttribute('role', 'dialog')
    pop.setAttribute('aria-label', 'Pin golden snapshot')

    const head = makeEl('div', undefined, 'shotPinHead')
    head.append(makeEl('strong', '★ Pin golden snapshot'))
    const cancelBtn = makeBtn('Cancel', closePinPopover, 'shotPinClose', 'Cancel (Esc)')
    cancelBtn.setAttribute('aria-label', 'Cancel pinning snapshot')
    head.append(cancelBtn)

    const form = makeEl('form', undefined, 'shotPinForm')
    form.id = 'shotPinForm'
    const nameInput = document.createElement('input')
    nameInput.id = 'shotPinNameInput'
    nameInput.type = 'text'
    nameInput.maxLength = 80
    nameInput.required = true
    nameInput.placeholder = 'Snapshot name (e.g. Hero v2)'

    const noteInput = document.createElement('input')
    noteInput.id = 'shotPinNoteInput'
    noteInput.type = 'text'
    noteInput.maxLength = 240
    noteInput.placeholder = 'Optional note'

    const errEl = makeEl('div', '', 'shotPinError')
    errEl.id = 'shotPinError'
    errEl.setAttribute('role', 'alert')

    const actions = makeEl('div', undefined, 'shotPinActions')
    const manageBtn = makeBtn('Manage all…', () => {
      const draftName = nameInput.value.trim()
      closePinPopover()
      openGoldenDialog(draftName)
    }, 'shotPinManageBtn', 'Open Golden Snapshots modal')
    const saveBtn = makeEl('button', 'Pin ★', 'shotPinSaveBtn')
    saveBtn.type = 'submit'
    saveBtn.id = 'shotPinSaveBtn'
    actions.append(manageBtn, saveBtn)

    form.append(nameInput, noteInput, errEl, actions)
    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const pid = currentProjectId()
      const name = nameInput.value.trim()
      const note = noteInput.value.trim()
      if (!pid) {
        errEl.textContent = 'Select a project first.'
        return
      }
      if (!name) {
        errEl.textContent = 'Enter a snapshot name.'
        nameInput.focus()
        return
      }
      errEl.textContent = ''
      saveBtn.disabled = true
      try {
        await apiAsk('snapshot_save', { id: pid, name, note })
        closePinPopover()
        await refreshSnapshots(pid)
        const trigger = document.getElementById('shotPinGoldenBtn')
        if (trigger) {
          if (state.pinFeedbackTimer) window.clearTimeout(state.pinFeedbackTimer)
          trigger.textContent = 'Pinned ★'
          trigger.dataset.pinned = '1'
          state.pinFeedbackTimer = window.setTimeout(() => {
            state.pinFeedbackTimer = 0
            trigger.textContent = 'Pin Golden ★'
            delete trigger.dataset.pinned
          }, 1800)
        }
        state.handlers.toast?.(`Pinned golden snapshot "${name}".`)
      } catch (err) {
        errEl.textContent = err?.message || 'Could not save snapshot'
      } finally {
        saveBtn.disabled = false
      }
    })

    pop.append(head, form)
    dialog.append(pop)
    return pop
  }

  function ensureDiffMetricsPill() {
    let pill = document.getElementById('shotDiffMetrics')
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return null
    if (!pill) {
      pill = makeEl('div', '', 'shotDiffPill')
      pill.id = 'shotDiffMetrics'
      pill.hidden = true
      pill.setAttribute('role', 'status')
      pill.setAttribute('aria-live', 'polite')
    }
    const compareBar = dialog.querySelector('.si-compare-bar')
    if (compareBar) {
      if (pill.parentElement !== compareBar) {
        const slider = compareBar.querySelector('.shotSlider')
        if (slider) slider.before(pill)
        else compareBar.append(pill)
      }
    } else {
      const choices = dialog.querySelector('.shotChoices')
      if (choices && choices.parentElement && pill.parentElement !== choices.parentElement) {
        choices.after(pill)
      } else if (!pill.parentElement) {
        dialog.prepend(pill)
      }
    }
    return pill
  }

  function ensurePinGoldenButton() {
    let btn = document.getElementById('shotPinGoldenBtn')
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return null
    if (!btn) {
      btn = makeBtn('Pin Golden ★', togglePinPopover, 'shotPinGoldenBtn', 'Pin current draft & capture as a Golden Snapshot')
      btn.id = 'shotPinGoldenBtn'
      btn.setAttribute('aria-expanded', 'false')
      btn.setAttribute('aria-controls', 'shotPinPopover')
    }
    const galleryBtn = document.getElementById('shotAllGalleryBtn')
    const compareBar = dialog.querySelector('.si-compare-bar')
    if (compareBar && state.shotMutationObserver && compareBar.dataset.wqObserved !== '1') {
      compareBar.dataset.wqObserved = '1'
      state.shotMutationObserver.observe(compareBar, { attributes: true, attributeFilter: ['hidden'] })
    }
    const footer = dialog.querySelector('footer')

    if (compareBar && compareBar.hidden && footer) {
      if (btn.parentElement !== footer) {
        const closeBtn = footer.querySelector('[data-dismiss]')
        if (closeBtn) footer.insertBefore(btn, closeBtn)
        else footer.append(btn)
      }
    } else if (galleryBtn && galleryBtn.parentElement) {
      if (btn.previousElementSibling !== galleryBtn) {
        galleryBtn.after(btn)
      }
    } else if (compareBar) {
      compareBar.prepend(btn)
    } else if (footer) {
      const closeBtn = footer.querySelector('[data-dismiss]')
      if (closeBtn) footer.insertBefore(btn, closeBtn)
      else footer.append(btn)
    } else if (!btn.parentElement) {
      dialog.prepend(btn)
    }
    return btn
  }

  function bindShotDialogObservers() {
    if (state.shotObserversBound) return
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return
    state.shotObserversBound = true

    dialog.addEventListener('close', () => {
      closePinPopover()
      state.lastDiffKey = ''
      renderDiffPill(null)
    })

    dialog.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        const pop = document.getElementById('shotPinPopover')
        if (pop && !pop.hidden) {
          e.preventDefault()
          e.stopPropagation()
          closePinPopover()
        }
      }
    })

    dialog.addEventListener('click', (e) => {
      const pop = document.getElementById('shotPinPopover')
      const btn = document.getElementById('shotPinGoldenBtn')
      if (pop && !pop.hidden && !pop.contains(e.target) && (!btn || !btn.contains(e.target))) {
        closePinPopover()
      }
    })

    const beforeSel = document.getElementById('shotBefore')
    const afterSel = document.getElementById('shotAfter')
    beforeSel?.addEventListener('change', () => scheduleDiffMetrics())
    afterSel?.addEventListener('change', () => scheduleDiffMetrics())

    if (typeof MutationObserver === 'function') {
      const mo = new MutationObserver(() => {
        ensurePinGoldenButton()
        ensurePinPopover()
        ensureDiffMetricsPill()
        if (dialog.open) scheduleDiffMetrics()
      })
      state.shotMutationObserver = mo
      mo.observe(dialog, { attributes: true, attributeFilter: ['open', 'data-si-mode', 'data-si-has-pair'] })
      const beforeImg = document.getElementById('shotImg')
      const afterImg = document.getElementById('shotAfterImg')
      const overlay = document.getElementById('shotOverlay')
      if (beforeImg) mo.observe(beforeImg, { attributes: true, attributeFilter: ['src'] })
      if (afterImg) mo.observe(afterImg, { attributes: true, attributeFilter: ['src'] })
      if (overlay) mo.observe(overlay, { attributes: true, attributeFilter: ['hidden'] })
      const compareBar = dialog.querySelector('.si-compare-bar')
      if (compareBar) {
        compareBar.dataset.wqObserved = '1'
        mo.observe(compareBar, { attributes: true, attributeFilter: ['hidden'] })
      }
    }
  }

  function ensureShotEnhancements() {
    ensureShotGalleryToggle()
    ensurePinGoldenButton()
    ensurePinPopover()
    ensureDiffMetricsPill()
    bindShotDialogObservers()
  }

  async function openSnapshotDiff(snap) {
    if (!snap || !snap.shotUrl) return openAllShotsCompare()
    const pid = currentProjectId()
    if (pid && state.snapshotsProjectId !== pid) {
      try {
        await refreshSnapshots(pid)
      } catch {
        // Ignore if unavailable
      }
    }
    const all = collectAllShots()
    let goldenIdx = all.findIndex((s) => s.url === snap.shotUrl)
    if (goldenIdx === -1) {
      all.push({
        url: snap.shotUrl,
        _source: 'golden',
        label: `★ ${snap.name}`,
        entry: snap.fileCount ? `${snap.fileCount} files` : '',
        viewport: [],
        errors: [],
        observation: snap.note || '',
      })
      goldenIdx = all.length - 1
    }

    // Prefer the latest turn capture that differs from the pinned golden snapshot.
    let latestIdx = -1
    for (let i = all.length - 1; i >= 0; i--) {
      if (all[i]._source === 'turn' && all[i].url !== snap.shotUrl) {
        latestIdx = i
        break
      }
    }
    if (latestIdx === -1) {
      for (let i = all.length - 1; i >= 0; i--) {
        if (i !== goldenIdx && all[i].url !== snap.shotUrl) {
          latestIdx = i
          break
        }
      }
    }
    if (latestIdx === -1) latestIdx = goldenIdx

    const target = all[latestIdx]
    state.allGalleryActive = true
    const toggle = document.getElementById('shotAllGalleryBtn')
    if (toggle) toggle.setAttribute('aria-pressed', 'true')

    const goldenDlg = document.getElementById('goldenDialog')
    if (goldenDlg?.open) goldenDlg.close()

    if (typeof state.handlers.openShot === 'function') {
      state.handlers.openShot(target, all)
    } else {
      fallbackOpenShotDialog(target, all)
    }

    const beforeSel = document.getElementById('shotBefore')
    const afterSel = document.getElementById('shotAfter')
    const splitInput = document.getElementById('shotSplit')
    if (beforeSel && afterSel && goldenIdx !== latestIdx) {
      beforeSel.value = String(goldenIdx)
      afterSel.value = String(latestIdx)
      if (splitInput) splitInput.value = '50'
      beforeSel.dispatchEvent(new Event('change', { bubbles: true }))
      splitInput?.dispatchEvent(new Event('input', { bubbles: true }))
      window.warpShotInspector?.setMode?.('compare')
    }
    ensureShotEnhancements()
    scheduleDiffMetrics(10)
    return true
  }

  async function openAllShotsCompare(preferredUrl) {
    const pid = currentProjectId()
    if (pid && state.snapshotsProjectId !== pid) {
      try {
        await refreshSnapshots(pid)
      } catch {
        // Ignore if snapshot endpoint is not yet wired
      }
    }
    const all = collectAllShots()
    if (!all.length) {
      state.handlers.toast?.('No turn captures or snapshot screenshots available yet.')
      return false
    }
    const target = all.find((s) => s.url === preferredUrl) || all.at(-1)
    state.allGalleryActive = true
    const toggle = document.getElementById('shotAllGalleryBtn')
    if (toggle) toggle.setAttribute('aria-pressed', 'true')

    const goldenDlg = document.getElementById('goldenDialog')
    if (goldenDlg?.open) goldenDlg.close()

    if (typeof state.handlers.openShot === 'function') {
      state.handlers.openShot(target, all)
    } else {
      fallbackOpenShotDialog(target, all)
    }
    ensureShotEnhancements()
    scheduleDiffMetrics(10)
    return true
  }

  function ensureShotGalleryToggle() {
    let btn = document.getElementById('shotAllGalleryBtn')
    const dialog = document.getElementById('shotDialog')
    if (!dialog) return null
    if (btn) return btn
    const choices = dialog.querySelector('.shotChoices')
    btn = makeBtn('All turns & snapshots', () => openAllShotsCompare(), '', 'Compare screenshots across all turns and golden snapshots')
    btn.id = 'shotAllGalleryBtn'
    btn.setAttribute('aria-pressed', 'false')
    if (choices && choices.parentElement) {
      choices.before(btn)
    } else {
      dialog.prepend(btn)
    }
    return btn
  }

  function setGoldenError(msg) {
    const err = document.getElementById('goldenError')
    if (err) err.textContent = String(msg || '')
  }

  async function refreshSnapshots(pid) {
    const target = pid || currentProjectId()
    if (!target) return []
    const res = await apiAsk('snapshots_list', { id: target })
    const items = Array.isArray(res?.snapshots) ? res.snapshots : Array.isArray(res) ? res : []
    state.snapshots = items
    state.snapshotsProjectId = target
    renderGoldenList()
    return items
  }

  function renderGoldenList() {
    const listEl = document.getElementById('goldenList')
    if (!listEl) return
    listEl.replaceChildren()
    const countEl = document.getElementById('goldenCount')
    const items = state.snapshots || []
    if (countEl) countEl.textContent = `${items.length} / 20 saved`
    if (!items.length) {
      listEl.append(makeEl('div', 'No golden snapshots saved yet. Pin a working draft above to compare or roll back later.', 'goldenEmpty'))
      return
    }
    items.forEach((snap) => {
      const card = makeEl('div', undefined, 'goldenCard')

      const thumb = makeEl('div', undefined, 'goldenThumb')
      if (snap.shotUrl) {
        const img = document.createElement('img')
        img.src = snap.shotUrl
        img.alt = snap.name
        img.loading = 'lazy'
        thumb.append(img)
      } else {
        thumb.textContent = 'No shot'
      }

      const info = makeEl('div', undefined, 'goldenInfo')
      const titleRow = makeEl('div', undefined, 'goldenNameRow')
      titleRow.append(makeEl('strong', snap.name, 'goldenName'))
      if (snap.quality && typeof snap.quality === 'object') {
        const flat = Number(snap.quality.flatTiles || 0)
        const luma = Math.round(Number(snap.quality.meanLuma || 0))
        const edge = Number(snap.quality.edgePct || 0).toFixed(1)
        const badge = makeEl(
          'span',
          `Luma ${luma} · Detail ${edge}% · ${flat}/16 flat`,
          'goldenQuality' + (flat >= 10 ? ' is-warning' : ''),
        )
        if (flat >= 10) badge.title = 'High flat/untextured tile count — check textures & shading'
        titleRow.append(badge)
      }
      info.append(titleRow)
      const metaBits = [
        snap.fileCount ? `${snap.fileCount} files` : '',
        snap.turnCount ? `Turn ${snap.turnCount}` : '',
        formatTime(snap.createdAt),
      ].filter(Boolean)
      info.append(makeEl('span', metaBits.join(' · '), 'goldenMeta'))
      if (snap.note) info.append(makeEl('span', snap.note, 'goldenNote'))

      const actions = makeEl('div', undefined, 'goldenActions')
      const cmpBtn = makeBtn(
        'Compare',
        () => openSnapshotDiff(snap),
        'goldenCompareBtn',
        snap.shotUrl ? 'Diff vs Latest capture (50% split)' : 'Open all turns & snapshots in visual diff slider',
      )
      cmpBtn.setAttribute('aria-label', snap.shotUrl ? `Compare ${snap.name} with latest capture` : `Open visual diff gallery`)
      const restoreBtn = makeBtn('Restore', async () => {
        if (!window.confirm(`Restore draft files from golden snapshot "${snap.name}"? Unpinned draft changes will be replaced.`)) return
        setGoldenError('')
        try {
          const data = await apiAsk('snapshot_restore', { id: currentProjectId(), snapId: snap.id })
          if (data?.project && typeof state.handlers.onState === 'function') state.handlers.onState(data)
          if (Array.isArray(data?.snapshots)) {
            state.snapshots = data.snapshots
            renderGoldenList()
          } else {
            await refreshSnapshots()
          }
          state.handlers.toast?.(`Restored golden snapshot "${snap.name}".`)
        } catch (err) {
          setGoldenError(err.message || 'Restore failed')
        }
      }, '', 'Replace draft with this snapshot')
      const delBtn = makeBtn('Delete', async () => {
        if (!window.confirm(`Delete golden snapshot "${snap.name}"?`)) return
        setGoldenError('')
        try {
          const data = await apiAsk('snapshot_delete', { id: currentProjectId(), snapId: snap.id })
          if (Array.isArray(data?.snapshots)) {
            state.snapshots = data.snapshots
            renderGoldenList()
          } else {
            await refreshSnapshots()
          }
        } catch (err) {
          setGoldenError(err.message || 'Delete failed')
        }
      }, 'goldenDelBtn', 'Delete snapshot')

      actions.append(cmpBtn, restoreBtn, delBtn)
      card.append(thumb, info, actions)
      listEl.append(card)
    })
  }

  function ensureGoldenDialog() {
    let dialog = document.getElementById('goldenDialog')
    if (dialog) return dialog
    dialog = makeEl('dialog')
    dialog.id = 'goldenDialog'

    const header = makeEl('div', undefined, 'goldenHeader')
    header.append(makeEl('h2', 'Golden snapshots & visual diff'))
    const closeTop = makeBtn('✕', () => dialog.close(), '', 'Close')
    closeTop.setAttribute('aria-label', 'Close golden snapshots')
    header.append(closeTop)

    const form = makeEl('form', undefined, 'goldenForm')
    form.id = 'goldenForm'
    const nameInput = document.createElement('input')
    nameInput.id = 'goldenNameInput'
    nameInput.placeholder = 'Snapshot name (e.g. Clean layout v1)'
    nameInput.maxLength = 80
    nameInput.required = true

    const noteInput = document.createElement('input')
    noteInput.id = 'goldenNoteInput'
    noteInput.placeholder = 'Optional note'
    noteInput.maxLength = 240

    const saveBtn = makeEl('button', 'Save snapshot', 'primary')
    saveBtn.type = 'submit'
    saveBtn.id = 'goldenSaveBtn'
    form.append(nameInput, noteInput, saveBtn)

    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const name = nameInput.value.trim()
      const note = noteInput.value.trim()
      const pid = currentProjectId()
      if (!pid || !name) return
      setGoldenError('')
      saveBtn.disabled = true
      try {
        await apiAsk('snapshot_save', { id: pid, name, note })
        nameInput.value = ''
        noteInput.value = ''
        await refreshSnapshots(pid)
        state.handlers.toast?.(`Saved golden snapshot "${name}".`)
      } catch (err) {
        setGoldenError(err.message || 'Could not save snapshot')
      } finally {
        saveBtn.disabled = false
      }
    })

    const toolbar = makeEl('div', undefined, 'goldenToolbar')
    const countEl = makeEl('span', '0 / 20 saved')
    countEl.id = 'goldenCount'
    const compareAllBtn = makeBtn('Open full visual diff gallery', () => openAllShotsCompare(), '', 'Compare captures across all turns and snapshots')
    toolbar.append(countEl, compareAllBtn)

    const listEl = makeEl('div', undefined, 'goldenList')
    listEl.id = 'goldenList'

    const errEl = makeEl('div', '', 'goldenError')
    errEl.id = 'goldenError'
    errEl.setAttribute('role', 'alert')

    const footer = makeEl('div', undefined, 'goldenFooter')
    footer.append(makeBtn('Close', () => dialog.close(), 'primary'))

    dialog.append(header, form, toolbar, listEl, errEl, footer)
    document.body.append(dialog)
    return dialog
  }

  async function openGoldenDialog(prefillName = '') {
    const dialog = ensureGoldenDialog()
    const sessionDlg = document.getElementById('sessionActions')
    if (sessionDlg?.open) sessionDlg.close()
    setGoldenError('')
    const nameInput = document.getElementById('goldenNameInput')
    if (prefillName && typeof prefillName === 'string' && nameInput && !nameInput.value.trim()) {
      nameInput.value = prefillName.trim().slice(0, 80)
    }
    renderGoldenList()
    if (!dialog.open && typeof dialog.showModal === 'function') dialog.showModal()
    try {
      await refreshSnapshots()
    } catch (err) {
      setGoldenError(err.message || 'Could not load snapshots')
    }
  }

  function ensureSessionActionButton() {
    let btn = document.getElementById('openGoldenBtn')
    if (btn) return btn
    const menu = document.getElementById('sessionActions')
    if (!menu) return null
    btn = makeBtn('Golden snapshots & visual diff', openGoldenDialog)
    btn.id = 'openGoldenBtn'
    const footer = menu.querySelector('footer')
    if (footer) footer.before(btn)
    else menu.append(btn)
    return btn
  }

  function init() {
    ensureQueueButton()
    ensureQueueBar()
    ensureSessionActionButton()
    ensureGoldenDialog()
    ensureShotEnhancements()
    bindPromptShortcuts()
    updateQueueButton()
    renderQueueBar()
  }

  function configure(opts = {}) {
    if (!opts || typeof opts !== 'object') return
    Object.assign(state.handlers, opts)
    state.configured = true
    init()
  }

  function setProject(project, activeId) {
    const prevId = state.projectId
    state.project = project || null
    state.projectId = project?.id || null
    state.activeId = activeId || null
    if (state.snapshotsProjectId !== state.projectId) {
      state.snapshots = []
      state.snapshotsProjectId = null
    }
    if (prevId !== state.projectId) {
      state.diffCache.clear()
      state.lastDiffKey = ''
    }
    init()
  }

  window.warpWorkExtras = {
    init,
    configure,
    setProject,
    enqueue,
    getQueue: readQueue,
    clearQueue,
    resumeQueue,
    onIdle,
    openGoldenDialog,
    refreshSnapshots,
    collectAllShots,
    openAllShotsCompare,
    openSnapshotDiff,
    updateDiffMetrics,
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true })
  } else {
    init()
  }
})()
