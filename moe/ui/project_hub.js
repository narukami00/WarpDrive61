/* WarpDrive61 Project Hub — Promote, Project Drawer, Memory, Import, Context Sharing & Chat→Project Bridge */
;(() => {
  'use strict'

  const MAX_MEDIA_BYTES = 24 * 1024 * 1024
  const MAX_FILE_BYTES = 4 * 1024 * 1024
  const LAST_PARENT_KEY = 'warpLastParentDir'
  const MEDIA_EXT_RE = /\.(png|jpe?g|webp|gif|svg|ico|bmp|avif|mp3|wav|ogg|m4a|flac|mp4|webm|mov|mkv|pdf|zip|tar|gz|woff2?|ttf|otf|glb|gltf|obj|stl|bin)$/i
  const MEDIA_MIME_RE = /^(image|audio|video|font)\//i

  const ICONS = {
    close: 'M6 6l12 12M18 6 6 18',
    folder: 'M3 6V4h7l3 3h9v13H3zM3 10h19',
    folderUp: 'M3 7V5h6l2 2h10v12H3zM12 16V10m-3 3 3-3 3 3',
    external: 'M14 4h6v6m0-6-9 9M10 6H6a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4',
    refresh: 'M3 11a9 9 0 1 1 2 7M3 4v7h7',
    branch: 'M6 3v12m12-6a3 3 0 1 0-3-3m-9 9a3 3 0 1 0 3 3m0-3a6 6 0 0 0 6-6',
    copy: 'M8 8h12v13H8zM4 16H3V3h12v1',
    undo: 'M9 14 4 9l5-5M4 9h10.5a5.5 5.5 0 0 1 0 11H11',
    save: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
    upload: 'M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5',
    plus: 'M5 12h14M12 5v14',
    spark: 'M10 3l2.6 6.4L19 12l-6.4 2.6L10 21l-2.6-6.4L1 12l6.4-2.6zM20 2v6m-3-3h6',
    globe: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18',
    trash: 'M4 7h16m-10 4v6m4-6v6M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13M9 7V4h6v3',
    arrowRight: 'M5 12h14m-6-6 6 6-6 6',
    compress: 'M4 4l6 6m0-6v6H4m16 10-6-6m0 6v-6h6M4 20l5-5M20 4l-5 5',
    moveProject: 'M3 7V5h6l2 2h10v12H3zM9 13h8m-3-3 3 3-3 3',
  }

  const state = {
    initialized: false,
    commandsRegistered: false,
    fileDropBound: false,
    mentionBound: false,
    chatSyncTimer: null,
    host: null,
    drawerProject: null,
    drawerTab: 'overview',
    dangerArmed: false,
    promoteProject: null,
    promoteFolderDirty: false,
    importFiles: [],
    pendingAttachmentRef: null,
    pendingHandoff: null,
    mentionMatches: [],
    mentionIndex: 0,
    mentionRange: null,
    chatTargetMode: 'existing',
    chatProjects: [],
  }

  /* ── DOM helpers (strictly XSS-safe) ── */
  const q = (id) => document.getElementById(id)

  function el(tag, text, className) {
    const node = document.createElement(tag)
    if (text !== undefined && text !== null) node.textContent = String(text)
    if (className) node.className = className
    return node
  }

  function svgIcon(name) {
    const ns = 'http://www.w3.org/2000/svg'
    const svg = document.createElementNS(ns, 'svg')
    svg.setAttribute('viewBox', '0 0 24 24')
    svg.setAttribute('aria-hidden', 'true')
    svg.setAttribute('fill', 'none')
    svg.setAttribute('stroke', 'currentColor')
    svg.setAttribute('stroke-width', '1.7')
    svg.setAttribute('stroke-linecap', 'round')
    svg.setAttribute('stroke-linejoin', 'round')
    const path = document.createElementNS(ns, 'path')
    path.setAttribute('d', ICONS[name] || ICONS.folder)
    svg.append(path)
    return svg
  }

  function btn(text, onClick, className, iconName, title) {
    const b = document.createElement('button')
    b.type = 'button'
    if (className) b.className = className
    if (title) {
      b.title = title
      b.setAttribute('aria-label', title)
    }
    if (iconName) b.append(svgIcon(iconName))
    if (text) b.append(el('span', text))
    if (typeof onClick === 'function') b.addEventListener('click', onClick)
    return b
  }

  function closeBtn(dialog) {
    const b = document.createElement('button')
    b.type = 'button'
    b.className = 'hubClose'
    b.title = 'Close'
    b.setAttribute('aria-label', 'Close')
    b.append(svgIcon('close'))
    b.addEventListener('click', () => {
      if (dialog?.open) dialog.close()
    })
    return b
  }

  function showErr(node, err) {
    if (!node) return
    const msg = err ? (err.message || String(err)) : ''
    node.textContent = msg
    node.hidden = !msg
  }

  /* ── Host bridges ── */
  async function apiAsk(action, body = {}) {
    const fn = state.host?.ask || window.__warpAsk
    if (typeof fn !== 'function') throw new Error('Control API unavailable. Restart the server.')
    return fn(action, body)
  }

  function getProject() {
    return state.host?.getProject?.() || null
  }

  function getProjects() {
    return state.host?.getProjects?.() || []
  }

  function isBusy() {
    return Boolean(state.host?.isBusy?.())
  }

  function getStatus() {
    return state.host?.getStatus?.() || ''
  }

  function notify(msg) {
    if (typeof state.host?.toast === 'function') {
      state.host.toast(String(msg || ''))
      return
    }
    const hint = q('workHint')
    const notice = q('notice')
    if (document.body.classList.contains('working') && hint) {
      hint.textContent = String(msg || '')
    } else if (notice) {
      notice.textContent = String(msg || '')
      notice.hidden = false
      clearTimeout(notify._t)
      notify._t = setTimeout(() => { notice.hidden = true }, 2600)
    }
  }

  function applyState(data) {
    if (data && typeof state.host?.onState === 'function') {
      state.host.onState(data)
    }
  }

  function fmtNum(n) {
    const num = Number(n)
    return Number.isFinite(num) ? num.toLocaleString() : '0'
  }

  function fmtBytes(n) {
    if (n < 1024) return n + ' B'
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB'
    return (n / (1024 * 1024)).toFixed(2) + ' MB'
  }

  function slugFolder(name) {
    return String(name || '')
      .trim()
      .replace(/[<>:"/\\|?*\x00-\x1f]/g, '')
      .replace(/\s+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^[-.\s]+|[-.\s]+$/g, '')
      .slice(0, 64) || 'new-project'
  }

  function joinDisplayPath(parent, folder) {
    const p = String(parent || '').trim().replace(/[\\/]+$/, '')
    const f = String(folder || '').trim().replace(/^[\\/]+/, '')
    if (!p) return f ? '…/' + f : 'Choose a parent directory'
    if (!f) return p
    const sep = p.includes('\\') && !p.includes('/') ? '\\' : (p.includes('\\') ? '\\' : '/')
    return p + sep + f
  }

  function isMediaFile(file) {
    if (!file) return false
    return MEDIA_MIME_RE.test(file.type || '') || MEDIA_EXT_RE.test(file.name || '')
  }

  async function arrayBufferToBase64(buf) {
    const bytes = new Uint8Array(buf)
    const chunkSize = 0x8000
    const parts = []
    for (let i = 0; i < bytes.length; i += chunkSize) {
      parts.push(String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize)))
    }
    return btoa(parts.join(''))
  }

  function isSafeRelativePath(p) {
    const s = String(p || '').trim().replace(/\\/g, '/')
    if (!s || s.startsWith('/') || /^[a-zA-Z]:/.test(s)) return false
    return !s.split('/').some((seg) => seg === '..' || seg === '')
  }

  function sanitizeRelPath(p) {
    return String(p || '')
      .trim()
      .replace(/\\/g, '/')
      .replace(/^\/+/, '')
      .replace(/\/+/g, '/')
  }

  function downloadJson(filename, obj) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1500)
  }

  function getActiveThread(project) {
    if (!project) return null
    const threads = Array.isArray(project.threads) ? project.threads : []
    if (!threads.length) return null
    return threads.find((t) => t.id === project.activeThreadId) || threads[0]
  }

  function threadTurnCount(t) {
    if (!t) return 0
    if (typeof t.turnCount === 'number') return t.turnCount
    if (typeof t.turns === 'number') return t.turns
    if (Array.isArray(t.turns)) return t.turns.length
    if (typeof t.count === 'number') return t.count
    return 0
  }

  function stopDialogKeys(dlg) {
    dlg.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') e.stopPropagation()
    })
  }

  /* ── 1. Promote Sandbox → Project Modal ── */
  function ensurePromoteDialog() {
    let dlg = q('promoteDialog')
    if (dlg) return dlg

    dlg = document.createElement('dialog')
    dlg.id = 'promoteDialog'
    dlg.className = 'hubDialog'
    dlg.setAttribute('aria-labelledby', 'promoteTitle')
    stopDialogKeys(dlg)

    const head = el('div', null, 'hubHead')
    const titleWrap = el('div', null, 'hubHeadTitle')
    const title = el('h2', 'Promote sandbox to project')
    title.id = 'promoteTitle'
    titleWrap.append(title)
    head.append(titleWrap, closeBtn(dlg))

    const form = document.createElement('form')
    form.style.display = 'flex'
    form.style.flexDirection = 'column'
    form.style.minHeight = '0'
    form.style.flex = '1'

    const body = el('div', null, 'hubBody')
    body.append(el('p', 'Moves your draft files into a real folder on disk while keeping all chat threads, history, and snapshots intact.', 'hubSub'))

    // Project name
    const fName = el('div', null, 'hubField')
    const lName = el('label', 'Project name')
    lName.htmlFor = 'promoteName'
    const iName = document.createElement('input')
    iName.id = 'promoteName'
    iName.className = 'hubInput'
    iName.type = 'text'
    iName.required = true
    iName.maxLength = 120
    iName.placeholder = 'My Project'
    fName.append(lName, iName)

    // Folder name
    const fFolder = el('div', null, 'hubField')
    const lFolder = el('label', 'Folder name')
    lFolder.htmlFor = 'promoteFolder'
    lFolder.append(el('span', 'Auto-generated from name', 'hubLabelHint'))
    const iFolder = document.createElement('input')
    iFolder.id = 'promoteFolder'
    iFolder.className = 'hubInput hubInputMono'
    iFolder.type = 'text'
    iFolder.required = true
    iFolder.maxLength = 80
    iFolder.placeholder = 'my-project'
    fFolder.append(lFolder, iFolder)

    // Parent directory
    const fParent = el('div', null, 'hubField')
    const lParent = el('label', 'Parent directory')
    lParent.htmlFor = 'promoteParent'
    const rowParent = el('div', null, 'hubInputRow')
    const iParent = document.createElement('input')
    iParent.id = 'promoteParent'
    iParent.className = 'hubInput hubInputMono'
    iParent.type = 'text'
    iParent.required = true
    iParent.placeholder = 'F:\\Projects'
    const bPick = btn('Choose folder…', async () => {
      bPick.disabled = true
      showErr(errBox, '')
      try {
        const res = await apiAsk('pick_parent', {})
        const picked = res?.parentDir || res?.path || res?.dir || ''
        if (picked) {
          iParent.value = picked
          try { localStorage.setItem(LAST_PARENT_KEY, picked) } catch {}
          updatePreview()
        }
      } catch (err) {
        showErr(errBox, err)
      } finally {
        bPick.disabled = false
      }
    }, 'hubBtn', 'folder')
    rowParent.append(iParent, bPick)
    fParent.append(lParent, rowParent)

    // Preview path
    const previewWrap = el('div', null, 'hubPreviewPath')
    previewWrap.append(el('strong', 'Resolved project folder'))
    const previewVal = el('span', '')
    previewVal.id = 'promotePreview'
    previewWrap.append(previewVal)

    // Checkboxes
    const cCopy = el('label', null, 'hubCheck')
    const iCopy = document.createElement('input')
    iCopy.id = 'promoteCopyDraft'
    iCopy.type = 'checkbox'
    iCopy.checked = true
    const copyText = el('span', 'Copy current draft files')
    copyText.append(el('small', 'Copies everything currently in the sandbox draft into the new folder.'))
    cCopy.append(iCopy, copyText)

    const cGit = el('label', null, 'hubCheck')
    const iGit = document.createElement('input')
    iGit.id = 'promoteGitInit'
    iGit.type = 'checkbox'
    iGit.checked = false
    const gitText = el('span', 'Initialize Git repository (git init)')
    gitText.append(el('small', 'Optional. Starts version control inside the newly created folder.'))
    cGit.append(iGit, gitText)

    const errBox = el('p', '', 'hubError')
    errBox.id = 'promoteError'
    errBox.hidden = true

    body.append(fName, fFolder, fParent, previewWrap, cCopy, cGit, errBox)

    const foot = el('div', null, 'hubFoot')
    const bCancel = btn('Cancel', () => dlg.close(), 'hubBtn hubBtnGhost')
    const bSubmit = document.createElement('button')
    bSubmit.type = 'submit'
    bSubmit.id = 'promoteSubmit'
    bSubmit.className = 'hubBtn hubBtnPrimary'
    bSubmit.textContent = 'Promote to project'
    foot.append(bCancel, bSubmit)

    form.append(body, foot)
    dlg.append(head, form)
    document.body.append(dlg)

    const updatePreview = () => {
      previewVal.textContent = joinDisplayPath(iParent.value, iFolder.value)
    }

    iName.addEventListener('input', () => {
      if (!state.promoteFolderDirty) {
        iFolder.value = slugFolder(iName.value)
      }
      updatePreview()
    })
    iFolder.addEventListener('input', () => {
      state.promoteFolderDirty = true
      updatePreview()
    })
    iParent.addEventListener('input', updatePreview)

    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const p = state.promoteProject || getProject()
      if (!p) return
      if (isBusy()) {
        showErr(errBox, 'Wait for the active run to finish before promoting.')
        return
      }
      const name = iName.value.trim()
      const folderName = iFolder.value.trim()
      const parentDir = iParent.value.trim()
      if (!name || !folderName || !parentDir) {
        showErr(errBox, 'Enter a project name, folder name, and parent directory.')
        return
      }
      showErr(errBox, '')
      bSubmit.disabled = true
      bSubmit.textContent = 'Promoting…'
      try {
        try { localStorage.setItem(LAST_PARENT_KEY, parentDir) } catch {}
        const data = await apiAsk('promote_sandbox', {
          id: p.id,
          revision: p.revision,
          parentDir,
          folderName,
          name,
          copyDraft: iCopy.checked,
          gitInit: iGit.checked,
        })
        applyState(data)
        dlg.close()
        const promotedName = data?.project?.name || name
        notify('Promoted to project · ' + promotedName)
        if (q('projectDrawer')?.open) {
          state.drawerProject = data?.project || p
          renderDrawer()
        }
      } catch (err) {
        showErr(errBox, err)
      } finally {
        bSubmit.disabled = false
        bSubmit.textContent = 'Promote to project'
      }
    })

    return dlg
  }

  function openPromote(project) {
    const p = project || getProject()
    if (!p) {
      notify('Open a sandbox first.')
      return
    }
    if (isBusy()) {
      notify('Stop or wait for the current run before promoting.')
      return
    }
    const dlg = ensurePromoteDialog()
    state.promoteProject = p
    state.promoteFolderDirty = false
    const iName = q('promoteName')
    const iFolder = q('promoteFolder')
    const iParent = q('promoteParent')
    const iCopy = q('promoteCopyDraft')
    const iGit = q('promoteGitInit')
    const errBox = q('promoteError')

    iName.value = p.name || 'New Project'
    iFolder.value = slugFolder(iName.value)
    try {
      iParent.value = localStorage.getItem(LAST_PARENT_KEY) || ''
    } catch {
      iParent.value = ''
    }
    iCopy.checked = true
    iGit.checked = false
    showErr(errBox, '')
    q('promotePreview').textContent = joinDisplayPath(iParent.value, iFolder.value)

    if (!dlg.open) dlg.showModal()
    iName.focus()
    iName.select()
  }

  /* ── 2. Calm Project Drawer ── */
  function ensureDrawer() {
    let dlg = q('projectDrawer')
    if (dlg) return dlg

    dlg = document.createElement('dialog')
    dlg.id = 'projectDrawer'
    dlg.className = 'hubDrawer'
    dlg.setAttribute('aria-labelledby', 'hubDrawerTitle')
    stopDialogKeys(dlg)

    // Click on backdrop closes drawer
    dlg.addEventListener('click', (e) => {
      if (e.target === dlg) dlg.close()
    })

    const head = el('div', null, 'hubHead')
    const titleWrap = el('div', null, 'hubHeadTitle')
    const title = el('h2', 'Project')
    title.id = 'hubDrawerTitle'
    const badge = el('span', 'Project', 'hubBadge')
    badge.id = 'hubDrawerBadge'
    titleWrap.append(title, badge)
    head.append(titleWrap, closeBtn(dlg))

    const tabs = el('div', null, 'hubTabs')
    tabs.setAttribute('role', 'tablist')
    const tabDefs = [
      ['overview', 'Overview'],
      ['memory', 'Memory'],
      ['permissions', 'Permissions'],
    ]
    for (const [id, label] of tabDefs) {
      const tb = el('button', label, 'hubTab')
      tb.type = 'button'
      tb.id = 'hubTab-' + id
      tb.setAttribute('role', 'tab')
      tb.dataset.hubTab = id
      tb.setAttribute('aria-selected', 'false')
      tb.addEventListener('click', () => setDrawerTab(id))
      tabs.append(tb)
    }

    const body = el('div', null, 'hubBody')
    body.id = 'hubDrawerBody'

    const overviewPane = el('div', null, 'hubTabPane')
    overviewPane.id = 'hubPane-overview'
    overviewPane.setAttribute('role', 'tabpanel')

    const memoryPane = el('div', null, 'hubTabPane')
    memoryPane.id = 'hubPane-memory'
    memoryPane.setAttribute('role', 'tabpanel')
    memoryPane.hidden = true

    const permPane = el('div', null, 'hubTabPane')
    permPane.id = 'hubPane-permissions'
    permPane.setAttribute('role', 'tabpanel')
    permPane.hidden = true

    body.append(overviewPane, memoryPane, permPane)
    dlg.append(head, tabs, body)
    document.body.append(dlg)
    return dlg
  }

  function setDrawerTab(tab) {
    state.drawerTab = ['overview', 'memory', 'permissions'].includes(tab) ? tab : 'overview'
    for (const name of ['overview', 'memory', 'permissions']) {
      const tb = q('hubTab-' + name)
      const pane = q('hubPane-' + name)
      const active = name === state.drawerTab
      if (tb) tb.setAttribute('aria-selected', String(active))
      if (pane) pane.hidden = !active
    }
    const p = currentDrawerProject()
    if (state.drawerTab === 'overview' && p) loadContextInfo(p)
    if (state.drawerTab === 'memory' && p) loadProjectMemory(p)
    if (state.drawerTab === 'permissions' && p) renderPermissionsPane(p)
  }

  function currentDrawerProject() {
    const live = getProject()
    if (live && state.drawerProject && live.id === state.drawerProject.id) return live
    return state.drawerProject || live || null
  }

  function renderDrawer() {
    const p = currentDrawerProject()
    if (!p) return
    const isSandbox = p.kind === 'sandbox'
    const title = q('hubDrawerTitle')
    const badge = q('hubDrawerBadge')
    if (title) title.textContent = p.name || 'Untitled'
    if (badge) {
      badge.textContent = isSandbox ? 'Sandbox' : 'Project'
      badge.className = 'hubBadge' + (isSandbox ? ' is-sandbox' : '')
    }
    renderOverviewPane(p)
    renderMemoryPane(p)
    renderPermissionsPane(p)
    setDrawerTab(state.drawerTab)
  }

  function renderOverviewPane(p) {
    const pane = q('hubPane-overview')
    if (!pane) return
    pane.replaceChildren()
    const isSandbox = p.kind === 'sandbox'
    const hasChanges = Array.isArray(p.changes) && p.changes.length > 0
    const busy = isBusy()

    // Sandbox promote banner
    if (isSandbox) {
      const card = el('div', null, 'hubCard hubCardPromote')
      const top = el('div', null, 'hubCardPromoteTop')
      const info = el('div')
      info.append(
        el('strong', 'Temporary sandbox'),
        el('p', 'Promote this draft into a real folder on disk without losing threads or history.')
      )
      const promoteBtn = btn('Promote to Project →', () => {
        q('projectDrawer')?.close()
        openPromote(p)
      }, 'hubBtn hubBtnPrimary hubBtnSm')
      promoteBtn.disabled = busy
      top.append(info, promoteBtn)
      card.append(top)
      pane.append(card)
    }

    // Inline rename
    const renameField = el('div', null, 'hubField')
    const renameLabel = el('label', 'Project name')
    renameLabel.htmlFor = 'hubRenameInput'
    const renameRow = el('div', null, 'hubInputRow')
    const renameInput = document.createElement('input')
    renameInput.id = 'hubRenameInput'
    renameInput.className = 'hubInput'
    renameInput.type = 'text'
    renameInput.maxLength = 120
    renameInput.value = p.name || ''
    const renameErr = el('p', '', 'hubError')
    renameErr.hidden = true
    const saveNameBtn = btn('Save', async () => {
      const next = renameInput.value.trim()
      if (!next) {
        showErr(renameErr, 'Name cannot be empty.')
        return
      }
      showErr(renameErr, '')
      saveNameBtn.disabled = true
      try {
        const data = await apiAsk('rename', { id: p.id, revision: p.revision, name: next })
        applyState(data)
        state.drawerProject = data?.project || { ...p, name: next }
        if (q('hubDrawerTitle')) q('hubDrawerTitle').textContent = state.drawerProject.name
        notify('Renamed to ' + state.drawerProject.name)
      } catch (err) {
        showErr(renameErr, err)
      } finally {
        saveNameBtn.disabled = false
      }
    }, 'hubBtn')
    saveNameBtn.disabled = busy
    renameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault()
        if (!saveNameBtn.disabled) saveNameBtn.click()
      }
    })
    renameRow.append(renameInput, saveNameBtn)
    renameField.append(renameLabel, renameRow, renameErr)
    pane.append(renameField)

    // Backing folder path + Reveal in Explorer
    const folderCard = el('div', null, 'hubField')
    folderCard.append(el('span', 'Backing folder', 'hubSectionLabel'))
    const pathBox = el('div', null, 'hubPathBox')
    const pathCode = el('code', p.root || '(Internal sandbox)')
    pathCode.title = p.root || ''
    const revealBtn = btn('Reveal', async () => {
      revealBtn.disabled = true
      try {
        await apiAsk('reveal_folder', { id: p.id })
        notify('Opened folder in Explorer')
      } catch (err) {
        notify(err.message || 'Could not reveal folder')
      } finally {
        revealBtn.disabled = false
      }
    }, 'hubBtn hubBtnSm', 'external', 'Reveal in Explorer')
    pathBox.append(pathCode, revealBtn)
    folderCard.append(pathBox)
    pane.append(folderCard)

    // Active thread context breakdown
    const ctxCard = el('div', null, 'hubCard')
    ctxCard.id = 'hubCtxCard'
    const ctxHead = el('div', null, 'hubCtxHead')
    ctxHead.append(el('span', 'Active thread context', 'hubSectionLabel'))
    const compactBtn = btn('Compact thread', async () => {
      compactBtn.disabled = true
      try {
        const res = await apiAsk('compact_session', { id: p.id })
        if (res?.project) applyState(res)
        notify(res?.message || 'Context compacted')
        loadContextInfo(currentDrawerProject() || p)
      } catch (err) {
        notify(err.message || 'Could not compact context')
      } finally {
        compactBtn.disabled = isBusy()
      }
    }, 'hubBtn hubBtnSm', 'compress')
    compactBtn.disabled = busy
    ctxHead.append(compactBtn)

    const ctxNums = el('div', 'Loading…', 'hubCtxNums')
    ctxNums.id = 'hubCtxNums'
    const ctxTrack = el('div', null, 'hubCtxTrack')
    const ctxFill = el('div', null, 'hubCtxFill')
    ctxFill.id = 'hubCtxFill'
    ctxTrack.append(ctxFill)
    const ctxMeta = el('div', null, 'hubCtxMeta')
    ctxMeta.id = 'hubCtxMeta'
    ctxCard.append(ctxHead, ctxNums, ctxTrack, ctxMeta)
    pane.append(ctxCard)

    // Action grid
    const actionsWrap = el('div', null, 'hubField')
    actionsWrap.append(el('span', 'Actions', 'hubSectionLabel'))
    const grid = el('div', null, 'hubActionGrid')

    const entry = state.host?.entryPath?.() || ''
    if (entry && typeof state.host?.launchDraft === 'function') {
      grid.append(btn('Open in Chrome', () => {
        q('projectDrawer')?.close()
        state.host.launchDraft(entry)
      }, 'hubBtn hubActionBtn', 'globe'))
    }

    const refreshBtn = btn('Refresh from disk', async () => {
      if (state.host?.mutate) {
        q('projectDrawer')?.close()
        state.host.mutate('refresh')
      } else {
        try {
          const data = await apiAsk('refresh', { id: p.id, revision: p.revision })
          applyState(data)
          notify('Refreshed from disk')
        } catch (err) {
          notify(err.message)
        }
      }
    }, 'hubBtn hubActionBtn', 'refresh')
    refreshBtn.disabled = busy || hasChanges
    grid.append(refreshBtn)

    const wtBtn = btn('Isolate in Git worktree', async () => {
      if (state.host?.mutate) {
        q('projectDrawer')?.close()
        state.host.mutate('worktree')
      } else {
        try {
          const data = await apiAsk('worktree', { id: p.id, revision: p.revision })
          applyState(data)
          notify('Created isolated Git worktree')
        } catch (err) {
          notify(err.message)
        }
      }
    }, 'hubBtn hubActionBtn', 'branch')
    wtBtn.disabled = busy || isSandbox
    if (isSandbox) wtBtn.title = 'Promote sandbox to a project folder first'
    grid.append(wtBtn)

    const dupBtn = btn('Duplicate project', async () => {
      if (state.host?.mutate) {
        q('projectDrawer')?.close()
        state.host.mutate('fork')
      } else {
        try {
          const data = await apiAsk('fork', { id: p.id, revision: p.revision })
          applyState(data)
          notify('Project duplicated')
        } catch (err) {
          notify(err.message)
        }
      }
    }, 'hubBtn hubActionBtn', 'copy')
    dupBtn.disabled = busy
    grid.append(dupBtn)

    const undoBtn = btn('Undo last apply', async () => {
      if (state.host?.mutate) {
        q('projectDrawer')?.close()
        state.host.mutate('undo')
      } else {
        try {
          const data = await apiAsk('undo', { id: p.id, revision: p.revision })
          applyState(data)
          notify('Restored previous files')
        } catch (err) {
          notify(err.message)
        }
      }
    }, 'hubBtn hubActionBtn', 'undo')
    undoBtn.disabled = busy || !p.undo || hasChanges
    grid.append(undoBtn)

    const exportBtn = btn('Export thread JSON', () => {
      const activeThread = getActiveThread(p)
      const payload = {
        format: 'warp-project-thread-v1',
        exportedAt: new Date().toISOString(),
        project: { id: p.id, name: p.name, kind: p.kind || 'project', root: p.root },
        thread: activeThread || { id: p.activeThreadId || null, turns: p.turns || [] },
      }
      const slug = slugFolder(p.name || 'project').toLowerCase()
      downloadJson('warp-' + slug + '-thread.json', payload)
      notify('Exported thread JSON')
    }, 'hubBtn hubActionBtn', 'save')
    grid.append(exportBtn)

    actionsWrap.append(grid)
    pane.append(actionsWrap)

    // Danger zone
    const danger = el('div', null, 'hubDangerZone')
    danger.append(el('span', 'Danger zone', 'hubSectionLabel'))
    danger.append(el(
      'p',
      isSandbox
        ? 'Deletes this sandbox, its temporary draft files, and its conversation history from WarpDrive61.'
        : 'Removes this project session, review draft, and undo history from WarpDrive61. Your real project folder on disk is kept intact.'
    ))
    const dangerRow = el('div', null, 'hubDangerConfirm')
    const armLabel = isSandbox ? 'Delete sandbox' : 'Remove project'
    const delBtn = btn(armLabel, async () => {
      if (!state.dangerArmed) {
        state.dangerArmed = true
        delBtn.textContent = isSandbox ? 'Confirm delete' : 'Confirm remove'
        cancelDelBtn.hidden = false
        return
      }
      delBtn.disabled = true
      try {
        if (state.host?.mutate) {
          q('projectDrawer')?.close()
          state.host.mutate('forget')
        } else {
          const data = await apiAsk('forget', { id: p.id, revision: p.revision })
          applyState(data)
          q('projectDrawer')?.close()
        }
        notify(isSandbox ? 'Sandbox deleted' : 'Project removed')
      } catch (err) {
        notify(err.message || 'Could not remove project')
        delBtn.disabled = false
      } finally {
        state.dangerArmed = false
      }
    }, 'hubBtn hubBtnDanger hubBtnSm', 'trash')
    delBtn.disabled = busy || hasChanges
    if (hasChanges) delBtn.title = 'Apply or discard pending draft changes first'
    const cancelDelBtn = btn('Cancel', () => {
      state.dangerArmed = false
      delBtn.textContent = armLabel
      cancelDelBtn.hidden = true
    }, 'hubBtn hubBtnGhost hubBtnSm')
    cancelDelBtn.hidden = true
    dangerRow.append(delBtn, cancelDelBtn)
    danger.append(dangerRow)
    pane.append(danger)
  }

  async function loadContextInfo(p) {
    const nums = q('hubCtxNums')
    const fill = q('hubCtxFill')
    const meta = q('hubCtxMeta')
    if (!nums || !fill || !meta) return
    try {
      const info = await apiAsk('context_info', { id: p.id })
      if (!q('projectDrawer')?.open) return
      const used = Number(info?.used ?? info?.tokens ?? info?.promptTokens ?? 0)
      const limit = Number(info?.ctx ?? info?.limit ?? info?.maxTokens ?? 0)
      const pct = limit > 0 ? Math.min(100, Math.round((used / limit) * 100)) : Number(info?.pct ?? 0)
      nums.replaceChildren()
      const bold = el('b', fmtNum(used))
      nums.append(bold, document.createTextNode(limit > 0 ? ' / ' + fmtNum(limit) + ' tokens (' + pct + '%)' : ' tokens'))
      fill.style.width = Math.min(100, Math.max(0, pct)) + '%'
      fill.classList.toggle('is-high', pct >= 80)

      meta.replaceChildren()
      const parts = []
      if (typeof info?.turns === 'number') parts.push(info.turns + ' turns')
      if (typeof info?.messages === 'number') parts.push(info.messages + ' messages')
      if (typeof info?.compacted === 'number' && info.compacted > 0) parts.push(info.compacted + ' compacted')
      if (typeof info?.systemTokens === 'number') parts.push('System ' + fmtNum(info.systemTokens))
      if (typeof info?.memoryTokens === 'number') parts.push('Memory ' + fmtNum(info.memoryTokens))
      if (typeof info?.toolTokens === 'number') parts.push('Tools ' + fmtNum(info.toolTokens))
      if (!parts.length && info?.summary) parts.push(String(info.summary))
      for (const txt of parts) meta.append(el('span', txt))
    } catch {
      if (nums) nums.textContent = 'Context info unavailable'
      if (meta) meta.replaceChildren()
    }
  }

  function renderMemoryPane(p) {
    const pane = q('hubPane-memory')
    if (!pane) return
    pane.replaceChildren()

    pane.append(el(
      'p',
      'Shared across every thread in this project. Each thread freezes a snapshot at start to keep KV-cache hits instant.',
      'hubSub'
    ))

    const fPriv = el('div', null, 'hubField')
    const lPriv = el('label', 'Private shared memory')
    lPriv.htmlFor = 'hubPrivateMemory'
    lPriv.append(el('span', 'memory.md · outside repo', 'hubLabelHint'))
    const tPriv = document.createElement('textarea')
    tPriv.id = 'hubPrivateMemory'
    tPriv.className = 'hubTextarea'
    tPriv.rows = 7
    tPriv.placeholder = 'Conventions, architecture notes, decisions shared across all threads…'
    if (typeof p.memory === 'string') tPriv.value = p.memory
    else if (typeof p.memory?.private === 'string') tPriv.value = p.memory.private
    tPriv.addEventListener('input', () => { tPriv.dataset.dirty = '1' })
    fPriv.append(lPriv, tPriv)

    const fWarp = el('div', null, 'hubField')
    const lWarp = el('label', 'Project WARP.md')
    lWarp.htmlFor = 'hubWarpMd'
    lWarp.append(el('span', 'optional repo file in draft', 'hubLabelHint'))
    const tWarp = document.createElement('textarea')
    tWarp.id = 'hubWarpMd'
    tWarp.className = 'hubTextarea hubTextareaMono'
    tWarp.rows = 7
    tWarp.placeholder = '# Project guidelines\n- Style rules, test commands, constraints…'
    if (typeof p.warpMd === 'string') tWarp.value = p.warpMd
    else if (typeof p.memory?.warpMd === 'string') tWarp.value = p.memory.warpMd
    else if (typeof p.memory?.projectText === 'string') tWarp.value = p.memory.projectText
    tWarp.addEventListener('input', () => { tWarp.dataset.dirty = '1' })
    fWarp.append(lWarp, tWarp)

    const errBox = el('p', '', 'hubError')
    errBox.id = 'hubMemoryError'
    errBox.hidden = true

    const foot = el('div', null, 'hubMemFoot')
    const memStatus = el('span', '', 'hubMemStatus')
    memStatus.id = 'hubMemoryStatus'

    const distillBtn = btn('Distill from threads', async () => {
      distillBtn.disabled = true
      saveBtn.disabled = true
      showErr(errBox, '')
      memStatus.textContent = 'Distilling…'
      try {
        let data
        try {
          data = await apiAsk('distill_memory', { id: p.id })
        } catch {
          const t = getActiveThread(p)
          if (!t?.id) throw new Error('No active thread to summarize.')
          data = await apiAsk('thread_summarize', { id: p.id, threadId: t.id, saveToMemory: true })
        }
        if (data?.project) applyState(data)
        if (typeof data?.private === 'string') tPriv.value = data.private
        else if (typeof data?.memory === 'string') tPriv.value = data.memory
        if (typeof data?.warpMd === 'string') tWarp.value = data.warpMd
        memStatus.textContent = 'Distilled'
        notify('Project memory updated from threads')
      } catch (err) {
        memStatus.textContent = ''
        showErr(errBox, err)
      } finally {
        distillBtn.disabled = isBusy()
        saveBtn.disabled = isBusy()
      }
    }, 'hubBtn', 'spark')
    distillBtn.disabled = isBusy()

    const saveBtn = btn('Save memory', async () => {
      saveBtn.disabled = true
      showErr(errBox, '')
      memStatus.textContent = 'Saving…'
      try {
        const payload = { id: p.id, private: tPriv.value }
        if (tWarp.dataset.dirty === '1') payload.warpMd = tWarp.value
        const data = await apiAsk('project_memory_set', payload)
        tPriv.dataset.dirty = ''
        tWarp.dataset.dirty = ''
        if (data?.project) applyState(data)
        memStatus.textContent = 'Saved'
        notify('Saved project memory')
      } catch (err) {
        memStatus.textContent = ''
        showErr(errBox, err)
      } finally {
        saveBtn.disabled = false
      }
    }, 'hubBtn hubBtnPrimary')

    foot.append(memStatus, distillBtn, saveBtn)
    pane.append(fPriv, fWarp, errBox, foot)
  }

  async function loadProjectMemory(p) {
    const tPriv = q('hubPrivateMemory')
    const tWarp = q('hubWarpMd')
    const memStatus = q('hubMemoryStatus')
    if (!tPriv || !tWarp) return
    try {
      const data = await apiAsk('project_memory_get', { id: p.id })
      if (!q('projectDrawer')?.open) return
      if (tPriv.dataset.dirty !== '1') {
        if (typeof data?.private === 'string') tPriv.value = data.private
        else if (typeof data?.memory === 'string') tPriv.value = data.memory
      }
      if (tWarp.dataset.dirty !== '1') {
        if (typeof data?.warpMd === 'string') tWarp.value = data.warpMd
        else if (typeof data?.projectText === 'string') tWarp.value = data.projectText
      }
      if (memStatus) memStatus.textContent = ''
    } catch {
      // Fallback already populated from project object
    }
  }

  function renderPermissionsPane(p) {
    const pane = q('hubPane-permissions')
    if (!pane) return
    pane.replaceChildren()

    pane.append(el(
      'p',
      'Commands starting with these prefixes are automatically allowed in this project without asking again.',
      'hubSub'
    ))

    const prefixes = Array.isArray(p.allowedPrefixes) ? p.allowedPrefixes : []
    if (!prefixes.length) {
      pane.append(el('p', 'No remembered command prefixes yet. When you choose “Always allow” on a command prompt, it will appear here.', 'hubEmpty'))
      return
    }

    const head = el('div', null, 'hubCtxHead')
    head.append(el('span', prefixes.length + ' remembered prefix' + (prefixes.length === 1 ? '' : 'es'), 'hubSectionLabel'))
    const clearAll = btn('Clear all', async () => {
      clearAll.disabled = true
      try {
        const data = await apiAsk('clear_prefixes', { id: p.id })
        applyState(data)
        state.drawerProject = data?.project || { ...p, allowedPrefixes: [] }
        renderPermissionsPane(state.drawerProject)
        notify('Cleared all command permissions')
      } catch (err) {
        notify(err.message || 'Could not clear permissions')
        clearAll.disabled = false
      }
    }, 'hubBtn hubBtnGhost hubBtnSm')
    head.append(clearAll)
    pane.append(head)

    const list = el('div', null, 'hubChipList')
    for (const pref of prefixes) {
      const chip = el('span', null, 'hubChip')
      const txt = el('span', pref)
      txt.title = pref
      const rm = document.createElement('button')
      rm.type = 'button'
      rm.textContent = '×'
      rm.title = 'Remove ' + pref
      rm.setAttribute('aria-label', 'Remove ' + pref)
      rm.addEventListener('click', async () => {
        rm.disabled = true
        try {
          const data = await apiAsk('clear_prefixes', { id: p.id, prefix: pref })
          applyState(data)
          state.drawerProject = data?.project || {
            ...p,
            allowedPrefixes: prefixes.filter((x) => x !== pref),
          }
          renderPermissionsPane(state.drawerProject)
          notify('Removed permission prefix')
        } catch (err) {
          notify(err.message || 'Could not remove prefix')
          rm.disabled = false
        }
      })
      chip.append(txt, rm)
      list.append(chip)
    }
    pane.append(list)
  }

  function openDrawer(project, tab = 'overview') {
    const p = project || getProject()
    if (!p) {
      notify('Open a project first.')
      return
    }
    const dlg = ensureDrawer()
    state.drawerProject = p
    state.drawerTab = tab || 'overview'
    state.dangerArmed = false
    renderDrawer()
    if (!dlg.open) dlg.showModal()
  }

  /* ── 3. Direct File Import & New File in #inspector ── */
  async function importFileList(files, subdir = '') {
    const p = getProject()
    if (!p) {
      notify('Open a project first.')
      return null
    }
    if (isBusy()) {
      notify('Wait for the active run to finish before importing files.')
      return null
    }
    const list = [...(files || [])].filter(Boolean)
    if (!list.length) return null

    const payload = []
    for (const file of list) {
      const media = isMediaFile(file)
      const cap = media ? MAX_MEDIA_BYTES : MAX_FILE_BYTES
      if (file.size > cap) {
        throw new Error(file.name + ' exceeds the ' + (media ? '24 MiB' : '4 MiB') + ' limit.')
      }
      const buf = await file.arrayBuffer()
      const base64 = await arrayBufferToBase64(buf)
      payload.push({ name: file.name, base64, type: file.type || '' })
    }

    const cleanSubdir = sanitizeRelPath(subdir)
    if (cleanSubdir && !isSafeRelativePath(cleanSubdir)) {
      throw new Error('Subfolder must be a relative path inside the project draft.')
    }

    const data = await apiAsk('import_files', {
      id: p.id,
      revision: p.revision,
      subdir: cleanSubdir,
      files: payload,
    })
    applyState(data)
    notify('Imported ' + payload.length + ' file(s) into draft')
    return data
  }

  function initFileDrop() {
    if (state.fileDropBound) return
    state.fileDropBound = true

    let dragDepth = 0
    let overlay = null

    const ensureOverlay = (inspector) => {
      inspector.classList.add('hubDragHost')
      if (!overlay || overlay.parentElement !== inspector) {
        overlay = el('div', null, 'hubDropOverlay')
        overlay.hidden = true
        overlay.append(
          svgIcon('upload'),
          el('strong', 'Drop files to import into project draft'),
          el('small', 'Media up to 24 MiB · text & code up to 4 MiB')
        )
        inspector.append(overlay)
      }
      return overlay
    }

    const hideOverlay = () => {
      dragDepth = 0
      if (overlay) overlay.hidden = true
    }

    const canAccept = (e) => {
      if (!document.body.classList.contains('working')) return null
      if (isBusy() || !getProject()) return null
      const inspector = q('inspector')
      if (!inspector || inspector.hidden) return null
      if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return null
      return e.target instanceof Element && e.target.closest('#inspector') ? inspector : null
    }

    window.addEventListener('dragenter', (e) => {
      const inspector = canAccept(e)
      if (!inspector) return
      dragDepth++
      const ov = ensureOverlay(inspector)
      ov.hidden = false
    }, true)

    window.addEventListener('dragover', (e) => {
      const inspector = canAccept(e)
      if (!inspector) return
      e.preventDefault()
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy'
      const ov = ensureOverlay(inspector)
      ov.hidden = false
    }, true)

    window.addEventListener('dragleave', (e) => {
      const inspector = q('inspector')
      if (!inspector || !overlay || overlay.hidden) return
      if (e.target === document || e.target === document.documentElement || (e.relatedTarget && !inspector.contains(e.relatedTarget))) {
        hideOverlay()
      } else {
        dragDepth = Math.max(0, dragDepth - 1)
        if (dragDepth === 0) hideOverlay()
      }
    }, true)

    window.addEventListener('drop', async (e) => {
      const inspector = canAccept(e)
      if (!inspector) {
        hideOverlay()
        return
      }
      const files = [...(e.dataTransfer?.files || [])]
      if (!files.length) {
        hideOverlay()
        return
      }
      e.preventDefault()
      e.stopImmediatePropagation()
      hideOverlay()
      try {
        await importFileList(files, '')
      } catch (err) {
        notify(err.message || 'File import failed')
      }
    }, true)
  }

  function ensureImportDialog() {
    let dlg = q('importFilesDialog')
    if (dlg) return dlg

    dlg = document.createElement('dialog')
    dlg.id = 'importFilesDialog'
    dlg.className = 'hubDialog'
    dlg.setAttribute('aria-labelledby', 'importFilesTitle')
    stopDialogKeys(dlg)

    const head = el('div', null, 'hubHead')
    const tw = el('div', null, 'hubHeadTitle')
    const h2 = el('h2', 'Add files to project draft')
    h2.id = 'importFilesTitle'
    tw.append(h2)
    head.append(tw, closeBtn(dlg))

    const body = el('div', null, 'hubBody')

    const fSub = el('div', null, 'hubField')
    const lSub = el('label', 'Target subfolder')
    lSub.htmlFor = 'importSubdir'
    lSub.append(el('span', 'Optional · e.g. assets/', 'hubLabelHint'))
    const iSub = document.createElement('input')
    iSub.id = 'importSubdir'
    iSub.className = 'hubInput hubInputMono'
    iSub.type = 'text'
    iSub.placeholder = 'assets/'
    fSub.append(lSub, iSub)

    const fileInput = document.createElement('input')
    fileInput.id = 'importFileInput'
    fileInput.type = 'file'
    fileInput.multiple = true
    fileInput.hidden = true

    const zone = el('div', null, 'hubDropZone')
    zone.tabIndex = 0
    zone.setAttribute('role', 'button')
    zone.setAttribute('aria-label', 'Choose or drop files to import')
    zone.append(
      svgIcon('upload'),
      el('strong', 'Click to choose files or drop them here'),
      el('small', 'Media & assets up to 24 MiB · regular files up to 4 MiB')
    )
    zone.addEventListener('click', () => fileInput.click())
    zone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        fileInput.click()
      }
    })
    zone.addEventListener('dragover', (e) => {
      e.preventDefault()
      zone.classList.add('is-over')
    })
    zone.addEventListener('dragleave', () => zone.classList.remove('is-over'))
    zone.addEventListener('drop', (e) => {
      e.preventDefault()
      e.stopPropagation()
      zone.classList.remove('is-over')
      addQueuedFiles(e.dataTransfer?.files || [])
    })

    const queue = el('div', null, 'hubFileQueue')
    queue.id = 'importFileQueue'
    const errBox = el('p', '', 'hubError')
    errBox.id = 'importError'
    errBox.hidden = true

    body.append(fSub, fileInput, zone, queue, errBox)

    const foot = el('div', null, 'hubFoot')
    const bCancel = btn('Cancel', () => dlg.close(), 'hubBtn hubBtnGhost')
    const bImport = btn('Import files', async () => {
      if (!state.importFiles.length) return
      bImport.disabled = true
      bImport.textContent = 'Importing…'
      showErr(errBox, '')
      try {
        await importFileList(state.importFiles, iSub.value)
        state.importFiles = []
        dlg.close()
      } catch (err) {
        showErr(errBox, err)
      } finally {
        bImport.disabled = !state.importFiles.length
        bImport.textContent = 'Import files'
      }
    }, 'hubBtn hubBtnPrimary')
    bImport.id = 'importSubmitBtn'
    bImport.disabled = true
    foot.append(bCancel, bImport)

    const renderQueue = () => {
      queue.replaceChildren()
      state.importFiles.forEach((f, idx) => {
        const row = el('div', null, 'hubFileItem')
        row.append(
          el('span', f.name, 'hubFileName'),
          el('span', fmtBytes(f.size), 'hubFileSize'),
          btn('', () => {
            state.importFiles.splice(idx, 1)
            renderQueue()
          }, 'hubClose', 'close', 'Remove ' + f.name)
        )
        queue.append(row)
      })
      bImport.disabled = !state.importFiles.length
      bImport.textContent = state.importFiles.length > 1
        ? 'Import ' + state.importFiles.length + ' files'
        : 'Import files'
    }

    const addQueuedFiles = (incoming) => {
      showErr(errBox, '')
      for (const f of incoming) {
        const media = isMediaFile(f)
        const cap = media ? MAX_MEDIA_BYTES : MAX_FILE_BYTES
        if (f.size > cap) {
          showErr(errBox, f.name + ' exceeds the ' + (media ? '24 MiB' : '4 MiB') + ' limit.')
          continue
        }
        state.importFiles.push(f)
      }
      renderQueue()
    }

    fileInput.addEventListener('change', () => {
      addQueuedFiles(fileInput.files || [])
      fileInput.value = ''
    })

    dlg._renderQueue = renderQueue
    dlg.append(head, body, foot)
    document.body.append(dlg)
    return dlg
  }

  function openImportPicker() {
    if (!getProject()) {
      notify('Open a project first.')
      return
    }
    if (isBusy()) {
      notify('Wait for the active run to finish before importing files.')
      return
    }
    const dlg = ensureImportDialog()
    state.importFiles = []
    q('importSubdir').value = ''
    showErr(q('importError'), '')
    dlg._renderQueue()
    if (!dlg.open) dlg.showModal()
  }

  function ensureNewFileDialog() {
    let dlg = q('newFileDialog')
    if (dlg) return dlg

    dlg = document.createElement('dialog')
    dlg.id = 'newFileDialog'
    dlg.className = 'hubDialog'
    dlg.setAttribute('aria-labelledby', 'newFileTitle')
    stopDialogKeys(dlg)

    const head = el('div', null, 'hubHead')
    const tw = el('div', null, 'hubHeadTitle')
    const h2 = el('h2', 'New file in draft')
    h2.id = 'newFileTitle'
    tw.append(h2)
    head.append(tw, closeBtn(dlg))

    const form = document.createElement('form')
    form.style.display = 'flex'
    form.style.flexDirection = 'column'
    form.style.flex = '1'
    form.style.minHeight = '0'

    const body = el('div', null, 'hubBody')

    const fPath = el('div', null, 'hubField')
    const lPath = el('label', 'Relative file path')
    lPath.htmlFor = 'newFilePath'
    const iPath = document.createElement('input')
    iPath.id = 'newFilePath'
    iPath.className = 'hubInput hubInputMono'
    iPath.type = 'text'
    iPath.required = true
    iPath.placeholder = 'src/utils.js'
    fPath.append(lPath, iPath)

    const fContent = el('div', null, 'hubField')
    fContent.id = 'newFileContentWrap'
    const lContent = el('label', 'Starter content')
    lContent.htmlFor = 'newFileContent'
    lContent.append(el('span', 'Optional', 'hubLabelHint'))
    const tContent = document.createElement('textarea')
    tContent.id = 'newFileContent'
    tContent.className = 'hubTextarea hubTextareaMono'
    tContent.rows = 8
    tContent.placeholder = ''
    fContent.append(lContent, tContent)

    const errBox = el('p', '', 'hubError')
    errBox.id = 'newFileError'
    errBox.hidden = true

    body.append(fPath, fContent, errBox)

    const foot = el('div', null, 'hubFoot')
    const bCancel = btn('Cancel', () => dlg.close(), 'hubBtn hubBtnGhost')
    const bCreate = document.createElement('button')
    bCreate.type = 'submit'
    bCreate.id = 'newFileSubmit'
    bCreate.className = 'hubBtn hubBtnPrimary'
    bCreate.textContent = 'Create file'
    foot.append(bCancel, bCreate)

    form.append(body, foot)
    dlg.append(head, form)
    document.body.append(dlg)

    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const p = getProject()
      if (!p) return
      const rel = sanitizeRelPath(iPath.value)
      if (!isSafeRelativePath(rel)) {
        showErr(errBox, 'Enter a valid relative path inside the project draft (no leading / or ..).')
        return
      }
      showErr(errBox, '')
      bCreate.disabled = true
      try {
        if (state.pendingAttachmentRef) {
          const ref = state.pendingAttachmentRef
          const lastSlash = rel.lastIndexOf('/')
          const subdir = lastSlash >= 0 ? rel.slice(0, lastSlash) : ''
          const name = lastSlash >= 0 ? rel.slice(lastSlash + 1) : rel
          const data = await apiAsk('import_files', {
            id: p.id,
            revision: p.revision,
            subdir,
            files: [{ name, base64: ref.base64 }],
          })
          applyState(data)
          notify('Saved ' + rel + ' into draft')
        } else {
          const data = await apiAsk('create_file', {
            id: p.id,
            revision: p.revision,
            path: rel,
            content: tContent.value,
          })
          applyState(data)
          notify('Created ' + rel)
        }
        state.pendingAttachmentRef = null
        dlg.close()
      } catch (err) {
        showErr(errBox, err)
      } finally {
        bCreate.disabled = false
      }
    })

    return dlg
  }

  function openNewFileModal() {
    if (!getProject()) {
      notify('Open a project first.')
      return
    }
    if (isBusy()) {
      notify('Wait for the active run to finish before creating a file.')
      return
    }
    state.pendingAttachmentRef = null
    const dlg = ensureNewFileDialog()
    q('newFileTitle').textContent = 'New file in draft'
    q('newFileSubmit').textContent = 'Create file'
    q('newFileContentWrap').hidden = false
    q('newFilePath').value = ''
    q('newFileContent').value = ''
    showErr(q('newFileError'), '')
    if (!dlg.open) dlg.showModal()
    q('newFilePath').focus()
  }

  function saveAttachmentToProject(ref) {
    if (!ref || !ref.name || !ref.base64) {
      notify('Attachment data unavailable.')
      return
    }
    if (!getProject()) {
      notify('Open a project first.')
      return
    }
    state.pendingAttachmentRef = ref
    const dlg = ensureNewFileDialog()
    const defaultDir = MEDIA_EXT_RE.test(ref.name) ? 'assets/' : ''
    q('newFileTitle').textContent = 'Save attachment to project draft'
    q('newFileSubmit').textContent = 'Save to draft'
    q('newFileContentWrap').hidden = true
    q('newFilePath').value = defaultDir + ref.name
    showErr(q('newFileError'), '')
    if (!dlg.open) dlg.showModal()
    q('newFilePath').focus()
    q('newFilePath').select()
  }

  /* ── 4. Context Sharing Helpers ── */
  function ensureHandoffBar() {
    let bar = q('threadHandoffBar')
    if (bar) return bar
    bar = el('div')
    bar.id = 'threadHandoffBar'
    bar.hidden = true
    const body = el('div', null, 'hubHandoffBody')
    const title = el('strong', 'Carried thread context')
    title.id = 'threadHandoffTitle'
    const text = el('p', '')
    text.id = 'threadHandoffText'
    body.append(title, text)
    const dismiss = btn('', () => clearPendingHandoff(), 'hubClose', 'close', 'Dismiss carried context')
    bar.append(body, dismiss)
    const composer = q('workComposer')
    if (composer?.parentElement) {
      composer.parentElement.insertBefore(bar, composer)
    }
    return bar
  }

  function setPendingHandoff(sibling, summary) {
    state.pendingHandoff = {
      threadId: sibling.id,
      title: sibling.title || 'Previous thread',
      summary: String(summary || '').trim(),
    }
    const bar = ensureHandoffBar()
    if (!bar.isConnected) {
      const composer = q('workComposer')
      if (composer?.parentElement) composer.parentElement.insertBefore(bar, composer)
    }
    q('threadHandoffTitle').textContent = 'Context from “' + state.pendingHandoff.title + '”'
    q('threadHandoffText').textContent = state.pendingHandoff.summary
    bar.hidden = false
  }

  function clearPendingHandoff() {
    state.pendingHandoff = null
    const bar = q('threadHandoffBar')
    if (bar) bar.hidden = true
  }

  function renderCarryPills(project, container) {
    const p = project || getProject()
    const target = container || q('workDock')
    if (!p || !target) return

    target.querySelector('.hubCarryRow')?.remove()

    const threads = Array.isArray(p.threads) ? p.threads : []
    const active = getActiveThread(p)
    const activeTurns = active ? threadTurnCount(active) : (Array.isArray(p.turns) ? p.turns.length : 0)
    if (activeTurns > 0) return

    const siblings = threads
      .filter((t) => t && t.id !== p.activeThreadId && threadTurnCount(t) > 0)
      .slice()
      .sort((a, b) => (Number(b.updatedAt || b.touched || 0) - Number(a.updatedAt || a.touched || 0)))
      .slice(0, 3)

    if (!siblings.length) return

    const row = el('div', null, 'hubCarryRow')
    row.append(el('span', 'Or continue with context from:', 'hubCarryLabel'))

    for (const sib of siblings) {
      const count = threadTurnCount(sib)
      const pill = el('button', null, 'hubCarryPill')
      pill.type = 'button'
      pill.title = 'Summarize and carry context from ' + (sib.title || 'thread')
      pill.append(el('span', sib.title || 'Thread'), el('small', count + 't'))
      pill.addEventListener('click', async () => {
        if (isBusy()) return
        pill.disabled = true
        try {
          const res = await apiAsk('thread_summarize', { id: p.id, threadId: sib.id })
          const summary = res?.summary || res?.text || ''
          if (!summary) throw new Error('Summary was empty.')
          setPendingHandoff(sib, summary)
          notify('Context ready from “' + (sib.title || 'thread') + '”')
        } catch (err) {
          notify(err.message || 'Could not summarize thread')
        } finally {
          pill.disabled = false
        }
      })
      row.append(pill)
    }

    const composer = q('workComposer')
    if (composer && composer.parentElement === target) {
      target.insertBefore(row, composer)
    } else {
      target.prepend(row)
    }
  }

  function ensureThreadMentionMenu() {
    let menu = q('threadMentionMenu')
    if (menu) return menu
    menu = el('div')
    menu.id = 'threadMentionMenu'
    menu.hidden = true
    menu.setAttribute('role', 'listbox')
    const dock = q('workDock')
    if (dock) dock.append(menu)
    else document.body.append(menu)
    return menu
  }

  function hideThreadMentions() {
    const menu = q('threadMentionMenu')
    if (menu) menu.hidden = true
    state.mentionMatches = []
    state.mentionRange = null
    state.mentionIndex = 0
  }

  function bindThreadMentions(textarea) {
    const ta = textarea || q('workPrompt')
    if (!ta || ta.dataset.hubMentionsBound === '1') return
    ta.dataset.hubMentionsBound = '1'
    state.mentionBound = true

    const applyMention = (thread) => {
      if (!state.mentionRange || !thread) return
      const { start, end } = state.mentionRange
      const title = String(thread.title || 'Thread').replace(/"/g, "'")
      const insert = '[Thread context: "' + title + '" (#' + thread.id + ')] '
      const before = ta.value.slice(0, start)
      const after = ta.value.slice(end)
      ta.value = before + insert + after
      const pos = before.length + insert.length
      ta.setSelectionRange(pos, pos)
      ta.dispatchEvent(new Event('input', { bubbles: true }))
      hideThreadMentions()
      const hint = q('workHint')
      if (hint) hint.textContent = 'Tip: Pi can inspect this thread directly via read_thread.'
      ta.focus()
    }

    const renderMenu = () => {
      const menu = ensureThreadMentionMenu()
      menu.replaceChildren()
      if (!state.mentionMatches.length) {
        menu.hidden = true
        return
      }
      state.mentionMatches.forEach((t, idx) => {
        const b = document.createElement('button')
        b.type = 'button'
        b.setAttribute('role', 'option')
        if (idx === state.mentionIndex) b.className = 'active'
        b.append(
          el('span', t.title || 'Untitled thread'),
          el('small', threadTurnCount(t) + ' turns')
        )
        b.addEventListener('mousedown', (e) => {
          e.preventDefault()
          applyMention(t)
        })
        menu.append(b)
      })
      menu.hidden = false
    }

    ta.addEventListener('input', () => {
      const p = getProject()
      const threads = Array.isArray(p?.threads) ? p.threads : []
      if (isBusy() || !p || threads.length <= 1) {
        hideThreadMentions()
        return
      }
      const caret = ta.selectionStart ?? ta.value.length
      const upToCaret = ta.value.slice(0, caret)
      const match = /(?:^|\s)#([^\s#]{0,60})$/.exec(upToCaret)
      if (!match) {
        hideThreadMentions()
        return
      }
      const query = match[1].toLowerCase()
      const hashStart = upToCaret.length - match[1].length - 1
      const siblings = threads.filter((t) => t && t.id !== p.activeThreadId)
      const filtered = siblings.filter((t) =>
        !query ||
        String(t.title || '').toLowerCase().includes(query) ||
        String(t.id || '').toLowerCase().includes(query)
      ).slice(0, 6)

      if (!filtered.length) {
        hideThreadMentions()
        return
      }
      state.mentionMatches = filtered
      state.mentionIndex = 0
      state.mentionRange = { start: hashStart, end: caret }
      renderMenu()
    })

    ta.addEventListener('keydown', (e) => {
      const menu = q('threadMentionMenu')
      if (!menu || menu.hidden || !state.mentionMatches.length) return
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        e.stopPropagation()
        state.mentionIndex = (state.mentionIndex + 1) % state.mentionMatches.length
        renderMenu()
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        e.stopPropagation()
        state.mentionIndex = (state.mentionIndex - 1 + state.mentionMatches.length) % state.mentionMatches.length
        renderMenu()
      } else if (e.key === 'Enter' || e.key === 'Tab') {
        e.preventDefault()
        e.stopPropagation()
        applyMention(state.mentionMatches[state.mentionIndex])
      } else if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        hideThreadMentions()
      }
    }, true)

    ta.addEventListener('blur', () => {
      setTimeout(hideThreadMentions, 120)
    })
  }

  async function saveThreadToMemory(project, threadId) {
    const p = project || getProject()
    if (!p) throw new Error('No active project.')
    const tid = threadId || p.activeThreadId || getActiveThread(p)?.id
    if (!tid) throw new Error('No active thread.')
    const res = await apiAsk('thread_summarize', { id: p.id, threadId: tid, saveToMemory: true })
    if (res?.project) applyState(res)
    notify('Saved summary to Project Memory')
    return res
  }

  /* ── 5. Chat → Project Bridge ── */
  function readCurrentChat() {
    if (typeof window.__warpGetCurrentChat === 'function') {
      try {
        const c = window.__warpGetCurrentChat()
        if (c && Array.isArray(c.messages)) return c
      } catch {}
    }
    try {
      const keys = ['warpChats', 'warpChatsQwen4']
      const activeTitle = document.querySelector('#history .historyItem.active button:first-child')?.textContent?.trim() || ''
      for (const k of keys) {
        const raw = localStorage.getItem(k)
        if (!raw) continue
        const list = JSON.parse(raw)
        if (!Array.isArray(list) || !list.length) continue
        if (activeTitle) {
          const found = list.find((c) => c?.title === activeTitle && Array.isArray(c.messages))
          if (found) return found
        }
        if (Array.isArray(list[0]?.messages) && list[0].messages.length) return list[0]
      }
    } catch {}
    return null
  }

  function syncChatMoveButton() {
    const b = q('chatMoveToProject')
    if (!b) return
    const working = document.body.classList.contains('working')
    const empty = document.body.classList.contains('empty')
    const chat = readCurrentChat()
    const hasMsgs = Boolean(chat?.messages?.length) && !empty
    const loading = getStatus() === 'busy'
    b.hidden = working || !hasMsgs || loading
  }

  function injectChatMoveButton() {
    if (q('chatMoveToProject')) {
      syncChatMoveButton()
      return
    }
    const recap = q('recap')
    const header = recap?.parentElement || document.querySelector('main > header')
    if (!header) return

    const b = document.createElement('button')
    b.type = 'button'
    b.id = 'chatMoveToProject'
    b.title = 'Move conversation to Work project'
    b.setAttribute('aria-label', 'Move conversation to Work project')
    b.hidden = true
    b.append(svgIcon('moveProject'))
    b.addEventListener('click', () => openChatToProject())

    if (recap && recap.parentElement === header) {
      recap.after(b)
    } else {
      const status = q('status')
      if (status && status.parentElement === header) header.insertBefore(b, status)
      else header.append(b)
    }

    syncChatMoveButton()

    if (!state.chatSyncTimer) {
      const obs = new MutationObserver(() => syncChatMoveButton())
      obs.observe(document.body, { attributes: true, attributeFilter: ['class'] })
      state.chatSyncTimer = setInterval(syncChatMoveButton, 1200)
    }
  }

  function ensureChatToProjectDialog() {
    let dlg = q('chatToProjectDialog')
    if (dlg) return dlg

    dlg = document.createElement('dialog')
    dlg.id = 'chatToProjectDialog'
    dlg.className = 'hubDialog'
    dlg.setAttribute('aria-labelledby', 'chatToProjectTitle')
    stopDialogKeys(dlg)

    const head = el('div', null, 'hubHead')
    const tw = el('div', null, 'hubHeadTitle')
    const h2 = el('h2', 'Move conversation to project')
    h2.id = 'chatToProjectTitle'
    tw.append(h2)
    head.append(tw, closeBtn(dlg))

    const form = document.createElement('form')
    form.style.display = 'flex'
    form.style.flexDirection = 'column'
    form.style.flex = '1'
    form.style.minHeight = '0'

    const body = el('div', null, 'hubBody')
    body.append(el('p', 'Turns this chat into a Work thread so Pi can inspect files, run tools, and build directly.', 'hubSub'))

    // Target toggle
    const seg = el('div', null, 'hubSeg')
    const bExist = el('button', 'Existing project')
    bExist.type = 'button'
    bExist.id = 'c2pModeExisting'
    bExist.setAttribute('aria-pressed', 'true')
    const bNew = el('button', 'New sandbox')
    bNew.type = 'button'
    bNew.id = 'c2pModeSandbox'
    bNew.setAttribute('aria-pressed', 'false')
    seg.append(bExist, bNew)

    const fExist = el('div', null, 'hubField')
    fExist.id = 'c2pExistingWrap'
    const lExist = el('label', 'Target project or sandbox')
    lExist.htmlFor = 'c2pProjectSelect'
    const sExist = document.createElement('select')
    sExist.id = 'c2pProjectSelect'
    sExist.className = 'hubSelect'
    fExist.append(lExist, sExist)

    const fNew = el('div', null, 'hubField')
    fNew.id = 'c2pSandboxWrap'
    fNew.hidden = true
    const lNew = el('label', 'Sandbox name')
    lNew.htmlFor = 'c2pSandboxName'
    const iNew = document.createElement('input')
    iNew.id = 'c2pSandboxName'
    iNew.className = 'hubInput'
    iNew.type = 'text'
    iNew.maxLength = 120
    iNew.placeholder = 'New sandbox'
    fNew.append(lNew, iNew)

    const fTitle = el('div', null, 'hubField')
    const lTitle = el('label', 'Thread title')
    lTitle.htmlFor = 'c2pThreadTitle'
    const iTitle = document.createElement('input')
    iTitle.id = 'c2pThreadTitle'
    iTitle.className = 'hubInput'
    iTitle.type = 'text'
    iTitle.maxLength = 120
    iTitle.required = true
    fTitle.append(lTitle, iTitle)

    const cFile = el('label', null, 'hubCheck')
    const iFile = document.createElement('input')
    iFile.id = 'c2pIncludeFile'
    iFile.type = 'checkbox'
    iFile.checked = false
    const fileLabel = el('span', 'Save full transcript to draft as chat-handoff.md')
    fileLabel.append(el('small', 'Useful if you want the entire conversation stored as a readable file in the draft.'))
    cFile.append(iFile, fileLabel)

    const errBox = el('p', '', 'hubError')
    errBox.id = 'c2pError'
    errBox.hidden = true

    body.append(seg, fExist, fNew, fTitle, cFile, errBox)

    const foot = el('div', null, 'hubFoot')
    const bCancel = btn('Cancel', () => dlg.close(), 'hubBtn hubBtnGhost')
    const bSubmit = document.createElement('button')
    bSubmit.type = 'submit'
    bSubmit.id = 'c2pSubmit'
    bSubmit.className = 'hubBtn hubBtnPrimary'
    bSubmit.textContent = 'Move to Work'
    foot.append(bCancel, bSubmit)

    form.append(body, foot)
    dlg.append(head, form)
    document.body.append(dlg)

    const setMode = (mode) => {
      state.chatTargetMode = mode
      const isExist = mode === 'existing'
      bExist.setAttribute('aria-pressed', String(isExist))
      bNew.setAttribute('aria-pressed', String(!isExist))
      fExist.hidden = !isExist
      fNew.hidden = isExist
    }
    dlg._setMode = setMode
    bExist.addEventListener('click', () => setMode('existing'))
    bNew.addEventListener('click', () => setMode('sandbox'))

    form.addEventListener('submit', async (e) => {
      e.preventDefault()
      const chat = readCurrentChat()
      if (!chat?.messages?.length) {
        showErr(errBox, 'Start a conversation before moving it to a project.')
        return
      }
      const createSandbox = state.chatTargetMode === 'sandbox'
      const projectId = createSandbox ? undefined : sExist.value
      const projectName = createSandbox ? (iNew.value.trim() || iTitle.value.trim() || 'New sandbox') : undefined
      const title = iTitle.value.trim() || chat.title || 'Imported chat'

      if (!createSandbox && !projectId) {
        showErr(errBox, 'Choose an existing project or switch to New sandbox.')
        return
      }
      showErr(errBox, '')
      bSubmit.disabled = true
      bSubmit.textContent = 'Moving…'
      try {
        const res = await apiAsk('chat_to_project', {
          projectId,
          createSandbox,
          projectName,
          title,
          messages: chat.messages.map((m) => ({
            role: m.role,
            content: m.content,
            ...(typeof m.reasoning_content === 'string' ? { reasoning_content: m.reasoning_content } : {}),
          })),
          includeTranscriptFile: iFile.checked,
        })
        dlg.close()
        const destName = res?.projectName || res?.project?.name || projectName || 'project'
        const destPid = res?.projectId || res?.project?.id || projectId
        const destTid = res?.threadId
        if (typeof state.host?.switchToWork === 'function') {
          state.host.switchToWork(destPid, destTid)
        } else {
          q('workMode')?.click()
        }
        notify('Moved conversation to ' + destName)
      } catch (err) {
        showErr(errBox, err)
      } finally {
        bSubmit.disabled = false
        bSubmit.textContent = 'Move to Work'
      }
    })

    return dlg
  }

  async function openChatToProject() {
    const chat = readCurrentChat()
    if (!chat?.messages?.length) {
      notify('Start a conversation first.')
      return
    }
    const dlg = ensureChatToProjectDialog()
    const sExist = q('c2pProjectSelect')
    const iNew = q('c2pSandboxName')
    const iTitle = q('c2pThreadTitle')
    const iFile = q('c2pIncludeFile')
    const errBox = q('c2pError')

    showErr(errBox, '')
    iTitle.value = chat.title || 'Chat handoff'
    iNew.value = chat.title || 'New sandbox'
    iFile.checked = false
    sExist.replaceChildren()
    sExist.append(new Option('Loading projects…', ''))

    if (!dlg.open) dlg.showModal()

    try {
      const data = await apiAsk('state', {})
      const list = Array.isArray(data?.projects) ? data.projects : getProjects()
      state.chatProjects = list
      sExist.replaceChildren()
      if (!list.length) {
        sExist.append(new Option('No projects yet', ''))
        dlg._setMode('sandbox')
      } else {
        for (const proj of list) {
          const tag = proj.kind === 'sandbox' ? 'Sandbox' : 'Project'
          sExist.append(new Option((proj.name || 'Untitled') + ' (' + tag + ')', proj.id))
        }
        const cur = getProject()
        if (cur?.id && list.some((x) => x.id === cur.id)) sExist.value = cur.id
        dlg._setMode('existing')
      }
    } catch (err) {
      sExist.replaceChildren(new Option('Could not load projects', ''))
      dlg._setMode('sandbox')
      showErr(errBox, err)
    }
  }

  /* ── 5b. Sleek Plan/Build Popover Sync & Sidebar Hash Cleanup ── */
  const WORK_KIND_ICONS = {
    plan: '<circle cx="12" cy="12" r="9"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
    build: '<path d="m14.7 6.3 3 3-9.9 9.9-4 1 1-4zM12.5 8.5l3 3"/>',
  }

  function initWorkKindPicker() {
    const sel = q('workKind')
    const btnEl = q('workKindBtn')
    const menu = q('workKindMenu')
    if (!sel || !btnEl || !menu || btnEl.dataset.bound === '1') return
    btnEl.dataset.bound = '1'

    const labelEl = btnEl.querySelector('.workKindLabel')
    const iconEl = btnEl.querySelector('.workKindIcon')
    const opts = Array.from(menu.querySelectorAll('.workKindOpt'))

    const syncUI = () => {
      const mode = sel.value === 'build' ? 'build' : 'plan'
      btnEl.dataset.mode = mode
      btnEl.disabled = Boolean(sel.disabled)
      if (labelEl) labelEl.textContent = mode === 'build' ? 'Build' : 'Plan'
      if (iconEl) iconEl.innerHTML = WORK_KIND_ICONS[mode]
      btnEl.setAttribute('aria-label', `Pi mode: ${mode === 'build' ? 'Build' : 'Plan'}`)
      for (const opt of opts) {
        opt.setAttribute('aria-checked', String(opt.dataset.mode === mode))
      }
    }

    const placeMenu = () => {
      const r = btnEl.getBoundingClientRect()
      const menuW = menu.offsetWidth || 268
      const menuH = menu.offsetHeight || 120
      const left = Math.max(12, Math.min(r.left, window.innerWidth - menuW - 12))
      const top = Math.max(8, r.top - menuH - 10)
      menu.style.left = left + 'px'
      menu.style.top = top + 'px'
    }

    // Intercept programmatic .value and .disabled assignments from work.js without polling
    const valDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')
    if (valDesc?.get && valDesc?.set) {
      Object.defineProperty(sel, 'value', {
        configurable: true,
        get() { return valDesc.get.call(this) },
        set(v) {
          valDesc.set.call(this, v)
          syncUI()
        },
      })
    }
    const disDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'disabled')
    if (disDesc?.get && disDesc?.set) {
      Object.defineProperty(sel, 'disabled', {
        configurable: true,
        get() { return disDesc.get.call(this) },
        set(v) {
          disDesc.set.call(this, v)
          syncUI()
        },
      })
    }

    sel.addEventListener('change', syncUI)
    new MutationObserver(syncUI).observe(sel, { attributes: true, attributeFilter: ['disabled'] })

    for (const opt of opts) {
      opt.addEventListener('click', () => {
        if (sel.disabled) return
        const nextMode = opt.dataset.mode === 'build' ? 'build' : 'plan'
        if (sel.value !== nextMode) {
          sel.value = nextMode
          sel.dispatchEvent(new Event('change', { bubbles: true }))
        } else {
          syncUI()
        }
        try { menu.hidePopover?.() } catch {}
        btnEl.focus()
      })
    }

    menu.addEventListener('toggle', () => {
      if (menu.matches?.(':popover-open')) {
        syncUI()
        placeMenu()
        window.addEventListener('resize', placeMenu)
      } else {
        window.removeEventListener('resize', placeMenu)
      }
    })

    menu.addEventListener('keydown', (e) => {
      const idx = opts.indexOf(document.activeElement)
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        opts[(idx + 1) % opts.length]?.focus()
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        opts[(idx - 1 + opts.length) % opts.length]?.focus()
      } else if (e.key === 'Escape') {
        e.preventDefault()
        try { menu.hidePopover?.() } catch {}
        btnEl.focus()
      }
    })

    syncUI()
  }

  let sessionObserverBound = false
  function cleanProjectSublabels() {
    const list = q('sessionList')
    if (!list) return
    const smalls = list.querySelectorAll('.projectMain small')
    for (const sm of smalls) {
      if (sm.dataset.hashCleaned === '1') continue
      const raw = (sm.textContent || '').trim()
      if (/^[0-9a-f]{6,8}$/i.test(raw)) {
        sm.hidden = true
        sm.dataset.hashCleaned = '1'
      } else if (/·\s*[0-9a-f]{6,8}$/i.test(raw)) {
        sm.textContent = raw.replace(/\s*·\s*[0-9a-f]{6,8}$/i, '').trim()
        if (!sm.textContent) sm.hidden = true
        sm.dataset.hashCleaned = '1'
      }
    }
  }

  function initProjectListCleanups() {
    if (sessionObserverBound) {
      cleanProjectSublabels()
      return
    }
    const list = q('sessionList')
    if (!list) return
    sessionObserverBound = true
    cleanProjectSublabels()
    new MutationObserver(() => cleanProjectSublabels()).observe(list, {
      childList: true,
      subtree: true,
    })
  }

  /* ── 6. Command Palette Integration ── */
  function registerCommands() {
    if (state.commandsRegistered) return
    const reg = window.warpPowerCommands?.register
    if (typeof reg !== 'function') return
    state.commandsRegistered = true

    const ensureWork = () => {
      if (!document.body.classList.contains('working')) q('workMode')?.click()
    }

    reg('Work: New thread in active project', async () => {
      ensureWork()
      const p = getProject()
      if (!p) return notify('Open a project first.')
      if (isBusy()) return notify('Wait for the active run to finish.')
      try {
        const data = await apiAsk('thread_create', { id: p.id })
        applyState(data)
        notify('Started new thread')
      } catch (err) {
        notify(err.message || 'Could not create thread')
      }
    })

    reg('Work: Project settings & memory', () => {
      ensureWork()
      openDrawer(getProject(), 'overview')
    })

    reg('Work: Promote sandbox to project', () => {
      ensureWork()
      openPromote(getProject())
    })

    reg('Work: Add files to project', () => {
      ensureWork()
      openImportPicker()
    })

    reg('Work: Create new file in project', () => {
      ensureWork()
      openNewFileModal()
    })

    reg('Chat: Move conversation to Work project', () => {
      openChatToProject()
    })
  }

  /* ── Public API ── */
  const api = {
    init(host) {
      if (host && typeof host === 'object') {
        state.host = { ...(state.host || {}), ...host }
      }
      state.initialized = true
      initFileDrop()
      injectChatMoveButton()
      initWorkKindPicker()
      initProjectListCleanups()
      const wp = q('workPrompt')
      if (wp) bindThreadMentions(wp)
      registerCommands()
      if (!state.commandsRegistered) {
        setTimeout(registerCommands, 250)
      }
      if (q('projectDrawer')?.open) {
        renderDrawer()
      }
    },
    openPromote,
    openDrawer,
    initFileDrop,
    openImportPicker,
    openNewFileModal,
    importFileList,
    saveAttachmentToProject,
    renderCarryPills,
    bindThreadMentions,
    saveThreadToMemory,
    getPendingHandoff: () => state.pendingHandoff,
    clearPendingHandoff,
    openChatToProject,
    injectChatMoveButton,
    syncChatMoveButton,
  }

  window.warpProjectHub = api

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
      injectChatMoveButton()
      initWorkKindPicker()
      initProjectListCleanups()
      registerCommands()
    }, { once: true })
  } else {
    injectChatMoveButton()
    initWorkKindPicker()
    initProjectListCleanups()
    registerCommands()
  }
})()
