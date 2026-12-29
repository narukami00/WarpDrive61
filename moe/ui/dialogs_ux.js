/* WarpDrive61 — Universal Dialog UX Upgrade
 * 1. Safe backdrop click-to-close (ignores drag-out & synthetic/keyboard clicks)
 * 2. Automatic sticky header + top-right × close button + internal scroll body + sticky footer
 * 3. Works for static dialogs, dynamically created dialogs, and late-appended dialog children
 * Zero external dependencies. XSS-safe (no innerHTML).
 */
(() => {
  'use strict'

  if (window.__warpDialogsUxLoaded) return
  window.__warpDialogsUxLoaded = true

  const SKIP_LAYOUT_IDS = new Set([
    'shotDialog',
    'warpLightboxDialog',
    'warpAnnotateDialog',
    'warpAnnotatorDialog',
    'projectDrawer',
    'skillsModal',
  ])

  const HEADER_SELECTOR = [
    '.engineTitle',
    '#prefTitle',
    '.prefTitle',
    '.prefHead',
    '.dialogHead',
    '.sheetHead',
    '.ph-head',
    '.ws-head',
    '.chat-preset-head',
    '.preset-dlg-head',
    '.goldenHeader',
    '.hubHead',
    '.skillsModalHead',
  ].join(',')

  const STANDALONE_FOOT_IDS = new Set(['paletteDone', 'displayDone'])
  const STANDALONE_FOOT_TEXT = /^(done|close|ok|cancel)$/i
  const CLOSE_TEXT = /^[×✕✖]$/
  const NON_LAYOUT_TAGS = new Set(['SCRIPT', 'STYLE', 'TEMPLATE'])

  const upgradedMeta = new WeakMap()
  const observedRoots = new WeakSet()
  let backdropDownDialog = null
  let mutating = false

  function isStrictlyOutside(e, dlg) {
    if (!dlg || typeof dlg.getBoundingClientRect !== 'function') return false
    const r = dlg.getBoundingClientRect()
    if (r.width === 0 && r.height === 0) return false
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom
  }

  function isDialogElement(node) {
    return !!node && node.nodeType === 1 && node.tagName === 'DIALOG'
  }

  function shouldSkipLayout(dlg) {
    if (!isDialogElement(dlg)) return true
    if (dlg.dataset.customDialog === '1') return true
    if (dlg.dataset.warpUx === 'backdrop-only') return true
    if (dlg.id && SKIP_LAYOUT_IDS.has(dlg.id)) return true
    if (
      dlg.classList.contains('hubDialog') ||
      dlg.classList.contains('hubDrawer') ||
      dlg.classList.contains('warpModalDialog')
    ) {
      return true
    }
    return false
  }

  function makeCloseButton(dlg) {
    const btn = document.createElement('button')
    btn.type = 'button'
    btn.className = 'warp-dlg-x'
    btn.setAttribute('data-dismiss', '')
    btn.setAttribute('aria-label', 'Close')

    const ns = 'http://www.w3.org/2000/svg'
    const svg = document.createElementNS(ns, 'svg')
    svg.setAttribute('viewBox', '0 0 24 24')
    svg.setAttribute('aria-hidden', 'true')
    const path = document.createElementNS(ns, 'path')
    path.setAttribute('d', 'M6 6l12 12M18 6L6 18')
    svg.appendChild(path)
    btn.appendChild(svg)

    btn.addEventListener('click', (e) => {
      e.preventDefault()
      e.stopPropagation()
      if (dlg.open) dlg.close('close-button')
    })
    return btn
  }

  function findExistingCloseButton(head) {
    if (!head) return null
    const explicit = head.querySelector(
      '[data-dismiss], .warp-dlg-x, .preset-dlg-close, .hubClose, [aria-label*="close" i], [title*="close" i]'
    )
    if (explicit && explicit.tagName === 'BUTTON') return explicit
    for (const btn of head.querySelectorAll('button')) {
      const txt = (btn.textContent || '').trim()
      if (CLOSE_TEXT.test(txt)) return btn
    }
    return null
  }

  function isHeaderElement(el) {
    if (!el || el.nodeType !== 1) return false
    if (el.tagName === 'HEADER') return true
    if (el.matches(HEADER_SELECTOR)) return true
    // Adopt a compact first-child header container pairing a heading with a close button
    if (
      (el.tagName === 'DIV' || el.tagName === 'SECTION') &&
      el.querySelector(':scope > h1, :scope > h2, :scope > h3') &&
      !el.querySelector('form, textarea, select, input:not([type="hidden"]), p, table') &&
      findExistingCloseButton(el)
    ) {
      return true
    }
    return false
  }

  function isHiddenInput(node) {
    return (
      node &&
      node.nodeType === 1 &&
      node.tagName === 'INPUT' &&
      (node.getAttribute('type') || '').toLowerCase() === 'hidden'
    )
  }

  function isWhitespaceText(node) {
    return node && node.nodeType === 3 && !(node.nodeValue || '').trim()
  }

  function getLayoutElementChildren(container) {
    const out = []
    for (const child of container.children) {
      if (NON_LAYOUT_TAGS.has(child.tagName)) continue
      out.push(child)
    }
    return out
  }

  function resolveInnerRoot(dlg) {
    const elems = getLayoutElementChildren(dlg)
    if (elems.length === 1 && elems[0].tagName === 'FORM') {
      return elems[0]
    }
    return dlg
  }

  function adoptLateNodes(dlg) {
    const meta = upgradedMeta.get(dlg)
    if (!meta) return
    const { root, body, head, searchWrap, foot } = meta
    if (!root || !body || !root.isConnected) return

    const stray = []
    for (const node of Array.from(root.childNodes)) {
      if (node === head || node === searchWrap || node === body || node === foot) continue
      if (isWhitespaceText(node)) continue
      if (node.nodeType === 1) {
        if (NON_LAYOUT_TAGS.has(node.tagName)) continue
        if (isHiddenInput(node)) continue
        if (
          node.classList.contains('warp-dlg-head') ||
          node.classList.contains('warp-dlg-search') ||
          node.classList.contains('warp-dlg-body') ||
          node.classList.contains('warp-dlg-foot')
        ) {
          continue
        }
      }
      stray.push(node)
    }
    if (stray.length === 0) return

    mutating = true
    try {
      for (const node of stray) body.appendChild(node)
    } finally {
      mutating = false
    }
  }

  function observeUpgradedRoot(dlg, root) {
    if (observedRoots.has(root) || typeof MutationObserver !== 'function') return
    observedRoots.add(root)
    const obs = new MutationObserver(() => {
      if (mutating) return
      adoptLateNodes(dlg)
    })
    obs.observe(root, { childList: true })
  }

  function upgradeDialog(dlg) {
    if (!isDialogElement(dlg)) return dlg
    if (dlg.dataset.warpDlgUpgraded === '1') {
      adoptLateNodes(dlg)
      return dlg
    }
    if (shouldSkipLayout(dlg)) return dlg

    const root = resolveInnerRoot(dlg)
    const initialElems = getLayoutElementChildren(root)
    if (initialElems.length === 0) return dlg

    mutating = true
    try {
      // ── Zone 1: Sticky Header (.warp-dlg-head) ──
      const first = initialElems[0]
      let head = null

      if (isHeaderElement(first)) {
        head = first
        head.classList.add('warp-dlg-head')
        const existingClose = findExistingCloseButton(head)
        if (existingClose) {
          if (!existingClose.hasAttribute('type')) existingClose.type = 'button'
          existingClose.classList.add('warp-dlg-x-native')
        } else {
          head.appendChild(makeCloseButton(dlg))
        }
      } else if (first && first.tagName === 'H2') {
        head = document.createElement('div')
        head.className = 'warp-dlg-head'
        head.appendChild(first)
        head.appendChild(makeCloseButton(dlg))
      } else {
        head = document.createElement('div')
        head.className = 'warp-dlg-head warp-dlg-head-minimal'
        head.appendChild(makeCloseButton(dlg))
      }

      // ── Zone 3: Sticky Footer (.warp-dlg-foot) ──
      let foot = null
      const candidates = getLayoutElementChildren(root).filter((el) => el !== head)

      for (let i = candidates.length - 1; i >= 0; i--) {
        const el = candidates[i]
        if (el.tagName === 'FOOTER') {
          foot = el
          break
        }
      }
      if (!foot) {
        for (let i = candidates.length - 1; i >= 0; i--) {
          const el = candidates[i]
          if (el.matches('.goldenFooter, .hubFoot, .warpModalFoot')) {
            foot = el
            break
          }
        }
      }
      if (foot) {
        foot.classList.add('warp-dlg-foot')
      } else if (candidates.length > 0) {
        const last = candidates[candidates.length - 1]
        const text = (last.textContent || '').trim()
        const isStandaloneDone =
          last.tagName === 'BUTTON' &&
          (STANDALONE_FOOT_IDS.has(last.id) ||
            last.hasAttribute('data-dismiss') ||
            STANDALONE_FOOT_TEXT.test(text))
        if (isStandaloneDone) {
          foot = document.createElement('footer')
          foot.className = 'warp-dlg-foot'
          foot.appendChild(last)
        }
      }

      // ── Optional pinned search bar (#commandDialog) ──
      let searchWrap = null
      if (dlg.id === 'commandDialog') {
        const searchEl = root.querySelector('#commandSearch')
        if (searchEl && searchEl.parentElement === root) {
          searchWrap = document.createElement('div')
          searchWrap.className = 'warp-dlg-search'
          searchWrap.appendChild(searchEl)
        }
      }

      // ── Zone 2: Scrollable Body (.warp-dlg-body) ──
      const body = document.createElement('div')
      body.className = 'warp-dlg-body'

      const keepAtRoot = []
      const toBody = []
      for (const node of Array.from(root.childNodes)) {
        if (node === head || node === foot || node === searchWrap) continue
        if (isWhitespaceText(node)) continue
        if (node.nodeType === 1 && (NON_LAYOUT_TAGS.has(node.tagName) || isHiddenInput(node))) {
          keepAtRoot.push(node)
          continue
        }
        toBody.push(node)
      }

      for (const node of toBody) body.appendChild(node)

      // Assemble zones cleanly inside root
      root.appendChild(head)
      if (searchWrap) root.appendChild(searchWrap)
      root.appendChild(body)
      if (foot) root.appendChild(foot)
      for (const node of keepAtRoot) root.appendChild(node)

      dlg.classList.add('warp-dlg-upgraded')
      dlg.dataset.warpDlgUpgraded = '1'
      upgradedMeta.set(dlg, { root, head, searchWrap, body, foot })
    } finally {
      mutating = false
    }

    observeUpgradedRoot(dlg, root)
    return dlg
  }

  function upgradeAll(scope = document) {
    if (!scope || typeof scope.querySelectorAll !== 'function') return
    for (const dlg of scope.querySelectorAll('dialog')) {
      upgradeDialog(dlg)
    }
  }

  // ── 1. Universal Safe Backdrop Click-to-Close (capture phase) ──
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (e.button !== 0 && e.button !== -1) {
        backdropDownDialog = null
        return
      }
      const t = e.target
      if (
        isDialogElement(t) &&
        t.open &&
        t.dataset.noBackdropClose !== '1' &&
        isStrictlyOutside(e, t)
      ) {
        backdropDownDialog = t
      } else {
        backdropDownDialog = null
      }
    },
    true
  )

  document.addEventListener(
    'click',
    (e) => {
      const t = e.target
      // Never close on synthetic/keyboard click events targeting a dialog backdrop
      if (e.detail === 0) {
        if (isDialogElement(t) && t.open && isStrictlyOutside(e, t)) {
          e.stopPropagation()
        }
        return
      }
      if (!isDialogElement(t) || !t.open) {
        backdropDownDialog = null
        return
      }
      if (!isStrictlyOutside(e, t)) {
        backdropDownDialog = null
        return
      }
      if (t === backdropDownDialog && t.dataset.noBackdropClose !== '1') {
        backdropDownDialog = null
        t.close('backdrop')
      } else {
        // Drag-out from inside dialog onto backdrop (or noBackdropClose):
        // prevent legacy per-dialog click handlers from closing accidentally.
        backdropDownDialog = null
        e.stopPropagation()
      }
    },
    true
  )

  document.addEventListener(
    'pointercancel',
    () => {
      backdropDownDialog = null
    },
    true
  )

  document.addEventListener(
    'close',
    (e) => {
      if (backdropDownDialog === e.target) backdropDownDialog = null
    },
    true
  )

  // Delegated fallback for any static or dynamically created [data-dismiss] button
  document.addEventListener('click', (e) => {
    const dismissBtn =
      e.target && typeof e.target.closest === 'function'
        ? e.target.closest('dialog[open] [data-dismiss]')
        : null
    if (!dismissBtn || e.defaultPrevented) return
    const dlg = dismissBtn.closest('dialog')
    if (dlg && dlg.open) dlg.close('dismiss')
  })

  // ── 2. Synchronous upgrade before dynamic dialog.showModal() ──
  if (typeof HTMLDialogElement === 'function' && HTMLDialogElement.prototype) {
    const origShowModal = HTMLDialogElement.prototype.showModal
    if (typeof origShowModal === 'function' && !origShowModal.__warpDlgWrapped) {
      const wrappedShowModal = function (...args) {
        try {
          upgradeDialog(this)
        } catch {
          // Never block opening a dialog if enhancement fails
        }
        return origShowModal.apply(this, args)
      }
      wrappedShowModal.__warpDlgWrapped = true
      HTMLDialogElement.prototype.showModal = wrappedShowModal
    }
  }

  // ── 3. Auto-upgrade existing & future <dialog> elements ──
  let bodyObserver = null
  function startObserver() {
    if (bodyObserver || typeof MutationObserver !== 'function' || !document.body) return
    bodyObserver = new MutationObserver((records) => {
      if (mutating) return
      for (const rec of records) {
        for (const node of rec.addedNodes) {
          if (node.nodeType !== 1) continue
          if (isDialogElement(node)) {
            upgradeDialog(node)
          } else if (typeof node.querySelectorAll === 'function') {
            const nested = node.querySelectorAll('dialog')
            if (nested.length > 0) {
              for (const dlg of nested) upgradeDialog(dlg)
            }
          }
        }
      }
    })
    bodyObserver.observe(document.body, { childList: true, subtree: true })
  }

  function boot() {
    upgradeAll(document)
    startObserver()
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true })
  } else {
    boot()
  }

  window.warpDialogsUx = {
    upgradeDialog,
    upgradeAll,
  }
})()
