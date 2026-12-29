/* WarpDrive61 — Lightweight UX Ergonomics & Micro-Interaction Polish
 * Zero bloat, zero global pollution, strictly preserves all existing IDs,
 * event handlers, polling logic, and Playwright test contracts.
 */
(() => {
  'use strict';

  if (window.__warpUiPolishInit) return;
  window.__warpUiPolishInit = true;

  const DARK_THEMES = new Set(['mint', 'iris', 'ember']);
  const LIGHT_THEMES = new Set(['paper', 'sage', 'clay']);
  const LAST_DARK_KEY = 'warpLastDark';
  const LAST_LIGHT_KEY = 'warpLastLight';
  const THEME_LABELS = Object.freeze({
    mint: 'Mint',
    iris: 'Iris',
    ember: 'Ember',
    paper: 'Paper',
    sage: 'Sage',
    clay: 'Clay',
  });
  const COPY_SELECTOR = [
    'button.copyCode',
    'button#copySrc',
    'button[data-copy]',
    'button.chatCopyUser',
    'button[title^="Copy" i]',
    'button[aria-label^="Copy" i]',
  ].join(',');

  const copyTimers = new WeakMap();
  let toastTimer = 0;

  function q(id) {
    return document.getElementById(id);
  }

  function safeStorageGet(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function safeStorageSet(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Storage may be blocked in restricted contexts.
    }
  }

  function isLightTheme(name) {
    return LIGHT_THEMES.has(name);
  }

  function rememberCurrentTheme(name) {
    if (DARK_THEMES.has(name)) safeStorageSet(LAST_DARK_KEY, name);
    else if (LIGHT_THEMES.has(name)) safeStorageSet(LAST_LIGHT_KEY, name);
  }

  function showPolishToast(text) {
    let el = q('warpPolishToast');
    if (!el) {
      el = document.createElement('div');
      el.id = 'warpPolishToast';
      el.setAttribute('role', 'status');
      el.setAttribute('aria-live', 'polite');
      el.setAttribute('aria-atomic', 'true');
      document.body.append(el);
    }
    el.textContent = text;
    el.dataset.open = 'true';
    clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      el.dataset.open = 'false';
    }, 1500);
  }

  /* ── 1. Instant "Copied ✓" Tactile Micro-Feedback ── */
  function markCopied(btn) {
    const hasVisibleText = Boolean((btn.textContent || '').trim());
    btn.dataset.copiedKind = hasVisibleText ? 'text' : 'icon';
    btn.dataset.copied = '1';
    const prev = copyTimers.get(btn);
    if (prev) clearTimeout(prev);
    const id = window.setTimeout(() => {
      delete btn.dataset.copied;
      delete btn.dataset.copiedKind;
      copyTimers.delete(btn);
    }, 1400);
    copyTimers.set(btn, id);
  }

  document.addEventListener(
    'click',
    (e) => {
      const target = e.target;
      if (!(target instanceof Element)) return;
      const btn = target.closest(COPY_SELECTOR);
      if (!btn || btn.disabled) return;
      markCopied(btn);
    },
    true
  );

  /* ── 2. Smart Keyboard Ergonomics ── */
  function isEditableElement(el) {
    if (!(el instanceof Element)) return false;
    const tag = el.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (el.isContentEditable) return true;
    return Boolean(el.closest('[contenteditable="true"], [contenteditable=""]'));
  }

  function isElementVisible(el) {
    if (!el || el.hidden) return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function getActiveComposer() {
    if (document.body.classList.contains('working')) {
      const wp = q('workPrompt');
      if (isElementVisible(wp)) return wp;
    }
    const p = q('prompt');
    if (isElementVisible(p)) return p;
    return null;
  }

  function toggleDarkLightTheme() {
    const root = document.documentElement;
    const current = root.dataset.theme || safeStorageGet('warpTheme') || 'mint';
    rememberCurrentTheme(current);

    let next;
    if (isLightTheme(current)) {
      const lastDark = safeStorageGet(LAST_DARK_KEY);
      next = DARK_THEMES.has(lastDark) ? lastDark : 'mint';
    } else {
      const lastLight = safeStorageGet(LAST_LIGHT_KEY);
      next = LIGHT_THEMES.has(lastLight) ? lastLight : 'clay';
    }

    safeStorageSet('warpTheme', next);
    rememberCurrentTheme(next);

    if (typeof window.applyPalette === 'function') {
      window.applyPalette(next);
      if (typeof window.wave === 'function') {
        try {
          window.wave();
        } catch {
          // Non-fatal if canvas isn't ready yet.
        }
      }
    } else {
      root.classList.add('switchingPalette');
      root.dataset.theme = next;
      requestAnimationFrame(() =>
        requestAnimationFrame(() => root.classList.remove('switchingPalette'))
      );
    }

    const modeLabel = isLightTheme(next) ? 'Light' : 'Dark';
    showPolishToast(`${modeLabel} theme · ${THEME_LABELS[next] || next}`);
  }

  function closeOpenPopoverIfFocused(e) {
    const active = document.activeElement;
    if (!(active instanceof Element)) return false;
    const pop = active.closest('[popover]:popover-open');
    if (!pop || typeof pop.hidePopover !== 'function') return false;
    e.preventDefault();
    pop.hidePopover();
    if (pop.id) {
      const trigger = document.querySelector(`[popovertarget="${CSS.escape(pop.id)}"]`);
      if (trigger instanceof HTMLElement && isElementVisible(trigger)) {
        trigger.focus();
      }
    }
    return true;
  }

  document.addEventListener('keydown', (e) => {
    // Ctrl+Shift+L — toggle remembered Dark ⇄ Light palette
    if (
      e.ctrlKey &&
      e.shiftKey &&
      !e.altKey &&
      !e.metaKey &&
      (e.key === 'L' || e.key === 'l')
    ) {
      e.preventDefault();
      toggleDarkLightTheme();
      return;
    }

    // Esc — cleanly close any open [popover] menu if focus is inside it
    if (e.key === 'Escape') {
      closeOpenPopoverIfFocused(e);
      return;
    }

    // `/` — focus active composer when idle (never hijack typing or dialogs)
    if (
      e.key === '/' &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      !e.shiftKey &&
      !e.isComposing
    ) {
      if (isEditableElement(document.activeElement) || isEditableElement(e.target)) return;
      if (document.querySelector('dialog[open], [popover]:popover-open')) return;
      const composer = getActiveComposer();
      if (!composer || composer.disabled) return;
      e.preventDefault();
      composer.focus({ preventScroll: false });
    }
  });

  // Track user palette selections made via the palette dialog too
  document.addEventListener('click', (e) => {
    const target = e.target;
    if (!(target instanceof Element)) return;
    const choice = target.closest('[data-theme-choice]');
    if (choice && choice.dataset.themeChoice) {
      rememberCurrentTheme(choice.dataset.themeChoice);
    }
  });

  /* ── 3. Header Scroll Hairline (data-scrolled="true") ── */
  let scrollRaf = 0;

  function syncHeaderScroll() {
    const header = document.querySelector('main > header');
    if (!header) return;
    const isWork = document.body.classList.contains('working');
    const feed = isWork ? q('workFeed') : q('feed');
    const scrolled = Boolean(feed && isElementVisible(feed) && feed.scrollTop > 12);
    if (scrolled) header.dataset.scrolled = 'true';
    else delete header.dataset.scrolled;
  }

  function scheduleHeaderSync() {
    if (scrollRaf) return;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      syncHeaderScroll();
    });
  }

  function bindScrollListeners() {
    for (const id of ['feed', 'workFeed']) {
      const el = q(id);
      if (el && !el.dataset.polishScrollBound) {
        el.dataset.polishScrollBound = '1';
        el.addEventListener('scroll', scheduleHeaderSync, { passive: true });
      }
    }
    syncHeaderScroll();
  }

  /* ── 4. Live Telemetry Tabular Attribute Sync ── */
  function syncSpeedBadgeState() {
    const statusBtn = q('status');
    const badge = q('speedBadge');
    if (!statusBtn || !badge) return;
    const visible = !badge.hidden && Boolean((badge.textContent || '').trim());
    if (visible) statusBtn.dataset.hasSpeed = 'true';
    else delete statusBtn.dataset.hasSpeed;
  }

  function initObservers() {
    rememberCurrentTheme(document.documentElement.dataset.theme || 'mint');
    bindScrollListeners();
    syncSpeedBadgeState();

    // Watch body.working flips so header scroll state stays accurate across modes
    const bodyObs = new MutationObserver(() => {
      bindScrollListeners();
      scheduleHeaderSync();
    });
    bodyObs.observe(document.body, { attributes: true, attributeFilter: ['class'] });

    // Watch #speedBadge updates without interfering with index.html polling
    const badge = q('speedBadge');
    if (badge) {
      const speedObs = new MutationObserver(syncSpeedBadgeState);
      speedObs.observe(badge, {
        attributes: true,
        attributeFilter: ['hidden'],
        childList: true,
        characterData: true,
        subtree: true,
      });
    }

    // Re-bind if #workFeed is mounted dynamically after DOMContentLoaded
    const main = document.querySelector('main');
    if (main) {
      const mainObs = new MutationObserver(() => bindScrollListeners());
      mainObs.observe(main, { childList: true, subtree: true });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initObservers, { once: true });
  } else {
    initObservers();
  }

  window.__warpUiPolish = Object.freeze({
    syncHeaderScroll,
    toggleDarkLightTheme,
    version: '1.0.0',
  });
})();
