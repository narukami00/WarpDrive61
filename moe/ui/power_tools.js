(() => {
  'use strict';

  const ALERTS_KEY = 'warpAlerts';
  const DEFAULT_ALERTS = Object.freeze({ sound: true, desktop: false });
  const MIB = 1024 * 1024;
  const q = (id) => document.getElementById(id);

  /* =========================================================================
   * 1. Completion & Approval Alerts (window.warpAlerts)
   * ========================================================================= */
  function readAlerts() {
    try {
      const raw = localStorage.getItem(ALERTS_KEY);
      if (!raw) return { ...DEFAULT_ALERTS };
      const parsed = JSON.parse(raw);
      return {
        sound: typeof parsed?.sound === 'boolean' ? parsed.sound : DEFAULT_ALERTS.sound,
        desktop: typeof parsed?.desktop === 'boolean' ? parsed.desktop : DEFAULT_ALERTS.desktop,
      };
    } catch {
      return { ...DEFAULT_ALERTS };
    }
  }

  let alertPrefs = readAlerts();
  let audioCtx = null;

  function saveAlerts(next) {
    alertPrefs = {
      sound: Boolean(next.sound),
      desktop: Boolean(next.desktop),
    };
    try {
      localStorage.setItem(ALERTS_KEY, JSON.stringify(alertPrefs));
    } catch {
      // Storage may be unavailable in restricted contexts.
    }
    syncAlertControls();
    return { ...alertPrefs };
  }

  function ensureAudioContext() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === 'suspended') {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  function playTone(ctx, freq, startOffset, duration, gainPeak, type = 'sine') {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, ctx.currentTime + startOffset);
    gain.gain.setValueAtTime(0.0001, ctx.currentTime + startOffset);
    gain.gain.exponentialRampToValueAtTime(gainPeak, ctx.currentTime + startOffset + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + startOffset + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(ctx.currentTime + startOffset);
    osc.stop(ctx.currentTime + startOffset + duration + 0.02);
  }

  function playChime(kind) {
    if (!alertPrefs.sound) return;
    const ctx = ensureAudioContext();
    if (!ctx) return;
    try {
      if (kind === 'approval') {
        playTone(ctx, 659.25, 0.0, 0.14, 0.06, 'triangle');
        playTone(ctx, 880.0, 0.11, 0.2, 0.055, 'triangle');
      } else if (kind === 'error') {
        playTone(ctx, 329.63, 0.0, 0.18, 0.055, 'sine');
        playTone(ctx, 261.63, 0.14, 0.24, 0.05, 'sine');
      } else if (kind === 'goal') {
        playTone(ctx, 587.33, 0.0, 0.16, 0.05, 'sine');
        playTone(ctx, 880.0, 0.1, 0.18, 0.048, 'sine');
        playTone(ctx, 1174.66, 0.2, 0.28, 0.04, 'sine');
      } else {
        // 'done' (default)
        playTone(ctx, 523.25, 0.0, 0.18, 0.05, 'sine');
        playTone(ctx, 783.99, 0.11, 0.24, 0.045, 'sine');
      }
    } catch {
      // Ignore Web Audio errors on locked/headless devices.
    }
  }

  async function requestDesktopPermission() {
    if (typeof Notification === 'undefined') return 'unsupported';
    if (Notification.permission === 'granted') return 'granted';
    if (Notification.permission === 'denied') return 'denied';
    try {
      return await Notification.requestPermission();
    } catch {
      return 'denied';
    }
  }

  function showDesktopNotification(title, body, kind) {
    if (!alertPrefs.desktop || !document.hidden) return false;
    if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return false;
    try {
      new Notification(String(title || 'WarpDrive61'), {
        body: body ? String(body) : '',
        tag: `warp-${kind || 'done'}`,
      });
      return true;
    } catch {
      return false;
    }
  }

  function notify(kind = 'done', title = 'WarpDrive61', body = '') {
    playChime(kind);
    const showedDesktop = showDesktopNotification(title, body, kind);
    document.dispatchEvent(
      new CustomEvent('warp:alert', { detail: { kind, title, body, desktop: showedDesktop } })
    );
    return { sound: alertPrefs.sound, desktop: showedDesktop };
  }

  const warpAlerts = {
    get: () => ({ ...alertPrefs }),
    set: (partial = {}) => saveAlerts({ ...alertPrefs, ...partial }),
    toggleSound: () => saveAlerts({ ...alertPrefs, sound: !alertPrefs.sound }),
    async toggleDesktop() {
      if (alertPrefs.desktop) {
        return saveAlerts({ ...alertPrefs, desktop: false });
      }
      const perm = await requestDesktopPermission();
      return saveAlerts({ ...alertPrefs, desktop: perm === 'granted' });
    },
    requestDesktopPermission,
    playChime,
    notify,
  };
  window.warpAlerts = warpAlerts;

  function makeBellSvg(enabled) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    const bell = document.createElementNS(ns, 'path');
    bell.setAttribute('d', 'M18 8a6 6 0 1 0-12 0c0 7-3 9-3 9h18s-3-2-3-9');
    const clapper = document.createElementNS(ns, 'path');
    clapper.setAttribute('d', 'M13.73 21a2 2 0 0 1-3.46 0');
    svg.append(bell, clapper);
    if (!enabled) {
      const slash = document.createElementNS(ns, 'path');
      slash.setAttribute('d', 'M3 3l18 18');
      svg.append(slash);
    }
    return svg;
  }

  function syncAlertControls() {
    const iconBtn = q('alertToggleButton');
    if (iconBtn) {
      iconBtn.dataset.sound = String(alertPrefs.sound);
      iconBtn.setAttribute('aria-pressed', String(alertPrefs.sound));
      iconBtn.title = alertPrefs.sound ? 'Mute alert chime' : 'Enable alert chime';
      iconBtn.setAttribute('aria-label', iconBtn.title);
      iconBtn.replaceChildren(makeBellSvg(alertPrefs.sound));
    }
    const soundCheck = q('warpAlertSoundToggle');
    if (soundCheck) soundCheck.checked = alertPrefs.sound;
    const desktopCheck = q('warpAlertDesktopToggle');
    if (desktopCheck) desktopCheck.checked = alertPrefs.desktop;
  }

  function injectAlertControls() {
    const actions = q('workspaceActions');
    if (actions && !q('alertToggleButton')) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = 'alertToggleButton';
      btn.addEventListener('click', () => {
        warpAlerts.toggleSound();
      });
      actions.append(btn);
    }

    const prefs = q('preferences');
    if (prefs && !q('warpAlertsPrefSection')) {
      const heading = document.createElement('h3');
      heading.id = 'warpAlertsPrefSection';
      heading.textContent = 'Alerts';

      const soundRow = document.createElement('label');
      soundRow.className = 'warpAlertRow';
      const soundLabel = document.createElement('span');
      soundLabel.textContent = 'Sound chime on done / approval';
      const soundInput = document.createElement('input');
      soundInput.type = 'checkbox';
      soundInput.id = 'warpAlertSoundToggle';
      soundInput.addEventListener('change', () => {
        warpAlerts.set({ sound: soundInput.checked });
      });
      soundRow.append(soundLabel, soundInput);

      const desktopRow = document.createElement('label');
      desktopRow.className = 'warpAlertRow';
      const desktopLabel = document.createElement('span');
      desktopLabel.textContent = 'Desktop notifications when tab is hidden';
      const desktopInput = document.createElement('input');
      desktopInput.type = 'checkbox';
      desktopInput.id = 'warpAlertDesktopToggle';
      desktopInput.addEventListener('change', async () => {
        if (desktopInput.checked) {
          const perm = await requestDesktopPermission();
          warpAlerts.set({ desktop: perm === 'granted' });
        } else {
          warpAlerts.set({ desktop: false });
        }
      });
      desktopRow.append(desktopLabel, desktopInput);

      prefs.append(heading, soundRow, desktopRow);
    }

    syncAlertControls();
  }

  /* =========================================================================
   * 2. SSD Prefix Cache Panel inside #engineDialog
   * ========================================================================= */
  function formatBytesMiB(bytes) {
    const val = Number(bytes || 0) / MIB;
    if (val >= 1024) return `${(val / 1024).toFixed(2)} GiB`;
    if (val >= 100) return `${Math.round(val)} MiB`;
    return `${val.toFixed(1)} MiB`;
  }

  function formatTokens(n) {
    return `${Number(n || 0).toLocaleString()} tok`;
  }

  async function callCacheApi(action, body = {}) {
    if (typeof window.__warpAsk !== 'function') {
      const err = new Error('unavailable');
      err.code = 'UNAVAILABLE';
      throw err;
    }
    return await window.__warpAsk(action, body);
  }

  function ensureCacheSection() {
    const dialog = q('engineDialog');
    if (!dialog) return null;
    let section = q('ssdCacheSection');
    if (section) return section;

    section = document.createElement('details');
    section.id = 'ssdCacheSection';

    const summary = document.createElement('summary');
    summary.textContent = 'SSD prefix cache slots';

    const meta = document.createElement('div');
    meta.id = 'ssdCacheMeta';

    const list = document.createElement('div');
    list.id = 'ssdCacheList';

    section.append(summary, meta, list);

    const logEl = q('engineLog');
    const logDetails = logEl ? logEl.closest('details') : null;
    if (logDetails && logDetails.parentNode) {
      logDetails.parentNode.insertBefore(section, logDetails);
    } else {
      const form = q('engineForm') || dialog;
      const footer = form.querySelector('footer');
      if (footer && footer.parentNode) {
        footer.parentNode.insertBefore(section, footer);
      } else {
        form.append(section);
      }
    }

    section.addEventListener('toggle', () => {
      if (section.open) refreshCacheSlots();
    });

    return section;
  }

  function renderCacheData(data) {
    const section = q('ssdCacheSection');
    const meta = q('ssdCacheMeta');
    const list = q('ssdCacheList');
    if (!section || !meta || !list) return;

    section.hidden = false;
    meta.replaceChildren();
    list.replaceChildren();

    const slots = Array.isArray(data?.slots) ? data.slots : [];
    const totalBytes = Number(data?.totalBytes || 0);
    const limitMiB = Number(data?.limitMiB ?? 4096);
    const limitBytes = limitMiB * MIB;

    const metaText = document.createElement('span');
    metaText.className = 'ssdCacheMetaText';
    metaText.textContent = `${slots.length} slot${slots.length === 1 ? '' : 's'} · ${formatBytesMiB(totalBytes)} / ${formatBytesMiB(limitBytes)}`;

    const refreshBtn = document.createElement('button');
    refreshBtn.type = 'button';
    refreshBtn.className = 'ssdCacheRefresh';
    refreshBtn.textContent = 'Refresh';
    refreshBtn.addEventListener('click', () => refreshCacheSlots());

    meta.append(metaText, refreshBtn);
    if (data?.budgetsMiB?.length) {
      const label = document.createElement('label');
      label.className = 'ssdCacheBudget';
      const select = document.createElement('select');
      select.id = 'ssdCacheLimit';
      select.className = 'ssdCacheRefresh';
      for (const mib of data.budgetsMiB) {
        const option = new Option(`${mib / 1024} GiB`, String(mib));
        option.disabled = mib * MIB < totalBytes && mib !== limitMiB;
        select.add(option);
      }
      select.value = String(limitMiB);
      select.addEventListener('change', async () => {
        select.disabled = true;
        try {
          renderCacheData(await callCacheApi('cache_budget', { mib: Number(select.value) }));
        } catch (err) {
          select.value = String(limitMiB);
          select.disabled = false;
          showCacheError(err?.message || 'Could not update the cache budget');
        }
      });
      label.append('SSD limit ', select);
      const hint = document.createElement('span');
      hint.textContent = 'Applies on the next save. Allow about 2.2 GiB per 100K project.';
      label.append(hint);
      meta.append(label);
    } else if (Array.isArray(data?.budgetsMiB)) {
      const hint = document.createElement('span');
      hint.textContent = 'Limit set by WARP_Q4_CACHE_MIB';
      meta.append(hint);
    }

    if (slots.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'ssdCacheEmpty';
      empty.textContent = 'No cached prefix slots on disk yet.';
      list.append(empty);
      return;
    }

    for (const slot of slots) {
      const row = document.createElement('div');
      row.className = slot.pinned ? 'ssdCacheRow pinned' : 'ssdCacheRow';
      row.dataset.slot = String(slot.slot);

      const info = document.createElement('div');
      info.className = 'ssdCacheInfo';

      const primary = document.createElement('div');
      primary.className = 'ssdCachePrimary';
      const kindLabel = slot.shared ? 'Shared' : 'Session';
      primary.textContent = `Slot ${slot.slot} · ${formatTokens(slot.tokens)} · ${formatBytesMiB(slot.totalBytes)} · ${kindLabel}`;

      const badges = document.createElement('div');
      badges.className = 'ssdCacheBadges';

      const kindBadge = document.createElement('span');
      kindBadge.className = slot.shared ? 'ssdCacheBadge shared' : 'ssdCacheBadge';
      kindBadge.textContent = kindLabel;
      badges.append(kindBadge);

      if (slot.pinned) {
        const pinBadge = document.createElement('span');
        pinBadge.className = 'ssdCacheBadge pinned';
        pinBadge.textContent = 'Pinned';
        badges.append(pinBadge);
      }

      if (slot.hasPrev) {
        const prevBadge = document.createElement('span');
        prevBadge.className = 'ssdCacheBadge';
        prevBadge.textContent = 'Prev';
        badges.append(prevBadge);
      }

      if (slot.tagPrefix) {
        const tagBadge = document.createElement('span');
        tagBadge.className = 'ssdCacheBadge';
        tagBadge.textContent = String(slot.tagPrefix);
        badges.append(tagBadge);
      }

      info.append(primary, badges);

      const actions = document.createElement('div');
      actions.className = 'ssdCacheActions';

      const pinBtn = document.createElement('button');
      pinBtn.type = 'button';
      pinBtn.className = 'ssdPinBtn';
      pinBtn.setAttribute('aria-pressed', String(Boolean(slot.pinned)));
      pinBtn.textContent = slot.pinned ? 'Unpin' : 'Pin';
      pinBtn.addEventListener('click', async () => {
        pinBtn.disabled = true;
        try {
          const next = await callCacheApi('cache_pin', {
            slot: slot.slot,
            pinned: !slot.pinned,
          });
          renderCacheData(next);
        } catch (err) {
          showCacheError(err?.message || 'Failed to update pin state');
          pinBtn.disabled = false;
        }
      });

      const evictBtn = document.createElement('button');
      evictBtn.type = 'button';
      evictBtn.className = 'ssdEvictBtn';
      evictBtn.textContent = 'Clear';
      evictBtn.addEventListener('click', async () => {
        evictBtn.disabled = true;
        try {
          const next = await callCacheApi('cache_evict', { slot: slot.slot });
          renderCacheData(next);
        } catch (err) {
          showCacheError(err?.message || 'Failed to clear slot');
          evictBtn.disabled = false;
        }
      });

      actions.append(pinBtn, evictBtn);
      row.append(info, actions);
      list.append(row);
    }
  }

  function showCacheError(message) {
    const list = q('ssdCacheList');
    if (!list) return;
    const prev = list.querySelector('.ssdCacheError');
    if (prev) prev.remove();
    const errEl = document.createElement('div');
    errEl.className = 'ssdCacheError';
    errEl.textContent = String(message || 'Unable to load SSD prefix cache slots');
    list.prepend(errEl);
  }

  async function refreshCacheSlots() {
    const section = ensureCacheSection();
    if (!section) return;
    if (typeof window.__warpAsk !== 'function') {
      section.hidden = true;
      return;
    }
    try {
      const data = await callCacheApi('cache_slots', {});
      renderCacheData(data);
    } catch (err) {
      const msg = String(err?.message || '');
      if (err?.code === 'UNAVAILABLE' || /404|not found|unknown/i.test(msg)) {
        section.hidden = true;
        return;
      }
      section.hidden = false;
      showCacheError(msg || 'Failed to inspect SSD prefix cache');
    }
  }

  function bindEngineDialog() {
    const dialog = q('engineDialog');
    if (!dialog) return;
    ensureCacheSection();
    const obs = new MutationObserver(() => {
      if (dialog.open) {
        refreshCacheSlots();
      }
    });
    obs.observe(dialog, { attributes: true, attributeFilter: ['open'] });
    if (dialog.open) refreshCacheSlots();
  }

  /* =========================================================================
   * 3. Extended Global Command Palette (Ctrl+K)
   * ========================================================================= */
  function setReasoningBudget(budget, label) {
    document.dispatchEvent(
      new CustomEvent('warp:reasoning', { detail: { budget, label } })
    );
    if (typeof window.__warpSetReasoning === 'function') {
      window.__warpSetReasoning(budget);
      return;
    }
    // Best-effort fallback against existing DOM controls
    const select =
      q('reasoningSelect') ||
      q('thinkingBudget') ||
      q('chatThinking') ||
      document.querySelector('select[data-reasoning]');
    if (select) {
      const value = String(budget);
      if (Array.from(select.options || []).some((o) => o.value === value)) {
        select.value = value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
      }
    }
    const toggle = q('thinkToggle') || q('reasoningToggle');
    if (toggle && 'checked' in toggle) {
      toggle.checked = budget > 0;
      toggle.dispatchEvent(new Event('change', { bubbles: true }));
    }
  }

  function triggerByIds(ids, customEventName) {
    for (const id of ids) {
      const el = q(id);
      if (el && !el.hidden && !el.disabled) {
        el.click();
        return true;
      }
    }
    if (customEventName) {
      document.dispatchEvent(new CustomEvent(customEventName));
    }
    return false;
  }

  const powerCommands = [
    { label: 'Reasoning: Off', run: () => setReasoningBudget(0, 'Off') },
    { label: 'Reasoning: Low (512)', run: () => setReasoningBudget(512, 'Low') },
    { label: 'Reasoning: Medium (2048)', run: () => setReasoningBudget(2048, 'Medium') },
    { label: 'Reasoning: High (4096)', run: () => setReasoningBudget(4096, 'High') },
    { label: 'Reasoning: Max (8192)', run: () => setReasoningBudget(8192, 'Max') },
    {
      label: 'Session: Compact context now',
      run: () => triggerByIds(['compactBtn', 'compactButton', 'compactContext'], 'warp:compact'),
    },
    {
      label: 'Session: Distill memory to WARP.md',
      run: () => triggerByIds(['distillMemoryBtn', 'distillBtn', 'memoryDistill'], 'warp:distill-memory'),
    },
    {
      label: 'Session: Golden snapshots & visual diff',
      run: () => triggerByIds(['goldenSnapBtn', 'snapshotsBtn', 'openSnapshots'], 'warp:snapshots'),
    },
    {
      label: 'Engine: Inspect SSD prefix cache & logs',
      run: () => {
        const dialog = q('engineDialog');
        const openBtn = q('engineOpen');
        if (openBtn && (!dialog || !dialog.open)) {
          openBtn.click();
        } else if (dialog && !dialog.open && typeof dialog.showModal === 'function') {
          dialog.showModal();
        }
        const section = ensureCacheSection();
        if (section) {
          section.hidden = false;
          section.open = true;
          refreshCacheSlots();
          section.scrollIntoView?.({ block: 'nearest' });
        }
      },
    },
    {
      label: 'Work: New empty sandbox',
      run: () => {
        if (!document.body.classList.contains('working')) q('workMode')?.click();
        triggerByIds(['newSandboxBtn', 'newSandbox', 'emptySandbox'], 'warp:new-sandbox');
      },
    },
    {
      label: 'Work: Open Goal & Milestone Map',
      run: () => {
        if (!document.body.classList.contains('working')) q('workMode')?.click();
        triggerByIds(['goalMapBtn', 'openGoalMap', 'goalLedgerBtn'], 'warp:goal-map');
      },
    },
    {
      label: 'Alerts: Toggle sound chime',
      run: () => warpAlerts.toggleSound(),
    },
    {
      label: () =>
        alertPrefs.desktop
          ? 'Alerts: Disable desktop notifications'
          : 'Alerts: Enable desktop notifications',
      run: () => warpAlerts.toggleDesktop(),
    },
  ];

  powerCommands.register = (label, run) => {
    if (!label || typeof run !== 'function') return;
    powerCommands.push({ label, run });
  };

  window.warpPowerCommands = powerCommands;

  function appendPowerCommands() {
    const dialog = q('commandDialog');
    const search = q('commandSearch');
    const results = q('commandResults');
    if (!dialog || !results) return;

    for (const stale of results.querySelectorAll('.powerCmd')) {
      stale.remove();
    }

    const query = (search?.value || '').trim().toLowerCase();
    for (const entry of powerCommands) {
      const label = typeof entry.label === 'function' ? entry.label() : String(entry.label);
      if (query && !label.toLowerCase().includes(query)) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'powerCmd';
      btn.textContent = label;
      btn.title = label;
      btn.addEventListener('click', () => {
        if (dialog.open && typeof dialog.close === 'function') dialog.close();
        entry.run();
      });
      results.append(btn);
    }
  }

  function bindCommandPalette() {
    const dialog = q('commandDialog');
    const search = q('commandSearch');
    if (!dialog) return;

    const obs = new MutationObserver(() => {
      if (dialog.open) {
        queueMicrotask(appendPowerCommands);
      }
    });
    obs.observe(dialog, { attributes: true, attributeFilter: ['open'] });

    if (search) {
      search.addEventListener('input', () => {
        queueMicrotask(appendPowerCommands);
      });
    }

    if (dialog.open) appendPowerCommands();
  }

  function init() {
    injectAlertControls();
    bindEngineDialog();
    bindCommandPalette();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
