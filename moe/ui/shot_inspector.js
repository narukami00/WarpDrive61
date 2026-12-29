/* WarpDrive61 — Image / Screenshot Inspector & Compare Studio (#shotDialog)
 * Pure vanilla JS, zero external dependencies, XSS-safe DOM construction.
 * Preserves 100% of the legacy #shotDialog IDs and event contracts used by
 * work.js, work_queue_snaps.js, annotator.js, index.html, and chat_visuals.js.
 */
(() => {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const MATTES = ['neutral', 'checker', 'dark', 'light'];
  const MATTE_LABELS = {
    neutral: 'Matte',
    checker: 'Grid',
    dark: 'Dark',
    light: 'Light',
  };
  const ASPECT_MISMATCH_RATIO = 0.12;
  const MIN_ZOOM = 0.5;
  const MAX_ZOOM = 8;
  const NATIVE_MIN_ZOOM = 0.1;
  const NATIVE_MAX_ZOOM = 16;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgIcon(paths, viewBox = '0 0 24 24') {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', viewBox);
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    for (const def of paths) {
      const node = document.createElementNS(SVG_NS, def.tag || 'path');
      for (const [k, v] of Object.entries(def)) {
        if (k === 'tag') continue;
        node.setAttribute(k, String(v));
      }
      svg.append(node);
    }
    return svg;
  }

  const ICONS = {
    close: () => svgIcon([{ d: 'M18 6 6 18' }, { d: 'm6 6 12 12' }]),
    minus: () => svgIcon([{ d: 'M5 12h14' }]),
    plus: () => svgIcon([{ d: 'M12 5v14' }, { d: 'M5 12h14' }]),
    swap: () => svgIcon([
      { d: 'm17 3 4 4-4 4' },
      { d: 'M3 7h18' },
      { d: 'm7 21-4-4 4-4' },
      { d: 'M21 17H3' },
    ]),
    download: () => svgIcon([
      { d: 'M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4' },
      { d: 'm7 10 5 5 5-5' },
      { d: 'M12 15V3' },
    ]),
    check: () => svgIcon([
      { d: 'M20 6 9 17l-5-5' },
    ]),
    grip: () => svgIcon([
      { d: 'm9 7-5 5 5 5' },
      { d: 'm15 7 5 5-5 5' },
    ]),
    split: () => svgIcon([
      { tag: 'rect', x: 3, y: 4, width: 8, height: 16, rx: 1.5 },
      { tag: 'rect', x: 13, y: 4, width: 8, height: 16, rx: 1.5 },
    ]),
    matte: () => svgIcon([
      { tag: 'rect', x: 3, y: 3, width: 18, height: 18, rx: 3 },
      { d: 'M3 12h18' },
      { d: 'M12 3v18' },
    ]),
  };

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function safeFilename(raw) {
    const cleaned = String(raw || 'capture')
      .replace(/[^\p{L}\p{N}._-]+/gu, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 64);
    const base = cleaned || 'capture';
    return /\.(png|jpe?g|webp|gif|svg)$/i.test(base) ? base : `${base}.png`;
  }

  function isSafeImageUrl(url) {
    if (!url || typeof url !== 'string') return false;
    const trimmed = url.trim();
    if (!trimmed) return false;
    if (/^data:image\/(png|jpeg|jpg|webp|gif|svg\+xml);/i.test(trimmed)) return true;
    if (/^blob:/i.test(trimmed)) return true;
    if (trimmed.startsWith('/')) return true;
    try {
      const parsed = new URL(trimmed, location.href);
      return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch {
      return false;
    }
  }

  function computeFit(natW, natH, availW, availH) {
    if (!natW || !natH || availW <= 0 || availH <= 0) {
      return { w: 0, h: 0, scale: 1 };
    }
    const rawScale = Math.min(availW / natW, availH / natH);
    const scale = Math.min(rawScale, 4);
    return {
      w: Math.max(1, natW * scale),
      h: Math.max(1, natH * scale),
      scale,
    };
  }

  let controller = null;

  function mount() {
    if (controller) return controller;
    const dialog = document.getElementById('shotDialog');
    if (!dialog) return null;
    if (dialog.dataset.siMounted === '1') return controller;

    const frame = document.getElementById('shotFrame');
    const compare = document.getElementById('shotCompare');
    const beforeImg = document.getElementById('shotImg');
    const overlay = document.getElementById('shotOverlay');
    const afterImg = document.getElementById('shotAfterImg');
    const titleEl = document.getElementById('shotTitle');
    const metaEl = document.getElementById('shotMeta');
    const strip = document.getElementById('captureStrip');
    const choices = dialog.querySelector('.shotChoices');
    const beforeSel = document.getElementById('shotBefore');
    const afterSel = document.getElementById('shotAfter');
    const slider = dialog.querySelector('.shotSlider');
    const splitInput = document.getElementById('shotSplit');
    const footer = dialog.querySelector('footer');
    const oldEngineTitle = dialog.querySelector('.engineTitle');
    const galleryBtn = document.getElementById('shotAllGalleryBtn');

    if (!frame || !compare || !beforeImg || !overlay || !afterImg || !titleEl || !metaEl || !footer) {
      return null;
    }

    dialog.dataset.siMounted = '1';
    dialog.dataset.customDialog = '1';
    dialog.dataset.siMode = 'single';
    dialog.dataset.siHasPair = 'false';
    dialog.dataset.siPixel = 'false';
    frame.dataset.siMatte = 'neutral';
    frame.dataset.siCanPan = 'false';
    frame.dataset.siPanning = 'false';

    // State
    const state = {
      mode: 'single', // 'single' | 'compare' | 'split'
      hasPair: false,
      zoom: 1,
      minZoom: MIN_ZOOM,
      maxZoom: MAX_ZOOM,
      tx: 0,
      ty: 0,
      fitScale: 1,
      boxW: 0,
      boxH: 0,
      splitBoxW: 0,
      splitBoxH: 0,
      splitPaneW: 0,
      splitPaneH: 0,
      matteIndex: 0,
      pixelated: false,
      metaExpanded: false,
      wasOpen: Boolean(dialog.open),
      lastHasPair: false,
      rafId: 0,
      syncing: false,
      draggingPan: false,
      panStartX: 0,
      panStartY: 0,
      panOriginX: 0,
      panOriginY: 0,
      draggingDivider: false,
      peekingBefore: false,
      lastFocused: null,
      downloadTimer: 0,
    };

    // ---- Build 3-Zone Editorial Shell ----
    const shell = el('div', 'si-shell');

    // Zone 1: Top Header Toolbar
    const header = el('div', 'si-header');
    const heading = el('div', 'si-heading');
    const titleRow = el('div', 'si-title-row');
    const dimsPill = el('span', 'si-dims-pill');
    dimsPill.id = 'shotDims';
    dimsPill.hidden = true;
    titleRow.append(titleEl, dimsPill);

    const metaRow = el('div', 'si-meta-row');
    const metaToggle = el('button', 'si-meta-toggle', 'More');
    metaToggle.type = 'button';
    metaToggle.hidden = true;
    metaToggle.setAttribute('aria-expanded', 'false');
    metaRow.append(metaEl, metaToggle);
    heading.append(titleRow, metaRow);

    // Center Segmented Mode Switcher
    const modesGroup = el('div', 'si-modes');
    modesGroup.setAttribute('role', 'group');
    modesGroup.setAttribute('aria-label', 'View mode');
    const modeButtons = new Map();
    for (const [modeId, label] of [
      ['single', 'Single'],
      ['compare', 'Compare'],
      ['split', 'Side-by-Side'],
    ]) {
      const btn = el('button', 'si-mode-btn', label);
      btn.type = 'button';
      btn.dataset.siMode = modeId;
      btn.setAttribute('aria-pressed', String(modeId === state.mode));
      btn.addEventListener('click', () => setMode(modeId));
      modeButtons.set(modeId, btn);
      modesGroup.append(btn);
    }

    // Right Tool Cluster
    const tools = el('div', 'si-tools');
    const zoomGroup = el('div', 'si-tool-group');
    zoomGroup.setAttribute('role', 'group');
    zoomGroup.setAttribute('aria-label', 'Zoom controls');

    const zoomOutBtn = el('button', 'si-tool-btn');
    zoomOutBtn.type = 'button';
    zoomOutBtn.id = 'shotZoomOut';
    zoomOutBtn.title = 'Zoom out (-)';
    zoomOutBtn.setAttribute('aria-label', 'Zoom out');
    zoomOutBtn.append(ICONS.minus());

    const zoomResetBtn = el('button', 'si-tool-btn', 'Fit');
    zoomResetBtn.type = 'button';
    zoomResetBtn.id = 'shotZoomReset';
    zoomResetBtn.title = 'Reset zoom to Fit (0)';
    zoomResetBtn.setAttribute('aria-label', 'Reset zoom to Fit');

    const zoomInBtn = el('button', 'si-tool-btn');
    zoomInBtn.type = 'button';
    zoomInBtn.id = 'shotZoomIn';
    zoomInBtn.title = 'Zoom in (+)';
    zoomInBtn.setAttribute('aria-label', 'Zoom in');
    zoomInBtn.append(ICONS.plus());

    const zoomNativeBtn = el('button', 'si-tool-btn', '1:1');
    zoomNativeBtn.type = 'button';
    zoomNativeBtn.id = 'shotZoomNative';
    zoomNativeBtn.title = 'Actual native pixels (1)';
    zoomNativeBtn.setAttribute('aria-label', 'Actual size 1:1');

    zoomGroup.append(zoomOutBtn, zoomResetBtn, zoomInBtn, zoomNativeBtn);

    const viewGroup = el('div', 'si-tool-group');
    viewGroup.setAttribute('role', 'group');
    viewGroup.setAttribute('aria-label', 'Display options');

    const pixelBtn = el('button', 'si-tool-btn', 'Px');
    pixelBtn.type = 'button';
    pixelBtn.id = 'shotPixelBtn';
    pixelBtn.title = 'Toggle crisp pixel rendering';
    pixelBtn.setAttribute('aria-pressed', 'false');

    const matteBtn = el('button', 'si-tool-btn');
    matteBtn.type = 'button';
    matteBtn.id = 'shotMatteBtn';
    matteBtn.title = 'Cycle backdrop matte (neutral / checkerboard / dark / light)';
    matteBtn.setAttribute('aria-label', 'Cycle backdrop matte');
    const matteLabel = el('span', '', MATTE_LABELS.neutral);
    matteLabel.id = 'shotMatteLabel';
    matteBtn.append(ICONS.matte(), matteLabel);

    const downloadBtn = el('button', 'si-tool-btn');
    downloadBtn.type = 'button';
    downloadBtn.id = 'shotDownloadBtn';
    downloadBtn.title = 'Download active image';
    downloadBtn.setAttribute('aria-label', 'Download active image');
    downloadBtn.append(ICONS.download());

    viewGroup.append(pixelBtn, matteBtn, downloadBtn);

    const closeBtn = el('button', 'si-close-btn');
    closeBtn.type = 'button';
    closeBtn.setAttribute('data-dismiss', '');
    closeBtn.setAttribute('aria-label', 'Close screenshot');
    closeBtn.title = 'Close (Esc)';
    closeBtn.append(ICONS.close());
    closeBtn.addEventListener('click', (e) => {
      e.preventDefault();
      if (dialog.open) dialog.close('dismiss');
    });

    tools.append(zoomGroup, viewGroup, closeBtn);
    header.append(heading, modesGroup, tools);

    // Zone 2: Stage Enhancements inside #shotFrame
    const dividerHandle = el('div', 'si-divider-handle');
    dividerHandle.id = 'shotDividerHandle';
    dividerHandle.setAttribute('role', 'separator');
    dividerHandle.setAttribute('aria-orientation', 'vertical');
    dividerHandle.setAttribute('aria-label', 'Drag to compare before and after');
    dividerHandle.setAttribute('aria-valuemin', '0');
    dividerHandle.setAttribute('aria-valuemax', '100');
    dividerHandle.setAttribute('aria-valuenow', splitInput ? splitInput.value : '50');
    dividerHandle.tabIndex = 0;
    const dividerLine = el('span', 'si-divider-line');
    const dividerGrip = el('span', 'si-divider-grip');
    dividerGrip.append(ICONS.grip());
    dividerHandle.append(dividerLine, dividerGrip);

    const badgeBefore = el('span', 'si-corner-badge si-corner-badge--before', 'Before');
    const badgeAfter = el('span', 'si-corner-badge si-corner-badge--after', 'After');
    compare.append(dividerHandle, badgeBefore, badgeAfter);

    const aspectHint = el('button', 'si-aspect-hint');
    aspectHint.type = 'button';
    aspectHint.id = 'shotAspectHint';
    aspectHint.hidden = true;
    aspectHint.append(
      ICONS.split(),
      el('span', '', 'Different aspect ratios · Switch to Side-by-Side'),
    );
    aspectHint.addEventListener('click', (e) => {
      e.stopPropagation();
      setMode('split');
    });

    // Side-by-Side twin panes
    const splitView = el('div', 'si-split-view');
    splitView.setAttribute('aria-label', 'Side-by-side comparison');

    function makeSplitPane(kind, labelText) {
      const pane = el('div', 'si-split-pane');
      pane.dataset.pane = kind;
      const canvas = el('div', 'si-split-canvas');
      const img = el('img', 'si-split-img');
      img.id = kind === 'before' ? 'shotSplitBeforeImg' : 'shotSplitAfterImg';
      img.alt = `${labelText} capture`;
      img.draggable = false;
      canvas.append(img);

      const label = el('div', 'si-split-label');
      label.append(el('span', '', labelText));
      const dims = el('span', 'si-split-dims');
      label.append(dims);

      pane.append(canvas, label);
      return { pane, canvas, img, dims };
    }

    const beforePane = makeSplitPane('before', 'Before');
    const afterPane = makeSplitPane('after', 'After');
    splitView.append(beforePane.pane, afterPane.pane);

    frame.append(aspectHint, splitView);

    // Zone 3: Sticky Bottom Dock
    const dock = el('div', 'si-dock');
    const compareBar = el('div', 'si-compare-bar');
    compareBar.hidden = true;

    // Insert Swap button neatly between Before and After labels inside .shotChoices
    let swapBtn = null;
    if (choices) {
      const labels = choices.querySelectorAll('label');
      if (labels.length >= 2) {
        swapBtn = el('button', '');
        swapBtn.type = 'button';
        swapBtn.id = 'shotSwapBtn';
        swapBtn.title = 'Swap Before and After';
        swapBtn.setAttribute('aria-label', 'Swap Before and After');
        swapBtn.append(ICONS.swap());
        labels[0].after(swapBtn);
      }
      if (galleryBtn) compareBar.append(galleryBtn);
      compareBar.append(choices);
    }
    if (slider) compareBar.append(slider);

    const bottomBar = el('div', 'si-bottom-bar');
    if (strip) bottomBar.append(strip);
    const kbdHint = el(
      'span',
      'si-kbd-hint',
      'Wheel zoom · Drag pan · Space peek · ←/→ captures · 0 fit',
    );
    kbdHint.id = 'shotKbdHint';
    kbdHint.setAttribute('aria-hidden', 'true');
    footer.prepend(kbdHint);
    bottomBar.append(footer);
    frame.tabIndex = -1;

    dock.append(compareBar, bottomBar);
    shell.append(header, frame, dock);

    // Remove legacy .engineTitle wrapper after extracting #shotTitle
    if (oldEngineTitle) oldEngineTitle.remove();

    dialog.replaceChildren(shell);

    // ---- Helper Functions ----
    function getActiveImg() {
      if (state.mode === 'compare' || state.mode === 'split') {
        if (state.hasPair && afterImg.getAttribute('src')) return afterImg;
      } else if (state.hasPair && afterImg.getAttribute('src')) {
        return afterImg;
      }
      return beforeImg.getAttribute('src') ? beforeImg : afterImg;
    }

    function computeHasPair() {
      const bSrc = beforeImg.getAttribute('src') || '';
      const aSrc = afterImg.getAttribute('src') || '';
      return Boolean(!overlay.hidden && bSrc && aSrc && bSrc !== aSrc);
    }

    function getStagePad() {
      return window.innerWidth <= 900 ? 14 : 24;
    }

    function getSplitValue() {
      const raw = Number(splitInput ? splitInput.value : 50);
      return Number.isFinite(raw) ? clamp(raw, 0, 100) : 50;
    }

    function applySplit(pct) {
      const value = clamp(Number(pct) || 0, 0, 100);
      compare.style.setProperty('--split', `${value}%`);
      if (state.hasPair) {
        // Left (0..value%) = Before (#shotImg), Right (value%..100%) = After (#shotOverlay)
        overlay.style.clipPath = state.mode === 'compare' ? `inset(0 0 0 ${value}%)` : 'none';
      }
      dividerHandle.setAttribute('aria-valuenow', String(Math.round(value)));
    }

    function setPeekBefore(active) {
      const next = Boolean(active && dialog.open && state.hasPair && (state.mode === 'single' || state.mode === 'compare'));
      if (state.peekingBefore === next) return;
      state.peekingBefore = next;
      if (next) {
        dialog.dataset.siPeek = 'true';
      } else {
        delete dialog.dataset.siPeek;
      }
    }

    function updateDimsReadout() {
      const active = getActiveImg();
      const nw = active?.naturalWidth || 0;
      const nh = active?.naturalHeight || 0;
      if (nw > 0 && nh > 0) {
        dimsPill.textContent = `${nw} × ${nh}`;
        dimsPill.hidden = false;
      } else {
        dimsPill.hidden = true;
      }
      if (beforeImg.naturalWidth && beforeImg.naturalHeight) {
        beforePane.dims.textContent = `${beforeImg.naturalWidth}×${beforeImg.naturalHeight}`;
      } else {
        beforePane.dims.textContent = '';
      }
      if (afterImg.naturalWidth && afterImg.naturalHeight) {
        afterPane.dims.textContent = `${afterImg.naturalWidth}×${afterImg.naturalHeight}`;
      } else {
        afterPane.dims.textContent = '';
      }
    }

    function updateMetaOverflow() {
      const text = (metaEl.textContent || '').trim();
      if (!text) {
        metaToggle.hidden = true;
        state.metaExpanded = false;
        header.classList.remove('si-meta-expanded');
        metaToggle.setAttribute('aria-expanded', 'false');
        return;
      }
      if (state.metaExpanded) {
        metaToggle.hidden = false;
        metaToggle.textContent = 'Less';
        metaToggle.setAttribute('aria-expanded', 'true');
        return;
      }
      const multiLine = text.includes('\n');
      const overflows = metaEl.scrollWidth > metaEl.clientWidth + 1;
      metaToggle.hidden = !(multiLine || overflows);
      metaToggle.textContent = 'More';
      metaToggle.setAttribute('aria-expanded', 'false');
    }

    function updateZoomReadout() {
      if (Math.abs(state.zoom - 1) < 0.015) {
        zoomResetBtn.textContent = 'Fit';
      } else {
        const effPct = Math.round(state.fitScale * state.zoom * 100);
        zoomResetBtn.textContent = `${Math.max(1, effPct)}%`;
      }
      zoomOutBtn.disabled = state.zoom <= state.minZoom + 0.005;
      zoomInBtn.disabled = state.zoom >= state.maxZoom - 0.005;
    }

    function getPanContainer() {
      if (state.mode === 'split') {
        return {
          cw: state.splitPaneW || beforePane.pane.clientWidth,
          ch: state.splitPaneH || beforePane.pane.clientHeight,
          bw: state.splitBoxW,
          bh: state.splitBoxH,
        };
      }
      return {
        cw: frame.clientWidth,
        ch: frame.clientHeight,
        bw: state.boxW,
        bh: state.boxH,
      };
    }

    function clampPan(tx, ty, zoom = state.zoom) {
      const { cw, ch, bw, bh } = getPanContainer();
      const sw = bw * zoom;
      const sh = bh * zoom;
      const slack = 24;
      const maxTx = sw > cw ? (sw - cw) / 2 + slack : 0;
      const maxTy = sh > ch ? (sh - ch) / 2 + slack : 0;
      return {
        tx: clamp(tx, -maxTx, maxTx),
        ty: clamp(ty, -maxTy, maxTy),
      };
    }

    function isPannable() {
      const { cw, ch, bw, bh } = getPanContainer();
      return bw * state.zoom > cw + 1 || bh * state.zoom > ch + 1;
    }

    function applyTransform() {
      const clamped = clampPan(state.tx, state.ty, state.zoom);
      state.tx = clamped.tx;
      state.ty = clamped.ty;
      dialog.style.setProperty('--si-zoom', String(Math.max(0.25, state.zoom)));
      const transform = `translate3d(${state.tx.toFixed(2)}px, ${state.ty.toFixed(2)}px, 0) scale(${state.zoom.toFixed(4)})`;
      compare.style.transform = transform;
      beforePane.canvas.style.transform = transform;
      afterPane.canvas.style.transform = transform;
      frame.dataset.siCanPan = isPannable() ? 'true' : 'false';
      updateZoomReadout();
    }

    function mirrorSplitSources() {
      const bSrc = beforeImg.getAttribute('src') || '';
      const aSrc = afterImg.getAttribute('src') || '';
      if (bSrc && beforePane.img.getAttribute('src') !== bSrc) {
        beforePane.img.src = bSrc;
      }
      if (aSrc && afterPane.img.getAttribute('src') !== aSrc) {
        afterPane.img.src = aSrc;
      }
    }

    function updateAspectHint() {
      if (!state.hasPair) {
        aspectHint.hidden = true;
        return;
      }
      const w1 = beforeImg.naturalWidth;
      const h1 = beforeImg.naturalHeight;
      const w2 = afterImg.naturalWidth;
      const h2 = afterImg.naturalHeight;
      if (!w1 || !h1 || !w2 || !h2) {
        aspectHint.hidden = true;
        return;
      }
      const r1 = w1 / h1;
      const r2 = w2 / h2;
      const mismatch = Math.abs(r1 - r2) / Math.max(r1, r2) > ASPECT_MISMATCH_RATIO;
      aspectHint.hidden = !mismatch;
    }

    function layout() {
      if (!dialog.open) return;
      const stageW = frame.clientWidth;
      const stageH = frame.clientHeight;
      if (stageW <= 0 || stageH <= 0) return;

      const pad = getStagePad();
      const availW = Math.max(40, stageW - pad * 2);
      const availH = Math.max(40, stageH - pad * 2);

      const w1 = beforeImg.naturalWidth;
      const h1 = beforeImg.naturalHeight;
      const w2 = afterImg.naturalWidth;
      const h2 = afterImg.naturalHeight;

      if (state.mode === 'split') {
        mirrorSplitSources();
        const panePad = 20;
        const p1W = beforePane.pane.clientWidth;
        const p1H = beforePane.pane.clientHeight;
        const p2W = afterPane.pane.clientWidth;
        const p2H = afterPane.pane.clientHeight;
        const fitB = computeFit(w1, h1, Math.max(40, p1W - panePad * 2), Math.max(40, p1H - panePad * 2));
        const fitA = computeFit(w2, h2, Math.max(40, p2W - panePad * 2), Math.max(40, p2H - panePad * 2));
        beforePane.canvas.style.width = `${fitB.w}px`;
        beforePane.canvas.style.height = `${fitB.h}px`;
        afterPane.canvas.style.width = `${fitA.w}px`;
        afterPane.canvas.style.height = `${fitA.h}px`;
        state.splitPaneW = Math.max(p1W, p2W);
        state.splitPaneH = Math.max(p1H, p2H);
        state.splitBoxW = Math.max(fitB.w, fitA.w);
        state.splitBoxH = Math.max(fitB.h, fitA.h);
        state.fitScale = fitA.w ? fitA.scale : fitB.scale;
      } else if (state.mode === 'compare' && state.hasPair) {
        const fit1 = computeFit(w1, h1, availW, availH);
        const fit2 = computeFit(w2, h2, availW, availH);
        const hasBoth = Boolean(w1 && h1 && w2 && h2);
        const mismatch = hasBoth
          ? Math.abs(w1 / h1 - w2 / h2) / Math.max(w1 / h1, w2 / h2) > ASPECT_MISMATCH_RATIO
          : false;
        let boxW;
        let boxH;
        if (mismatch) {
          boxW = Math.min(availW, Math.max(fit1.w, fit2.w));
          boxH = Math.min(availH, Math.max(fit1.h, fit2.h));
        } else if (fit2.w > 0) {
          boxW = fit2.w;
          boxH = fit2.h;
        } else {
          boxW = fit1.w;
          boxH = fit1.h;
        }
        if (boxW > 0 && boxH > 0) {
          compare.style.width = `${boxW}px`;
          compare.style.height = `${boxH}px`;
        }
        state.boxW = boxW;
        state.boxH = boxH;
        state.fitScale = fit2.w ? fit2.scale : fit1.scale;
        applySplit(getSplitValue());
      } else {
        const active = getActiveImg();
        const nw = active?.naturalWidth || 0;
        const nh = active?.naturalHeight || 0;
        const fit = computeFit(nw, nh, availW, availH);
        if (fit.w > 0 && fit.h > 0) {
          compare.style.width = `${fit.w}px`;
          compare.style.height = `${fit.h}px`;
        }
        state.boxW = fit.w;
        state.boxH = fit.h;
        state.fitScale = fit.scale;
        if (state.hasPair) {
          overlay.style.clipPath = 'none';
        }
      }

      updateDimsReadout();
      updateAspectHint();
      updateMetaOverflow();
      applyTransform();
    }

    function scheduleLayout() {
      if (state.rafId) return;
      state.rafId = requestAnimationFrame(() => {
        state.rafId = 0;
        layout();
      });
    }

    function updateChromeVisibility() {
      dialog.dataset.siHasPair = String(state.hasPair);
      dialog.dataset.siMode = state.mode;
      modesGroup.hidden = !state.hasPair;
      for (const [id, btn] of modeButtons.entries()) {
        btn.setAttribute('aria-pressed', String(id === state.mode));
      }
      const choicesVisible = choices ? !choices.hidden : false;
      const sliderVisible = slider ? !slider.hidden : false;
      const galleryVisible = Boolean(document.getElementById('shotAllGalleryBtn') && choicesVisible);
      compareBar.hidden = !(choicesVisible || sliderVisible || galleryVisible);
      if (slider) {
        slider.style.visibility = state.mode === 'compare' && state.hasPair ? '' : 'hidden';
      }
      if (swapBtn && beforeSel && afterSel) {
        swapBtn.disabled = beforeSel.value === afterSel.value;
      }
      const dlSrc = getActiveImg()?.getAttribute('src') || '';
      downloadBtn.disabled = !isSafeImageUrl(dlSrc);
    }

    function resetView() {
      state.zoom = 1;
      state.minZoom = MIN_ZOOM;
      state.maxZoom = MAX_ZOOM;
      state.tx = 0;
      state.ty = 0;
      applyTransform();
    }

    function setMode(nextMode) {
      let target = nextMode;
      if (!['single', 'compare', 'split'].includes(target)) target = 'single';
      if (!state.hasPair && target !== 'single') target = 'single';
      const changed = state.mode !== target;
      state.mode = target;
      if (target === 'split') setPeekBefore(false);
      updateChromeVisibility();
      if (changed) {
        state.zoom = 1;
        state.minZoom = MIN_ZOOM;
        state.maxZoom = MAX_ZOOM;
        state.tx = 0;
        state.ty = 0;
      }
      layout();
    }

    function setZoom(nextZoom, anchorX = 0, anchorY = 0) {
      const oldZoom = state.zoom;
      const clampedZoom = clamp(nextZoom, state.minZoom, state.maxZoom);
      if (Math.abs(clampedZoom - oldZoom) < 0.0005) return;
      const u = (anchorX - state.tx) / oldZoom;
      const v = (anchorY - state.ty) / oldZoom;
      state.zoom = clampedZoom;
      state.tx = anchorX - u * clampedZoom;
      state.ty = anchorY - v * clampedZoom;
      applyTransform();
    }

    function zoomBy(factor, anchorX = 0, anchorY = 0) {
      state.minZoom = Math.min(state.minZoom, MIN_ZOOM);
      state.maxZoom = Math.max(state.maxZoom, MAX_ZOOM);
      setZoom(state.zoom * factor, anchorX, anchorY);
    }

    function setNative1to1() {
      if (!state.fitScale || state.fitScale <= 0) return;
      const target = clamp(1 / state.fitScale, NATIVE_MIN_ZOOM, NATIVE_MAX_ZOOM);
      state.minZoom = Math.min(MIN_ZOOM, target);
      state.maxZoom = Math.max(MAX_ZOOM, target);
      state.zoom = target;
      state.tx = 0;
      state.ty = 0;
      applyTransform();
    }

    function setMatte(matte) {
      const idx = MATTES.indexOf(matte);
      state.matteIndex = idx >= 0 ? idx : 0;
      const active = MATTES[state.matteIndex];
      frame.dataset.siMatte = active;
      matteLabel.textContent = MATTE_LABELS[active] || active;
    }

    function cycleMatte() {
      setMatte(MATTES[(state.matteIndex + 1) % MATTES.length]);
    }

    function togglePixelated() {
      state.pixelated = !state.pixelated;
      dialog.dataset.siPixel = String(state.pixelated);
      pixelBtn.setAttribute('aria-pressed', String(state.pixelated));
    }

    function sync(options = {}) {
      if (state.syncing) return;
      state.syncing = true;
      try {
        // Pull #shotAllGalleryBtn into .si-compare-bar if injected dynamically after mount
        const dynGallery = document.getElementById('shotAllGalleryBtn');
        if (dynGallery && dynGallery.parentElement !== compareBar) {
          compareBar.prepend(dynGallery);
        }

        const nowOpen = Boolean(dialog.open);
        const justOpened = nowOpen && !state.wasOpen;
        state.wasOpen = nowOpen;

        const nextHasPair = computeHasPair();
        const pairChanged = nextHasPair !== state.lastHasPair;
        state.hasPair = nextHasPair;
        state.lastHasPair = nextHasPair;

        if (justOpened) {
          if (document.activeElement && !dialog.contains(document.activeElement)) {
            state.lastFocused = document.activeElement;
          }
          setPeekBefore(false);
          state.metaExpanded = false;
          header.classList.remove('si-meta-expanded');
          state.mode = nextHasPair ? 'compare' : 'single';
          state.zoom = 1;
          state.minZoom = MIN_ZOOM;
          state.maxZoom = MAX_ZOOM;
          state.tx = 0;
          state.ty = 0;
        } else if (options.autoMode !== false && pairChanged) {
          setPeekBefore(false);
          state.mode = nextHasPair ? 'compare' : 'single';
          state.zoom = 1;
          state.minZoom = MIN_ZOOM;
          state.maxZoom = MAX_ZOOM;
          state.tx = 0;
          state.ty = 0;
        } else if (!nextHasPair && state.mode !== 'single') {
          setPeekBefore(false);
          state.mode = 'single';
        } else if (options.reset) {
          setPeekBefore(false);
          state.zoom = 1;
          state.minZoom = MIN_ZOOM;
          state.maxZoom = MAX_ZOOM;
          state.tx = 0;
          state.ty = 0;
        }
        if (!nowOpen) {
          setPeekBefore(false);
        }

        mirrorSplitSources();
        updateChromeVisibility();
        if (nowOpen) {
          layout();
          scheduleLayout();
        }
      } finally {
        state.syncing = false;
      }
    }

    function downloadActiveImage() {
      const img = getActiveImg();
      const src = img?.getAttribute('src') || '';
      if (!isSafeImageUrl(src)) return;
      const a = document.createElement('a');
      a.href = src;
      a.download = safeFilename(titleEl.textContent || 'capture');
      a.rel = 'noopener';
      document.body.append(a);
      a.click();
      a.remove();
      if (state.downloadTimer) clearTimeout(state.downloadTimer);
      downloadBtn.dataset.siFeedback = 'saved';
      downloadBtn.title = 'Downloaded';
      downloadBtn.setAttribute('aria-label', 'Downloaded active image');
      downloadBtn.replaceChildren(ICONS.check());
      state.downloadTimer = window.setTimeout(() => {
        state.downloadTimer = 0;
        delete downloadBtn.dataset.siFeedback;
        downloadBtn.title = 'Download active image';
        downloadBtn.setAttribute('aria-label', 'Download active image');
        downloadBtn.replaceChildren(ICONS.download());
      }, 1400);
    }

    function openSingle(src, opts = {}) {
      if (!isSafeImageUrl(src)) return false;
      if (strip) {
        strip.replaceChildren();
        strip.hidden = true;
      }
      if (choices) choices.hidden = true;
      if (slider) slider.hidden = true;
      overlay.hidden = true;
      titleEl.textContent = opts.title || 'Image preview';
      metaEl.textContent = opts.meta || '';
      beforeImg.src = src;
      if (typeof opts.pixelated === 'boolean' && opts.pixelated !== state.pixelated) {
        togglePixelated();
      }
      if (opts.matte) setMatte(opts.matte);
      if (document.activeElement && !dialog.contains(document.activeElement)) {
        state.lastFocused = document.activeElement;
      }
      if (!dialog.open && typeof dialog.showModal === 'function') {
        dialog.showModal();
      }
      sync({ reset: true });
      return true;
    }

    // ---- Event Wiring ----
    zoomOutBtn.addEventListener('click', () => zoomBy(1 / 1.25));
    zoomInBtn.addEventListener('click', () => zoomBy(1.25));
    zoomResetBtn.addEventListener('click', resetView);
    zoomNativeBtn.addEventListener('click', setNative1to1);
    pixelBtn.addEventListener('click', togglePixelated);
    matteBtn.addEventListener('click', cycleMatte);
    downloadBtn.addEventListener('click', downloadActiveImage);

    metaToggle.addEventListener('click', () => {
      state.metaExpanded = !state.metaExpanded;
      header.classList.toggle('si-meta-expanded', state.metaExpanded);
      updateMetaOverflow();
      scheduleLayout();
    });

    if (swapBtn && beforeSel && afterSel) {
      swapBtn.addEventListener('click', () => {
        const bVal = beforeSel.value;
        const aVal = afterSel.value;
        if (bVal === aVal) return;
        setPeekBefore(false);
        beforeSel.value = aVal;
        afterSel.value = bVal;
        afterSel.dispatchEvent(new Event('change', { bubbles: true }));
        sync();
        applySplit(getSplitValue());
      });
    }

    if (beforeSel) beforeSel.addEventListener('change', () => scheduleLayout());
    if (afterSel) afterSel.addEventListener('change', () => scheduleLayout());
    if (splitInput) {
      splitInput.addEventListener('input', () => applySplit(getSplitValue()));
    }

    // Release peek and restore focus cleanly on dialog close
    dialog.addEventListener('close', () => {
      setPeekBefore(false);
      const returnTarget = state.lastFocused;
      state.lastFocused = null;
      if (!returnTarget || !returnTarget.isConnected || typeof returnTarget.focus !== 'function') return;
      requestAnimationFrame(() => {
        const active = document.activeElement;
        if (active && active !== document.body && !dialog.contains(active)) return;
        try { returnTarget.focus({ preventScroll: true }); } catch {}
      });
    });

    // Backdrop click-to-close (only when clicking outside dialog rectangle)
    dialog.addEventListener('click', (e) => {
      if (e.target !== dialog || !dialog.open) return;
      const rect = dialog.getBoundingClientRect();
      const outside =
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom;
      if (outside) dialog.close();
    });

    // Image load listeners
    beforeImg.addEventListener('load', scheduleLayout);
    afterImg.addEventListener('load', scheduleLayout);
    beforePane.img.addEventListener('load', scheduleLayout);
    afterPane.img.addEventListener('load', scheduleLayout);

    // Wheel zoom toward pointer
    frame.addEventListener('wheel', (e) => {
      if (!dialog.open) return;
      e.preventDefault();
      const rect = frame.getBoundingClientRect();
      let anchorX;
      let anchorY;
      if (state.mode === 'split') {
        const paneRect = e.target.closest?.('.si-split-pane')?.getBoundingClientRect() || rect;
        anchorX = e.clientX - (paneRect.left + paneRect.width / 2);
        anchorY = e.clientY - (paneRect.top + paneRect.height / 2);
      } else {
        anchorX = e.clientX - (rect.left + rect.width / 2);
        anchorY = e.clientY - (rect.top + rect.height / 2);
      }
      const delta = clamp(e.deltaY, -240, 240);
      const factor = Math.exp(-delta * 0.0022);
      state.minZoom = Math.min(state.minZoom, MIN_ZOOM);
      state.maxZoom = Math.max(state.maxZoom, MAX_ZOOM);
      setZoom(state.zoom * factor, anchorX, anchorY);
    }, { passive: false });

    // Double-click toggles Fit <-> 2x
    frame.addEventListener('dblclick', (e) => {
      if (e.target.closest?.('#shotDividerHandle, #shotAspectHint')) return;
      if (Math.abs(state.zoom - 1) < 0.05) {
        const rect = frame.getBoundingClientRect();
        const paneRect = state.mode === 'split'
          ? (e.target.closest?.('.si-split-pane')?.getBoundingClientRect() || rect)
          : rect;
        const ax = e.clientX - (paneRect.left + paneRect.width / 2);
        const ay = e.clientY - (paneRect.top + paneRect.height / 2);
        setZoom(2, ax, ay);
      } else {
        resetView();
      }
    });

    // Pointer pan on stage
    frame.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      if (e.target.closest?.('#shotDividerHandle, #shotAspectHint')) return;
      try { frame.focus({ preventScroll: true }); } catch {}
      if (!isPannable()) return;
      state.draggingPan = true;
      state.panStartX = e.clientX;
      state.panStartY = e.clientY;
      state.panOriginX = state.tx;
      state.panOriginY = state.ty;
      frame.dataset.siPanning = 'true';
      try { frame.setPointerCapture(e.pointerId); } catch {}
    });

    frame.addEventListener('pointermove', (e) => {
      if (!state.draggingPan) return;
      state.tx = state.panOriginX + (e.clientX - state.panStartX);
      state.ty = state.panOriginY + (e.clientY - state.panStartY);
      applyTransform();
    });

    const endPan = (e) => {
      if (!state.draggingPan) return;
      state.draggingPan = false;
      frame.dataset.siPanning = 'false';
      try { frame.releasePointerCapture(e.pointerId); } catch {}
    };
    frame.addEventListener('pointerup', endPan);
    frame.addEventListener('pointercancel', endPan);

    // Draggable on-canvas wipe divider handle
    function updateDividerFromClientX(clientX) {
      const rect = compare.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = clamp(((clientX - rect.left) / rect.width) * 100, 0, 100);
      if (splitInput) splitInput.value = String(Math.round(pct));
      applySplit(pct);
    }

    dividerHandle.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      state.draggingDivider = true;
      dividerHandle.dataset.dragging = 'true';
      try { dividerHandle.setPointerCapture(e.pointerId); } catch {}
      updateDividerFromClientX(e.clientX);
    });

    dividerHandle.addEventListener('pointermove', (e) => {
      if (!state.draggingDivider) return;
      e.preventDefault();
      e.stopPropagation();
      updateDividerFromClientX(e.clientX);
    });

    const endDivider = (e) => {
      if (!state.draggingDivider) return;
      state.draggingDivider = false;
      delete dividerHandle.dataset.dragging;
      try { dividerHandle.releasePointerCapture(e.pointerId); } catch {}
    };
    dividerHandle.addEventListener('pointerup', endDivider);
    dividerHandle.addEventListener('pointercancel', endDivider);

    dividerHandle.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      e.stopPropagation();
      const step = e.shiftKey ? 10 : 2;
      const next = clamp(getSplitValue() + (e.key === 'ArrowLeft' ? -step : step), 0, 100);
      if (splitInput) splitInput.value = String(Math.round(next));
      applySplit(next);
    });

    // Dialog-level keyboard shortcuts
    dialog.addEventListener('keydown', (e) => {
      if (!dialog.open) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target;
      if (target && target.closest?.('input, select, textarea, [contenteditable]')) return;
      if (target === dividerHandle) return;

      if (e.code === 'Space' || e.key === ' ') {
        if (!target || !target.closest?.('button, a, summary')) {
          if (state.hasPair && (state.mode === 'single' || state.mode === 'compare')) {
            e.preventDefault();
            if (!e.repeat) setPeekBefore(true);
            return;
          }
        }
      }

      if (e.key === '+' || e.key === '=') {
        e.preventDefault();
        zoomBy(1.25);
      } else if (e.key === '-' || e.key === '_') {
        e.preventDefault();
        zoomBy(1 / 1.25);
      } else if (e.key === '0') {
        e.preventDefault();
        resetView();
      } else if (e.key === '1') {
        e.preventDefault();
        setNative1to1();
      } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && strip && !strip.hidden) {
        if (e.defaultPrevented || strip.contains(target)) return; // Let work.js captureStrip.onkeydown handle it cleanly
        const buttons = Array.from(strip.querySelectorAll('button'));
        if (buttons.length < 2) return;
        e.preventDefault();
        const currentIdx = buttons.findIndex((b) => b.getAttribute('aria-pressed') === 'true');
        const nextIdx = clamp((currentIdx >= 0 ? currentIdx : 0) + (e.key === 'ArrowLeft' ? -1 : 1), 0, buttons.length - 1);
        buttons[nextIdx]?.click();
      }
    });

    window.addEventListener('keyup', (e) => {
      if (state.peekingBefore && (e.code === 'Space' || e.key === ' ')) {
        setPeekBefore(false);
      }
    });
    window.addEventListener('blur', () => {
      if (state.peekingBefore) setPeekBefore(false);
    });

    // Observers for automatic integration with work.js / index.html / chat_visuals.js
    const attrObserver = new MutationObserver(() => {
      sync();
    });
    attrObserver.observe(dialog, { attributes: true, attributeFilter: ['open'] });
    attrObserver.observe(overlay, { attributes: true, attributeFilter: ['hidden'] });
    attrObserver.observe(beforeImg, { attributes: true, attributeFilter: ['src'] });
    attrObserver.observe(afterImg, { attributes: true, attributeFilter: ['src'] });
    if (choices) attrObserver.observe(choices, { attributes: true, attributeFilter: ['hidden'] });
    if (slider) attrObserver.observe(slider, { attributes: true, attributeFilter: ['hidden'] });
    attrObserver.observe(metaEl, { childList: true, characterData: true, subtree: true });

    if (typeof ResizeObserver === 'function') {
      const ro = new ResizeObserver(() => {
        if (dialog.open) scheduleLayout();
      });
      ro.observe(frame);
      ro.observe(beforePane.pane);
      ro.observe(afterPane.pane);
    }
    window.addEventListener('resize', () => {
      if (dialog.open) scheduleLayout();
    });

    // Watch for dynamically injected #shotAllGalleryBtn
    const childObserver = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          if (node.id === 'shotAllGalleryBtn' && node.parentElement !== compareBar) {
            compareBar.prepend(node);
            updateChromeVisibility();
          }
        }
      }
    });
    childObserver.observe(dialog, { childList: true, subtree: true });

    controller = {
      sync,
      resetView,
      setMode,
      zoomBy: (factor) => zoomBy(factor),
      setZoom: (z) => setZoom(z),
      setNative1to1,
      setMatte,
      openSingle,
    };

    sync();
    return controller;
  }

  window.warpShotInspector = {
    sync: (options) => mount()?.sync(options),
    resetView: () => mount()?.resetView(),
    setMode: (mode) => mount()?.setMode(mode),
    zoomBy: (factor) => mount()?.zoomBy(factor),
    setZoom: (z) => mount()?.setZoom(z),
    setNative1to1: () => mount()?.setNative1to1(),
    setMatte: (matte) => mount()?.setMatte(matte),
    openSingle: (src, opts) => mount()?.openSingle(src, opts),
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mount, { once: true });
  } else {
    mount();
  }
})();
