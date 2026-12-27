// WarpDrive61 — Image Lightbox, Interactive Canvas Annotator ("Circle & Steer"),
// and Work Mode Screenshot Steer Payload Helper.
// Pure vanilla ES2022 JS, zero external dependencies, strict CSP / XSS safe.
(() => {
  'use strict';

  const MAX_CANVAS_DIM = 1280;
  const MAX_STEER_IMAGES = 2;
  const MAX_STEER_IMAGE_BYTES = Math.floor(1.2 * 1024 * 1024); // 1.2 MiB decoded
  const ALLOWED_IMAGE_MIME = /^data:image\/(png|jpeg|jpg|webp);base64,/i;
  const ALLOWED_IMAGE_EXT = /\.(?:png|jpe?g|webp)$/i;

  const SWATCHES = [
    { name: 'Red', value: '#ff3b30' },
    { name: 'Amber', value: '#ff9f0a' },
    { name: 'Cyan', value: '#32d2ff' },
    { name: 'Lime', value: '#34c759' },
    { name: 'White', value: '#ffffff' },
  ];

  const STROKE_WIDTHS = [
    { label: 'Thin', short: 'S', value: 2 },
    { label: 'Medium', short: 'M', value: 4 },
    { label: 'Bold', short: 'L', value: 7 },
  ];

  const TOOLS = [
    { id: 'circle', label: 'Circle', key: '1' },
    { id: 'rect', label: 'Box', key: '2' },
    { id: 'arrow', label: 'Arrow', key: '3' },
    { id: 'pen', label: 'Pen', key: '4' },
    { id: 'text', label: 'Text', key: '5' },
  ];

  const SVG_NS = 'http://www.w3.org/2000/svg';

  function makeEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function makeSvgIcon(kind) {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    const add = (tag, attrs) => {
      const node = document.createElementNS(SVG_NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      svg.appendChild(node);
    };
    switch (kind) {
      case 'circle':
        add('ellipse', { cx: '12', cy: '12', rx: '8.5', ry: '7' });
        break;
      case 'rect':
        add('rect', { x: '4', y: '5', width: '16', height: '14', rx: '2' });
        break;
      case 'arrow':
        add('path', { d: 'M5 19L19 5M11 5h8v8' });
        break;
      case 'pen':
      case 'pencil':
        add('path', { d: 'M4 20l4.5-1 10.5-10.5a2.1 2.1 0 0 0-3-3L5.5 16 4 20z' });
        add('path', { d: 'M13.5 7.5l3 3' });
        break;
      case 'text':
        add('path', { d: 'M5 6h14M12 6v13M9 19h6' });
        break;
      case 'undo':
        add('path', { d: 'M9 14L4 9l5-5' });
        add('path', { d: 'M4 9h10a6 6 0 1 1 0 12h-3' });
        break;
      case 'trash':
        add('path', { d: 'M4 7h16M10 11v6M14 11v6' });
        add('path', { d: 'M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12' });
        add('path', { d: 'M9 7V4h6v3' });
        break;
      case 'close':
        add('path', { d: 'M6 6l12 12M18 6L6 18' });
        break;
      default:
        add('circle', { cx: '12', cy: '12', r: '6' });
    }
    return svg;
  }

  function decodeBase64ByteLength(b64) {
    if (typeof b64 !== 'string' || !b64.length) return 0;
    const clean = b64.replace(/\s+/g, '');
    if (!clean.length) return 0;
    let pad = 0;
    if (clean.endsWith('==')) pad = 2;
    else if (clean.endsWith('=')) pad = 1;
    return Math.max(0, Math.floor((clean.length * 3) / 4) - pad);
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not load image for annotation.'));
      img.src = src;
    });
  }

  function computeCanvasSize(natW, natH) {
    const w = Math.max(1, natW || 1);
    const h = Math.max(1, natH || 1);
    const maxDim = Math.max(w, h);
    if (maxDim <= MAX_CANVAS_DIM) return { width: w, height: h };
    const scale = MAX_CANVAS_DIM / maxDim;
    return {
      width: Math.max(1, Math.round(w * scale)),
      height: Math.max(1, Math.round(h * scale)),
    };
  }

  // ---- Drawing primitives (all vector so Undo / Clear All are lossless) ----
  function drawRoundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawShape(ctx, shape, resScale) {
    if (!shape) return;
    const lw = Math.max(1.5, (shape.width || 4) * resScale);
    const color = shape.color || '#ff3b30';
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lw;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // Subtle dark halo keeps bright annotations crisp on both light and dark UIs
    ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
    ctx.shadowBlur = Math.max(2, lw * 0.9);

    if (shape.tool === 'circle') {
      const cx = (shape.x1 + shape.x2) / 2;
      const cy = (shape.y1 + shape.y2) / 2;
      const rx = Math.abs(shape.x2 - shape.x1) / 2;
      const ry = Math.abs(shape.y2 - shape.y1) / 2;
      if (rx >= 1 || ry >= 1) {
        ctx.beginPath();
        ctx.ellipse(cx, cy, Math.max(2, rx), Math.max(2, ry), 0, 0, Math.PI * 2);
        ctx.stroke();
      }
    } else if (shape.tool === 'rect') {
      const x = Math.min(shape.x1, shape.x2);
      const y = Math.min(shape.y1, shape.y2);
      const w = Math.abs(shape.x2 - shape.x1);
      const h = Math.abs(shape.y2 - shape.y1);
      if (w >= 1 || h >= 1) {
        drawRoundRect(ctx, x, y, Math.max(2, w), Math.max(2, h), Math.min(8 * resScale, w / 4, h / 4));
        ctx.stroke();
      }
    } else if (shape.tool === 'arrow') {
      const dx = shape.x2 - shape.x1;
      const dy = shape.y2 - shape.y1;
      const len = Math.hypot(dx, dy);
      if (len >= 2) {
        const angle = Math.atan2(dy, dx);
        const headLen = Math.min(Math.max(12 * resScale, lw * 3.6), len * 0.55);
        const headAngle = Math.PI / 6;
        const shaftEndX = shape.x2 - headLen * 0.65 * Math.cos(angle);
        const shaftEndY = shape.y2 - headLen * 0.65 * Math.sin(angle);

        ctx.beginPath();
        ctx.moveTo(shape.x1, shape.y1);
        ctx.lineTo(shaftEndX, shaftEndY);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(shape.x2, shape.y2);
        ctx.lineTo(
          shape.x2 - headLen * Math.cos(angle - headAngle),
          shape.y2 - headLen * Math.sin(angle - headAngle)
        );
        ctx.lineTo(
          shape.x2 - headLen * Math.cos(angle + headAngle),
          shape.y2 - headLen * Math.sin(angle + headAngle)
        );
        ctx.closePath();
        ctx.fill();
      }
    } else if (shape.tool === 'pen') {
      const pts = shape.points || [];
      if (pts.length === 1) {
        ctx.beginPath();
        ctx.arc(pts[0].x, pts[0].y, lw / 2, 0, Math.PI * 2);
        ctx.fill();
      } else if (pts.length > 1) {
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i].x, pts[i].y);
        }
        ctx.stroke();
      }
    } else if (shape.tool === 'text' && shape.text) {
      const fontSize = Math.round(Math.max(15, 16 * resScale + (shape.width || 4) * 1.1));
      ctx.font = `700 ${fontSize}px 'Segoe UI', system-ui, sans-serif`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      const padX = Math.round(fontSize * 0.55);
      const padY = Math.round(fontSize * 0.32);
      const textW = ctx.measureText(shape.text).width;
      const boxW = textW + padX * 2;
      const boxH = fontSize + padY * 2;
      const boxX = shape.x;
      const boxY = shape.y - boxH / 2;

      ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
      ctx.shadowBlur = Math.max(4, 6 * resScale);
      ctx.fillStyle = 'rgba(12, 16, 24, 0.90)';
      drawRoundRect(ctx, boxX, boxY, boxW, boxH, Math.round(boxH * 0.36));
      ctx.fill();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, 1.8 * resScale);
      ctx.stroke();

      ctx.fillStyle = color === '#ffffff' ? '#ffffff' : '#f8fafc';
      ctx.fillText(shape.text, boxX + padX, shape.y + 0.5);
    }

    ctx.restore();
  }

  // ---- Singleton Lightbox Dialog ----
  let lightboxDialog = null;
  let lightboxImg = null;
  let lightboxTitle = null;
  let lightboxMeta = null;
  let lightboxAnnotateBtn = null;
  let lightboxRemoveBtn = null;
  let lightboxState = null;

  function ensureLightbox() {
    if (lightboxDialog) return lightboxDialog;
    lightboxDialog = makeEl('dialog', 'warpModalDialog');
    lightboxDialog.id = 'warpLightboxDialog';
    lightboxDialog.setAttribute('aria-label', 'Image preview');

    const head = makeEl('div', 'warpModalHead');
    const titleGroup = makeEl('div', 'warpModalTitleGroup');
    lightboxTitle = makeEl('h2', 'warpModalTitle', 'Screenshot');
    lightboxMeta = makeEl('span', 'warpModalMeta', '');
    lightboxMeta.hidden = true;
    titleGroup.append(lightboxTitle, lightboxMeta);

    const closeX = makeEl('button', 'warpModalClose');
    closeX.type = 'button';
    closeX.setAttribute('aria-label', 'Close preview');
    closeX.appendChild(makeSvgIcon('close'));
    closeX.onclick = () => lightboxDialog.close();
    head.append(titleGroup, closeX);

    const stage = makeEl('div', 'warpLightboxStage');
    lightboxImg = makeEl('img', 'warpLightboxImg');
    lightboxImg.alt = 'Attached image preview';
    stage.appendChild(lightboxImg);

    const foot = makeEl('div', 'warpModalFoot');
    lightboxRemoveBtn = makeEl('button', 'warpBtn warpBtnDanger');
    lightboxRemoveBtn.type = 'button';
    lightboxRemoveBtn.append(makeSvgIcon('trash'), makeEl('span', '', 'Remove'));
    lightboxRemoveBtn.onclick = () => {
      const fn = lightboxState?.onRemove;
      lightboxDialog.close();
      if (typeof fn === 'function') fn();
    };

    lightboxAnnotateBtn = makeEl('button', 'warpBtn warpBtnPrimary');
    lightboxAnnotateBtn.type = 'button';
    lightboxAnnotateBtn.append(makeSvgIcon('pencil'), makeEl('span', '', 'Annotate / Draw'));
    lightboxAnnotateBtn.onclick = () => {
      const st = lightboxState;
      if (!st) return;
      lightboxDialog.close();
      if (typeof st.onAnnotate === 'function') {
        st.onAnnotate();
      } else {
        openAnnotator(st.dataUrl, { title: st.title, onSave: st.onSave });
      }
    };

    const closeBtn = makeEl('button', 'warpBtn', 'Close');
    closeBtn.type = 'button';
    closeBtn.onclick = () => lightboxDialog.close();

    foot.append(lightboxRemoveBtn, lightboxAnnotateBtn, closeBtn);
    lightboxDialog.append(head, stage, foot);

    lightboxDialog.addEventListener('click', (e) => {
      if (e.target === lightboxDialog) lightboxDialog.close();
    });

    document.body.appendChild(lightboxDialog);
    return lightboxDialog;
  }

  function openLightbox(dataUrl, options = {}) {
    if (!dataUrl) return;
    ensureLightbox();
    const label = options.title || options.name || 'Screenshot';
    const disabled = !!options.disabled;
    lightboxState = { ...options, dataUrl, title: label };
    lightboxTitle.textContent = label;
    lightboxMeta.textContent = '';
    lightboxMeta.hidden = true;
    lightboxImg.alt = label;
    lightboxImg.onload = () => {
      if (lightboxImg.naturalWidth && lightboxImg.naturalHeight) {
        lightboxMeta.textContent = `${lightboxImg.naturalWidth} × ${lightboxImg.naturalHeight}`;
        lightboxMeta.hidden = false;
      }
    };
    lightboxImg.src = dataUrl;
    lightboxAnnotateBtn.hidden = !(options.onAnnotate || options.onSave);
    lightboxAnnotateBtn.disabled = disabled;
    lightboxRemoveBtn.hidden = typeof options.onRemove !== 'function';
    lightboxRemoveBtn.disabled = disabled;
    if (!lightboxDialog.open) lightboxDialog.showModal();
  }

  // ---- Singleton Interactive Canvas Annotator Dialog ----
  let annDialog = null;
  let annCanvas = null;
  let annCtx = null;
  let annFrame = null;
  let annTitle = null;
  let annMeta = null;
  let annUndoBtn = null;
  let annClearBtn = null;
  let annSaveBtn = null;
  let annTextWrap = null;
  let annTextInput = null;
  let annToolBtns = new Map();
  let annSwatchBtns = new Map();
  let annWidthBtns = new Map();

  let annState = {
    img: null,
    history: [],
    activeShape: null,
    tool: 'circle',
    color: '#ff3b30',
    strokeWidth: 4,
    resScale: 1,
    drawing: false,
    pointerId: null,
    onSave: null,
    pendingTextPos: null,
  };

  function setTool(toolId) {
    commitPendingText();
    annState.tool = toolId;
    if (annCanvas) annCanvas.dataset.tool = toolId;
    for (const [id, btn] of annToolBtns.entries()) {
      btn.setAttribute('aria-pressed', String(id === toolId));
    }
  }

  function setColor(hex) {
    annState.color = hex;
    for (const [val, btn] of annSwatchBtns.entries()) {
      btn.setAttribute('aria-pressed', String(val === hex));
    }
  }

  function setStrokeWidth(widthVal) {
    annState.strokeWidth = widthVal;
    for (const [val, btn] of annWidthBtns.entries()) {
      btn.setAttribute('aria-pressed', String(val === widthVal));
    }
  }

  function updateAnnButtons() {
    if (!annUndoBtn) return;
    const hasShapes = annState.history.length > 0;
    annUndoBtn.disabled = !hasShapes;
    annClearBtn.disabled = !hasShapes;
  }

  function redraw() {
    if (!annCtx || !annCanvas || !annState.img) return;
    annCtx.clearRect(0, 0, annCanvas.width, annCanvas.height);
    annCtx.drawImage(annState.img, 0, 0, annCanvas.width, annCanvas.height);
    for (const s of annState.history) {
      drawShape(annCtx, s, annState.resScale);
    }
    if (annState.activeShape) {
      drawShape(annCtx, annState.activeShape, annState.resScale);
    }
    updateAnnButtons();
  }

  function undoLast() {
    cancelPendingText();
    if (!annState.history.length) return;
    annState.history.pop();
    redraw();
  }

  function clearAll() {
    cancelPendingText();
    if (!annState.history.length) return;
    annState.history = [];
    redraw();
  }

  function canvasPoint(e) {
    const rect = annCanvas.getBoundingClientRect();
    const scaleX = annCanvas.width / (rect.width || 1);
    const scaleY = annCanvas.height / (rect.height || 1);
    return {
      x: Math.max(0, Math.min(annCanvas.width, (e.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.min(annCanvas.height, (e.clientY - rect.top) * scaleY)),
    };
  }

  function cancelPendingText() {
    annState.pendingTextPos = null;
    if (annTextWrap) annTextWrap.hidden = true;
    if (annTextInput) annTextInput.value = '';
  }

  function commitPendingText() {
    if (!annState.pendingTextPos || !annTextInput) {
      cancelPendingText();
      return;
    }
    const text = annTextInput.value.trim();
    const pos = annState.pendingTextPos;
    cancelPendingText();
    if (!text) return;
    annState.history.push({
      tool: 'text',
      x: pos.x,
      y: pos.y,
      text,
      color: annState.color,
      width: annState.strokeWidth,
    });
    redraw();
  }

  function openTextInputAt(pt, clientX, clientY) {
    if (!annTextWrap || !annTextInput || !annFrame) return;
    const frameRect = annFrame.getBoundingClientRect();
    const relX = Math.max(10, Math.min(frameRect.width - 210, clientX - frameRect.left));
    const relY = Math.max(22, Math.min(frameRect.height - 22, clientY - frameRect.top));
    annState.pendingTextPos = pt;
    annTextWrap.style.left = `${relX}px`;
    annTextWrap.style.top = `${relY}px`;
    annTextWrap.hidden = false;
    annTextInput.value = '';
    setTimeout(() => annTextInput.focus(), 0);
  }

  function handlePointerDown(e) {
    if (!annState.img || e.button > 0) return;
    if (annState.tool === 'text') {
      e.preventDefault();
      if (annState.pendingTextPos) commitPendingText();
      const pt = canvasPoint(e);
      openTextInputAt(pt, e.clientX, e.clientY);
      return;
    }
    e.preventDefault();
    cancelPendingText();
    const pt = canvasPoint(e);
    annState.drawing = true;
    annState.pointerId = e.pointerId;
    try { annCanvas.setPointerCapture(e.pointerId); } catch {}

    if (annState.tool === 'pen') {
      annState.activeShape = {
        tool: 'pen',
        points: [pt],
        color: annState.color,
        width: annState.strokeWidth,
      };
    } else {
      annState.activeShape = {
        tool: annState.tool,
        x1: pt.x,
        y1: pt.y,
        x2: pt.x,
        y2: pt.y,
        color: annState.color,
        width: annState.strokeWidth,
      };
    }
    redraw();
  }

  function handlePointerMove(e) {
    if (!annState.drawing || !annState.activeShape) return;
    if (annState.pointerId !== null && e.pointerId !== annState.pointerId) return;
    e.preventDefault();
    const pt = canvasPoint(e);
    if (annState.activeShape.tool === 'pen') {
      const pts = annState.activeShape.points;
      const last = pts[pts.length - 1];
      if (!last || Math.hypot(pt.x - last.x, pt.y - last.y) >= 1.5) {
        pts.push(pt);
      }
    } else {
      annState.activeShape.x2 = pt.x;
      annState.activeShape.y2 = pt.y;
    }
    redraw();
  }

  function handlePointerUp(e) {
    if (!annState.drawing) return;
    if (annState.pointerId !== null && e.pointerId !== annState.pointerId) return;
    try { annCanvas.releasePointerCapture(e.pointerId); } catch {}
    annState.drawing = false;
    annState.pointerId = null;
    if (annState.activeShape) {
      annState.history.push(annState.activeShape);
      annState.activeShape = null;
      redraw();
    }
  }

  function ensureAnnotator() {
    if (annDialog) return annDialog;

    annDialog = makeEl('dialog', 'warpModalDialog');
    annDialog.id = 'warpAnnotateDialog';
    annDialog.setAttribute('aria-label', 'Annotate screenshot');

    // Header
    const head = makeEl('div', 'warpModalHead');
    const titleGroup = makeEl('div', 'warpModalTitleGroup');
    annTitle = makeEl('h2', 'warpModalTitle', 'Annotate screenshot');
    annMeta = makeEl('span', 'warpModalMeta', '');
    titleGroup.append(annTitle, annMeta);

    const closeX = makeEl('button', 'warpModalClose');
    closeX.type = 'button';
    closeX.setAttribute('aria-label', 'Cancel annotation');
    closeX.appendChild(makeSvgIcon('close'));
    closeX.onclick = () => {
      cancelPendingText();
      annDialog.close();
    };
    head.append(titleGroup, closeX);

    // Toolbar
    const toolbar = makeEl('div', 'warpAnnotateToolbar');
    const toolGroup = makeEl('div', 'warpToolGroup');
    toolGroup.setAttribute('role', 'group');
    toolGroup.setAttribute('aria-label', 'Drawing tools');

    for (const t of TOOLS) {
      const btn = makeEl('button', 'warpToolBtn');
      btn.type = 'button';
      btn.dataset.tool = t.id;
      btn.title = `${t.label} (${t.key})`;
      btn.setAttribute('aria-pressed', String(t.id === 'circle'));
      btn.append(makeSvgIcon(t.id), makeEl('span', '', t.label));
      btn.onclick = () => setTool(t.id);
      annToolBtns.set(t.id, btn);
      toolGroup.appendChild(btn);
    }

    const swatchGroup = makeEl('div', 'warpSwatchGroup');
    swatchGroup.setAttribute('role', 'group');
    swatchGroup.setAttribute('aria-label', 'Color');
    for (const s of SWATCHES) {
      const sw = makeEl('button', 'warpSwatchBtn');
      sw.type = 'button';
      sw.title = s.name;
      sw.setAttribute('aria-label', s.name);
      sw.style.background = s.value;
      sw.setAttribute('aria-pressed', String(s.value === annState.color));
      sw.onclick = () => setColor(s.value);
      annSwatchBtns.set(s.value, sw);
      swatchGroup.appendChild(sw);
    }

    const widthGroup = makeEl('div', 'warpToolGroup');
    widthGroup.setAttribute('role', 'group');
    widthGroup.setAttribute('aria-label', 'Stroke width');
    for (const w of STROKE_WIDTHS) {
      const wb = makeEl('button', 'warpWidthBtn', w.short);
      wb.type = 'button';
      wb.title = `${w.label} stroke`;
      wb.setAttribute('aria-pressed', String(w.value === annState.strokeWidth));
      wb.onclick = () => setStrokeWidth(w.value);
      annWidthBtns.set(w.value, wb);
      widthGroup.appendChild(wb);
    }

    const spacer = makeEl('div', 'warpToolbarSpacer');

    const actionGroup = makeEl('div', 'warpToolGroup');
    annUndoBtn = makeEl('button', 'warpToolBtn');
    annUndoBtn.type = 'button';
    annUndoBtn.id = 'warpAnnotateUndo';
    annUndoBtn.title = 'Undo (Ctrl+Z)';
    annUndoBtn.append(makeSvgIcon('undo'), makeEl('span', '', 'Undo'));
    annUndoBtn.onclick = undoLast;

    annClearBtn = makeEl('button', 'warpToolBtn');
    annClearBtn.type = 'button';
    annClearBtn.id = 'warpAnnotateClear';
    annClearBtn.title = 'Clear all annotations';
    annClearBtn.append(makeSvgIcon('trash'), makeEl('span', '', 'Clear'));
    annClearBtn.onclick = clearAll;
    actionGroup.append(annUndoBtn, annClearBtn);

    toolbar.append(toolGroup, swatchGroup, widthGroup, spacer, actionGroup);

    // Stage + Canvas
    const stage = makeEl('div', 'warpAnnotateStage');
    annFrame = makeEl('div', 'warpCanvasFrame');
    annCanvas = makeEl('canvas');
    annCanvas.id = 'warpAnnotateCanvas';
    annCanvas.dataset.tool = 'circle';
    annCtx = annCanvas.getContext('2d');

    annCanvas.addEventListener('pointerdown', handlePointerDown);
    annCanvas.addEventListener('pointermove', handlePointerMove);
    annCanvas.addEventListener('pointerup', handlePointerUp);
    annCanvas.addEventListener('pointercancel', handlePointerUp);

    // Inline text label input overlay
    annTextWrap = makeEl('div', 'warpTextInputWrap');
    annTextWrap.hidden = true;
    annTextInput = makeEl('input', 'warpTextInput');
    annTextInput.type = 'text';
    annTextInput.placeholder = 'Short label… (Enter)';
    annTextInput.maxLength = 80;
    const textOk = makeEl('button', 'warpTextConfirm', 'Add');
    textOk.type = 'button';
    textOk.onclick = commitPendingText;
    annTextInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        e.stopPropagation();
        commitPendingText();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        cancelPendingText();
      }
    });
    annTextWrap.append(annTextInput, textOk);

    annFrame.append(annCanvas, annTextWrap);
    stage.appendChild(annFrame);

    // Footer
    const foot = makeEl('div', 'warpModalFoot');
    const hint = makeEl('span', 'warpModalFootLeft', 'Drag to mark · Ctrl+Z Undo · 1–5 Tools');
    const cancelBtn = makeEl('button', 'warpBtn', 'Cancel');
    cancelBtn.type = 'button';
    cancelBtn.onclick = () => {
      cancelPendingText();
      annDialog.close();
    };

    annSaveBtn = makeEl('button', 'warpBtn warpBtnPrimary', 'Save Annotated Image');
    annSaveBtn.type = 'button';
    annSaveBtn.id = 'warpAnnotateSave';
    annSaveBtn.onclick = () => {
      commitPendingText();
      if (!annState.img) return;
      redraw();
      let newDataUrl;
      try {
        newDataUrl = annCanvas.toDataURL('image/png');
      } catch (err) {
        console.error('WarpAnnotator export failed:', err);
        return;
      }
      const cb = annState.onSave;
      annDialog.close();
      if (typeof cb === 'function') cb(newDataUrl);
    };

    foot.append(hint, cancelBtn, annSaveBtn);
    annDialog.append(head, toolbar, stage, foot);

    annDialog.addEventListener('keydown', (e) => {
      if (document.activeElement === annTextInput) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        undoLast();
        return;
      }
      const toolMatch = TOOLS.find((t) => t.key === e.key);
      if (toolMatch) {
        e.preventDefault();
        setTool(toolMatch.id);
      }
    });

    annDialog.addEventListener('cancel', (e) => {
      if (annTextWrap && !annTextWrap.hidden) {
        e.preventDefault();
        cancelPendingText();
      }
    });

    document.body.appendChild(annDialog);
    return annDialog;
  }

  async function openAnnotator(dataUrl, options = {}) {
    if (!dataUrl) return;
    ensureAnnotator();
    annTitle.textContent = options.title || 'Annotate screenshot';
    annState.history = [];
    annState.activeShape = null;
    annState.drawing = false;
    annState.onSave = typeof options.onSave === 'function' ? options.onSave : null;
    cancelPendingText();
    setTool('circle');

    try {
      const img = await loadImage(dataUrl);
      const { width, height } = computeCanvasSize(img.naturalWidth, img.naturalHeight);
      annCanvas.width = width;
      annCanvas.height = height;
      annState.img = img;
      annState.resScale = Math.max(0.9, Math.min(2.0, Math.max(width, height) / 720));
      annMeta.textContent = `${width} × ${height}`;
      redraw();
      if (!annDialog.open) annDialog.showModal();
    } catch (err) {
      console.error('WarpAnnotator could not load image:', err);
    }
  }

  // ---- Rich Image Attachment Chip ----
  function renderImageChip({ name, dataUrl, disabled = false, onRemove, onUpdate } = {}) {
    const label = name || 'screenshot.png';
    const chip = makeEl('div', 'warpImgChip');
    chip.setAttribute('data-name', label);

    const mainBtn = makeEl('button', 'warpImgChipMain');
    mainBtn.type = 'button';
    mainBtn.title = `Preview ${label}`;
    mainBtn.setAttribute('aria-label', `Preview ${label}`);

    const thumb = makeEl('img', 'warpImgChipThumb');
    thumb.src = dataUrl || '';
    thumb.alt = label;

    const nameSpan = makeEl('span', 'warpImgChipName', label);
    mainBtn.append(thumb, nameSpan);

    const triggerAnnotate = () => {
      if (disabled) return;
      openAnnotator(thumb.src || dataUrl, {
        title: `Annotate · ${label}`,
        onSave: (newDataUrl) => {
          thumb.src = newDataUrl;
          if (typeof onUpdate === 'function') onUpdate(newDataUrl);
        },
      });
    };

    mainBtn.onclick = () => {
      openLightbox(thumb.src || dataUrl, {
        title: label,
        name: label,
        disabled,
        onAnnotate: triggerAnnotate,
        onRemove: typeof onRemove === 'function' ? onRemove : undefined,
      });
    };

    const editBtn = makeEl('button', 'warpImgChipIconBtn warpImgChipEdit');
    editBtn.type = 'button';
    editBtn.title = 'Annotate screenshot';
    editBtn.setAttribute('aria-label', `Annotate ${label}`);
    editBtn.disabled = !!disabled;
    editBtn.appendChild(makeSvgIcon('pencil'));
    editBtn.onclick = (e) => {
      e.stopPropagation();
      triggerAnnotate();
    };

    const removeBtn = makeEl('button', 'warpImgChipIconBtn warpImgChipRemove');
    removeBtn.type = 'button';
    removeBtn.title = 'Remove';
    removeBtn.setAttribute('aria-label', `Remove ${label}`);
    removeBtn.disabled = !!disabled;
    removeBtn.appendChild(makeSvgIcon('close'));
    removeBtn.onclick = (e) => {
      e.stopPropagation();
      if (!disabled && typeof onRemove === 'function') onRemove();
    };

    chip.append(mainBtn, editBtn, removeBtn);
    return chip;
  }

  // ---- Work Mode Screenshot Steer Payload Helper ----
  function prepareSteerPayload(text, references) {
    const cleanText = typeof text === 'string' ? text.trim() : '';
    const images = [];
    if (Array.isArray(references)) {
      for (const ref of references) {
        if (images.length >= MAX_STEER_IMAGES) break;
        if (!ref || typeof ref !== 'object') continue;
        const rawDataUrl = typeof ref.image === 'string' ? ref.image
          : (typeof ref.dataUrl === 'string' ? ref.dataUrl : '');
        const rawBase64 = typeof ref.base64 === 'string' ? ref.base64 : '';
        const name = (typeof ref.name === 'string' && ref.name.trim()) ? ref.name.trim() : `steer-${images.length + 1}.png`;

        let base64 = '';
        if (rawDataUrl) {
          if (!ALLOWED_IMAGE_MIME.test(rawDataUrl)) continue;
          const idx = rawDataUrl.indexOf(',');
          if (idx === -1) continue;
          base64 = rawDataUrl.slice(idx + 1).trim();
        } else if (rawBase64) {
          // Only accept image items when no dataUrl is provided
          if (!ALLOWED_IMAGE_EXT.test(name) && !ref.isImage) continue;
          base64 = rawBase64.replace(/^data:image\/(?:png|jpeg|jpg|webp);base64,/i, '').trim();
        } else {
          continue;
        }

        if (!base64) continue;
        const decodedBytes = decodeBase64ByteLength(base64);
        if (decodedBytes <= 0 || decodedBytes > MAX_STEER_IMAGE_BYTES) continue;

        images.push({ name, base64 });
      }
    }
    return { text: cleanText, images };
  }

  // ---- Automatic #shotDialog Integration ("Annotate & attach") ----
  async function imgElementToDataUrl(imgEl) {
    const src = imgEl?.getAttribute('src') || imgEl?.src || '';
    if (!src) throw new Error('No screenshot loaded.');
    if (src.startsWith('data:image/')) return src;
    const loaded = await loadImage(src);
    const { width, height } = computeCanvasSize(loaded.naturalWidth, loaded.naturalHeight);
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    c.getContext('2d').drawImage(loaded, 0, 0, width, height);
    return c.toDataURL('image/png');
  }

  function attachShotDialogHook() {
    const shotDialog = document.getElementById('shotDialog');
    const attachBtn = document.getElementById('attachCapture');
    if (!shotDialog || !attachBtn) return false;
    const footer = shotDialog.querySelector('footer');
    if (!footer) return false;
    if (document.getElementById('warpAnnotateCapture')) return true;

    const btn = makeEl('button', 'warpBtn');
    btn.type = 'button';
    btn.id = 'warpAnnotateCapture';
    btn.title = 'Circle defects on this screenshot and attach it';
    btn.append(makeSvgIcon('pencil'), makeEl('span', '', 'Annotate & attach'));

    const syncState = () => {
      btn.hidden = attachBtn.hidden;
      btn.disabled = attachBtn.disabled;
    };
    syncState();

    const obs = new MutationObserver(syncState);
    obs.observe(attachBtn, { attributes: true, attributeFilter: ['hidden', 'disabled'] });

    btn.onclick = async () => {
      const overlay = document.getElementById('shotOverlay');
      const useAfter = overlay && !overlay.hidden;
      const imgEl = document.getElementById(useAfter ? 'shotAfterImg' : 'shotImg')
        || document.getElementById('shotAfterImg')
        || document.getElementById('shotImg');
      if (!imgEl || !imgEl.getAttribute('src')) return;
      try {
        const dataUrl = await imgElementToDataUrl(imgEl);
        const rawTitle = document.getElementById('shotTitle')?.textContent || 'capture';
        const safeName = rawTitle.replace(/[^\p{L}\p{N} ._-]/gu, '_').slice(0, 60).trim() || 'capture';
        const fileName = safeName.endsWith('.png') ? safeName : `${safeName}-annotated.png`;
        openAnnotator(dataUrl, {
          title: `Annotate · ${rawTitle}`,
          onSave: (newDataUrl) => {
            try {
              const studio = window.warpWorkStudio;
              if (studio && typeof studio.attach === 'function') {
                const info = typeof studio.info === 'function' ? studio.info() : null;
                if (!info || (info.vision && !info.busy && info.room > 0)) {
                  studio.attach([{ name: fileName, image: newDataUrl }]);
                  if (shotDialog.open) shotDialog.close();
                  return;
                }
              }
            } catch (err) {
              console.warn('WarpAnnotator studio attach fallback:', err);
            }
            window.dispatchEvent(new CustomEvent('warp-annotate-capture', {
              detail: { name: fileName, dataUrl: newDataUrl },
            }));
          },
        });
      } catch (err) {
        console.error('WarpAnnotator shotDialog error:', err);
      }
    };

    attachBtn.after(btn);
    return true;
  }

  // Expose public API
  window.warpAnnotator = {
    MAX_STEER_IMAGES,
    MAX_STEER_IMAGE_BYTES,
    renderImageChip,
    openLightbox,
    open: openAnnotator,
    prepareSteerPayload,
    attachShotDialogHook,
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', attachShotDialogHook, { once: true });
  } else {
    attachShotDialogHook();
  }
})();
