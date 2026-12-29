/* WarpDrive61 cosmic brand identity, live emblem picker & interactive
 * gravitational-wave / supernova hero canvas.
 * Zero global clutter; strictly preserves existing DOM IDs & test contracts.
 */
(() => {
  'use strict';

  const DEFAULT_BRAND = 'supernova';
  const STORAGE_KEY = 'warpLogo';

  const BRAND_ALIASES = Object.freeze({
    alcubierre: 'horizon',
    turbine: 'quasar',
    silicon: 'eclipse',
    prism: 'supernova',
  });

  const BRANDS = [
    {
      id: 'supernova',
      label: 'Supernova',
      title: 'Supernova — broken shockwave halo pierced by diagonal twin gamma-ray polar jets',
      body:
        '<g transform="rotate(38 16 16)">' +
        '<path d="M10.58 22.93 A8.80 8.80 0 0 1 10.58 9.07" fill="none" stroke="currentColor" stroke-width="2.15" stroke-opacity="0.72" stroke-linecap="round"/>' +
        '<path d="M21.42 9.07 A8.80 8.80 0 0 1 21.42 22.93" fill="none" stroke="currentColor" stroke-width="2.15" stroke-opacity="0.72" stroke-linecap="round"/>' +
        '<path d="M23.8 8.2 L20.9 12.1 L19.9 11.1 Z" fill="currentColor" fill-opacity="0.88"/>' +
        '<path d="M8.2 23.8 L11.1 19.9 L12.1 20.9 Z" fill="currentColor" fill-opacity="0.88"/>' +
        '<path d="M16 1.1 L18.15 13.75 L27.0 16 L18.15 18.25 L16 30.9 L13.85 18.25 L5.0 16 L13.85 13.75 Z" fill="var(--wd-cut,#101318)" stroke="var(--wd-cut,#101318)" stroke-width="1.9" stroke-linejoin="miter"/>' +
        '<path d="M16 1.1 L18.15 13.75 L27.0 16 L18.15 18.25 L16 30.9 L13.85 18.25 L5.0 16 L13.85 13.75 Z" fill="currentColor"/>' +
        '<circle cx="16" cy="16" r="2.2" fill="var(--wd-cut,#101318)"/>' +
        '</g>',
    },
    {
      id: 'horizon',
      label: 'Horizon',
      title: 'Event Horizon — gravitationally lensed Kerr black hole & swept accretion ring',
      body:
        '<g transform="rotate(-18 16 16)">' +
        '<path d="M7.8 15.2 C8.0 8.9 11.4 6.1 15.5 6.1 C20.0 6.1 23.9 8.9 24.2 15.2 L21.6 15.2 C21.2 11.5 19.0 9.6 16.0 9.6 C12.8 9.6 10.6 11.6 10.3 15.2 Z" fill="currentColor"/>' +
        '<path d="M9.1 17.5 C9.6 22.5 12.4 24.9 16.3 24.9 C20.0 24.9 22.5 22.5 22.9 17.5 L21.0 17.5 C20.6 20.5 18.6 22.1 16.0 22.1 C13.4 22.1 11.4 20.5 11.0 17.5 Z" fill="currentColor" fill-opacity="0.76"/>' +
        '<circle cx="16" cy="16" r="5.6" fill="var(--wd-cut,#101318)"/>' +
        '<path d="M0.7 14.1 C6.0 15.9 11.2 16.4 16.0 16.4 C20.9 16.4 26.0 15.8 31.3 14.0 C26.4 18.9 20.9 20.5 14.7 20.5 C8.1 20.5 3.3 18.3 0.7 14.1 Z" fill="var(--wd-cut,#101318)" stroke="var(--wd-cut,#101318)" stroke-width="1.8" stroke-linejoin="round"/>' +
        '<path d="M1.1 14.3 C6.2 16.1 11.2 16.6 16.0 16.6 C20.8 16.6 25.8 16.0 30.9 14.2 C26.2 18.5 20.8 19.8 14.8 19.8 C8.5 19.8 3.7 17.9 1.1 14.3 Z" fill="currentColor"/>' +
        '<ellipse cx="9.6" cy="17.3" rx="2.3" ry="0.62" fill="var(--wd-cut,#101318)" fill-opacity="0.55"/>' +
        '</g>',
    },
    {
      id: 'quasar',
      label: 'Quasar-61',
      title: 'Quasar-61 — dual swept plasma inflow spirals slashed by relativistic polar jets',
      body:
        '<g fill="currentColor">' +
        '<path d="M4.2 14.4 C4.3 7.6 10.2 3.4 17.8 5.2 C21.8 6.2 24.4 8.7 25.0 11.7 C22.6 9.3 19.3 8.3 15.6 9.2 C11.6 10.2 9.4 12.8 9.2 15.8 C7.2 16.0 4.6 15.5 4.2 14.4 Z"/>' +
        '<path d="M4.2 14.4 C4.3 7.6 10.2 3.4 17.8 5.2 C21.8 6.2 24.4 8.7 25.0 11.7 C22.6 9.3 19.3 8.3 15.6 9.2 C11.6 10.2 9.4 12.8 9.2 15.8 C7.2 16.0 4.6 15.5 4.2 14.4 Z" transform="rotate(180 16 16)"/>' +
        '</g>' +
        '<g transform="rotate(36 16 16)">' +
        '<path d="M16 1.5 L18.9 16 L16 30.5 L13.1 16 Z" fill="var(--wd-cut,#101318)" stroke="var(--wd-cut,#101318)" stroke-width="2.2" stroke-linejoin="round"/>' +
        '<path d="M16 1.5 L18.55 16 L16 30.5 L13.45 16 Z" fill="currentColor"/>' +
        '</g>' +
        '<circle cx="16" cy="16" r="4.85" fill="var(--wd-cut,#101318)"/>' +
        '<circle cx="16" cy="16" r="3.9" fill="currentColor"/>' +
        '<circle cx="16" cy="16" r="1.8" fill="var(--wd-cut,#101318)"/>',
    },
    {
      id: 'eclipse',
      label: 'Eclipse',
      title: 'Einstein Ring — offset gravitational-lens crescent with caustic diamond-ring flare',
      body:
        '<path d="M2.52 12.91 A13.40 13.40 0 0 1 10.82 4.01" fill="none" stroke="currentColor" stroke-width="2.0" stroke-opacity="0.78" stroke-linecap="round"/>' +
        '<path d="M28.14 20.74 A13.40 13.40 0 0 1 19.54 29.34" fill="none" stroke="currentColor" stroke-width="2.0" stroke-opacity="0.78" stroke-linecap="round"/>' +
        '<path fill-rule="evenodd" fill="currentColor" d="M15.4 6.0 A10.6 10.6 0 1 0 15.4 27.2 A10.6 10.6 0 1 0 15.4 6.0 Z M16.95 7.55 A7.65 7.65 0 1 1 16.95 22.85 A7.65 7.65 0 1 1 16.95 7.55 Z"/>' +
        '<path d="M23.1 3.7 L24.55 7.75 L28.6 9.2 L24.55 10.65 L23.1 14.7 L21.65 10.65 L17.6 9.2 L21.65 7.75 Z" fill="var(--wd-cut,#101318)" stroke="var(--wd-cut,#101318)" stroke-width="1.6" stroke-linejoin="round"/>' +
        '<path d="M23.1 3.7 L24.45 7.85 L28.6 9.2 L24.45 10.55 L23.1 14.7 L21.75 10.55 L17.6 9.2 L21.75 7.85 Z" fill="currentColor"/>' +
        '<circle cx="23.1" cy="9.2" r="1.05" fill="var(--wd-cut,#101318)"/>',
    },
  ];

  const BRAND_MAP = Object.create(null);
  for (const item of BRANDS) BRAND_MAP[item.id] = item;

  const isLightTheme = () => {
    const t = document.documentElement.dataset.theme;
    return t === 'paper' || t === 'sage' || t === 'clay';
  };

  const validBrand = (name) => {
    const key = String(name || '').trim().toLowerCase();
    if (BRAND_MAP[key]) return key;
    if (BRAND_ALIASES[key]) return BRAND_ALIASES[key];
    return DEFAULT_BRAND;
  };

  const readInitialBrand = () => {
    try {
      const q = new URLSearchParams(location.search).get('logo');
      if (q) {
        const k = q.trim().toLowerCase();
        if (BRAND_MAP[k] || BRAND_ALIASES[k]) return validBrand(k);
      }
    } catch {}
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const k = saved.trim().toLowerCase();
        if (BRAND_MAP[k] || BRAND_ALIASES[k]) return validBrand(k);
      }
    } catch {}
    return DEFAULT_BRAND;
  };

  let activeBrand = readInitialBrand();

  const makeLogoSvg = (brandId) => {
    const info = BRAND_MAP[validBrand(brandId)];
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 32 32');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'wd-logo-svg');
    svg.setAttribute('data-wd-brand', info.id);
    svg.innerHTML = info.body;
    return svg;
  };

  const getThemeColors = () => {
    const s = getComputedStyle(document.documentElement);
    const v = (k, fallback) => s.getPropertyValue(k).trim() || fallback;
    return {
      accent: v('--accent', '#78f5d0'),
      waveStart: v('--waveStart', '#45bfff'),
      waveMid: v('--waveMid', v('--accent', '#78f5d0')),
      link: v('--link', '#a29bff'),
      ink: v('--theme-ink', v('--ink', '#f2f4f6')),
      line: v('--theme-line', v('--line', '#2a333e')),
      rail: v('--theme-rail', v('--rail', '#101318')),
      base: v('--theme-base', v('--base', '#101318')),
    };
  };

  const updateFavicon = () => {
    const c = getThemeColors();
    const bg = c.rail;
    const accent = c.accent;
    const inner = BRAND_MAP[activeBrand].body
      .replaceAll('currentColor', accent)
      .replaceAll('var(--wd-cut,#101318)', bg);
    const svg =
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">' +
      `<rect width="32" height="32" rx="7" fill="${bg}"/>` +
      '<g transform="translate(16 16) scale(0.84) translate(-16 -16)">' +
      inner +
      '</g></svg>';
    let link = document.querySelector('link[rel~="icon"]');
    if (!link) {
      link = document.createElement('link');
      link.rel = 'icon';
      document.head.appendChild(link);
    }
    link.type = 'image/svg+xml';
    link.href = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
  };

  const upgradeBrandLockup = () => {
    const brandEl = document.querySelector('.brand');
    if (!brandEl) return;
    const oldSvg = brandEl.querySelector(':scope > svg');
    if (oldSvg && oldSvg.dataset.wdBrand !== activeBrand) {
      oldSvg.replaceWith(makeLogoSvg(activeBrand));
    }
    const wordSpan = brandEl.querySelector(':scope > span');
    if (wordSpan && !wordSpan.classList.contains('wd-brand-lockup')) {
      wordSpan.className = 'wd-brand-lockup';
      wordSpan.textContent = 'WarpDrive';
      const chip = document.createElement('span');
      chip.className = 'wd-brand-chip';
      chip.textContent = '61';
      wordSpan.appendChild(chip);
    }
  };

  const upgradeBotAvatars = (root = document) => {
    const nodes = root.querySelectorAll('.bot > svg');
    for (const svg of nodes) {
      if (svg.dataset.wdBrand !== activeBrand) {
        svg.replaceWith(makeLogoSvg(activeBrand));
      }
    }
  };

  const syncPickerButtons = () => {
    for (const btn of document.querySelectorAll('[data-wd-brand-choice]')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.wdBrandChoice === activeBrand));
    }
  };

  const setBrand = (name, persist = true) => {
    activeBrand = validBrand(name);
    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEY, activeBrand);
      } catch {}
    }
    upgradeBrandLockup();
    upgradeBotAvatars();
    syncPickerButtons();
    updateFavicon();
    scheduleWarpDraw(true);
  };

  // --- Brand mark picker inside #paletteDialog -----------------------------
  const injectBrandPicker = () => {
    const dialog = document.getElementById('paletteDialog');
    const doneBtn = document.getElementById('paletteDone');
    if (!dialog || !doneBtn || dialog.querySelector('.wd-brand-picker')) return;

    const section = document.createElement('div');
    section.className = 'wd-brand-picker';

    const head = document.createElement('div');
    head.className = 'wd-brand-picker-head';
    const title = document.createElement('strong');
    title.textContent = 'Brand mark';
    const hint = document.createElement('span');
    hint.textContent = 'Sidebar, avatars & tab icon';
    head.append(title, hint);

    const grid = document.createElement('div');
    grid.className = 'wd-brand-grid';

    for (const item of BRANDS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'wd-brand-option';
      btn.dataset.wdBrandChoice = item.id;
      btn.title = item.title;
      btn.setAttribute('aria-pressed', String(item.id === activeBrand));
      const label = document.createElement('span');
      label.textContent = item.label;
      btn.append(makeLogoSvg(item.id), label);
      btn.addEventListener('click', () => setBrand(item.id, true));
      grid.appendChild(btn);
    }

    section.append(head, grid);
    const paletteGrid = dialog.querySelector('.paletteGrid');
    if (paletteGrid && paletteGrid.parentNode) {
      paletteGrid.parentNode.insertBefore(section, paletteGrid.nextSibling);
    } else if (doneBtn && doneBtn.parentNode === dialog) {
      dialog.insertBefore(section, doneBtn);
    } else {
      (dialog.querySelector('.warp-dlg-body') || dialog).appendChild(section);
    }
  };

  // --- Dynamic hardware telemetry strip inside #hero -----------------------
  let specBtn = null;
  const formatCtx = (raw) => {
    const n = Number(String(raw || '').replace(/[^\d]/g, ''));
    if (!Number.isFinite(n) || n <= 0) return '32K Context';
    if (n % 1000 === 0 && n >= 1000) return `${n / 1000}K Context`;
    if (n >= 1024) {
      const k = Math.round(n / 1024);
      return `${k}K Context`;
    }
    return `${n.toLocaleString()} ctx`;
  };

  const renderHeroSpecs = (ctxLabel, hasVision) => {
    if (!specBtn) return;
    specBtn.replaceChildren();
    const dot = document.createElement('span');
    dot.className = 'wd-spec-dot';
    dot.setAttribute('aria-hidden', 'true');
    specBtn.appendChild(dot);

    const parts = [
      ['Quadro P4000', true],
      ['SM 6.1', false],
      [ctxLabel, true],
    ];
    if (hasVision) parts.push(['Native Vision', false]);

    parts.forEach(([text, key], idx) => {
      if (idx > 0) {
        const sep = document.createElement('span');
        sep.className = 'wd-spec-sep';
        sep.setAttribute('aria-hidden', 'true');
        sep.textContent = '·';
        specBtn.appendChild(sep);
      }
      const span = document.createElement('span');
      if (key) span.className = 'wd-spec-key';
      span.textContent = text;
      specBtn.appendChild(span);
    });
  };

  const syncHeroSpecsFromDom = () => {
    const machineText = document.getElementById('machine')?.textContent || '';
    const modelSpecText = document.getElementById('modelSpec')?.textContent || '';
    const combined = `${machineText} ${modelSpecText}`;
    const ctxMatch = machineText.match(/([\d,]+)\s*context/i);
    const hasVision = /native vision/i.test(combined);
    renderHeroSpecs(ctxMatch ? formatCtx(ctxMatch[1]) : '32K Context', hasVision);
  };

  const initHeroSpecs = () => {
    const hero = document.getElementById('hero');
    if (!hero || hero.querySelector('.wd-hero-specs')) return;
    specBtn = document.createElement('button');
    specBtn.type = 'button';
    specBtn.className = 'wd-hero-specs';
    specBtn.title = 'Open local engine settings';
    specBtn.setAttribute('aria-label', 'Hardware telemetry — open engine settings');
    specBtn.addEventListener('click', () => {
      const target =
        document.getElementById('engineOpen') ||
        document.getElementById('status') ||
        document.getElementById('prefs');
      if (target) target.click();
    });
    const sub = hero.querySelector('p');
    if (sub && sub.nextSibling) hero.insertBefore(specBtn, sub.nextSibling);
    else hero.appendChild(specBtn);
    syncHeroSpecsFromDom();

    const machineEl = document.getElementById('machine');
    if (machineEl) {
      new MutationObserver(syncHeroSpecsFromDom).observe(machineEl, {
        childList: true,
        characterData: true,
        subtree: true,
      });
    }
    const modelSpecEl = document.getElementById('modelSpec');
    if (modelSpecEl) {
      new MutationObserver(syncHeroSpecsFromDom).observe(modelSpecEl, {
        childList: true,
        characterData: true,
        subtree: true,
      });
    }
  };

  // --- Interactive Ribbon Wave Hero Canvas ---------------------------------
  // Pure silky 43-ribbon interference wave that blends seamlessly into the page
  // background (zero backdrop rectangle, zero background stars, zero clipped
  // halos). Responds smoothly to cursor proximity and click wave ripples.
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const VW = 680;
  const VH = 180;
  const VCY = VH * 0.5;
  const RIBBON_COUNT = 43;
  const BRAND_WAVE_STYLE = Object.freeze({
    supernova: { envK: 0.42, f1: 4.1, f2: 2.05, a1: 42, a2: 16, speed: 1.06, spread: 0.24, helix: 0.0, gleamPow: 8 },
    horizon: { envK: 0.44, f1: 3.9, f2: 1.9, a1: 41, a2: 15.5, speed: 1.0, spread: 0.22, helix: 0.0, gleamPow: 8 },
    quasar: { envK: 0.43, f1: 4.05, f2: 2.4, a1: 40, a2: 16, speed: 1.08, spread: 0.23, helix: 1.0, gleamPow: 8 },
    eclipse: { envK: 0.50, f1: 3.55, f2: 1.65, a1: 37, a2: 14, speed: 0.88, spread: 0.20, helix: 0.0, gleamPow: 7 },
  });

  let warpCanvas = null;
  let warpRaf = 0;
  let lastDraw = 0;
  let lastTick = 0;
  let heroBound = false;

  // Pointer wave-bend state (spring-damped in logical 680x180 space)
  const lens = {
    x: VW * 0.5,
    y: VCY,
    tx: VW * 0.5,
    ty: VCY,
    power: 0,
    targetPower: 0,
  };

  // Active click-triggered wave ripples propagating purely through the ribbons
  const pulses = [];

  const isHeroVisible = () => {
    if (!warpCanvas || document.hidden) return false;
    if (!document.body.classList.contains('empty')) return false;
    if (document.body.classList.contains('working')) return false;
    return warpCanvas.clientWidth > 0 && warpCanvas.clientHeight > 0;
  };

  const clientToCanvas = (clientX, clientY) => {
    if (!warpCanvas) return null;
    const rect = warpCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: ((clientX - rect.left) / rect.width) * VW,
      y: ((clientY - rect.top) / rect.height) * VH,
    };
  };

  const spawnWaveRipple = (cx, cy) => {
    const clampedX = Math.max(48, Math.min(VW - 48, cx));
    const clampedY = Math.max(36, Math.min(VH - 36, cy));
    pulses.push({ x: clampedX, y: clampedY, age: 0, dur: 1.55, maxR: 290 });
    if (pulses.length > 4) pulses.shift();
    scheduleWarpDraw(true);
  };

  const bindHeroInteractions = () => {
    if (heroBound) return;
    const hero = document.getElementById('hero');
    if (!hero) return;
    heroBound = true;

    hero.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch') return;
      const pt = clientToCanvas(e.clientX, e.clientY);
      if (!pt) return;
      if (pt.x >= -60 && pt.x <= VW + 60 && pt.y >= -40 && pt.y <= VH + 70) {
        lens.tx = Math.max(24, Math.min(VW - 24, pt.x));
        lens.ty = Math.max(24, Math.min(VH - 24, pt.y));
        lens.targetPower = 1;
        scheduleWarpDraw(false);
      } else {
        lens.targetPower = 0;
      }
    }, { passive: true });

    hero.addEventListener('pointerleave', () => {
      lens.targetPower = 0;
      scheduleWarpDraw(false);
    }, { passive: true });

    hero.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType !== 'touch') return;
      if (e.target && e.target.closest('button, a, input, textarea, select, label, [role="button"]')) {
        return;
      }
      const pt = clientToCanvas(e.clientX, e.clientY);
      if (!pt || reduceMotion.matches) return;
      if (pt.y < -30 || pt.y > VH + 90) return;
      spawnWaveRipple(pt.x, pt.y);
    }, { passive: true });
  };

  const stepPhysics = (dt) => {
    const ease = 1 - Math.exp(-dt * 9.0);
    lens.x += (lens.tx - lens.x) * ease;
    lens.y += (lens.ty - lens.y) * ease;
    const pEase = 1 - Math.exp(-dt * (lens.targetPower > lens.power ? 7.0 : 4.0));
    lens.power += (lens.targetPower - lens.power) * pEase;
    if (lens.power < 0.004 && lens.targetPower === 0) lens.power = 0;

    for (let i = pulses.length - 1; i >= 0; i--) {
      pulses[i].age += dt;
      if (pulses[i].age >= pulses[i].dur) pulses.splice(i, 1);
    }
  };

  // Smooth vertical soft-knee so ribbons NEVER touch top/bottom canvas bounds
  const softClampY = (y) => {
    const maxDev = VCY - 22;
    const dy = y - VCY;
    return VCY + maxDev * Math.tanh(dy / maxDev);
  };

  const renderWarpFrame = (now = 0) => {
    warpRaf = 0;
    if (!isHeroVisible()) return;
    if (!reduceMotion.matches) {
      warpRaf = requestAnimationFrame(renderWarpFrame);
    }
    if (now && now - lastDraw < 28 && !reduceMotion.matches) return;
    const dt = lastTick && now ? Math.min(0.06, Math.max(0.001, (now - lastTick) * 0.001)) : 0.016;
    lastDraw = now;
    lastTick = now;

    const w = warpCanvas.clientWidth;
    const h = warpCanvas.clientHeight;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const cw = Math.round(w * dpr);
    const ch = Math.round(h * dpr);
    if (warpCanvas.width !== cw || warpCanvas.height !== ch) {
      warpCanvas.width = cw;
      warpCanvas.height = ch;
    }

    const g = warpCanvas.getContext('2d');
    if (!g) return;
    g.setTransform(cw / VW, 0, 0, ch / VH, 0, 0);
    g.clearRect(0, 0, VW, VH);

    const colors = getThemeColors();
    const light = isLightTheme();
    const style = BRAND_WAVE_STYLE[activeBrand] || BRAND_WAVE_STYLE.supernova;
    const t = reduceMotion.matches ? 0 : now * 0.00068 * style.speed;

    if (!reduceMotion.matches) stepPhysics(dt);

    // Pure horizontal gradient fading strictly to alpha 0 well inside left/right bounds
    const paint = g.createLinearGradient(0, 0, VW, 0);
    paint.addColorStop(0.0, colors.waveStart + '00');
    paint.addColorStop(0.11, colors.waveStart + '00');
    paint.addColorStop(0.28, colors.waveStart + (light ? 'cc' : ''));
    paint.addColorStop(0.50 + 0.07 * Math.sin(t), colors.waveMid);
    paint.addColorStop(0.72, colors.link + (light ? 'cc' : ''));
    paint.addColorStop(0.89, colors.link + '00');
    paint.addColorStop(1.0, colors.link + '00');

    g.globalCompositeOperation = light ? 'source-over' : 'lighter';
    g.strokeStyle = paint;
    g.lineCap = 'round';
    g.lineJoin = 'round';

    const lp = lens.power;
    const lx = lens.x;
    const ly = lens.y;
    const cxDrift = 0.21 * Math.sin(t);

    const activePulses = pulses.length > 0
      ? pulses.map((p) => {
          const prog = p.age / p.dur;
          return {
            x: p.x,
            y: p.y,
            rad: 10 + Math.pow(prog, 0.72) * p.maxR,
            amp: (1 - prog) * (1 - prog) * 24.0,
            invW: 1 / (28 + prog * 34),
          };
        })
      : null;

    // 43 silky luminous interference ribbons (pure wave only — zero stars/halos/clipped rings)
    for (let i = 0; i < RIBBON_COUNT; i++) {
      const phase = i * 0.108;
      const gleam = Math.pow(Math.abs(Math.cos(phase * 0.76 + t * 0.95)), style.gleamPow);
      const helixFlip = style.helix && i % 2 === 1 ? -1 : 1;
      const baseAlpha = light ? 0.15 + 0.42 * gleam : 0.17 + 0.48 * gleam;
      g.beginPath();
      g.globalAlpha = baseAlpha;
      g.lineWidth = (light ? 0.88 : 0.84) + gleam * 0.62;

      for (let x = 28; x <= VW - 28; x += 3) {
        const s = (x - VW * 0.5) / 108;
        const amp = Math.exp(-style.envK * (s - cxDrift) ** 2);
        let y =
          VCY +
          amp *
            (style.a1 * Math.sin(style.f1 * s * helixFlip + phase - 1.65 * t) +
              style.a2 * Math.cos(style.f2 * s - phase * 0.86 + t)) +
          (i - 21) * style.spread;

        // Smooth edge taper so pointer bend & ripples never move ribbon ends near sides
        const edgeX = Math.min(1, Math.min((x - 28) / 80, (VW - 28 - x) / 80));

        // Pure ribbon-only cursor refraction (no clipped glow circle!)
        if (lp > 0.01 && edgeX > 0.01) {
          const dx = x - lx;
          if (Math.abs(dx) < 128) {
            const dy = y - ly;
            const d2 = dx * dx + dy * dy;
            if (d2 < 12500) {
              const dist = Math.sqrt(d2) + 10;
              const gauss = Math.exp(-d2 / 2900);
              const push = ((dy / dist) * 22 + Math.sin(dx * 0.06 - t * 2.4) * 3.0) * gauss * lp * edgeX;
              y += push;
            }
          }
        }

        // Pure ribbon-only click ripple propagation (no clipped oval/spark shapes!)
        if (activePulses && edgeX > 0.01) {
          for (let pIdx = 0; pIdx < activePulses.length; pIdx++) {
            const ap = activePulses[pIdx];
            const pdx = x - ap.x;
            const pdy = y - ap.y;
            const pDist = Math.sqrt(pdx * pdx + pdy * pdy);
            const delta = pDist - ap.rad;
            const wEnv = Math.exp(-(delta * delta) * ap.invW * ap.invW);
            if (wEnv > 0.008) {
              y += Math.sin(delta * 0.18) * ap.amp * wEnv * edgeX;
            }
          }
        }

        const fy = softClampY(y);
        if (x === 28) g.moveTo(x, fy);
        else g.lineTo(x, fy);
      }
      g.stroke();
    }

    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';
  };

  const scheduleWarpDraw = (forceImmediate = false) => {
    if (!warpCanvas) return;
    if (forceImmediate) {
      lastDraw = 0;
      if (warpRaf) {
        cancelAnimationFrame(warpRaf);
        warpRaf = 0;
      }
    }
    if (!warpRaf && isHeroVisible()) {
      warpRaf = requestAnimationFrame(renderWarpFrame);
    }
  };

  const initWarpCanvas = () => {
    const oldWave = document.getElementById('wave');
    const hero = document.getElementById('hero');
    if (!oldWave || !hero || document.getElementById('wdWarpCanvas')) return;
    warpCanvas = document.createElement('canvas');
    warpCanvas.id = 'wdWarpCanvas';
    warpCanvas.setAttribute('aria-hidden', 'true');
    oldWave.parentNode.insertBefore(warpCanvas, oldWave);
    document.body.classList.add('wd-warp-ready');
    bindHeroInteractions();
    scheduleWarpDraw(true);
  };

  // --- Boot & observers ----------------------------------------------------
  const syncWorkingState = () => {
    const working =
      document.body.classList.contains('working') &&
      Boolean(document.getElementById('status')?.classList.contains('tracking'));
    const chatLive = Boolean(document.querySelector('.bot.live'));
    document.body.classList.toggle('wd-working', working || chatLive);
  };

  const boot = () => {
    upgradeBrandLockup();
    upgradeBotAvatars();
    injectBrandPicker();
    initHeroSpecs();
    initWarpCanvas();
    updateFavicon();
    syncWorkingState();

    // Upgrade newly appended assistant avatars without touching unrelated DOM
    for (const id of ['messages', 'workTurns']) {
      const container = document.getElementById(id);
      if (!container) continue;
      new MutationObserver(() => {
        upgradeBotAvatars(container);
        syncWorkingState();
      }).observe(container, { childList: true, subtree: true });
    }

    // React to theme changes (favicon + warp-field colors)
    new MutationObserver(() => {
      updateFavicon();
      scheduleWarpDraw(true);
    }).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });

    // React to hero visibility / mode switches
    new MutationObserver(() => {
      syncWorkingState();
      scheduleWarpDraw(true);
    }).observe(document.body, {
      attributes: true,
      attributeFilter: ['class'],
    });

    const statusEl = document.getElementById('status');
    if (statusEl) {
      new MutationObserver(syncWorkingState).observe(statusEl, {
        attributes: true,
        attributeFilter: ['class'],
      });
    }

    window.addEventListener('resize', () => scheduleWarpDraw(true), { passive: true });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && warpRaf) {
        cancelAnimationFrame(warpRaf);
        warpRaf = 0;
      } else {
        lastTick = 0;
        scheduleWarpDraw(true);
      }
    });
    window.addEventListener('storage', (e) => {
      if (e.key === STORAGE_KEY) setBrand(e.newValue, false);
      if (e.key === 'warpTheme') {
        updateFavicon();
        scheduleWarpDraw(true);
      }
    });

    if (typeof reduceMotion.addEventListener === 'function') {
      reduceMotion.addEventListener('change', () => scheduleWarpDraw(true));
    }

    // Re-sync favicon after palette settles once all inline scripts finish
    requestAnimationFrame(() => {
      upgradeBrandLockup();
      updateFavicon();
      scheduleWarpDraw(true);
    });
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true });
  } else {
    boot();
  }
})();
