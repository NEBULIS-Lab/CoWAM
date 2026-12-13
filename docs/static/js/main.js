/* CoWAM project page — zero external dependencies, brick-red theme. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ease = x => 1 - Math.pow(1 - clamp(x), 3);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const D = window.COWAM_DATA, CFG = window.COWAM_CONFIG || { links: {} };
  const NS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const cssVar = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  // SVG presentation attributes keep these references live across theme changes.
  const COL = {
    glight: 'var(--glight)', ours: 'var(--ours)', sel: 'var(--sel)', con: 'var(--con)',
    rgbd: 'var(--rgbd)', fc: 'var(--fc)', oracle: 'var(--oracle)', bg: 'var(--bg)'
  };
  const onView = (node, fn, threshold = .25) => {
    if (!node) return;
    const o = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { o.disconnect(); fn(); } }, { threshold });
    o.observe(node);
  };
  const animate = (dur, fn) => new Promise(res => {
    if (reduced) { fn(1); return res(); }
    const t0 = performance.now();
    const step = now => { const p = clamp((now - t0) / dur); fn(ease(p)); p < 1 ? requestAnimationFrame(step) : res(); };
    requestAnimationFrame(step);
  });

  const root = document.documentElement;
  const themeToggle = $('#themeToggle');
  function setTheme(theme) {
    const dark = theme !== 'light';
    root.dataset.theme = dark ? 'dark' : 'light';
    $('link[rel="icon"]').href = 'static/images/cowam-logo-' + root.dataset.theme + '.svg';
    themeToggle.setAttribute('aria-checked', String(dark));
    themeToggle.dataset.hint = dark ? 'Switch to light theme' : 'Switch to dark theme';
    $('meta[name="theme-color"]').content = cssVar('--bg');
    window.dispatchEvent(new Event('themechange'));
  }
  setTheme(root.dataset.theme);
  themeToggle.hidden = false;
  themeToggle.addEventListener('click', () => {
    setTheme(root.dataset.theme === 'light' ? 'dark' : 'light');
    try { localStorage.setItem('cowam-theme', root.dataset.theme); }
    catch { /* The switch still works without persistent storage. */ }
  });
  addEventListener('storage', e => {
    if (e.key === 'cowam-theme') setTheme(e.newValue);
  });

  const coco = $('#coco');
  try {
    if (localStorage.getItem('cowam-coco-side') === 'right') coco.setAttribute('side', 'right');
  } catch { /* Use the default corner. */ }
  function dockCoco(side) {
    coco.setAttribute('side', side);
    coco.resetPosition();
    coco.react('happy');
    try { localStorage.setItem('cowam-coco-side', side); }
    catch { /* Docking still works for this visit. */ }
  }
  coco.addEventListener('mascotmove', e => {
    dockCoco(e.detail.x + coco.offsetWidth / 2 < innerWidth / 2 ? 'left' : 'right');
  });
  coco.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      dockCoco(e.key === 'ArrowLeft' ? 'left' : 'right');
    }
  });

  /* ─────────── sticky nav visibility & active section ─────────── */
  const nav = $('#nav');
  const navToggle = $('.nav-toggle', nav);
  const menuOpen = () => navToggle.getAttribute('aria-expanded') === 'true';
  const setMenu = open => navToggle.setAttribute('aria-expanded', String(open));
  navToggle.addEventListener('click', () => setMenu(!menuOpen()));
  document.addEventListener('click', e => {
    if (menuOpen() && !navToggle.contains(e.target)) setMenu(false);
  });
  nav.addEventListener('focusout', e => {
    if (e.relatedTarget && !nav.contains(e.relatedTarget)) setMenu(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    coco.hideMessage?.();
    if (menuOpen()) {
      setMenu(false);
      navToggle.focus({ preventScroll: true });
    }
  });
  matchMedia('(max-width: 900px)').addEventListener('change', () => setMenu(false));
  const toggleNav = () => nav && nav.classList.toggle('is-on', scrollY > Math.min(260, innerHeight * .32));
  addEventListener('scroll', toggleNav, { passive: true });
  addEventListener('resize', toggleNav);
  toggleNav();

  const navMap = {
    method: 'method', results: 'results', physical: 'physical',
    benchmarks: 'benchmarks', ablations: 'ablations', cases: 'cases', bibtex: 'bibtex'
  };
  const navLinks = $$('.nav-links a');
  const secIo = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) navLinks.forEach(a => a.classList.toggle('is-active', a.getAttribute('href') === '#' + navMap[e.target.id]));
  }), { rootMargin: '-42% 0px -50% 0px' });
  Object.keys(navMap).forEach(id => { const n = document.getElementById(id); if (n) secIo.observe(n); });

  /* ─────────── configurable external links & BibTeX copy ─────────── */
  $$('[data-link]').forEach(a => {
    const url = (CFG.links || {})[a.dataset.link];
    if (url) { a.href = url; a.target = '_blank'; a.rel = 'noopener'; }
    else { a.classList.add('is-soon'); a.removeAttribute('href'); a.setAttribute('aria-disabled', 'true'); a.title = 'Coming soon'; }
  });
  const bibCopy = $('#bibCopy');
  if (bibCopy) {
    bibCopy.addEventListener('click', async e => {
      const text = $('#bibText').textContent;
      try { await navigator.clipboard.writeText(text); }
      catch {
        const r = document.createRange(); r.selectNodeContents($('#bibText'));
        getSelection().removeAllRanges(); getSelection().addRange(r); document.execCommand('copy');
      }
      e.target.textContent = 'Copied';
      coco.react?.('celebrate');
      setTimeout(() => { e.target.textContent = 'Copy'; }, 1600);
    });
  }

  /* The muted clip supplies 256 x 224 cell colors, not a second visible layer.
     Its 384 poses and loop transition are encoded at the original 18 fps. */
  (function tiles() {
    const cv = $('#tiles'), target = $('.workcell'), toggle = $('#motionToggle');
    if (!cv || !target) return;
    const ctx = cv.getContext('2d');
    const field = document.createElement('canvas'), bg = field.getContext('2d');
    const W = 256, H = 224, fps = 18;
    const cell = document.createElement('canvas'), ink = cell.getContext('2d');
    const accents = [], poster = new Image(), clip = document.createElement('video');
    clip.muted = clip.playsInline = clip.loop = true;
    const format = clip.canPlayType('video/mp4; codecs="avc1.64001e"') ? 'mp4' : 'webm';
    let light, matte;
    let mx = -1, my = -1;
    cv.parentElement.addEventListener('pointermove', e => {
      const rect = cv.getBoundingClientRect();
      mx = (e.clientX-rect.left)*cv.width/rect.width;
      my = (e.clientY-rect.top)*cv.height/rect.height;
    });
    cv.parentElement.addEventListener('pointerleave', () => { mx = -1; });
    let x, y, pitch, callback, time = 0, last = 0;
    const perFrame = typeof clip.requestVideoFrameCallback === 'function';
    let visible = false, paused = reduced;
    const hash = (i, j) => {
      const n = Math.imul(i, 374761393) + Math.imul(j, 668265263);
      return (Math.imul(n ^ n >>> 13, 1274126177) >>> 0) / 4294967296;
    };

    // Recursively halve distant 24px tiles toward the workspace. The finest
    // cells share their origin and pitch with the moving objects.
    function layout() {
      const a = target.getBoundingClientRect(), b = cv.getBoundingClientRect();
      const dpr = Math.min(2, Math.max(devicePixelRatio, 1));
      cv.width = field.width = Math.round(b.width * dpr);
      cv.height = field.height = Math.round(b.height * dpr);
      pitch = Math.min(a.width / W, a.height / H) * dpr;
      x = (a.left - b.left) * dpr;
      y = (a.top - b.top) * dpr;
      const max = (b.width < 700 ? 18 : 24) * dpr;
      if (!pitch) return;
      light = root.dataset.theme === 'light';
      bg.fillStyle = cssVar('--bg');
      bg.fillRect(0,0,cv.width,cv.height);
      accents.length = 0;
      const outer = 2 ** Math.floor(Math.log2(max / pitch));
      const size = outer * pitch;
      function tile(i, j, k) {
        const s = k * pitch, left = x + i * pitch, top = y + j * pitch;
        if (left > cv.width || top > cv.height || left + s < 0 || top + s < 0) return;
        const u = (i + k/2 - W/2) / (W/2), v = (j + k/2 - H/2) / (H/2);
        const distance = Math.hypot(u,v);
        const noise = hash(i+413, j+731);
        if (k > 1 && distance < 1.03 + Math.log2(k) * .15 + noise * .15) {
          const h = k/2;
          tile(i,j,h); tile(i+h,j,h); tile(i,j+h,h); tile(i+h,j+h,h);
          return;
        }
        const hot = Math.max(0, 1 - Math.abs(distance - .7) / 1.12);
        const edge = Math.min(1,(top+s)/(.12*cv.height),(cv.height-top)/(.13*cv.height));
        const opacity = (.018 + noise * .045 + hot * (.023 + noise * .073)) * edge;
        const gap = s * (k === 1 ? .16 : .24);
        const tint = light ? (noise > .26 ? '198,69,39' : '100,105,120')
                           : (noise > .26 ? '227,91,61' : '245,220,210');
        bg.fillStyle = 'rgba('+tint+','+opacity*(noise > .26 ? 1 : .42)+')';
        bg.fillRect(left+gap/2,top+gap/2,s-gap,s-gap);
        // Carry the same moving crest through the fine grid behind the arms.
        const inner = k === 1 ? clamp((1.2 - distance) * 4) : 0;
        if (k > 1 || noise > .97 - .21 * inner) {
          const phase = 2*Math.PI*(1.35*left/cv.width + .44*top/cv.height) + noise*.5;
          const strength = Math.max(.18 + .82*clamp((distance-.88)*2), .86*inner);
          const power = edge * strength * (.38 + .62*noise);
          accents.push({left:left+gap/2,top:top+gap/2,side:s-gap,phase,power,noise});
        }
      }
      for (let i = -Math.ceil(x/size)*outer; x+i*pitch < cv.width; i+=outer) {
        for (let j = -Math.ceil(y/size)*outer; y+j*pitch < cv.height; j+=outer) tile(i,j,outer);
      }
      // Draw even gutters at four samples per cell to avoid subpixel shimmer.
      cell.width = W*4;
      cell.height = H*4;
      ink.imageSmoothingEnabled = false;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(field,0,0);
      paint();
    }

    // Turn the clip's black backdrop white at native resolution, so darken
    // compositing keeps the surrounding tiles. No frame readback is needed.
    function onLight(frame) {
      if (!matte) {
        const surface = document.createElement('canvas');
        surface.width = W;
        surface.height = H;
        matte = surface.getContext('2d', { alpha: false });
      }
      matte.globalCompositeOperation = 'source-over';
      matte.drawImage(frame,0,0,W,H);
      // Luminance mask: discard near-black compression noise, then ramp
      // from background to foreground over the next 16 intensity levels.
      matte.fillStyle = '#101010';
      matte.globalCompositeOperation = 'color';
      matte.fillRect(0,0,W,H);
      matte.globalCompositeOperation = 'lighten';
      matte.fillRect(0,0,W,H);
      matte.globalCompositeOperation = 'difference';
      matte.fillRect(0,0,W,H);
      matte.globalCompositeOperation = 'lighter';
      for (let i=0;i<4;i++) matte.drawImage(matte.canvas,0,0);
      matte.globalCompositeOperation = 'difference';
      matte.fillStyle = '#fff';
      matte.fillRect(0,0,W,H);
      matte.globalCompositeOperation = 'lighter';
      matte.drawImage(frame,0,0,W,H);
      return matte.canvas;
    }

    function paint() {
      const frame = clip.readyState >= 2 ? clip : poster;
      if (frame === poster && !poster.naturalWidth) return;
      ink.clearRect(0,0,cell.width,cell.height);
      ink.drawImage(light ? onLight(frame) : frame,0,0,cell.width,cell.height);
      ink.globalCompositeOperation = 'destination-out';
      ink.fillStyle = pitch < 2 ? 'rgba(0,0,0,.3)' : 'rgba(0,0,0,.52)';
      ink.beginPath();
      for (let i=0;i<cell.width;i+=4) ink.rect(i,0,1,cell.height);
      for (let j=0;j<cell.height;j+=4) ink.rect(0,j,cell.width,1);
      ink.fill();
      ink.globalCompositeOperation = 'source-over';
      ctx.drawImage(field,0,0);
      ctx.fillStyle = light ? '#cc4d2f' : '#eb6442';
      const travel = time / 740;
      for (const {left,top,side,phase,power,noise} of accents) {
        const wave = .5 + .5*Math.cos(phase-travel);
        const pulse = .5 + .5*Math.sin(phase*2+13*noise+time/480);
        const hover = mx < 0 ? 0 : Math.max(0,1-((left-mx)**2+(top-my)**2)/(cv.width*.12)**2);
        const alpha = power*(.26*wave**4 + .11*pulse**5 + .25*hover);
        if (alpha < .006) continue;
        ctx.globalAlpha = alpha;
        ctx.fillRect(left,top,side,side);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = light ? 'darken' : 'lighten';
      ctx.drawImage(cell,x,y,W*pitch,H*pitch);
      ctx.globalCompositeOperation = 'source-over';
    }

    // Match each decoded frame once; use a throttled clock on older browsers.
    function tick(now) {
      if (perFrame || !last || now-last >= 1000/fps) {
        if (last) time += Math.min(100,now-last);
        last = now;
        paint();
      }
      callback = perFrame ? clip.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    }
    function sync() {
      if (callback !== undefined) {
        if (perFrame) clip.cancelVideoFrameCallback(callback);
        else cancelAnimationFrame(callback);
        callback = undefined;
      }
      last = 0;
      const text = paused ? 'Play animation' : 'Pause animation';
      toggle.title = text;
      toggle.setAttribute('aria-label',text);
      const icon = toggle.querySelector('img');
      const src = paused ? 'static/images/play.svg' : 'static/images/pause.svg';
      if (icon.getAttribute('src') !== src) icon.src = src;
      if (paused || !visible || document.hidden) {
        clip.pause();
        return;
      }
      if (!clip.src) clip.src = 'static/images/flow.' + format;
      clip.play().catch(e => {
        // A visibility change can cancel a pending play. Keep the poster usable
        // when the browser requires a manual start instead.
        if (e.name === 'AbortError') return;
        paused = true;
        sync();
      });
      tick(performance.now());
    }
    const ready = () => { toggle.hidden = false; paint(); };
    poster.onload = ready;
    poster.src = 'static/images/flow-still.webp';
    clip.addEventListener('loadeddata',ready);
    toggle.addEventListener('click', () => {
      paused = !paused;
      sync();
      coco.react?.(paused ? 'thinking' : 'happy');
    });
    document.addEventListener('visibilitychange',sync);
    addEventListener('themechange',layout);
    const resize = new ResizeObserver(layout);
    resize.observe(cv); resize.observe(target);
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; sync(); }).observe(cv);
    sync();
    layout();
  })();

  /* ─────────── reveal on scroll ─────────── */
  const rio = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add('is-in'); rio.unobserve(e.target); }
  }), { rootMargin: '60px 0px -2% 0px' });
  $$('[data-reveal]').forEach(n => rio.observe(n));

  /* ─────────── tooltips & responsive SVG charts ─────────── */
  function tipFor(host) { let t = host.querySelector('.tip'); if (!t) { t = document.createElement('div'); t.className = 'tip'; host.appendChild(t); } return t; }
  function placeTip(tip, host, svg, x, y, html) {
    const r = svg.getBoundingClientRect(), hr = host.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    tip.innerHTML = html; tip.style.opacity = 1;
    let left = r.left - hr.left + x * r.width / vb.width, top = r.top - hr.top + y * r.height / vb.height;
    left = clamp(left, tip.offsetWidth / 2 + 4, hr.width - tip.offsetWidth / 2 - 4);
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  }

  const mounted = [];
  function mount(host, build, dur = 1100) {
    if (!host) return;
    const c = { host, shown: false };
    c.draw = () => { host.querySelectorAll('svg').forEach(n => n.remove()); c.set = build(host, Math.max(280, host.clientWidth)); c.set(c.shown ? 1 : 0); };
    c.draw(); mounted.push(c);
    onView(host, () => { c.shown = true; animate(dur, p => c.set(p)); });
  }
  let rz = 0;
  addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => mounted.forEach(c => c.draw()), 160); });

  function lineChart(host, { labels, series, min, max, ticks, xTitle, notes = [], tipTitle }) {
    mount(host, (host, W) => {
      const H = Math.round(clamp(W * .58, 255, 320)), L = 40, R = 18, T = 26, B = 50;
      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': xTitle }, host);
      const x = i => L + i * (W - L - R) / (labels.length - 1);
      const y = v => T + (1 - (v - min) / (max - min)) * (H - T - B);
      const grid = svgEl('g', { class: 'grid' }, svg);
      ticks.forEach(v => {
        svgEl('line', { x1: L, x2: W - R, y1: y(v), y2: y(v) }, grid);
        svgEl('text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, svg).textContent = v + '%';
      });
      labels.forEach((l, i) => { svgEl('text', { x: x(i), y: H - B + 20, 'text-anchor': 'middle' }, svg).textContent = l; });
      svgEl('text', { x: W / 2, y: H - 8, 'text-anchor': 'middle', class: 'axis-title' }, svg).textContent =
        W < 410 ? 'Pool size K (80 states each)' : xTitle;
      const id = 'clip' + Math.random().toString(36).slice(2), cp = svgEl('clipPath', { id }, svgEl('defs', {}, svg));
      const rect = svgEl('rect', { x: 0, y: 0, width: 0, height: H }, cp);
      const g = svgEl('g', { 'clip-path': `url(#${id})` }, svg);
      const rad = s => s.dash ? 3.8 : 5;
      const dots = series.map(s => {
        svgEl('polyline', {
          points: s.values.map((v, i) => `${x(i)},${y(v)}`).join(' '),
          fill: 'none', stroke: s.color, 'stroke-width': s.dash ? 2.4 : 3.4,
          'stroke-dasharray': s.dash ? '7 6' : '', 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
        }, g);
        return s.values.map((v, i) => svgEl('circle', { cx: x(i), cy: y(v), r: rad(s), fill: COL.bg, stroke: s.color, 'stroke-width': 2.4 }, g));
      });
      notes.forEach(n => {
        const s = series[n.s];
        svgEl('text', {
          x: x(n.i) + (n.dx || 0), y: y(s.values[n.i]) + (n.dy || -12),
          'text-anchor': n.anchor || 'middle', class: 'val', style: `fill:${s.color}`
        }, g).textContent = n.text || (s.values[n.i].toFixed(1) + '%');
      });
      const guide = svgEl('line', { x1: 0, x2: 0, y1: T, y2: H - B, stroke: 'var(--guide)', 'stroke-dasharray': '3 4', opacity: 0 }, svg);
      const hit = svgEl('rect', { x: L - 12, y: T, width: W - L - R + 24, height: H - T - B, fill: 'transparent' }, svg);
      const tip = tipFor(host);
      const pick = e => { const r = svg.getBoundingClientRect(); return Math.round(clamp(((e.clientX - r.left) * W / r.width - L) / (W - L - R)) * (labels.length - 1)); };
      hit.addEventListener('pointermove', e => {
        const i = pick(e);
        guide.setAttribute('x1', x(i)); guide.setAttribute('x2', x(i)); guide.setAttribute('opacity', 1);
        dots.forEach((ds, k) => ds.forEach((d, j) => d.setAttribute('r', j === i ? 6.5 : rad(series[k]))));
        const head = tipTitle ? tipTitle(i) : labels[i];
        placeTip(tip, host, svg, x(i), Math.min(...series.map(s => y(s.values[i]))) - 8,
          `<b>${head}</b>` + series.map(s => `<div><i style="background:${s.color}"></i>${s.name}: <strong>${s.values[i].toFixed(1)}%</strong></div>`).join(''));
      });
      hit.addEventListener('pointerleave', () => {
        tip.style.opacity = 0; guide.setAttribute('opacity', 0);
        dots.forEach((ds, k) => ds.forEach(d => d.setAttribute('r', rad(series[k]))));
      });
      return p => rect.setAttribute('width', L - 10 + p * (W - L + 10));
    }, 1250);
  }

  // Use paired horizontal bars when the seven selector names cannot fit side by side.
  function eventRows(host, W, groups, series, tipFmt) {
    const H = groups.length * 52;
    const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Valid selection and false intervention rates' }, host);
    const tip = tipFor(host), bars = [];
    groups.forEach((group, i) => {
      const y = i * 52;
      svgEl('text', { x: 0, y: y + 13, class: 'val' }, svg).textContent = group.replace(/-\n/g, '-').replace(/\n/g, ' ');
      series.forEach((s, j) => {
        const v = s.values[i], top = y + 19 + j * 12;
        svgEl('rect', { x: 0, y: top, width: W - 49, height: 8, rx: 2, fill: 'var(--track)' }, svg);
        const bar = svgEl('rect', { x: 0, y: top, width: 0, height: 8, rx: 2, fill: s.color }, svg);
        bars.push({ bar, width: (W - 49) * v / 100 });
        svgEl('text', { x: W, y: top + 8, 'text-anchor': 'end', style: 'fill:' + s.color + ';font-size:11px' }, svg).textContent = v + '%';
      });
      const hit = svgEl('rect', { x: 0, y, width: W, height: 46, fill: 'transparent' }, svg);
      hit.addEventListener('pointermove', () => placeTip(tip, host, svg, W / 2, y, tipFmt(null, null, i)));
      hit.addEventListener('pointerleave', () => { tip.style.opacity = 0; });
    });
    return p => bars.forEach(({ bar, width }) => bar.setAttribute('width', width * p));
  }

  function barChart(host, { groups, series, max = 100, ticks = [0, 25, 50, 75, 100], xTitle, unit = '%', labelFmt, tipFmt, multiline = false }) {
    mount(host, (host, W) => {
      if (host.id === 'chartEvent' && W < 535) return eventRows(host, W, groups, series, tipFmt);
      const wrapNames = W < 385;
      const H = Math.round(clamp(W * .52, 260, 340)), L = 34, R = 8, T = 26, B = (multiline || wrapNames ? 50 : 36) + (xTitle ? 18 : 0);
      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, host);
      const y = v => T + (1 - v / max) * (H - T - B), gw = (W - L - R) / groups.length;
      const gap = Math.min(series.length > 4 ? 3 : 4, gw / (series.length * 4));
      const bw = Math.min(36, (gw * .82 - gap * (series.length - 1)) / series.length);
      const grid = svgEl('g', { class: 'grid' }, svg);
      ticks.forEach(v => {
        svgEl('line', { x1: L, x2: W - R, y1: y(v), y2: y(v) }, grid);
        svgEl('text', { x: L - 7, y: y(v) + 4, 'text-anchor': 'end' }, svg).textContent = v;
      });
      const bars = [], tip = tipFor(host);
      groups.forEach((gname, gi) => {
        const cx = L + gw * (gi + .5);
        const label = wrapNames ? String(gname).replace(' (', '\n(').replace(/^(Sync|Aligned)/, '$1\n') : gname;
        const lines = label.split('\n');
        const gt = svgEl('text', { x: cx, y: H - B + 18, 'text-anchor': 'middle', style: `fill:var(--intro);font-size:${W < 460 ? 10.5 : 11.5}px` }, svg);
        lines.forEach((ln, li) => {
          const ts = svgEl('tspan', { x: cx, dy: li === 0 ? 0 : 13 }, gt);
          ts.textContent = ln;
        });
        series.forEach((s, si) => {
          const v = s.values[gi], bx = cx - (series.length * bw + (series.length - 1) * gap) / 2 + si * (bw + gap);
          const r = svgEl('rect', { x: bx, y: y(0), width: bw, height: 0, rx: 3, fill: s.color }, svg);
          const showLab = bw + gap >= (series.length === 4 ? 20 : 15);
          const lab = svgEl('text', {
            x: bx + bw / 2, y: y(v) - 6, 'text-anchor': 'middle', class: 'val',
            style: `fill:${s.color};opacity:0;font-size:${bw < 22 ? 9.5 : 11.5}px`
          }, svg);
          lab.textContent = showLab ? (labelFmt ? labelFmt(v, s, gi) : (Number.isInteger(v) ? v : v.toFixed(1))) : '';
          const hit = svgEl('rect', { x: bx - gap / 2, y: T, width: bw + gap, height: H - T - B, fill: 'transparent' }, svg);
          hit.addEventListener('pointermove', () => placeTip(tip, host, svg, bx + bw / 2, y(v) - 10,
            tipFmt ? tipFmt(v, s, gi) : `<b>${gname.replace(/\n/g, ' ')}</b><i style="background:${s.color}"></i>${s.name}: <strong>${v}${unit}</strong>`));
          hit.addEventListener('pointerleave', () => { tip.style.opacity = 0; });
          bars.push({ r, lab, v, showLab });
        });
      });
      if (xTitle) svgEl('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle', class: 'axis-title' }, svg).textContent = xTitle;
      return p => bars.forEach(b => {
        const h = (y(0) - y(b.v)) * p;
        b.r.setAttribute('y', y(0) - h); b.r.setAttribute('height', h);
        if (b.showLab) b.lab.style.opacity = p > .82 ? (p - .82) / .18 : 0;
      });
    }, 1050);
  }

  function taskDualBars(host, tasks) {
    mount(host, (host, W) => {
      const stacked = W < 440, rowH = stacked ? 54 : 38;
      const L = stacked ? 0 : Math.round(clamp(W * .34, 130, 182)), R = 76, T = 10;
      const H = T + tasks.length * rowH + 14;
      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Per-task natural closed-loop success' }, host);
      const x = v => L + (v / 30) * (W - L - R);
      const tip = tipFor(host);
      const items = tasks.map((row, i) => {
        const yy = T + i * rowH, by = stacked ? yy + 20 : yy + 7;
        const lbl = svgEl('text', stacked ? { x: 0, y: yy + 13 } : { x: L - 10, y: yy + 21, 'text-anchor': 'end' }, svg);
        lbl.textContent = row.task;
        lbl.setAttribute('style', 'fill:var(--intro);font:500 12.5px var(--sans)');
        svgEl('rect', { x: L, y: by, width: W - L - R, height: 20, rx: 4, fill: 'var(--track)' }, svg);
        // Oracle ceiling marker
        const ox = x(row.oracle);
        svgEl('line', { x1: ox, x2: ox, y1: by - 2, y2: by + 22, stroke: COL.oracle, 'stroke-width': 2, 'stroke-dasharray': '3 2' }, svg);
        // CoWAM bar (back/wider) and Selective Control bar (overlay slim lower bar)
        const bC = svgEl('rect', { x: L, y: by + 1, width: 0, height: 10, rx: 3, fill: COL.ours }, svg);
        const bS = svgEl('rect', { x: L, y: by + 12, width: 0, height: 7, rx: 2.5, fill: COL.sel, opacity: .88 }, svg);
        const val = svgEl('text', { x: L + 8, y: by + 14, class: 'val', style: `fill:${COL.glight};opacity:0;font-size:12px` }, svg);
        const diff = row.cowam - row.selective;
        val.textContent = `${row.cowam}/30 (+${diff})`;
        const hit = svgEl('rect', { x: L, y: by - 3, width: W - L, height: 26, fill: 'transparent' }, svg);
        hit.addEventListener('pointermove', () => placeTip(tip, host, svg, x(row.cowam), by,
          `<b>${row.task} (30 paired seeds)</b>` +
          `<div><i style="background:${COL.ours}"></i>CoWAM: <strong>${row.cowam}/30</strong> (${(row.cowam / 30 * 100).toFixed(1)}%)</div>` +
          `<div><i style="background:${COL.sel}"></i>Selective Control: <strong>${row.selective}/30</strong> (+${diff} gain)</div>` +
          `<div><i style="background:${COL.oracle}"></i>Same-Pool Oracle: <strong>${row.oracle}/30</strong></div>`));
        hit.addEventListener('pointerleave', () => { tip.style.opacity = 0; });
        return { bC, bS, val, row };
      });
      return p => items.forEach(({ bC, bS, val, row }) => {
        const wC = (x(row.cowam) - L) * p, wS = (x(row.selective) - L) * p;
        bC.setAttribute('width', wC); bS.setAttribute('width', wS);
        val.setAttribute('x', Math.max(L + wC + 8, x(row.oracle) + 7));
        val.style.opacity = p > .8 ? (p - .8) / .2 : 0;
      });
    }, 1050);
  }

  /* ─────────── tables ─────────── */
  function table(host, spec) {
    if (!host) return;
    const { cols, rows, better = [], note, digits } = spec;
    const dataRows = rows.filter(r => r[cols.length] !== 'group');
    const best = cols.map((_, j) => {
      if (!better[j]) return null;
      const vals = dataRows.map(r => r[j]).filter(v => typeof v === 'number');
      if (!vals.length) return null;
      return better[j] === 'max' ? Math.max(...vals) : Math.min(...vals);
    });
    let h = '<table><thead><tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr></thead><tbody>';
    rows.forEach(r => {
      const tag = r[cols.length] || '';
      if (tag === 'group') {
        h += `<tr class="group"><td colspan="${cols.length}">${r[0]}</td></tr>`;
        return;
      }
      h += `<tr class="${tag}">` + cols.map((_, j) => {
        const v = r[j];
        if (j === 0) return `<td>${v}</td>`;
        const s = typeof v !== 'number' ? (v === '' ? '—' : v) : (digits && digits[j] !== null ? v.toFixed(digits[j]) : String(v));
        return `<td class="${typeof v === 'number' && v === best[j] ? 'best' : ''}">${s}</td>`;
      }).join('') + '</tr>';
    });
    host.innerHTML = '<div class="table-scroll">' + h + '</tbody></table></div>' +
      (note ? `<p class="tnote">${note}</p>` : '');
  }

  /* ─────────── Section 02: Event audit & Natural closed-loop ─────────── */
  const E = D.eventChart;
  barChart($('#chartEvent'), {
    groups: E.methods, multiline: true, max: 100, ticks: [0, 25, 50, 75, 100],
    series: [
      { name: 'Valid selection ↑', color: COL.ours, values: E.valid },
      { name: 'False intervention ↓', color: COL.fc, values: E.falseRate }
    ],
    tipFmt: (v, s, gi) => `<b>${E.methods[gi].replace(/\n/g, ' ')}</b>` +
      `<div><i style="background:${COL.ours}"></i>Valid: <strong>${E.validCount[gi]} (${E.valid[gi].toFixed(1)}%)</strong></div>` +
      `<div><i style="background:${COL.fc}"></i>False: <strong>${E.falseCount[gi]} (${E.falseRate[gi].toFixed(1)}%)</strong></div>` +
      `<div><i style="background:${COL.sel}"></i>Harm: <strong>${E.harmCount[gi]} (${E.harmRate[gi].toFixed(1)}%)</strong></div>`
  });
  taskDualBars($('#chartNaturalTasks'), D.naturalTasks);
  table($('#tblEvent'), D.eventTable);
  table($('#tblNatural'), D.naturalAgg);
  table($('#tblFamilies'), D.eventFamilies);

  /* ─────────── Section 03: Physical Dual- & Four-Arm PiPER ─────────── */
  const P = D.physicalCharts;
  barChart($('#chartPhysicalSR'), {
    groups: P.regimes, max: 85, ticks: [0, 20, 40, 60, 80],
    series: P.methods.map(m => ({ name: m.name, color: COL[m.key], values: m.sr })),
    labelFmt: v => v.toFixed(1),
    tipFmt: (v, s, gi) => `<b>${P.regimes[gi]}</b><i style="background:${s.color}"></i>${s.name}: <strong>${v.toFixed(2)}% SR</strong>`
  });
  barChart($('#chartPhysicalVR'), {
    groups: P.regimes, max: 40, ticks: [0, 10, 20, 30, 40],
    series: P.methods.map(m => ({ name: m.name, color: COL[m.key], values: m.vr })),
    labelFmt: v => v.toFixed(1),
    tipFmt: (v, s, gi) => `<b>${P.regimes[gi]}</b><i style="background:${s.color}"></i>${s.name}: <strong>${v.toFixed(2)}% VR</strong>`
  });
  table($('#tblPhysical'), D.physicalTable);

  /* ─────────── Section 04: robosuite closed-loop & scaling ─────────── */
  const RS = D.robosuiteChart;
  barChart($('#chartRobosuite'), {
    groups: RS.tasks, max: 100, ticks: [0, 25, 50, 75, 100],
    series: RS.series.map(s => ({ ...s, color: COL[s.key] })),
    labelFmt: v => Math.round(v),
    tipFmt: (v, s, gi) => `<b>${RS.tasks[gi]} · ${s.name}</b>` +
      `<div><i style="background:${s.color}"></i>Success: <strong>${v.toFixed(1)}%</strong></div>` +
      `<div>Overall Viol: <strong>${s.viol}%</strong> · Harm: <strong>${s.harm}%</strong> · Ovr: <strong>${s.ovr}%</strong></div>`
  });
  const SC = D.scalingChart;
  lineChart($('#chartScaling'), {
    labels: SC.k, min: 0, max: 102, ticks: [0, 25, 50, 75, 100],
    xTitle: 'Candidate pool size K (80 independent states each)',
    series: [
      { name: 'CoWAM rescue ↑', color: COL.ours, values: SC.cowamRescue },
      { name: 'Future-Consensus false ↓', color: COL.sel, values: SC.fcFalse, dash: true },
      { name: 'CoWAM false ↓', color: COL.con, values: SC.cowamFalse, dash: true }
    ],
    notes: [
      { s: 0, i: 3, dy: -11, anchor: 'end', text: '95.0%' },
      { s: 1, i: 3, dy: -10, anchor: 'end', text: '53.8%' },
      { s: 2, i: 3, dy: -10, anchor: 'end', text: '6.3%' }
    ],
    tipTitle: i => `${SC.k[i]} (${SC.opp[i]} oracle-confirmed opportunities)`
  });
  table($('#tblRobosuite'), D.robosuiteTable);
  table($('#tblRoboFactory'), D.robofactoryTable);
  table($('#tblProposer'), D.proposerTable);

  /* ─────────── Section 05: Interactive Gate-Threshold Explorer & Ablations ─────────── */
  (function thresholdExplorer() {
    const tl = $('#thrTimeline'), slider = $('#thrSlider'), barsHost = $('#thrBars');
    if (!tl || !slider || !barsHost) return;
    for (let k = 0; k < 30; k++) tl.appendChild(document.createElement('i'));
    const tiles = $$('i', tl);
    const barDefs = [
      { label: 'Valid rescues (/150)', key: 'validPct', color: COL.ours },
      { label: 'False overrides (/180)', key: 'falsePct', color: COL.sel },
      { label: 'Harmful (/180)', key: 'harmPct', color: COL.fc }
    ];
    const barNodes = barDefs.map(def => {
      const d = document.createElement('div');
      d.className = 'ctx-bar';
      d.innerHTML = `<span>${def.label}</span><span class="track"><i style="background:${def.color}"></i></span><b></b>`;
      barsHost.appendChild(d);
      return { d, def };
    });
    function render(idx) {
      const st = D.thresholds[idx];
      const validPct = (st.valid / 150) * 100;
      const falsePct = (st.falseN / 180) * 100;
      const harmPct = (st.harmN / 180) * 100;
      const onCount = Math.round((st.valid / 150) * 30);
      const warnCount = Math.max(0, Math.round((st.falseN / 180) * 18));
      tiles.forEach((t, k) => {
        t.classList.toggle('on', k < onCount && k < 30 - warnCount);
        t.classList.toggle('warn', k >= 30 - warnCount);
      });
      $('#thrScale').textContent = st.scale;
      const reg = $('#thrRegion');
      reg.textContent = st.region;
      reg.className = 'grp' + (st.cls ? ' ' + st.cls : '');
      $('#thrValid').textContent = `${st.valid} / 150`;
      $('#thrSub').textContent = `${validPct.toFixed(1)}% valid · ${st.falseN}/180 false · ${st.harmN}/180 harm`;
      const vals = {
        validPct: { w: validPct, txt: `${st.valid}/150 (${validPct.toFixed(1)}%)` },
        falsePct: { w: Math.min(100, falsePct * 4), txt: `${st.falseN}/180 (${falsePct.toFixed(1)}%)` },
        harmPct: { w: Math.min(100, harmPct * 8), txt: `${st.harmN}/180 (${harmPct.toFixed(1)}%)` }
      };
      barNodes.forEach(({ d, def }) => {
        d.querySelector('i').style.width = vals[def.key].w.toFixed(1) + '%';
        d.querySelector('b').textContent = vals[def.key].txt;
      });
      $('#thrNote').textContent = st.note;
    }
    let touched = false;
    slider.addEventListener('input', () => { touched = true; render(+slider.value); });
    render(2);
    onView($('#thrExplorer'), async () => {
      if (reduced) return;
      for (const i of [0, 1, 2, 3, 4, 2]) {
        if (touched) return;
        slider.value = i; render(i);
        await new Promise(r => setTimeout(r, 620));
      }
    }, .45);
  })();

  table($('#tblAblGate'), D.ablationGate);
  table($('#tblAblRep'), D.ablationRep);

  /* ─────────── scoped tabs ─────────── */
  $$('.tab-group').forEach(grp => {
    const tabs = $$('.tab', grp), panes = $$('.tabpane', grp);
    tabs.forEach(b => b.addEventListener('click', () => {
      tabs.forEach(x => { x.classList.toggle('is-on', x === b); x.setAttribute('aria-selected', x === b ? 'true' : 'false'); });
      panes.forEach(p => p.classList.toggle('is-on', p.dataset.pane === b.dataset.tab));
    }));
  });

  /* ─────────── click-to-zoom lightbox ─────────── */
  const lb = $('#lightbox'), lbImg = $('#lightboxImg'), lbCap = $('#lightboxCap'), lbClose = $('#lightboxClose');
  // Each paper plate is one image. Clip only its photos, keeping the camera
  // headings and row labels. The same normalized clip scales with the lightbox.
  const plates = {
    fig_real_four_arm: [1800,915, [[4,440],[454,892],[906,1342],[1357,1794]], [[5,441],[470,906]]],
    fig_lift_pot: [1800,357, [[172,371],[376,574],[580,778],[783,982],[987,1185],[1191,1389],[1394,1593],[1598,1796]], [[33,183],[197,346]]],
    fig_main_cases: [1400,604, [[212,601],[609,997],[1005,1393]], [[52,344],[352,597]]],
    fig_robosuite_cases: [1400,808, [[212,601],[609,997],[1005,1393]], [[52,296],[304,549],[557,801]]],
    fig_three_arm_case: [1400,709, [[6,463],[472,928],[937,1393]], [[6,350],[358,702]]],
    fig_task_structures: [1200,740, [[5,300],[303,598],[602,897],[900,1195]], [[46,268],[279,502],[513,735]]]
  };
  const masks = svgEl('svg',{width:0,height:0,'aria-hidden':true},document.body);
  masks.style.position = 'absolute';
  const defs = svgEl('defs',{},masks);
  function roundFrames(img) {
    const id = img.src.split('/').pop().split('.')[0];
    if (!plates[id]) return;
    const [width,height,cols,rows] = plates[id];
    img.width = width;
    img.height = height;
    const clip = svgEl('clipPath',{id:'clip-'+id,clipPathUnits:'objectBoundingBox'},defs);
    if (cols[0][0]>10) svgEl('rect',{width:(cols[0][0]-3)/width,height:1},clip);
    if (rows[0][0]>10) svgEl('rect',{width:1,height:(rows[0][0]-2)/height},clip);
    for (const [x,right] of cols) for (const [y,bottom] of rows) {
      const r = Math.min(18,(bottom-y)*.077);
      svgEl('rect',{x:x/width,y:y/height,width:(right-x)/width,height:(bottom-y)/height,
        rx:r/width,ry:r/height},clip);
    }
    img.style.clipPath = 'url(#clip-'+id+')';
  }
  let lastStage;
  function closeLb() {
    if (!lb.classList.contains('is-open')) return;
    lb.classList.remove('is-open');
    coco.inert = false;
    lastStage.focus({ preventScroll: true });
  }
  $$('.fig-stage[data-zoom]').forEach(stage => {
    const img = stage.querySelector('img');
    roundFrames(img);
    // Native lazy loading can fetch the full overview while the hero is still visible.
    if (img.dataset.src) {
      onView(stage.closest('section'), () => { img.src = img.dataset.src; }, 0);
    }
    stage.tabIndex = 0;
    stage.setAttribute('role', 'button');
    stage.setAttribute('aria-label', 'Enlarge: ' + img.alt);
    stage.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        stage.click();
      }
    });
    stage.addEventListener('click', () => {
      lastStage = stage;
      $('#fullFigure').href = lbImg.src = img.dataset.src || img.src;
      lbImg.alt = img.alt;
      lbImg.style.clipPath = img.style.clipPath;
      lbCap.textContent = stage.dataset.caption || img.alt;
      lb.classList.add('is-open');
      coco.inert = true;
      lbClose.focus({ preventScroll: true });
    });
  });
  lb.addEventListener('click', e => { if (e.target === lb || e.target === lbClose) closeLb(); });
  lb.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeLb();
    if (e.key === 'Tab') {
      e.preventDefault();
      (document.activeElement === lbClose ? $('#fullFigure') : lbClose).focus();
    }
  });
})();
