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
  const COL = {
    g: cssVar('--g'), glight: cssVar('--glight'), ours: cssVar('--ours'),
    sel: cssVar('--sel'), con: cssVar('--con'), rgbd: cssVar('--rgbd'),
    fc: cssVar('--fc'), oracle: cssVar('--oracle'), bg: cssVar('--bg')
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

  /* ─────────── sticky nav visibility & active section ─────────── */
  const nav = $('#nav');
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
      setTimeout(() => { e.target.textContent = 'Copy'; }, 1600);
    });
  }

  /* ─────────── hero canvas: brick-red candidate-contract tile field ─────────── */
  (function tiles() {
    const cv = $('#tiles');
    if (!cv) return;
    const ctx = cv.getContext('2d'), host = cv.parentElement;
    let W = 0, H = 0, S = 24, cols = 0, rows = 0, visible = true, mx = -1e4, my = -1e4, raf = 0;
    const hash = (x, y) => {
      let h = (x * 374761393 + y * 668265263) | 0;
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
    };
    function size() {
      const dpr = Math.min(2, devicePixelRatio || 1);
      W = cv.clientWidth; H = cv.clientHeight;
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      S = W < 700 ? 18 : 24;
      cols = Math.ceil(W / S) + 1; rows = Math.ceil(H / S) + 1;
    }
    function draw(t) {
      ctx.clearRect(0, 0, W, H);
      const gateX = Math.round(W * .74 / S) * S;
      const win = (0.22 + 0.20 * (0.5 + 0.5 * Math.sin(t * .00022))) * W;
      const sweep = ((t * .048) % (W + 600)) - 300, q = S - 7;
      for (let j = 0; j < rows; j++) {
        const y = j * S, vf = Math.pow(Math.sin(Math.PI * clamp((y + S / 2) / H)), .7);
        for (let i = 0; i < cols; i++) {
          const x = i * S, n = hash(i, j), dx = gateX - x;
          let g = 0;
          if (dx > 0 && dx < win) g = Math.pow(1 - dx / win, 1.8) * (.45 + .55 * (0.5 + 0.5 * Math.sin(t * .0016 + n * 6.283)));
          else if (dx <= 0 && dx > -S * 5) g = .34 * n * (0.5 + 0.5 * Math.sin(t * .005 + i * 1.7 + j));
          const md = Math.hypot(x - mx, y - my);
          if (md < 175) g = Math.max(g, (1 - md / 175) * .8);
          g += Math.exp(-Math.pow((x - sweep) / 70, 2)) * .34 * n;
          const a = (.028 + .046 * n) * vf;
          ctx.fillStyle = g > .03
            ? `rgba(216,90,66,${Math.min(.86, a + g * .54 * vf).toFixed(3)})`
            : `rgba(246,234,230,${a.toFixed(3)})`;
          ctx.fillRect(x + 3.5, y + 3.5, q, q);
        }
      }
      ctx.fillStyle = 'rgba(247,197,182,.26)';
      ctx.fillRect(gateX + S / 2, 0, 1, H);
    }
    const loop = t => { draw(t); raf = visible ? requestAnimationFrame(loop) : 0; };
    size();
    addEventListener('resize', () => { size(); if (reduced) draw(4000); });
    host.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); mx = e.clientX - r.left; my = e.clientY - r.top; });
    host.addEventListener('pointerleave', () => { mx = my = -1e4; });
    if (reduced) { draw(4000); return; }
    new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible && !raf) raf = requestAnimationFrame(loop); }).observe(host);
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
      svgEl('text', { x: (L + W - R) / 2, y: H - 8, 'text-anchor': 'middle', class: 'axis-title' }, svg).textContent = xTitle;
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
      const guide = svgEl('line', { x1: 0, x2: 0, y1: T, y2: H - B, stroke: 'rgba(246,234,230,.25)', 'stroke-dasharray': '3 4', opacity: 0 }, svg);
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

  function barChart(host, { groups, series, max = 100, ticks = [0, 25, 50, 75, 100], xTitle, unit = '%', labelFmt, tipFmt, multiline = false }) {
    mount(host, (host, W) => {
      const H = Math.round(clamp(W * .52, 260, 340)), L = 38, R = 8, T = 26, B = (multiline ? 50 : 36) + (xTitle ? 18 : 0);
      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, host);
      const y = v => T + (1 - v / max) * (H - T - B), gw = (W - L - R) / groups.length;
      const gap = series.length > 4 ? 3 : 4;
      const bw = Math.min(36, Math.max(8, (gw * .82 - gap * (series.length - 1)) / series.length));
      const grid = svgEl('g', { class: 'grid' }, svg);
      ticks.forEach(v => {
        svgEl('line', { x1: L, x2: W - R, y1: y(v), y2: y(v) }, grid);
        svgEl('text', { x: L - 7, y: y(v) + 4, 'text-anchor': 'end' }, svg).textContent = v;
      });
      const bars = [], tip = tipFor(host);
      groups.forEach((gname, gi) => {
        const cx = L + gw * (gi + .5);
        const lines = String(gname).split('\n');
        const gt = svgEl('text', { x: cx, y: H - B + 18, 'text-anchor': 'middle', style: `fill:#ebe0dc;font-size:${W < 460 ? 10.5 : 11.5}px` }, svg);
        lines.forEach((ln, li) => {
          const ts = svgEl('tspan', { x: cx, dy: li === 0 ? 0 : 13 }, gt);
          ts.textContent = ln;
        });
        series.forEach((s, si) => {
          const v = s.values[gi], bx = cx - (series.length * bw + (series.length - 1) * gap) / 2 + si * (bw + gap);
          const r = svgEl('rect', { x: bx, y: y(0), width: bw, height: 0, rx: 3, fill: s.color }, svg);
          const showLab = bw >= 13;
          const lab = svgEl('text', {
            x: bx + bw / 2, y: y(v) - 6, 'text-anchor': 'middle', class: 'val',
            style: `fill:${s.color};opacity:0;font-size:${bw < 18 ? 9.5 : 11.5}px`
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
        lbl.setAttribute('style', 'fill:#e9deda;font:500 12.5px var(--sans)');
        svgEl('rect', { x: L, y: by, width: W - L - R, height: 20, rx: 4, fill: 'rgba(246,234,230,.05)' }, svg);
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
    host.innerHTML = h + '</tbody></table>' + (note ? `<p class="tnote">${note}</p>` : '');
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
  const closeLb = () => { if (lb) lb.classList.remove('is-open'); };
  $$('.fig-stage[data-zoom]').forEach(stage => {
    stage.addEventListener('click', () => {
      const img = stage.querySelector('img');
      if (!img || !lb) return;
      lbImg.src = img.src;
      lbImg.alt = img.alt || '';
      lbImg.classList.toggle('is-dark', stage.classList.contains('dark'));
      lbCap.textContent = stage.dataset.caption || img.alt || '';
      lb.classList.add('is-open');
    });
  });
  if (lb) lb.addEventListener('click', e => { if (e.target === lb || e.target === lbClose) closeLb(); });
  addEventListener('keydown', e => { if (e.key === 'Escape') closeLb(); });
})();
