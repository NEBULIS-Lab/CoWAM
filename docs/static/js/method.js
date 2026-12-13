(() => {
  'use strict';

  // Eqs. (2), (4)-(6). Only alternatives face the six tests; the nominal
  // supplies the reference even when it violates the current contract.
  function bounds(values, penalty) {
    const mean = values.reduce((a, b) => a + b) / values.length;
    const variance = values.reduce((s, x) => s + (x - mean) ** 2, 0) / (values.length - 1);
    return mean + penalty * Math.sqrt(variance);
  }

  function evidence(row, active, cfg) {
    const contract = active.every((on, j) => !on || row.pass[j]);
    const risk = bounds(row.risk, cfg.riskPenalty);
    const utility = bounds(row.utility, -cfg.utilityPenalty);
    const confidence = Math.min(...row.confidence.filter((_, j) => active[j]));
    const score = utility + cfg.bonus * row.opportunity - cfg.cost * risk;
    return { ...row, contract, risk, utility, confidence, score };
  }

  function decide(pool, cfg) {
    const base = pool[0];
    let chosen = null;
    const checks = pool.map(({ contract, risk, utility, opportunity, confidence, score }, i) => {
      if (!i) return [];
      const tests = [
        contract, risk <= cfg.cap, utility >= base.utility - cfg.tolerance,
        opportunity >= cfg.opportunity, confidence >= cfg.confidence,
        score - base.score >= cfg.margin
      ];
      // Strict comparison preserves the proposer order in a tie.
      if (tests.every(Boolean) && (chosen === null || score > pool[chosen].score)) chosen = i;
      return tests;
    });
    if (chosen === null && base.contract) chosen = 0;
    return { checks, chosen, outcome: chosen === null ? 'Abstain' : chosen ? 'Override' : 'Preserve' };
  }

  // The two relative vertical displacement traces from examples/lift_pot.py.
  function lift(delayed) {
    const frames = Array.from({ length: 9 }, (_, i) => ({
      left: 0.2 * i / 8, right: delayed ? 0.2 * Math.max(0, i - 4) / 4 : 0.2 * i / 8
    }));
    const maxGap = Math.max(...frames.map(p => Math.abs(p.left - p.right)));
    return { frames, maxGap, pass: maxGap <= 0.08 };
  }

  // Illustrative inputs only. No measured outcomes or chart data enter this example.
  function example(validNominal, relation) {
    const active = [true, true, false];
    const cfg = {
      riskPenalty: .5, utilityPenalty: .5, bonus: .1, cost: .2,
      cap: .2, tolerance: .02, opportunity: .7, confidence: .7
    };
    const pool = [
      { pass: [lift(!validNominal).pass, true, true], utility: [.5, .55, .6], opportunity: .3 },
      { pass: [true, false, true], utility: [.8, .85, .9], opportunity: .9 },
      { pass: [lift(false).pass, true, true], utility: [.7, .75, .8], opportunity: .8 }
    ].map(row => evidence({ risk: [.06, .1, .14], confidence: [.9, .8, .4], ...row }, active, cfg));
    const gap = pool[2].score - pool[0].score;
    cfg.margin = gap * [0.6, 1, 1.4][relation];
    return { active, pool, ...decide(pool, cfg) };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { evidence, decide, lift, example };
    return;
  }

  const root = document.getElementById('decision');
  const physical = document.getElementById('deployment');
  const paper = root.querySelector('.cw-paper');
  const back = document.querySelector('.cw-back');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const tabs = ['Overview', 'Candidates', 'Contracts', 'Verifier', 'Gate'];
  const names = ['Nominal', 'Alt 1', 'Alt 2'];
  const rules = ['Synchronization', 'Role compatibility', 'Collision convergence'];
  const gates = [
    ['Contract', 'g<sub>i</sub> = 1', 'Every active obligation must hold.'],
    ['Risk', 'R<sub>i</sub><sup>+</sup> ≤ τ<sub>r</sub>', 'Disagreement raises the risk estimate.'],
    ['Utility', 'U<sub>i</sub><sup>−</sup> ≥ U<sub>0</sub><sup>−</sup> − ε<sub>u</sub>', 'Retain progress relative to the nominal action.'],
    ['Opportunity', 'ô<sub>i</sub> ≥ τ<sub>o</sub>', 'An improvement over the nominal action must be likely.'],
    ['Confidence', 'Q<sub>i</sub> ≥ τ<sub>q</sub>', 'Even the least confident active check must clear the floor.'],
    ['Margin', 'S<sub>i</sub> − S<sub>0</sub> ≥ τ<sub>m</sub>', 'The score gain must justify the switch.']
  ];
  const state = {
    tab: 0, selected: 2, valid: false, relation: 0, rule: 0, frame: 4,
    evidence: false, structured: false, channel: 2, spread: 1
  };

  // Lucide icons, ISC. See static/images/lucide-license.txt.
  const paths = {
    'maximize-2': '<path d="M15 3h6v6" /><path d="m21 3-7 7" /><path d="m3 21 7-7" /><path d="M9 21H3v-6" />',
    'minimize-2': '<path d="m14 10 7-7" /><path d="M20 10h-6V4" /><path d="m3 21 7-7" /><path d="M4 14h6v6" />',
    'play': '<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z" />',
    'pause': '<rect x="14" y="3" width="5" height="18" rx="1" /><rect x="5" y="3" width="5" height="18" rx="1" />',
    'rotate-ccw': '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" /><path d="M3 3v5h5" />',
    'arrow-up-right': '<path d="M7 7h10v10" /><path d="M7 17 17 7" />',
    'arrow-right': '<path d="M5 12h14" /><path d="m12 5 7 7-7 7" />',
    'arrow-down': '<path d="M12 5v14" /><path d="m19 12-7 7-7-7" />',
    'check': '<path d="M20 6 9 17l-5-5" />',
    'x': '<path d="M18 6 6 18" /><path d="m6 6 12 12" />',
    'lock-keyhole': '<circle cx="12" cy="16" r="1" /><rect x="3" y="10" width="18" height="12" rx="2" /><path d="M7 10V7a5 5 0 0 1 10 0v3" />',
    'image': '<rect width="18" height="18" x="3" y="3" rx="2" ry="2" /><circle cx="9" cy="9" r="2" /><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21" />',
    'repeat-2': '<path d="m2 9 3-3 3 3" /><path d="M13 18H7a2 2 0 0 1-2-2V6" /><path d="m22 15-3 3-3-3" /><path d="M11 6h6a2 2 0 0 1 2 2v10" />'
  };
  function icon(name) {
    return `<svg class="cw-icon" viewBox="0 0 24 24" aria-hidden="true">${paths[name]}</svg>`;
  }

  function tool(action, glyph, label) {
    return `<button class="cw-tool" data-${action} aria-label="${label}" title="${label}">${icon(glyph)}</button>`;
  }

  function options(action, labels, selected, title) {
    return `<div class="cw-options" role="group" aria-label="${title}">${labels.map((name, i) =>
      `<button data-${action}="${i}" aria-pressed="${i === Number(selected)}">${name}</button>`
    ).join('')}</div>`;
  }

  function mark(test) {
    if (test == null) return '<span class="cw-skip" aria-label="Inactive">–</span>';
    return `<span class="${test ? 'cw-yes' : 'cw-no'}" role="img" aria-label="${test ? 'Pass' : 'Fail'}">${icon(test ? 'check' : 'x')}</span>`;
  }

  const arrow = icon('arrow-right');
  const img = (src, alt) => `<img loading="lazy" src="static/images/method-${src}.jpg" alt="${alt}">`;
  const selected = i => i === state.selected ? 'cw-selected' : '';
  const camera = () => `<span class="cw-camera">${img('rgb', 'RGB view of two grippers')}${img('depth', 'Corresponding depth view')}</span>`;

  function heading(i, text) {
    return `<button class="cw-heading" data-tab="${i}"><span>${'ABCD'[i - 1]}</span>${text}${icon('arrow-up-right')}</button>`;
  }

  // A changed nominal is a schematic, not the original delayed forecast.
  function synchronizedStrip() {
    const { frames } = lift(false);
    return `<svg class="cw-sync" viewBox="0 0 210 71" role="img" aria-label="Synchronized nominal lift illustration">
      ${[0,4,8].map((frame, j) => `<g transform="translate(${70 * j + 3} 0)">
        <rect x="0" y="7" width="64" height="57" rx="2" fill="var(--track)"/>
        <g transform="translate(0 ${44 - frames[frame].left * 113})">
          <path d="M18 0h28v6q0 7-6 7H24q-6 0-6-7ZM18 4h-6M46 4h6" stroke="var(--secondary)" stroke-width="2" fill="var(--line2)"/>
          <path d="M6 -11l5 10m-4 0h7v7" stroke="var(--con)" fill="none" stroke-width="3"/>
          <path d="M58 -11l-5 10m4 0h-7v7" stroke="var(--accent)" fill="none" stroke-width="3"/>
        </g></g>`).join('')}
    </svg>`;
  }

  function candidates() {
    const strips = ['nominal', 'alternative', 'synchronized'];
    return `<div class="cw-strips" role="group" aria-label="Inspect a candidate">${strips.map((src, i) => `
      <button data-select="${i}" aria-pressed="${i === state.selected}">
        <span>${names[i]} <i>a<sub>${i}</sub> ${arrow} ẑ<sub>${i}</sub></i></span>
        <span class="cw-film">${i === 0 && state.valid ? synchronizedStrip() : img(src, 'Illustrative forecast from the paper')}</span>
      </button>`).join('')}</div>`;
  }

  function matrix(d, detail = false) {
    return `<div class="cw-matrix${detail ? ' is-detail' : ''}" role="group" aria-label="Active obligations by candidate">
      <span>Lift phase</span>${names.map((n, i) =>
        `<button data-select="${i}" aria-pressed="${i === state.selected}">${n}</button>`).join('')}
      ${rules.map((r, j) => `
        <button data-rule="${j}" ${detail ? `aria-pressed="${state.rule === j}"` : ''}>
          <i class="${d.active[j] ? 'is-active' : ''}"></i>${r}</button>
        ${d.pool.map((row, i) => `<span class="${selected(i)}" aria-label="${names[i]}: ${r}">${mark(d.active[j] ? row.pass[j] : null)}</span>`).join('')}`).join('')}
      <b>Contract g<sub>i</sub></b>${d.pool.map((p, i) =>
        `<b class="${selected(i)} ${p.contract ? 'cw-ok' : 'cw-fail'}">${p.contract ? 'Pass' : 'Veto'}</b>`).join('')}
    </div>`;
  }

  const channels = ['Coordination failure', 'Collision', 'Synchronization failure', 'Object consistency failure',
    'Role failure', 'Irrecoverable state', 'No progress', 'Task success', 'Progress'];
  function tensor(detail = false) {
    return `<div class="cw-tensor${detail ? ' is-detail' : ''}" aria-label="Three members, eight event logits and one progress estimate each">
      ${[1, 2, 3].map(i => `<span>M${i}</span>${channels.map((c, j) =>
        `<i class="${j === 8 ? 'cw-progress' : ''} ${j === state.channel ? 'cw-pick' : ''}"></i>`).join('')}`).join('')}
    </div>`;
  }

  function gateGrid(d, detail = false) {
    return `<div class="cw-gates${detail ? ' is-detail' : ''}">
      <span>All must pass</span>${[1, 2].map(i => `<button data-select="${i}" aria-pressed="${i === state.selected}">${names[i]}</button>`).join('')}
      ${gates.map(([label, formula, why], j) => `
        <span><b>${label}</b><i>${formula}</i>${detail ? `<small>${why}</small>` : ''}</span>
        ${[1, 2].map(i => `<span class="${selected(i)}" aria-label="${names[i]}: ${label}">${mark(d.checks[i][j])}</span>`).join('')}`).join('')}
    </div>`;
  }

  function branches(d) {
    return `<div class="cw-branches">${['Override', 'Preserve', 'Abstain'].map((word, i) =>
      `<span class="${d.outcome === word ? 'is-chosen' : ''}">${d.outcome === word ? icon('check') : ''}${word}</span>`).join('')}</div>`;
  }

  function overview(d) {
    return `<div class="cw-map">
      <section class="cw-node cw-pool" data-node="1">
        ${heading(1, 'Candidate pool')}
        <div class="cw-note">${icon('lock-keyhole')} Frozen proposer + WAM</div>
        ${candidates()}
      </section>
      <section class="cw-node cw-contract" data-node="2">
        ${heading(2, 'Coordination contracts')}
        ${matrix(d)}
        <div class="cw-compact">Sync &amp; roles ${arrow} ${d.pool.map(p => mark(p.contract)).join('')}</div>
      </section>
      <section class="cw-node cw-verify" data-node="3">
        ${heading(3, 'Event-conditioned verifier')}
        <div class="cw-encode">
          <div>${camera()}<small>Future + action</small></div>
          ${arrow}
          <div>${tensor()}<small>Ensemble</small></div>
          ${arrow}
          <div class="cw-bounds"><b>R⁺ &nbsp; U⁻</b><small>Risk &amp; utility</small></div>
        </div>
        <div class="cw-note">Active events ${arrow} Confidence, opportunity &amp; score</div>
      </section>
      <section class="cw-node cw-gate" data-node="4">
        ${heading(4, 'Selective gate')}
        ${gateGrid(d)}
        <div class="cw-compact">Six checks ${arrow} ${d.chosen ? 'Alt 2 eligible' : 'No eligible alternative'}</div>
        ${branches(d)}
      </section>
      <svg class="cw-wires" aria-hidden="true"></svg>
    </div>`;
  }

  function trace(delayed) {
    const { frames, pass } = lift(delayed);
    const line = side => frames.map(({ [side]: dz }, i) => `${152 + i * 30},${132 - dz * 480}`).join(' ');
    const { left, right } = frames[state.frame];
    const hand = (x, dz, color) => `<g transform="translate(${x} ${132 - dz * 480})" stroke="${color}">
      <path d="M-12 -8v10h6M12 -8v10H6M-8 -17H8v10H-8ZM0 -17v-12" fill="none" stroke-width="4"/>
      <rect x="-6" y="-2" width="12" height="6" rx="1" fill="${color}"/></g>`;
    return `<div class="cw-trace">
      <div><b>${delayed ? 'Delayed right arm' : 'Synchronized arms'}</b>
        <span class="${pass ? 'cw-ok' : 'cw-fail'}">${mark(pass)} ${pass ? 'In sync' : 'Sync veto'}</span></div>
      <svg viewBox="0 0 410 168" role="img" aria-label="${delayed ? 'Right arm starts late, then catches up' : 'Arms rise together'}">
        <path d="M16 132H394M16 84H394M16 36H394" stroke="var(--line2)" stroke-dasharray="4 5"/>
        ${hand(42, left, 'var(--con)')}${hand(102, right, 'var(--number)')}
        <g fill="currentColor" font-size="13" text-anchor="middle">
          <text x="42" y="156">L</text><text x="102" y="156">R</text>
          <text x="152" y="156">Start</text><text x="272" y="156">Lift</text><text x="392" y="156">End</text>
        </g>
        <polyline points="${line('left')}" stroke="var(--con)" stroke-width="4" fill="none"/>
        <polyline points="${line('right')}" stroke="var(--number)" stroke-dasharray="7 6" stroke-width="3" fill="none"/>
        <line x1="${152 + state.frame * 30}" x2="${152 + state.frame * 30}" y1="22" y2="138" stroke="var(--muted)"/>
        <circle cx="${152 + state.frame * 30}" cy="${132 - left * 480}" r="6" fill="var(--con)"/>
        <circle cx="${152 + state.frame * 30}" cy="${132 - right * 480}" r="4" fill="var(--number)"/>
      </svg>
    </div>`;
  }

  function candidateView() {
    return `<div class="cw-detail">
      <h3>Same start, same finish. Did the arms lift together?</h3>
      <p>Each proposed joint action is paired with its own predicted future, starting from the same observation. In this lift example, the contract checks the largest gap between the handles’ vertical displacements over the whole motion.</p>
      <div class="cw-traces">${trace(true)}${trace(false)}</div>
      <div class="cw-scrub">${tool('lift', 'play', 'Play both lifts')}
        <input type="range" min="0" max="8" step="1" value="${state.frame}" aria-label="Time in both lift trajectories">
        <span><b>Left arm</b><b>Right arm</b></span>
      </div>
      <div class="cw-note">The delayed arm catches up at the end, but the earlier mismatch still counts.</div>
    </div>`;
  }

  const obligationInfo = [
    ['Timing', 'Do the arms lift together?', 'A shared load needs support from both arms throughout the lift. A late start can break synchronization even if both hands reach the target height.', 'Vertical displacement over time'],
    ['Assignment', 'Does each arm reach its assigned handle?', 'The role check compares the approach to the assigned object with the approach to the other object. Alt 1 may move quickly, but it targets the wrong role.', 'Assigned vs. crossed approaches'],
    ['Separation', 'Are the arms converging too closely?', 'The predicate combines separation with the direction of relative motion. An inactive obligation does not count as a pass or a failure.', 'Relative approach and clearance']
  ];

  function ruleGraphic() {
    const paths = [
      ['M15 80H50L144 16', 'M15 80H102L144 16', 'M176 80H211L306 16', 'M176 80H211L306 16'],
      ['M32 14L116 76', 'M116 14L32 76', 'M197 14V76', 'M281 14V76'],
      ['M15 14L69 74', 'M145 14L91 74', 'M176 14L210 74', 'M306 14L272 74']
    ][state.rule];
    return `<svg class="cw-rule-art" viewBox="0 0 320 117" aria-hidden="true">
      <path d="M160 8V112M10 81H150M170 81H310" stroke="var(--line2)"/>
      ${paths.map((path, i) => `<path d="${path}" fill="none" stroke="${i % 2 ? 'var(--number)' : 'var(--con)'}" stroke-width="4" ${i % 2 ? 'stroke-dasharray="7 5"' : ''}/>`).join('')}
      ${state.rule === 1 ? [32,116,197,281].map((x,i) => `<circle cx="${x}" cy="76" r="7" fill="${i % 2 ? 'var(--number)' : 'var(--con)'}"/>`).join('') : ''}
      <g fill="currentColor" font-size="13" text-anchor="middle"><text x="80" y="106">${['Delayed', 'Swapped', 'Closing'][state.rule]}</text>
        <text x="240" y="106">${['Together', 'Assigned', 'Separated'][state.rule]}</text></g>
    </svg>`;
  }

  function contractView(d) {
    const [label, question, explanation, caption] = obligationInfo[state.rule];
    const item = d.pool[state.selected];
    const failed = rules.filter((_, j) => d.active[j] && !item.pass[j]);
    return `<div class="cw-detail cw-cols">
      <div>
        <h3>One phase, one set of obligations</h3>
        <p>Task phase and roles set the same active mask for every candidate. Each active predicate must pass.</p>
        ${matrix(d, true)}
        <div class="cw-note"><i class="is-active"></i> Active &nbsp; <i></i> Inactive</div>
        <p><b>${names[state.selected]}</b> ${failed.length ? `is vetoed by ${failed.join(' and ').toLowerCase()}.` : 'satisfies all active obligations.'}</p>
      </div>
      <div>
        <div class="cw-kicker">${label} · ${d.active[state.rule] ? 'Active' : 'Inactive'}</div>
        <h3>${question}</h3>
        <figure>${ruleGraphic()}<figcaption>${caption}</figcaption></figure>
        <p>${explanation}</p>
      </div>
    </div>`;
  }

  function encode() {
    const source = state.structured ? 'Structured' : 'RGB-D';
    const port = (name, note) => `<div class="cw-port"><b>${name}</b><small>${note}</small></div>`;
    return `<div class="cw-encoder">
      <div class="cw-row"><h3>Encode one action and its future</h3>
        ${options('source', ['RGB-D', 'Structured'], state.structured, 'Future representation')}</div>
      <div class="cw-lanes">
        <div class="cw-lane">
          ${state.structured ? port('State sequence', 'Predicted features') :
            `<div class="cw-sensor">${camera()}<small>RGB + depth</small></div>`}
          ${arrow}
          ${state.structured ? port('State adapter', 'Linear projection') : port('Frozen LeWM', 'Separate visual passes')}
          ${arrow}
          ${state.structured ? port('Time steps', 'Projected sequence') : port('View pooling', 'Concat. with proprioception')}
          ${arrow}${port('Future GRU', 'Future feature')}
        </div>
        <div class="cw-lane">
          ${port('Joint chunk', 'Left + right commands')}${arrow}
          ${port(`${source} adapter`, 'Arm-wise projections')}${arrow}
          ${port('Arm fusion', 'Arm ID + concatenation')}${arrow}
          ${port('Action GRU', 'Action feature')}
        </div>
      </div>
      <div class="cw-fusion">${icon('arrow-down')} <b>Future + α · action + ${source} source embedding</b> ${arrow} Event logits &amp; progress</div>
      <p>${state.structured ? 'The structured adapter replaces the visual branch. Its matching action adapter and source embedding change with it.' :
        'At each of four future steps, RGB, depth and depth geometry are projected and averaged across views separately. Predicted proprioception joins them before temporal encoding (4 × 192 → 768 → 192).'}</p>
    </div>`;
  }

  function boundPosition(i) {
    const spread = [.08, .22, .36][state.spread];
    return bounds([.5 - spread, .5, .5 + spread], i ? -.5 : .5) * 100 + '%';
  }

  function evidenceView() {
    return `<div class="cw-cols">
      <div>
        <h3>Three independently trained members</h3>
        <p>Each predicts eight event logits and one progress value. The ensemble combines matching channels across members.</p>
        ${tensor(true)}
        <label class="cw-channel">Output channel
          <select aria-label="Inspect verifier output channel">${channels.map((c, i) => `<option value="${i}" ${state.channel === i ? 'selected' : ''}>${i + 1} · ${c}</option>`).join('')}</select>
        </label>
        <small>${state.channel === 8 ? 'Progress head: linear regression' : 'Event head: layer normalization, dropout, linear projection'}</small>
      </div>
      <div>
        <h3>From predictions to evidence</h3>
        <p>The controller uses satisfaction, risk, utility, opportunity and confidence. The weakest active confidence sets Q<sub>i</sub>.</p>
        <b>Ensemble disagreement</b>
        ${options('spread', ['Low', 'Medium', 'High'], state.spread, 'Ensemble disagreement')}
        <div class="cw-scales">${['Risk R⁺', 'Utility U⁻'].map((name,i) =>
          `<div><b>${name}</b><span style="--at:${boundPosition(i)}"></span><small>${i ? 'μ − κs' : 'μ + κs'}</small></div>`
        ).join('')}</div>
        <small>At fixed means, greater disagreement raises risk and lowers utility. This illustration is independent of the gate example.</small>
      </div>
    </div>`;
  }

  function verifierView() {
    return `<div class="cw-detail">
      <div class="cw-row"><span class="cw-kicker">Dual-source verifier · ${names[state.selected]}</span>
        ${options('layer', ['Encoding', 'Evidence'], state.evidence, 'Verifier layer')}</div>
      ${state.evidence ? evidenceView() : encode()}
      <details><summary>Training and calibration</summary>
        <p>For simulated training states, each forecast is paired with its executed outcome. Event classification and progress regression train the verifier; within-pool comparisons supervise ranking. Candidates from one source stay together. Validation sets the thresholds, which are frozen at test time.</p>
        <p>The dual-source network is one implementation. Structured benchmarks can use their own predictors, checks and fallback rules.</p>
      </details>
    </div>`;
  }

  function gateView(d) {
    const { valid, relation } = state;
    const message = {
      Override: relation === 1 ? 'Alt 2 meets the margin exactly. Equality passes.' : 'Alt 2 clears all six checks and replaces the nominal action.',
      Preserve: 'No alternative qualifies. The nominal action satisfies the contract, so it stays.',
      Abstain: 'No alternative qualifies and the nominal action fails synchronization. Use the task fallback.'
    };
    return `<div class="cw-detail cw-cols">
      <div>
        <h3>Which alternatives qualify?</h3>
        ${gateGrid(d, true)}
        <p>Alt 1 scores highest but violates the role assignment. Only eligible alternatives compete, with ties settled in proposer order.</p>
      </div>
      <div class="cw-test">
        <h3>Is the improvement enough?</h3>
        <p>Alt 2 gains Δ = S<sub>2</sub> − S<sub>0</sub> over the nominal action. Its predictions stay fixed as the required margin changes.</p>
        <label>Minimum margin τ<sub>m</sub></label>
        ${options('margin', ['Below Δ', 'Equal to Δ', 'Above Δ'], relation, 'Minimum margin')}
        <div class="cw-ruler" style="--threshold:${[30, 50, 70][relation]}%" aria-hidden="true"><span>Δ</span><b>τ<sub>m</sub></b></div>
        <label>Nominal lift</label>
        ${options('valid', ['Delayed', 'Synchronized'], valid, 'Nominal lift')}
        ${branches(d)}
        <p aria-live="polite">${message[d.outcome]}</p>
        <details><summary>How the score is computed</summary>
          <p>S<sub>i</sub> = U<sub>i</sub><sup>−</sup> + λ<sub>o</sub> ô<sub>i</sub> − λ<sub>r</sub> R<sub>i</sub><sup>+</sup>. Utility and opportunity raise the score; risk reduces it.</p>
        </details>
        <a class="cw-sweep" href="#thrExplorer">Threshold sweep across decisions ${arrow}</a>
      </div>
    </div>`;
  }

  function hardware(n) {
    const arms = Array.from({ length: n }, (_, i) => i);
    const drawing = `<svg class="cw-robot" viewBox="0 0 244 154" role="img" aria-label="${n} coordinated PiPER arms around a shared object">
      <rect x="18" y="17" width="208" height="120" rx="8" fill="var(--track)" stroke="var(--line2)"/>
      <rect x="98" y="58" width="48" height="38" rx="5" fill="var(--gdim)" stroke="var(--number)" stroke-width="2"/>
      <path stroke="var(--number)" d="M110 63v28M134 63v28" stroke-dasharray="3 4"/>
      ${arms.map(i => {
        const sx = i % 2 ? -1 : 1;
        const sy = i > 1 ? -1 : 1;
        const y = n === 2 ? 63 : 40;
        const tip = n === 2 ? 77 : 61;
        return `<g transform="translate(${sx < 0 ? 244 : 0} ${sy < 0 ? 154 : 0}) scale(${sx} ${sy})" stroke="currentColor" style="color:var(${i < 2 ? '--con' : '--rgbd'})">
          <path d="M34 ${y}L63 ${y-19}L87 ${tip-9}" fill="none" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
          <g fill="var(--panel)" stroke-width="3">
            <circle cx="34" cy="${y}" r="10"/><circle cx="63" cy="${y-19}" r="6"/>
            <circle cx="87" cy="${tip-9}" r="5"/>
          </g>
          <path d="M87 ${tip-4}v4m11 -7H87v14h11" fill="none" stroke-width="3"/>
        </g>`;
      }).join('')}
    </svg>`;
    physical.innerHTML = `
      <header class="cw-row"><h3>From observation to synchronized control</h3>
        ${options('arms', ['2 arms', '4 arms'], n === 4, 'PiPER configuration')}</header>
      <div class="cw-stack">
        <div class="cw-joint">
          <div class="cw-kicker">Joint proposal</div>
          <b>Fine-tuned π<sub>0.5</sub></b>
          <small>RealSense D455 RGB-D, joint states and instruction</small>
          <div class="cw-slots" aria-label="Eight candidates with one component per arm">
            ${arms.map(i => `<div><span>A${i + 1}</span>${'<i></i>'.repeat(8)}</div>`).join('')}
          </div>
          <strong>8 paired plans · ${7 * n} DoF</strong>
        </div>
        ${arrow}
        <div class="cw-wam">
          <div class="cw-kicker">Action-conditioned prediction</div>
          <b>UniWAM</b>
          <div class="cw-condition">
            <span>Qwen3-VL-2B<small>Scene, state &amp; instruction</small></span>
            <span>Action adapter<small>Arm ID, time &amp; control</small></span>
          </div>
          ${icon('arrow-down')}
          <span>Wan2.2-TI2V-5B<small>One forecast per joint action</small></span>
        </div>
        ${arrow}
        <div class="cw-send">
          <div class="cw-kicker">Selective execution</div>
          <b>CoWAM</b>
          <small>Paired plans and forecasts, RGB-D geometry and forward kinematics</small>
          ${drawing}
          <strong>${n} arms · one joint command</strong>
        </div>
      </div>
      <p>The models stay frozen during execution. CoWAM selects a complete action chunk, not a separate winner for each arm. All ${n} arms receive their component together.</p>`;
  }

  physical.addEventListener('click', e => {
    const b = e.target.closest('[data-arms]');
    if (!b) return;
    hardware(b.dataset.arms === '0' ? 2 : 4);
    physical.querySelector(`[data-arms="${b.dataset.arms}"]`).focus({ preventScroll: true });
  });
  hardware(2);

  const toolbar = document.createElement('div');
  toolbar.className = 'cw-toolbar';
  toolbar.innerHTML = `
    <div class="cw-tabs" role="group" aria-label="Method views">${tabs.map((tab, i) =>
      `<button data-tab="${i}">${tab}</button>`).join('')}</div>
    <div class="cw-tools">
      ${tool('play', 'play', 'Play overview')}${tool('reset', 'rotate-ccw', 'Replay overview')}
      ${tool('expand', 'maximize-2', 'Expand diagram')}
    </div>`;
  root.prepend(toolbar);
  toolbar.querySelector('.cw-tools').prepend(paper);
  paper.innerHTML = icon('image') + 'Paper figure';
  const view = document.createElement('div');
  view.className = 'cw-view';
  const foot = document.createElement('div');
  foot.className = 'cw-foot';
  root.append(view, foot);
  back.hidden = false;

  // Route each split to its actual module, not to fixed screen coordinates.
  function wire() {
    const svg = view.querySelector('.cw-wires');
    if (!svg) return;
    const origin = svg.getBoundingClientRect();
    const [pool, contract, verifier, gate] = [...view.querySelectorAll('.cw-node')].map(node => {
      const box = node.getBoundingClientRect();
      return { l: box.left - origin.left, r: box.right - origin.left,
        t: box.top - origin.top, b: box.bottom - origin.top,
        x: box.left + box.width / 2 - origin.left, y: box.top + box.height / 2 - origin.top };
    });
    const paths = [];
    function edge(i, line, x, y, angle, dashed = false) {
      paths.push(`<g data-edge="${i}"${dashed ? ' class="cw-condition-edge"' : ''}>
        <path d="${line}"/><polygon points="-7,-4 0,0 -7,4" transform="translate(${x} ${y}) rotate(${angle})"/></g>`);
    }
    if (pool.r < contract.l) {
      const x = (pool.r + contract.l) / 2;
      for (const [box, j] of [[contract, 2], [verifier, 3]]) {
        edge(j, `M${pool.r} ${pool.y}H${x}V${box.y}H${box.l}`, box.l, box.y, 0);
        edge(4, `M${box.r} ${box.y}H${gate.l}`, gate.l, box.y, 0);
      }
      edge(3, `M${contract.x} ${contract.b}V${verifier.t}`, verifier.x, verifier.t, 90, true);
    } else {
      // Stacked layout: both paths share a bus, not a serial B -> C dependency.
      const x = pool.l + 5;
      const y = pool.r - 5;
      for (const [box, j] of [[contract, 2], [verifier, 3]]) {
        edge(j, `M${x} ${pool.b}V${box.y}H${box.l}`, box.l, box.y, 0);
      }
      edge(4, `M${contract.r} ${contract.y}H${y}V${gate.t}`, y, gate.t, 90);
      edge(4, `M${verifier.r} ${verifier.y}H${y}V${gate.t}`, y, gate.t, 90);
      edge(3, `M${contract.x} ${contract.b}V${verifier.t}`, verifier.x, verifier.t, 90, true);
    }
    svg.innerHTML = paths.join('');
  }

  const scenes = [
    [1200, 'One observation, one ordered pool of joint plans.'],
    [1800, 'The frozen world model predicts a different future for each joint action.'],
    [2000, 'A failed obligation vetoes a candidate, regardless of its score.'],
    [2800, 'The verifier pairs each forecast with its action and estimates coordination risks.'],
    [2800, 'Only eligible alternatives compete with the nominal plan.']
  ];
  const tour = { running: false, elapsed: 0, since: 0, timer: 0, first: true };
  const playButton = toolbar.querySelector('[data-play]');
  const expandButton = toolbar.querySelector('[data-expand]');
  const modal = document.createElement('dialog');
  modal.className = 'cw-modal';
  modal.setAttribute('aria-label', 'Expanded method diagram');
  document.body.append(modal);
  let onScreen = false;
  let liftTimer;

  function updateFooter(stage) {
    const d = example(state.valid, state.relation);
    const reason = d.chosen === null ? 'Use the task fallback' :
      d.chosen === 0 ? 'Keep the nominal action' : `Execute ${names[d.chosen]}`;
    const note = stage == null ? 'Execute one joint command, then observe again.' : scenes[stage][1];
    foot.innerHTML = `<span>Illustrative decision</span><b>${d.outcome} ${arrow} ${reason}</b>
      <span>${icon('repeat-2')}${note}</span>`;
  }

  function render() {
    const d = example(state.valid, state.relation);
    const elements = [overview, candidateView, contractView, verifierView, gateView];
    view.innerHTML = elements[state.tab](d);
    toolbar.querySelectorAll('[data-tab]').forEach((b, i) => b.setAttribute('aria-pressed', i === state.tab));
    playButton.disabled = state.tab !== 0;
    updateFooter();
    wire();
  }

  function playback() {
    const active = tour.running && !state.tab;
    const label = active ? 'Pause overview' : 'Play overview';
    playButton.innerHTML = icon(active ? 'pause' : 'play');
    playButton.title = label;
    playButton.setAttribute('aria-label', label);
    root.classList.toggle('cw-paused', !active);
  }

  function pause() {
    if (tour.running) tour.elapsed += performance.now() - tour.since;
    tour.running = false;
    clearTimeout(tour.timer);
    stopLift();
    playback();
  }

  function tick() {
    const elapsed = tour.elapsed + performance.now() - tour.since;
    let end = 0;
    const stage = scenes.findIndex(([duration]) => (end += duration) > elapsed);
    if (stage === -1) {
      pause();
      tour.elapsed = 0;
      delete root.dataset.stage;
      updateFooter();
      return;
    }
    root.dataset.stage = stage;
    updateFooter(stage);
    tour.timer = setTimeout(tick, end - elapsed);
  }

  function play() {
    tour.first = false;
    tour.running = true;
    tour.since = performance.now();
    playback();
    tick();
  }

  function inspect() {
    pause();
    tour.first = false;
    tour.elapsed = 0;
    delete root.dataset.stage;
  }

  function updateLift() {
    view.querySelector('.cw-traces').innerHTML = trace(true) + trace(false);
    view.querySelector('input').value = state.frame;
  }

  function stopLift() {
    clearInterval(liftTimer);
    liftTimer = null;
    const b = view.querySelector('[data-lift]');
    if (b) {
      b.innerHTML = icon('play');
      b.title = 'Play both lifts';
      b.setAttribute('aria-label', b.title);
    }
  }

  function playLift(b) {
    if (liftTimer) return stopLift();
    b.innerHTML = icon('pause');
    b.title = 'Pause both lifts';
    b.setAttribute('aria-label', b.title);
    if (state.frame === 8) state.frame = 0;
    updateLift();
    liftTimer = setInterval(() => {
      state.frame++;
      updateLift();
      if (state.frame === 8) stopLift();
    }, 480);
  }

  function expand(open) {
    pause();
    if (open) {
      root.before(modal);
      modal.append(root);
      modal.showModal();
    } else {
      modal.close();
      modal.before(root);
    }
    const label = open ? 'Exit expanded view' : 'Expand diagram';
    expandButton.title = label;
    expandButton.setAttribute('aria-label', label);
    expandButton.innerHTML = icon(open ? 'minimize-2' : 'maximize-2');
    expandButton.focus({ preventScroll: true });
    wire();
  }
  modal.addEventListener('cancel', e => {
    e.preventDefault();
    expand(false);
  });
  paper.addEventListener('click', () => {
    if (modal.open) expand(false);
    pause();
  }, true);

  function refreshControl(selector) {
    const open = view.querySelector('details')?.open;
    render();
    const details = view.querySelector('details');
    if (details && open) details.open = true;
    view.querySelector(selector)?.focus({ preventScroll: true });
  }

  root.addEventListener('click', e => {
    if (e.target.closest('.cw-sweep') && modal.open) expand(false);
    const b = e.target.closest('button');
    if (!b) return;
    const data = b.dataset;
    if ('expand' in data) return expand(!modal.open);
    if ('play' in data) return tour.running ? pause() : play();
    if ('lift' in data) return playLift(b);
    inspect();
    if ('reset' in data) {
      state.tab = 0;
      render();
      return play();
    }
    const [key] = Object.keys(data);
    const value = Number(data[key]);
    const changeView = key === 'tab' || (key === 'rule' && !state.tab);
    switch (key) {
      case 'tab': state.tab = value; break;
      case 'rule': state.rule = value; state.tab = 2; break;
      case 'select': state.selected = value; break;
      case 'valid': state.valid = Boolean(value); break;
      case 'margin': state.relation = value; break;
      case 'source': state.structured = Boolean(value); break;
      case 'layer': state.evidence = Boolean(value); break;
      case 'spread':
        state.spread = value;
        view.querySelectorAll('[data-spread]').forEach((item, i) => item.setAttribute('aria-pressed', i === value));
        view.querySelectorAll('.cw-scales span').forEach((scale, i) => scale.style.setProperty('--at', boundPosition(i)));
        return;
      default: return;
    }
    if (changeView) {
      render();
      playback();
      toolbar.querySelector(`[data-tab="${state.tab}"]`).focus({ preventScroll: true });
      if (modal.open) modal.scrollTop = 0;
      else if (root.getBoundingClientRect().top < 74) root.scrollIntoView({ block: 'start' });
    } else {
      refreshControl(`[data-${key}="${value}"]`);
    }
  });

  view.addEventListener('input', e => {
    if (!e.target.matches('input[type=range]')) return;
    stopLift();
    state.frame = Number(e.target.value);
    updateLift();
  });
  view.addEventListener('change', e => {
    if (!e.target.matches('select')) return;
    state.channel = Number(e.target.value);
    refreshControl('select');
  });
  back.addEventListener('click', () => {
    inspect();
    state.tab = 4;
    render();
  });

  function checkVisibility() {
    if (document.hidden || !onScreen) pause();
    else if (tour.first && !reduced.matches && !state.tab) play();
  }
  new IntersectionObserver(([entry]) => {
    onScreen = entry.intersectionRatio >= .35;
    checkVisibility();
  }, { threshold: [0, .35] }).observe(root);
  document.addEventListener('visibilitychange', checkVisibility);
  reduced.addEventListener('change', () => { if (reduced.matches) pause(); });
  new ResizeObserver(wire).observe(view);
  render();
  playback();
})();
