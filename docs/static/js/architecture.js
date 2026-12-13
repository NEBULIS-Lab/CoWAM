/* The original print figure is the index. Coordinates below are in the source
   slides' 1800-unit space. No experimental results enter the worked example. */
(() => {
  'use strict';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const compact = matchMedia('(max-width: 760px)');
  const map = document.querySelector('#method-map');
  map.querySelector('.map-zoom').addEventListener('click', e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    map.querySelector('[data-zoom]').click();
  });
  document.querySelectorAll('.plate-index a').forEach(link => {
    const area = map.querySelector('a[href="' + link.hash + '"]');
    for (const event of ['pointerenter', 'pointerleave', 'focus', 'blur']) {
      link.addEventListener(event, () => area.classList.toggle('lit', ['pointerenter', 'focus'].includes(event)));
    }
  });

  const checks = [
    'Contract. An active breach vetoes candidate 1, even though its score is the highest. Candidate 5 also fails this check.',
    'Risk. The upper bound must stay at or below the calibrated cap. Candidate 2 exceeds it.',
    'Utility retention. Candidate 3 falls below the nominal lower bound minus the allowed tolerance.',
    'Opportunity. Candidates 3 and 6 do not clear the minimum estimated benefit of changing the action.',
    'Confidence. The least confident active event must still clear the floor. Candidate 5 fails here.',
    'Score margin. A replacement must improve on the nominal score by at least the calibrated margin. Candidates 3 and 6 fall short.'
  ];
  const chapters = {
    pool: [
      [[48,124,475,380], 'The workspace and both wrist cameras describe one state. Every candidate starts from these observations and the same task instruction.'],
      [[48,545,475,190], 'The frozen proposer supplies a nominal chunk at index 0 and seven alternatives. The pool keeps its original order.'],
      [[573,181,352,173], 'A candidate contains synchronized left and right commands, not two independently ranked arm movements.'],
      [[945,182,504,174], 'Nominal. The first rollout shows a pot beginning to tilt. The forecast belongs to candidate 0 throughout the comparison.', 'film'],
      [[945,372,504,174], 'Candidate 1. The lid and pot move, but the highlighted handle shows why task progress alone cannot establish coordination.', 'film'],
      [[945,562,504,174], 'Alternative n. The grasp at the highlighted handle is maintained. Its action and forecast travel together to the contract and verifier.', 'film'],
      [[1518,205,222,509], 'All selectors receive the same ordered pairs. The three filmstrips are the examples shown in Figure 2, not a separate three-action pool.']
    ],
    contracts: [
      [[48,245,367,272], 'The lift assigns one handle to each arm. This assignment remains fixed while the candidates are compared.'],
      [[48,518,367,337], 'At lift time the contract activates synchronization and role compatibility. The clearance predicate is inactive in this example.'],
      [[450,397,804,124], 'Synchronization. The two contact traces rise at different times. The predicate tests their lag and the order of phase transitions.', 'lag'],
      [[450,547,804,128], 'Roles. Left and right must maintain their assigned handles. Reaching the same object does not establish a valid assignment.'],
      [[450,700,804,129], 'Collision convergence. The predicate tracks clearance and approach along the forecast. Its inactive bit makes it neutral for this lift.'],
      [[1295,245,456,610], 'The same mask is applied to every row. ID 1 fails synchronization, ID 5 fails its role, and the other six candidates pass.', 'contractRows'],
      [[292,902,937,80], 'The verifier uses the active obligations. The gate receives a separate hard validity bit for each candidate, including the nominal one.']
    ],
    verifier: [
      [[47,123,649,283], 'Visual path. A frozen LeWM encoder processes RGB and depth in separate passes. The depth profile supplies a third geometric stream.', 'encoder'],
      [[47,123,649,283], 'Each visual stream projects to 192 dimensions, adds camera identity and averages across the three views independently.', 'projection'],
      [[48,413,664,56], 'Predicted proprioception has its own 16-to-192 projection. It joins the three visual streams rather than entering their view averages.'],
      [[710,129,249,338], 'At each forecast step, the four streams concatenate into 768 features. A projection and temporal GRU yield the last valid 192-dimensional state.', 'gru'],
      [[46,490,913,180], 'Structured path. A sequence of 65-dimensional states can replace the visual path. Its own projection and GRU produce the same output width.', 'source'],
      [[46,690,416,228], 'The matching action adapter projects the two seven-dimensional arm trajectories separately and adds their arm identities.'],
      [[465,690,493,228], 'The joint action encoder concatenates the arm features and reads the last valid GRU state. The resulting vector stays paired with this forecast.'],
      [[965,356,135,565], 'Source routing selects one future encoding. The verifier adds the weighted action feature and the embedding of that source.'],
      [[1104,248,201,530], 'A shared candidate representation feeds two heads. One predicts eight event logits and the other predicts progress.'],
      [[968,111,342,128], 'The event head distinguishes coordination failure, collision, synchronization, object consistency, roles, recovery, progress and task success.'],
      [[1359,36,416,468], 'Three independently trained members supply event and progress predictions. The current contract identifies the relevant events.'],
      [[1371,510,395,332], 'Disagreement raises the risk estimate and lowers the utility estimate. The two bounds move in opposite directions from their respective means.', 'bounds'],
      [[1361,847,414,167], 'The evidence combines conservative risk and utility with opportunity and confidence. Ranking does not replace the hard contract test.']
    ],
    gate: [
      [[48,129,380,610], 'The score combines utility, opportunity and risk. The gate retains the nominal evidence as the reference for alternatives.'],
      ...checks.map((label,i) => [[486,214+73*i,499,58],label,'check']),
      [[1141,129,610,610], 'Only 4 and 7 pass every condition. They tie on score, so the earlier candidate, 4, wins. Ineligible scores cannot affect this comparison.', 'winners'],
      [[62,830,654,119], 'With a nonempty eligible set, the controller executes the highest-scoring eligible joint chunk. This illustrated pool takes the override branch.'],
      [[741,828,618,150], 'If no alternative qualifies, a valid nominal action is preserved. The controller executes candidate 0.'],
      [[1424,887,316,96], 'If no alternative qualifies and the nominal action is also invalid, the controller abstains and invokes the task-specific fallback.']
    ],
    hardware: [
      [[48,126,380,424], 'Each arm contributes six joint commands and one gripper command. The policy observes the team through RGB-D, joint states and the task instruction.'],
      [[475,126,814,158], 'The fine-tuned policy samples eight candidate chunks using distinct noise draws. Each chunk spans all 14 or 28 control channels.'],
      [[478,390,549,154], 'UniWAM conditions its visual prediction on the scene and instruction. The adapter supplies the arm identity, temporal index and action at each step.'],
      [[1029,390,255,154], 'Wan2.2 generates a visual forecast conditioned on each joint action. Corresponding predictions and commands retain the same candidate ID.'],
      [[1337,126,414,424], 'CoWAM combines paired forecasts and commands with RGB-D geometry and forward kinematics. It selects one team command, not a different sample for each arm.'],
      [[206,554,1364,94], 'The selected commands execute synchronously. The next observation starts another decision.']
    ]
  };

  const svgNS = 'http://www.w3.org/2000/svg';
  const controlIcon = name => '<svg aria-hidden="true"><use href="#plate-' + name + '"/></svg>';
  const signal = '#117e89';
  const clamp = (x, lo=0, hi=1) => Math.max(lo, Math.min(hi, x));
  function mark(parent, tag, attributes) {
    const e = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attributes)) e.setAttribute(key, value);
    parent.append(e);
    return e;
  }

  function transform(m) {
    return 'matrix(' + [m.a,m.b,m.c,m.d,m.e,m.f].join(' ') + ')';
  }

  // Collect the actual slide primitives once; nested slide groups have local coordinates.
  function artwork(svg) {
    const fromScreen = svg.getScreenCTM().inverse();
    const items = [...svg.querySelectorAll('[data-flow], g[data-part^="Feature cells"]')].map(node => {
      const b = node.getBBox();
      const m = fromScreen.multiply(node.getScreenCTM());
      const { x, y } = new DOMPoint(b.x + b.width/2, b.y + b.height/2).matrixTransform(m);
      return { node, x, y, m };
    });
    const layer = mark(svg, 'g', {'pointer-events':'none', 'aria-hidden':'true'});
    const effects = [];
    function cue([area, , kind], index) {
      layer.replaceChildren();
      for (const restore of effects) restore();
      effects.length=0;
      if (!area) return null;
      const [x,y,w,h] = area;
      const play = [];
      // Animate the original glyphs, retaining all labels and numerical values.
      function trace(nodes,attribute,fn) {
        for (const e of nodes) {
          const original=e.getAttribute(attribute);
          effects.push(()=>original===null ? e.removeAttribute(attribute) : e.setAttribute(attribute,original));
          play.push(t=>e.setAttribute(attribute,fn(t,e)));
        }
      }
      const box = (x,y,w,h,c=signal) => mark(layer, 'rect', { x,y,width:w,height:h,rx:6,
        fill:'none', stroke:c, 'stroke-width':3.4 });
      const outline = box(x-4,y-4,w+8,h+8);
      if (kind==='encoder' || kind==='projection') {
        const region = kind==='encoder' ? [278,180,110,135] : [531,181,174,198];
        box(...region);
      }
      const within = items.filter(p => p.x >= x && p.x < x+w && p.y >= y && p.y < y+h);
      const vertical = kind === 'gru' || h > w;
      for (const { node, x:cx, y:cy, m } of within) {
        const delay = .64 * (vertical ? (cy-y)/h : (cx-x)/w);
        if (node.hasAttribute('data-flow')) {
          const length = node.getTotalLength();
          if (length < 13) continue;
          const trail = mark(layer,'polyline',{points:node.getAttribute('points'), transform:transform(m),
            stroke:signal, fill:'none', 'stroke-width':3.4, 'stroke-dasharray':length});
          play.push(t => trail.setAttribute('stroke-dashoffset', length*(1-clamp((t-delay)*5))));
        } else {
          const b = node.getBBox();
          const tile = mark(layer,'rect',{x:b.x,y:b.y,width:b.width,height:b.height,transform:transform(m),
            fill:'#076875',stroke:signal,'stroke-width':2.5});
          play.push(t => {
            const hot = clamp(1-Math.abs(t-delay-.14)*6);
            tile.setAttribute('opacity',hot*.85);
            tile.setAttribute('fill-opacity',hot*.29);
          });
        }
      }
      if (kind==='source') {
        const selector=svg.querySelector('[data-part^="Choose one future source"]');
        const contact=selector.querySelector('polyline[points="1025,482 1052,499"]');
        trace([contact],'points',t=>t<.35?'1025,482 1052,499':'1025,516 1052,499');
        trace([selector.querySelector('rect[height="13.5"][fill="none"]')],'y',t=>t<.35?657:670.5);
      }
      if (kind === 'gru' || kind === 'source') {
        const channel=kind==='gru'?'Visual future adapter':'Structured future adapter';
        const units=[...svg.querySelectorAll('g[data-part^="'+channel+'"] text')].filter(e=>e.textContent==='GRU');
        units.forEach((unit,j)=>{
          trace([unit.previousElementSibling],'fill',t=> Math.min(3,Math.floor(4*t))===j?'#b9a6de':'#ebe4f5');
          trace([unit],'font-weight',t=> Math.min(3,Math.floor(4*t))===j?'bold':'normal');
        });
      } else if (kind === 'film') {
        const cursor = box(x+14,y+27,158,119,'#f6ca61');
        cursor.setAttribute('stroke-width',5);
        play.push(t => cursor.setAttribute('x',x+14+159*Math.min(2,Math.floor(t*3))));
      } else if (kind === 'lag') {
        const trace = svg.querySelector('[data-part="Contact order and lag"]');
        const m = svg.getScreenCTM().inverse().multiply(trace.getScreenCTM());
        const head = mark(layer,'line',{x1:31,x2:31,y1:9,y2:91,stroke:'#ac5a17','stroke-width':2.4,transform:transform(m)});
        play.push(t => {
          const offset = 31+190*t;
          head.setAttribute('x1',offset); head.setAttribute('x2',offset);
        });
      } else if (kind === 'contractRows') {
        const rows = svg.querySelector('[data-part="Active predicate intersection"]');
        const outputs = [...rows.querySelectorAll('text')].filter(e=>e.getAttribute('x')==='395' && /^[01]$/.test(e.textContent));
        outputs.forEach((e,i)=>trace([e,e.previousElementSibling],'opacity',t=>.18+.82*clamp(t*8-i)));
        const cursor = box(1310,401,420,38);
        play.push(t => cursor.setAttribute('y',401+40*Math.min(7,Math.floor(8*t))));
      } else if (kind === 'bounds') {
        for (const [start,y,offset,color] of [[1523,704,146,'#9c5514'],[1611,805,-146,'#266842']]) {
          const point = mark(layer,'circle',{cx:start,cy:y,r:8,fill:color,stroke:'white','stroke-width':2});
          play.push(t => point.setAttribute('cx',start+offset*clamp(t*1.35)));
        }
      } else if (kind === 'check') {
        const col=1202+50*(index-1);
        const table=svg.querySelector('[data-part="Gate mask and score ordering"]');
        const cells=[...table.querySelectorAll('rect[width="49"]')];
        trace(cells,'opacity',(t,e)=> {
          const active=Number(e.getAttribute('x'))===61.5+50*(index-1);
          return active ? 1 : .4;
        });
        const column=box(col,192,50,403);
        play.push(t => column.setAttribute('height',44+359*clamp(t*1.6)));
      } else if (kind === 'winners') {
        const bars=svg.querySelectorAll('[data-part="Gate mask and score ordering"] polyline[stroke-width="12"]:not([stroke="#E2E8EB"])');
        for (const line of bars) {
          const width=line.getTotalLength();
          trace([line],'stroke-dasharray',()=>width);
          trace([line],'stroke-dashoffset',t=>width*(1-clamp(t*1.5)));
        }
        for (const id of [4,7]) box(1153,234+52*(id-1),584,48);
      }
      return progress => {
        outline.setAttribute('stroke-opacity',.72+.28*Math.sin(progress*Math.PI));
        for (const update of play) update(progress);
      };
    }
    return cue;
  }

  function activate(figure, svg) {
    const steps = chapters[figure.dataset.plate];
    const host = figure.querySelector('.plate-art');
    const caption = figure.querySelector('figcaption');
    const initial = caption.textContent;
    const full = svg.getAttribute('viewBox');
    svg.setAttribute('aria-label', initial);
    host.replaceChildren(svg);
    const drawing = document.createElementNS(svgNS,'g');
    drawing.append(...[...svg.children].slice(1));
    const cropId = 'focus-' + figure.dataset.plate;
    const crop = mark(mark(mark(svg,'defs',{}),'clipPath',{id:cropId}),'rect',{});
    svg.append(drawing);
    const motionCrop = mark(svg.querySelector('defs'),'clipPath',{id:cropId+'-motion'});
    const motionRect = mark(motionCrop,'rect',{});
    const cue = artwork(svg);
    const signals=svg.lastElementChild;
    const bar = document.createElement('div');
    bar.className = 'plate-tools';
    figure.insertBefore(bar,caption);
    const reader = document.createElement('dialog');
    reader.className = 'plate-reader';
    reader.setAttribute('aria-label', figure.querySelector('h3').textContent);
    document.body.append(reader);
    const placeholder = document.createElement('div');
    const duration = 4700;
    let position = -1, elapsed = 0, paint = null, previous = 0, timer = 0;
    let playing = !compact.matches && !reduce.matches;
    let visible = false, closeUp = false;

    function name(button, icon, label) {
      button.innerHTML = controlIcon(icon);
      button.title = label;
      button.setAttribute('aria-label', label);
    }
    function button(icon, label, handler) {
      const item = document.createElement('button');
      item.type = 'button';
      name(item, icon, label);
      item.addEventListener('click', handler);
      bar.append(item);
      return item;
    }
    const change = offset => {
      const next = (Math.max(-1,position)+offset+steps.length+1)%(steps.length+1);
      visit(next === steps.length ? -1 : next);
    };
    button('chevron-left','Previous step',()=>change(-1));
    const toggle = button('play','Play walkthrough',()=>{
      playing = !playing;
      if (playing && (position < 0 || elapsed===duration)) {
        closeUp = closeUp || compact.matches;
        show(Math.max(0,position),0);
      }
      sync();
    });
    button('chevron-right','Next step',()=>change(1));
    const count = document.createElement('span');
    count.className = 'plate-count';
    const meter = document.createElement('span');
    meter.className = 'plate-meter';
    meter.innerHTML = '<i></i>';
    meter.setAttribute('aria-hidden','true');
    bar.append(count,meter);
    button('rotate-ccw','Replay from the beginning',()=>{
      playing = true;
      closeUp = closeUp || compact.matches;
      show(0,0); sync();
    });
    const zoom = button('zoom-in','Enlarge detail',()=>{
      closeUp = !closeUp;
      if (position < 0) visit(0);
      else frame();
    });
    const expand = button('maximize-2','Full screen',()=>{
      if (reader.open) return reader.close();
      placeholder.style.height = figure.offsetHeight+'px';
      figure.replaceWith(placeholder);
      reader.append(figure);
      reader.showModal();
      name(expand,'x','Close full screen');
      expand.focus({preventScroll:true});
      sync();
    });
    reader.addEventListener('close',()=>{
      placeholder.replaceWith(figure);
      name(expand,'maximize-2','Full screen');
      expand.focus({preventScroll:true});
      sync();
    });

    function frame() {
      const focused = closeUp && position>=0;
      if (focused) {
        const [area,,kind] = steps[position];
        // For a single inequality keep the other five visible as a reference.
        const [x,y,w,h] = kind==='check' ? [480,207,509,445] : area;
        const width=Math.max(330,w+34), height=Math.max(130,h+34);
        for (const [k,v] of Object.entries({x:x-2,y:y-2,width:w+4,height:h+4})) crop.setAttribute(k,v);
        for (const [k,v] of Object.entries({x:x-10,y:y-10,width:w+20,height:h+20})) motionRect.setAttribute(k,v);
        signals.setAttribute('clip-path','url(#'+cropId+'-motion)');
        drawing.setAttribute('clip-path','url(#'+cropId+')');
        svg.setAttribute('viewBox',[x+(w-width)/2,y+(h-height)/2,width,height].join(' '));
      } else {
        signals.removeAttribute('clip-path');
        drawing.removeAttribute('clip-path');
        svg.setAttribute('viewBox',full);
      }
      host.classList.toggle('focused',focused);
      name(zoom,focused?'zoom-out':'zoom-in',focused?'Full diagram':'Enlarge detail');
      zoom.setAttribute('aria-pressed',String(focused));
    }
    function update() {
      const t = elapsed/duration;
      if (paint) paint(t);
      meter.firstChild.style.transform='scaleX('+(position<0 ? 0 : (position+t)/steps.length)+')';
    }
    function show(n,ms) {
      elapsed=ms;
      position=n;
      const step=steps[n];
      caption.textContent=step ? step[1] : initial;
      count.textContent=(n+1)+' / '+steps.length;
      if (step) paint=cue(step,n);
      else {
        paint=cue([]);
        closeUp=false;
      }
      frame();
      update();
    }
    function visit(n) {
      playing=false;
      closeUp = closeUp || compact.matches;
      show(n, duration);
      sync();
    }
    function tick(now) {
      if (!previous) previous=now;
      elapsed += Math.min(now-previous,100);
      previous=now;
      if (elapsed>=duration) {
        if (position===steps.length-1) {
          playing=false;
          show(-1,0);
          sync();
          return;
        }
        show(position+1,0);
      } else update();
      timer=requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(timer);
      previous=0;
      name(toggle,playing?'pause':'play',playing?'Pause walkthrough':'Play walkthrough');
      if (playing && (visible || reader.open) && !document.hidden && !document.querySelector('.lightbox.is-open')) {
        if (position<0) show(0,0);
        timer=requestAnimationFrame(tick);
      }
    }
    function point(e) {
      const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      return steps.findIndex(([[x,y,w,h]]) => p.x>=x && p.x<=x+w && p.y>=y && p.y<=y+h);
    }
    svg.addEventListener('pointermove',e=>{
      svg.style.cursor=closeUp ? 'zoom-out' : point(e)>=0 ? 'zoom-in' : 'default';
    });
    svg.addEventListener('click',e=>{
      if (closeUp) {closeUp=false; frame(); return;}
      const i=point(e);
      if (i<0) return;
      closeUp=true; visit(i);
    });
    bar.addEventListener('keydown',event=>{
      if (event.key==='ArrowLeft' || event.key==='ArrowRight') {
        event.preventDefault();
        change(event.key==='ArrowRight' ? 1 : -1);
      }
    });
    reduce.addEventListener('change',()=>{if(reduce.matches) visit(-1);});
    document.addEventListener('visibilitychange',sync);
    new MutationObserver(sync).observe(document.querySelector('.lightbox'),{attributeFilter:['class']});
    show(-1,0);
    sync();
    new IntersectionObserver(([entry])=>{
      visible=entry.isIntersecting && entry.intersectionRatio>=.30;
      sync();
    },{threshold:[0,.3]}).observe(host);
  }

  // Keep the print SVG as a direct, standalone fallback, including offline use.
  const nearby = new IntersectionObserver(entries=>{
    entries.forEach(async ({target,isIntersecting})=>{
      if (!isIntersecting) return;
      nearby.unobserve(target);
      const image=target.querySelector('.plate-art img');
      try {
        const source=await fetch(image.src,{mode:'same-origin'});
        if (!source.ok) return;
        const parsed=new DOMParser().parseFromString(await source.text(),'image/svg+xml');
        if (parsed.documentElement.localName==='svg') activate(target,document.importNode(parsed.documentElement,true));
      } catch (error) {
        console.warn('Static diagram:',error.message);
      }
    });
  },{rootMargin:'360px 0px'});
  if (location.protocol!=='file:') {
    document.querySelectorAll('[data-plate]').forEach(figure=>nearby.observe(figure));
  }
})();
