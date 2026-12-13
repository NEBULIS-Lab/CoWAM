/* CoWAM Figure 2. Coordinates describe the paper's branches, not page regions.
   All artwork is constructed here except the camera, forecast and depth samples. */
(() => {
  'use strict';
  const figure = document.getElementById('framework');
  if (!figure) return;
  const view = figure.querySelector('.cw-view');
  const controls = figure.querySelector('.cw-controls');
  const caption = figure.querySelector('.cw-note');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const compact = matchMedia('(max-width: 850px)');
  const phases = [
    ['Pool', 'One observation produces an ordered pool. Each synchronized action chunk stays paired with its own predicted future.'],
    ['Contracts', 'The lift activates synchronization and role checks. Only active predicates can veto a candidate.'],
    ['Futures', 'Separate RGB and depth passes, depth geometry and proprioception form four 192-D streams. Structured states provide an alternative input.'],
    ['Fusion', 'Each arm has its own projection and identity. The temporal action feature joins one future source and its source embedding.'],
    ['Evidence', 'Three independent members predict events and progress. Disagreement raises the risk bound and lowers the utility bound.'],
    ['Gate', 'An alternative must pass all six checks. A high score cannot cancel a failed contract or excessive risk.'],
    ['Decision', '']
  ];
  // Illustrative logical states, not trial data. Candidate 1 always violates a role.
  const cases = [
    {nominal:false, safe:true, note:'Candidate 2 passes all tests. The controller overrides the nominal action and executes the eligible joint chunk.'},
    {nominal:true, safe:false, note:'The alternative exceeds the risk cap. With no eligible replacement, the controller preserves the valid nominal action.'},
    {nominal:false, safe:false, note:'No alternative qualifies and the nominal action fails synchronization. The controller invokes the task fallback.'}
  ];
  const modeNames = ['Override','Preserve','Abstain'];
  const state = {phase:0, example:0, time:0, playing:!reduced.matches, visible:false, zoom:false};
  const duration = 3900;
  const tone = c => 'var(--cw-'+c+')';
  const at = (x,y,body,extra='') => '<g transform="translate('+x+' '+y+')" '+extra+'>'+body+'</g>';
  const times = (n,fn) => Array.from({length:n},(_,i)=>fn(i)).join('');
  const text = (x,y,value,size=15,c='ink',align='middle',weight=500,cls='') =>
    `<text x="${x}" y="${y}" text-anchor="${align}" class="${cls}" font-size="${size}" font-weight="${weight}" fill="${tone(c)}">${value}</text>`;
  const math = (x,y,value,size=18,c='ink') => text(x,y,value,size,c,'middle',400,'cw-math');
  const sub = v => '<tspan dy=".29em" font-size="76%">'+v+'</tspan><tspan dy="-.22em">&#8203;</tspan>';
  const name = (x,y,value,c='ink',size=17) => text(x,y,value,size,c,'start',680);
  const title = (x,y,part,label) => name(x,y,part,'red',21)+name(x+34,y,label,'ink',21);
  const rect = (x,y,w,h,r,c,fill=.08,line=.65,dash='') =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${tone(c)}" fill-opacity="${fill}" stroke="${tone(c)}" stroke-opacity="${line}" stroke-width="1.35" stroke-dasharray="${dash||'none'}"/>`;
  const dot = (x,y,r,c,extra='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${tone(c)}" ${extra}/>`;
  const path = (d,c='wire',width=1.6,attrs='') =>
    `<path d="${d}" fill="none" stroke="${tone(c)}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" ${attrs}/>`;
  const glyph = (d,c,alpha=1) => `<path d="${d}" fill="${tone(c)}" fill-opacity="${alpha}" stroke="${tone(c)}" stroke-width="1.4" stroke-linejoin="round"/>`;
  const motion = (beat,content) => `<g data-beat="${beat}">${content}</g>`;
  const wire = (d,c='wire',arrow=true,delay=0) =>
    path(d,c,1.65,arrow?'marker-end="url(#cw-tip-'+c+')"':'')+
    path(d,c,3.6,'class="cw-packet" pathLength="100" style="--wait:'+delay+'s"');
  const image = (x,y,w,h,n) => `<image href="static/images/paper-${String(n).padStart(3,'0')}.jpg" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="xMidYMid slice"/>`;
  const tag = (x,y,w,h,t,c='violet',size=14) =>
    rect(x,y,w,h,5,c,.10,.63)+text(x+w/2,y+h/2+size*.33,t,size,c,'middle',610);
  const add = (x,y,c='mint',t='+') => dot(x,y,11,'bg')+rect(x-11,y-11,22,22,11,c,.1,1)+text(x,y+5,t,18,c);
  const lock = (x,y,c) => at(x,y,path('M3 7V4a5 5 0 0 1 10 0v3',c,2)+rect(0,7,16,13,3,c,.25,1)+dot(8,13,1.8,c));
  const defs = () => '<defs>'+['wire','blue','violet','mint','gold','red','green','rose'].map(c=>
    `<marker id="cw-tip-${c}" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 7 3.5 0 7Z" fill="${tone(c)}"/></marker>`
  ).join('')+'</defs>';
  // A token is a discrete cell. Coloured scans run through the projected channels.
  function tokens(x,y,w,h,n,m,colors,offset=0) {
    const dx=w/m,dy=h/n;
    const palette=typeof colors==='string'?[colors]:colors;
    return at(x,y,times(n,i=>times(m,j=>{
      const c=palette[j%palette.length],v=.18+.09*((3*j+5*i+i*j+offset)%7);
      return `<rect x="${(j*dx).toFixed(2)}" y="${(i*dy).toFixed(2)}" width="${(dx-1.3).toFixed(2)}" height="${(dy-1.3).toFixed(2)}" fill="${tone(c)}" fill-opacity="${v.toFixed(2)}" class="cw-cell" style="--ink-strength:${v.toFixed(2)};--wait:${(offset*.07+j*.095+i*.14).toFixed(2)}s"/>`;
    }))+rect(-.7,-.7,w,h,1,'wire',0,.45));
  }
  function grid(x,y,w,h,c,n=5,m=7) {
    const skew=h*.30;
    const face='M'+skew+' 0h'+w+'l-'+skew+' '+h+'H0Z';
    const lines=times(m-1,i=>'M'+(skew+w*(i+1)/m)+' 0l-'+skew+' '+h)+
      times(n-1,i=>'M'+(skew*(1-(i+1)/n))+' '+h*(i+1)/n+'h'+w);
    return at(x,y,at(4,-4,glyph(face,c,.09))+glyph(face,c,.15)+path(lines,c,.75,'opacity=".67"')+
      path('M'+skew+' 0L0 '+h,c,3.5,'class="cw-scan" style="--span:'+w+'px"'));
  }
  function timing(x,y,delay,content) {
    return at(x,y,content,'class="cw-signal" style="--wait:'+delay+'s"');
  }
  function tick(x,y,value,delay=0) {
    const c=value==null?'muted':value?'green':'rose';
    return at(x,y,dot(0,0,10,c,'opacity=".15"')+
      path(value==null?'M-4 0H4':value?'M-5 0l3.5 4 7-8':'M-4-4l8 8M-4 4l8-8',c,2.4,
      'pathLength="1" class="cw-tick" style="--wait:'+delay+'s"'));
  }
  function encoderStack(x,y) {
    return at(x,y,times(4,i=>timing(10*i,6*i,.17*i,glyph('M0 10 21 0V66L0 76Z','blue',.27+i*.08)))+lock(15,39,'blue'));
  }

  function observation() {
    return motion(0, title(9,28,'A','WAM Candidate Pool')+
      rect(9,46,294,158,8,'red',.08,.6)+image(15,52,195,146,0)+image(214,52,83,71,1)+image(214,127,83,71,2)+
      wire('M156 204V234','red')+
      at(24,245,times(4,i=>timing(i*5,-i*5,i*.13,glyph('M0 9 15 0H59V45L44 54H0Z','blue',.15)))+
      lock(27,18,'ink'))+
      name(119,260,'Frozen proposer','ink',18)+name(119,285,'+ frozen WAM','ink',18)+
      text(156,328,'Shared identities and order',16,'muted')+wire('M156 338V365','red'));
  }
  const films=[5,7,9];
  function film(n) {
    // Three film apertures use the original three photos in paper order.
    // Advancing the first exposure through the strip is a discrete rollout.
    return at(0,0,image(0,0,278,94,films[n])+
      [1,2].map(j=>`<svg x="${8+88*j}" y="14" width="87" height="66" viewBox="23 43 262 198" data-frame="${j}" overflow="hidden">
        <image width="839" height="284" href="static/images/paper-00${films[n]}.jpg"/>
      </svg>`).join(''));
  }
  function pocketPool() {
    return motion(0,title(18,27,'A','WAM Candidate Pool')+
      image(19,48,118,86,0)+image(141,48,55,41,1)+image(141,93,55,41,2)+
      wire('M198 90H224','blue')+lock(235,56,'blue')+
      name(265,72,'Frozen proposer','ink',17)+name(265,97,'+ frozen WAM','ink',17)+
      text(334,130,'Shared observation',16,'muted')+
      wire('M229 136V160','blue')+
      times(3,i=>at(24,166+i*125,
        math(24,42,'i = '+i,21)+name(0,70,['Nominal','Alt. A','Alt. B'][i],'ink',17)+
        tokens(0,85,64,22,2,6,['blue','mint'])+wire('M73 52H105','blue')+
        at(110,0,'<g transform="scale(1.08)">'+film(i)+'</g>'))));
  }
  function rollouts() {
    return motion(0,name(9,16,'Action','mint',15)+math(74,16,'a'+sub('i'),17,'mint')+
      name(110,16,'Predicted future','blue',15)+math(247,16,'ẑ'+sub('i'),17,'blue')+
      times(3,i=>at(16,36+i*147,
        text(0,17,'i = '+i,16,'ink','start',650,'cw-math')+
        name(53,17,['Nominal','Alternative A','Alternative B'][i],'ink',16)+
        tokens(210,4,68,17,2,7,['blue','mint'],i)+at(0,28,film(i))))+
      (compact.matches?'':wire('M152 466V486','gold')));
  }
  function mask() {
    return motion(1,tag(14,1,282,36,'Task phase   ·   Lift','gold',16)+wire('M155 37V60','gold')+
      name(18,84,'Active mask','ink',16)+math(140,84,'m'+sub('t'),19)+
      times(3,j=>timing(174+j*38,61,.28*j,tag(0,0,34,30,j===2?'0':'1',j===2?'muted':'gold',17))));
  }

  function tracer(d,c) {
    return path(d,c,2)+path(d,c,5,'class="cw-trace" pathLength="100"');
  }
  function predicates() {
    return motion(1,title(8,28,'B','Coordination Contracts')+
      name(10,64,'Sync.','blue',15)+
      tracer('M102 66H122V52H182V66H204','blue')+tracer('M102 82H142V70H196V82H204','mint')+
      timing(122,52,.22,dot(0,0,4,'blue'))+timing(142,70,.57,dot(0,0,4,'mint'))+
      math(253,71,'Δt ≤ δ',19)+
      name(10,116,'Role','mint',15)+
      times(2,i=>at(111,104+i*22,dot(0,0,6,i?'mint':'blue')+wire('M10 0H74',i?'mint':'blue')+rect(76,-6,13,12,2,i?'mint':'blue',.3)))+
      text(253,117,'Assignment',14,'muted')+
      name(10,170,'Collision','violet',15)+
      tracer('M102 146Q155 169 204 154','blue')+tracer('M102 181Q155 157 204 175','mint')+
      timing(153,159,.43,dot(0,0,4,'blue')+dot(0,10,4,'mint'))+math(253,171,'d'+sub('min')+' ≥ δ',18)+
      path('M10 199H300','line',1)+
      math(154,230,'g'+sub('i')+' = ∏'+sub('e')+' (1 − m'+sub('t,e')+' + m'+sub('t,e')+' c'+sub('i,e')+')',19)+
      text(154,260,'Inactive predicates contribute 1',15,'muted'));
  }

  function visual() {
    const streams=['blue','cyan','mint'];
    return motion(2,
      name(6,20,'Visual future','blue',17)+name(159,20,'Projection','ink',15)+name(285,20,'View aggregation','ink',15)+
      image(6,38,82,61,17)+image(6,119,82,61,19)+
      text(47,113,'RGB',14,'blue')+text(47,197,'Depth',14,'cyan')+
      wire('M88 69H107','blue')+wire('M88 150H101V124H107','cyan')+
      encoderStack(107,55)+text(131,171,'LeWM',14,'blue','middle',650)+
      wire('M88 150H95V204H123','mint')+
      path('M123 204h7l4-9 6 5 9-9 9 13h7v-10','mint',2)+text(149,223,'8-D geometry',13,'muted')+
      times(3,j=>{
        const c=streams[j],top=[69,132,194][j];
        return at(0,top,wire('M165 0H182',c)+
          at(182,-18,glyph('M9 0H71L62 36H0Z',c,.12)+text(36,23,'Linear',15,c))+
          wire('M254 0H275',c)+add(286,0,c)+
          tokens(303,-16,48,33,3,4,c,j)+wire('M352 0H370',c)+
          tag(370,-15,55,30,'Mean',c,14)+wire('M425 0H453',c));
      })+
      math(286,43,'v'+sub('j'),16,'blue')+math(286,106,'v'+sub('j'),16,'cyan')+math(286,168,'v'+sub('j'),16,'mint')+
      times(3,j=>at(454,54+63*j,tokens(0,0,32,30,4,3,streams[j],j)))+
      path('M492 54h6V210h-6','wire')+
      name(8,256,'Proprioception','gold',15)+text(64,278,'16-D',14,'muted')+
      tokens(134,240,62,39,4,5,'gold')+wire('M197 260H217','gold')+tag(217,244,70,32,'Linear','gold',15)+
      wire('M287 260H314','gold')+tokens(317,240,63,39,4,5,'gold')+
      wire(compact.matches?'M380 260H498V293':'M380 260H507Q516 260 516 251V209H526','gold')+
      text(242,306,'Independent projections to 192-D per stream',15,'muted'));
  }
  function recurrent(x,y,width,c,top=true) {
    const dx=(width-49)/3;
    return at(x,y,times(4,j=>at(dx*j,0,at(0,0,tag(0,0,49,29,'GRU',c,14),'class="cw-gru" style="--wait:'+j*.38+'s"')+
      (j===3?'':wire('M49 14H'+dx,c,true,.39*j))+
      (top ? text(24,-10,'t+'+(j+1),13,'muted') : ''))));
  }
  function temporal() {
    return motion(2,name(5,20,'Visual sequence','blue',17)+
      text(307,20,'4 steps',14,'muted','end')+
      grid(1,49,101,75,'blue',4,6)+
      times(4,i=>text(133,60+i*21,'t+'+(i+1),13,'muted','start'))+
      text(64,149,'3 × 192-D',14,'muted')+wire('M64 154V180','blue')+
      tag(6,181,116,42,'Concat','blue',15)+
      text(66,243,'4 × 768',15,'muted')+
      at(170,39,rect(0,0,142,141,8,'violet',.055,.4,'4 4')+
        tag(12,10,118,29,'Linear','violet')+wire('M71 39V55','violet')+
        tag(12,56,118,29,'LayerNorm','violet')+wire('M71 85V101','violet')+
        tag(12,102,118,29,'GELU','violet'))+
      wire('M122 202H163V29H241V48','violet')+
      wire('M241 171V195','violet')+tokens(191,197,101,30,4,8,'violet')+
      text(241,243,'4 × 192',14,'muted')+
      wire('M297 211H320V250H22V262','violet')+
      recurrent(2,262,249,'violet',false)+wire('M252 276H271','violet')+tokens(273,261,43,30,1,4,'violet')+
      text(125,312,'Temporal GRU',15,'violet')+text(294,312,'192-D',14,'muted'));
  }

  function structured() {
    return motion(2,name(8,22,'Structured future','mint',17)+text(501,21,'Alternative source',14,'muted','end')+
      tokens(10,44,54,40,4,5,'mint')+text(36,105,'65-D',14,'muted')+wire('M64 64H84','mint')+
      tag(85,43,92,42,'Projection','mint')+text(131,105,'192-D',14,'muted')+
      wire('M177 64H199','mint')+recurrent(200,49,228,'mint',false)+text(313,105,'Temporal GRU',14,'muted')+
      wire('M428 64H450','mint')+tokens(453,49,49,29,1,5,'mint')+text(477,105,'192-D',14,'muted'));
  }
  function actions() {
    return motion(3,name(8,22,'Joint action encoding','gold',17)+text(501,21,'Source-specific adapter',14,'muted','end')+
      times(2,j=>at(0,56+48*j,
        name(8,5,j?'Right':'Left',j?'mint':'blue',15)+tokens(58,-13,43,26,2,5,j?'mint':'blue')+
        wire('M102 0H117','gold')+tag(118,-14,72,28,'7 → 192','gold')+wire('M190 0H209','gold')+
        add(220,0,'gold')+math(220,-15,j?'eᵣ':'eₗ',16,'gold')+
        wire('M231 0H244V'+(j?-13:13)+'H256','gold')))+
      tokens(258,54,59,52,4,4,['blue','blue','mint','mint'])+text(288,129,'384-D',14,'muted')+
      wire('M317 80H337','gold')+tag(338,62,64,36,'Linear','gold',15)+
      wire('M402 80H421','gold')+tag(422,62,78,36,'GRU','gold',16)+text(461,121,'192-D',14,'muted'));
  }

  function router() {
    return motion(3,path('M3 23L37 35V71L3 83Z','wire')+
      dot(12,40,3.5,'violet')+dot(12,66,3.5,'mint')+dot(30,53,3.5,'wire')+
      path('M12 40L30 53','violet',2.7,'class="cw-switch"')+
      path('M12 66L30 53','mint',2.7,'class="cw-switch-alt"')+
      math(18,14,'s',18)+wire('M37 53H47V173','violet')+
      text(10,117,'ID',13,'muted')+tokens(-3,126,25,21,2,3,'violet')+
      wire('M9 148V185H35','violet')+add(47,185,'violet')+
      add(10,230,'gold','×')+math(10,262,'α',19,'gold')+wire('M21 230H28V204L39 193','gold')+
      wire(compact.matches?'M58 185H71V82H131':'M47 197V278H-105V287','violet'));
  }
  function heads() {
    return motion(3,name(5,23,'Fused candidate','violet',17)+
      math(110,55,'h'+sub('i')+' = f'+sub('s')+' + α a'+sub('s')+' + b'+sub('s'),18)+
      tokens(47,71,127,19,1,10,'violet')+wire('M110 90V106H53V119','violet')+
      wire('M110 106H170V119','green')+
      tag(2,120,102,29,'LayerNorm','violet')+wire('M53 149V160','violet')+
      tag(2,161,102,29,'Dropout','violet')+wire('M53 190V201','violet')+
      tag(2,202,102,29,'Linear','violet')+
      tag(126,120,88,29,'Linear','green')+wire('M170 149V204','green')+
      math(170,224,'Δ',24,'green')+
      wire('M53 231V244','violet')+wire('M170 231V244','green')+
      tokens(2,246,145,18,1,8,channels)+tokens(147,246,32,18,1,1,'green')+
      text(74,284,'8 event logits',14,'violet')+text(181,284,'Progress',14,'green'));
  }
  const channels = ['violet','gold','gold','violet','violet','gold','violet','mint'];

  function ensemble() {
    const swatches=channels.concat('green');
    return motion(4,name(7,20,'Independent ensemble','violet',17)+
      text(250,20,'×3',16,'violet','end',650)+
      times(3,i=>at(0,39+i*28,math(24,15,'M'+sub(i+1),17)+tokens(49,0,194,20,1,9,swatches,i*3)))+
      text(146,139,'3 × 9 predictions',14,'muted')+
      wire('M45 102H40V149H68V162','violet')+wire('M246 102H251V149H193V162','violet')+
      tag(14,163,109,32,'Mean  μ','violet',16)+tag(138,163,109,32,'Std. dev.  σ','violet',16)+
      wire('M69 195V215','violet')+wire('M193 195V215','violet')+
      name(9,235,'Event-aware evidence','mint',17)+
      text(48,267,'Mask',15,'muted')+times(3,j=>timing(84+j*48,246,.25*j,tag(0,0,43,28,j===2?'0':'1',j===2?'muted':'gold')))+
      wire(compact.matches?'M130 277V284':'M130 277V302','mint'));
  }
  function bounds(safe) {
    return motion(4,times(2,j=>{
      const c=j?'green':'gold',dir=j?-1:1,span=j?69:safe?43:83;
      return at(0,6+j*85,
        name(6,17,j?'Utility':'Risk',c,16)+math(161,17,j?'U⁻ = μᵤ − κᵤ σᵤ':'R⁺ = μᵣ + κᵣ σᵣ',17,c)+
        path('M9 51H247','wire',1.25)+path('M130 37V60','wire')+
        times(3,k=>timing(130+[-32,-13,45][k]*dir*(j||safe ? .8 : 1.5),51,.26*k,dot(0,0,5,c,'opacity=".64"')))+
        path('M130 51V32h'+dir*span,c,1.5,'marker-end="url(#cw-tip-'+c+')"')+
        math(130,73,'μ',16,'muted')+
        math(130+dir*span,74,j?'U⁻':'R⁺',16,c)+
        at(130,51,'<g data-bound="'+(span*dir)+'">'+glyph('M0-7 7 0 0 7-7 0Z',c)+'</g>'));
    })+
      path('M5 178H256','line',1)+
      times(4,j=>timing(3+64*j,190,.25*j,tag(0,0,60,30,['R⁺','U⁻','ô','Q'][j],['gold','green','blue','violet'][j],17)))+
      math(130,252,'S'+sub('i')+' = U⁻'+sub('i')+' + λₒ ô'+sub('i')+' − λᵣ R⁺'+sub('i'),19));
  }

  function logo() {
    return '<image class="cw-logo-night" href="static/images/cowam-logo-dark.svg" x="16" y="0" width="72" height="52"/>'+
      '<image class="cw-logo-day" href="static/images/cowam-logo-light.svg" x="16" y="0" width="72" height="52"/>'+
      name(102,41,'CoWAM','red',44);
  }
  function gate(bits) {
    return motion(5,name(9,23,'Selective Intervention Gate','red',20)+
      text(9,51,'All conditions must pass',15,'muted','start')+math(282,51,'i = 2',17)+
      times(6,j=>{
        const c=['mint','gold','green','blue','violet','red'][j];
        const formulas=['g'+sub('i')+' = 1','R⁺'+sub('i')+' ≤ τᵣ','U⁻'+sub('i')+' ≥ U⁻₀ − εᵤ','ô'+sub('i')+' ≥ τₒ','Q'+sub('i')+' ≥ τ'+sub('q'),'S'+sub('i')+' − S₀ ≥ τₘ'];
        return at(8,68+37*j,rect(0,0,300,33,4,c,.1,0)+rect(0,1,3.5,31,1,c,.92,0)+
          name(13,22,['Contract','Risk','Utility','Opportunity','Confidence','Margin'][j],c,15)+
          math(189,22,formulas[j],17.5)+tick(278,16,bits[j],j*.35));
      })+text(10,315,'Eligible alternative',16,'ink','start',650)+
      math(256,315,'G₂ = '+Number(bits.every(Boolean)),19,bits.every(Boolean)?'green':'rose'));
  }
  function table(rows) {
    return motion(1,name(8,24,'Active obligations','mint',19)+
      text(309,24,'Lift',15,'muted','end')+
      times(3,j=>text(156+65*j,57,['Nominal','Alt. A','Alt. B'][j],14,'muted'))+
      times(3,j=>at(0,80+33*j,path('M8-15H309','line',1)+
        name(8,5,['Lift in sync','Roles match','Clearance'][j],j===2?'muted':'ink',15)+
        times(3,i=>tick(156+65*i,0,rows[i][j],.33*j+.17*i))))+
      path('M8 164H309','wire',1)+math(41,190,'g'+sub('i'),19)+
      times(3,i=>timing(156+65*i,189,1.6+.16*i,text(0,0,rows[i].includes(false)?'0':'1',17,rows[i].includes(false)?'rose':'green','middle',700))));
  }

  function decision(outcome) {
    const on=n=>outcome===n;
    const branch=(i,x,y,line,desc,color)=>{
      const active=on(i);
      return at(x,y,
        rect(0,0,146,74,8,color,active ? .19 : .025,active?1:.38)+
        text(73,28,modeNames[i],18,color,'middle',700)+text(73,53,desc,14,active?'ink':'muted')+
        '<title>Trace the '+modeNames[i].toLowerCase()+' example</title>',
        'class="cw-case" data-example="'+i+'" role="button" tabindex="0" aria-label="Trace '+modeNames[i]+' example" aria-pressed="'+active+'"')+
        (active?wire(line,color):path(line,'muted',1.25,'opacity=".5"'));
    };
    return motion(6,title(8,26,'D','Selective Intervention')+
      text(8,56,'Illustrative decision paths',15,'muted','start')+
      tag(8,88,111,51,'Eligible set?','violet',15)+
      text(140,105,'Yes',13,'muted')+text(79,166,'No',13,'muted','start')+
      (on(0)?path('M63 139V203','muted',1.25,'opacity=".45"'):wire('M63 139V203','blue'))+
      rect(8,203,111,66,6,'blue',.08,.7)+text(63,227,'Nominal',15,'blue','middle',600)+math(63,252,'g₀ = 1 ?',18)+
      text(140,221,'Yes',13,'muted')+text(72,300,'No',13,'muted','start')+
      branch(0,164,77,'M119 113H164','Execute a₂','green')+
      branch(1,164,199,'M119 236H164','Execute a₀','blue')+
      branch(2,164,311,'M63 269V348H164','Task fallback','gold')+
      math(235,170,'i* = arg max S'+sub('i'),17,'muted'));
  }

  // The folded layout reuses these same elements, masks and logical state.
  function scene() {
    const ex=cases[state.example];
    const rows=[[ex.nominal,true,null],[true,false,null],[true,true,null]];
    const admissible=rows.map(row=>!row.includes(false));
    const bits=[admissible[2],ex.safe,true,true,true,true];
    const outcome=bits.every(Boolean)?0:admissible[0]?1:2;
    const key=state.phase;
    const part = (id,x,y,body,scale=1) =>
      `<g id="cw-${id}" transform="translate(${x} ${y}) scale(${scale})">${body}</g>`;
    if (compact.matches) {
      const steps=[
        ()=>part('pool',0,5,pocketPool()),
        ()=>part('contracts',74,0,predicates())+
          part('mask',74,276,mask())+part('matrix',74,370,table(rows)),
        ()=>part('vision',6,7,visual(),.85)+part('temporal',96,272,temporal(),.85)+
          motion(2,wire('M429 255V278H74V444H101','gold')+
            wire('M429 117H448V301H152V309','blue')),
        ()=>part('structured',10,7,structured(),.84)+part('joint',10,123,actions(),.84)+
          part('router',129,259,router(),.84)+part('heads',201,256,heads(),.84)+
          motion(3,wire('M432 60H448V245H107V314H131','mint')+
            wire('M431 190H439V235H85V452H128','gold')+
            text(48,291,'Visual',16,'violet')+wire('M77 292H131','violet')),
        ()=>part('statistics',98,3,ensemble())+part('bounds',98,289,bounds(ex.safe))+motion(4,wire('M228 287V294','mint')),
        ()=>part('gate',38,5,gate(bits),1.2),
        ()=>part('decision',41,6,decision(outcome),1.18)
      ];
      return [460,[550,570,558,519,558,402,480][key],steps[key]()];
    }

    const plate=rect(1,2,316,993,13,'line',0,.86,'6 6')+
      part('observation',4,13,observation())+part('rollouts',4,396,rollouts())+
      part('mask',4,886,mask())+
      at(341,13,title(8,28,'C','Candidate Qualification')+
        name(389,28,'Event-Conditioned Verifier','violet',20)+
        text(851,28,'× 3 members',16,'muted','end'))+
      rect(350,61,854,334,12,'violet',.025,.45,'5 5')+rect(345,66,854,335,12,'violet',.02,.5,'5 5')+
      rect(340,71,854,336,12,'violet',.045,.58,'5 5')+
      motion(0,wire('M307 143H353','blue')+wire('M296 610H340','gold'))+
      part('vision',348,74,visual())+part('temporal',869,74,temporal())+
      motion(2,wire('M846 203H874','blue'))+
      rect(340,427,530,120,9,'mint',.04,.49,'5 5')+
      part('structured',345,431,structured())+
      rect(340,558,530,140,9,'gold',.04,.5,'5 5')+
      part('joint',345,562,actions())+
      motion(3,wire('M1185 350H1190V417H904V466','violet')+
        wire('M847 495H878V493H895','mint')+wire('M845 642H872V657H891','gold'))+
      part('routing',892,427,router())+
      rect(340,714,318,281,11,'mint',.025,.6,'5 5')+
      part('contracts',345,718,predicates())+
      part('heads',684,706,heads())+
      motion(1,wire('M300 966H342','gold')+wire('M298 796H340','mint'))+
      motion(4,wire('M863 961H947V480H960','violet'))+
      part('ensemble',948,429,ensemble())+part('bounds',948,731,bounds(ex.safe))+
      motion(5,wire('M1207 960H1219V125H1241','red'))+
      part('logo',1240,9,logo())+part('gate',1236,79,gate(bits))+
      path('M1242 410H1547','line',1.5)+
      part('obligations',1236,421,table(rows))+
      motion(1,wire('M1547 604H1556V163H1544','mint'))+
      motion(6,wire('M1243 391H1229V632H1395V652','red'))+
      part('decision',1236,650,decision(outcome),.99)+
      motion(6,wire('M1546 '+[763,884,995][outcome]+'H1556V1060H160Q12 1060 12 1010V996','red')+
        rect(542,1044,530,31,0,'bg',1,0)+text(807,1066,'Execute the joint command   →   Observe   →   Replan',17,'red','middle',650));
    return [1566,1080,plate];
  }

  const stageBar=controls.querySelector('.cw-stages');
  const btn=cmd=>controls.querySelector('[data-cmd="'+cmd+'"]');
  const dialog=document.createElement('dialog');
  dialog.className='cw-reader';
  dialog.setAttribute('aria-label','CoWAM method overview');
  document.body.append(dialog);
  const space=document.createElement('div');
  const anchor=document.querySelector('.cw-return');
  const buttons=phases.map(([label],i)=>{
    const el=document.createElement('button');
    el.type='button';
    el.textContent=label;
    el.addEventListener('click',()=>seek(i));
    stageBar.append(el);
    return el;
  });
  let beatGroups=[], exposures=[], markers=[];
  function render() {
    const [w,h,art]=scene();
    view.innerHTML=`<svg class="cw-svg" viewBox="0 0 ${w} ${h}" role="group" aria-labelledby="cw-title cw-desc">
      <title id="cw-title">CoWAM: Coordination contracts for multi-robot manipulation</title>
      <desc id="cw-desc">Paired action forecasts share an ordered pool. Active predicates and ensemble evidence determine whether an alternative can replace the nominal action. The three paths illustrate override, preservation and fallback.</desc>
      ${defs()}${art}</svg>`;
    // Normalized path lengths synchronize timing. Keep packets small even on the feedback loop.
    for (const p of view.querySelectorAll('.cw-packet')) {
      const length=p.getTotalLength();
      p.style.strokeDasharray=Math.min(18,1200/length)+' 112';
    }
    beatGroups=[...view.querySelectorAll('[data-beat]')];
    exposures=[...view.querySelectorAll('[data-frame]')];
    markers=[...view.querySelectorAll('[data-bound]')];
  }
  function sample() {
    const t=state.time/duration;
    for(const img of exposures){
      const j=Number(img.dataset.frame);
      const frame=state.phase===0?Math.min(j,Math.floor(t*3.65)):j;
      if (Number(img.dataset.current)===frame) continue;
      img.dataset.current=frame;
      img.style.visibility=frame===j?'hidden':'visible';
      img.setAttribute('viewBox',(23+frame*266)+' 43 262 198');
    }
    for(const marker of markers) {
      const move=state.phase===4?Math.max(0,Math.min(1,(t-.26)*1.8)):1;
      const transform='translate('+Number(marker.dataset.bound)*move+' 0)';
      if(marker.getAttribute('transform')!==transform) marker.setAttribute('transform',transform);
    }
    buttons[state.phase].style.setProperty('--portion',t);
  }
  function icon(cmd,glyph,label) {
    const el=btn(cmd);
    el.querySelector('use').setAttribute('href','#cw-'+glyph);
    el.title=label; el.setAttribute('aria-label',label);
  }
  function phase(rebuild=false) {
    if (rebuild||compact.matches) render();
    if (compact.matches && state.zoom) view.scrollTo(0,0);
    for(const el of beatGroups) el.classList.toggle('cw-live',Number(el.dataset.beat)===state.phase);
    buttons.forEach((b,i)=>{
      b.setAttribute('aria-pressed',String(i===state.phase));
      if(i!==state.phase)b.style.removeProperty('--portion');
    });
    caption.textContent=state.phase===6?cases[state.example].note:phases[state.phase][1];
    sample();
  }
  let request=0, last=0;
  function run(now) {
    if(last)state.time+=Math.min(now-last,120);
    last=now;
    if(state.time>=duration){
      state.time=0;
      state.phase=(state.phase+1)%phases.length;
      phase();
    } else sample();
    request=requestAnimationFrame(run);
  }
  function sync() {
    cancelAnimationFrame(request);
    const active=state.playing&&(state.visible||dialog.open)&&!document.hidden;
    last=0;
    figure.classList.toggle('cw-paused',!active);
    icon('play',state.playing?'pause':'play',state.playing?'Pause animation':'Play animation');
    if(active)request=requestAnimationFrame(run);
  }
  function seek(i) {
    state.phase=i; state.time=state.playing ? 0 : duration*.92;
    phase(); sync();
    if(state.zoom && !compact.matches) zoom(true);
  }
  function selectExample(button,focus) {
    state.example=Number(button.dataset.example);
    state.phase=6; state.time=0;
    phase(true); sync();
    if(focus)view.querySelector('[data-example="'+state.example+'"]').focus({preventScroll:true});
  }
  view.addEventListener('click',e=>{
    const target=e.target.closest('[data-example]');
    if(target)selectExample(target,false);
  });
  view.addEventListener('keydown',e=>{
    if (e.target.hasAttribute('data-example') && (e.key==='Enter'||e.key===' ')) {
      e.preventDefault();selectExample(e.target,true);
    }
  });
  btn('play').onclick=()=>{
    state.playing=!state.playing;
    if(state.playing && state.time>=duration*.92) state.time=0;
    sync();
  };
  btn('restart').onclick=()=>{
    state.playing=true;state.phase=0;state.time=0;state.example=0;
    phase(true);sync();
  };
  anchor?.addEventListener('click',()=>seek(5));
  function zoom(enable) {
    if(enable && !state.zoom && state.playing) {
      state.playing=false;
      sync();
    }
    state.zoom=enable;
    figure.classList.toggle('cw-zoomed',enable);
    icon('zoom',enable?'zoom-out':'zoom-in',enable?'Fit diagram':'Enlarge diagram');
    if(enable&&!compact.matches) {
      const x=[.09,.32,.50,.45,.72,.96,.96][state.phase];
      const y=[.45,.81,.14,.63,.75,.20,.83][state.phase];
      view.scrollTo(x*view.scrollWidth-view.clientWidth/2,y*view.scrollHeight-view.clientHeight/2);
    } else view.scrollTo(0,0);
  }
  btn('expand').onclick=()=>{
    if(dialog.open){dialog.close();return;}
    space.style.height=figure.offsetHeight+'px';
    figure.replaceWith(space);dialog.append(figure);dialog.showModal();
    icon('expand','x','Close full screen');
    btn('expand').focus({preventScroll:true});sync();
  };
  btn('zoom').onclick=()=>zoom(!state.zoom);
  dialog.onclose=()=>{
    space.replaceWith(figure);zoom(false);
    icon('expand','maximize-2','Full screen');
    btn('expand').focus({preventScroll:true});sync();
  };
  compact.addEventListener('change',()=>{zoom(false);phase(true);});
  reduced.addEventListener('change',()=>{if(reduced.matches){state.playing=false;state.time=duration;phase();sync();}});
  document.addEventListener('visibilitychange',sync);
  const seen=new IntersectionObserver(([entry])=>{state.visible=entry.isIntersecting;sync();});
  if(!state.playing)state.time=duration;
  phase(true);controls.hidden=false;sync();seen.observe(view);
})();
