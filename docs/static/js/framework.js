/* CoWAM Figure 2. Coordinates describe the paper's branches, not page regions.
   All artwork is constructed here except the camera, forecast and depth samples. */
(() => {
  'use strict';
  const method = document.getElementById('framework');
  if (!method) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const compact = matchMedia('(max-width: 850px)');
  const phases = [
    ['Pool', 'One observation produces an ordered pool. Each synchronized action chunk stays paired with its own predicted future.'],
    ['Contracts', 'Both arms must lift their assigned handles together. In this example, the mask activates timing and roles but not clearance.'],
    ['Futures', 'Separate RGB and depth passes, depth geometry and proprioception form four 192-D streams. Structured states provide an alternative input.'],
    ['Fusion', 'Each arm has its own projection and identity. The temporal action feature joins one future source and its source embedding.'],
    ['Evidence', 'Ensemble disagreement raises risk and lowers utility. Confidence is the minimum over active obligations.'],
    ['Gate', 'An alternative must pass all six checks. A high score cannot cancel a failed contract or excessive risk.'],
    ['Decision', '']
  ];
  // Illustrative logical states, not trial data. Candidate 1 always violates a role.
  const cases = [
    {nominal:false, safe:true, note:'Only candidate 2 qualifies. CoWAM selects the highest-scoring eligible alternative, breaking ties in proposer order.'},
    {nominal:true, safe:false, note:'The alternative exceeds the risk cap. With no eligible replacement, the controller preserves the valid nominal action.'},
    {nominal:false, safe:false, note:'No alternative qualifies and the nominal action fails synchronization. The controller invokes the task fallback.'}
  ];
  const modeNames = ['Override','Preserve','Abstain'];
  const newState=()=>({phase:0, example:0, time:0, playing:!reduced.matches, visible:false, zoom:false});
  const state=newState();
  const duration = 3900;
  const tone = c => 'var(--cw-'+c+')';
  const at = (x,y,body,extra='') => '<g transform="translate('+x+' '+y+')" '+extra+'>'+body+'</g>';
  const times = (n,fn) => Array.from({length:n},(_,i)=>fn(i)).join('');
  const text = (x,y,value,size=15,c='ink',align='middle',weight=500,cls='') =>
    `<text x="${x}" y="${y}" text-anchor="${align}" class="${cls}" font-size="${size}" font-weight="${weight}" fill="${tone(c)}">${value}</text>`;
  const math = (x,y,value,size=18,c='ink') => text(x,y,value,size,c,'middle',400,'cw-math');
  const sub = v => '<tspan dy=".29em" font-size="76%">'+v+'</tspan><tspan dy="-.22em">&#8203;</tspan>';
  const name = (x,y,value,c='ink',size=17) => text(x,y,value,size,c,'start',680);
  const title = (x,y,part,label,color='ink') => name(x,y,part,'red',21)+name(x+34,y,label,color,21);
  const rect = (x,y,w,h,r,c,fill=.08,line=.65) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${tone(c)}" fill-opacity="${fill}" stroke="${tone(c)}" stroke-opacity="${line}" stroke-width="1.25"/>`;
  const dot = (x,y,r,c,extra='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${tone(c)}" ${extra}/>`;
  const path = (d,c='wire',width=1.6,attrs='') =>
    `<path d="${d}" fill="none" stroke="${tone(c)}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" ${attrs}/>`;
  const glyph = (d,c,alpha=1) => `<path d="${d}" fill="${tone(c)}" fill-opacity="${alpha}" stroke="${tone(c)}" stroke-width="1.4" stroke-linejoin="round"/>`;
  const motion = (beat,content) => `<g data-beat="${beat}">${content}</g>`;
  // Shaft width and arrowhead size in viewBox units. The hierarchy also holds at rest.
  const links = {
    detail: [1.35, 6, 6], stream: [2.25, 8, 9], route: [3.6, 11, 13], stage: [6.6, 14, 21]
  };
  function makeLinks(id) {
    function wire(d,delay=0,level='detail',c='wire') {
      const [width,tip]=links[level];
      const end='class="cw-link" marker-end="url(#'+id+'-tip-'+level+'-'+c+')"';
      return path(d,c,width,end)+
        path(d,'ink',width+1,'class="cw-packet" data-tip="'+tip+'" pathLength="100" style="--wait:'+delay+'s"');
    }
    const stream=(d,delay=0)=>wire(d,delay,'stream');
    const route=(d,delay=0)=>wire(d,delay,'route');
    const flow=(x,y,length,direction='down')=>
      wire('M'+x+' '+y+(direction==='down'?'v':'h')+length,0,'stage','brick');
    function defs() {
      const marker=(level,c)=>{
        const [,length,height]=links[level];
        return `<marker id="${id}-tip-${level}-${c}" markerWidth="${length}" markerHeight="${height}" refX="10" refY="5" viewBox="0 0 10 10" preserveAspectRatio="none" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 10 5 0 10Z" fill="${tone(c)}"/></marker>`;
      };
      return '<defs><clipPath id="'+id+'-image" clipPathUnits="objectBoundingBox"><rect width="1" height="1" rx=".057" ry=".076"/></clipPath>'+
        marker('detail','wire')+marker('stream','wire')+marker('route','wire')+
        marker('stage','brick')+marker('stream','gold')+marker('stream','sage')+'</defs>';
    }
    return {wire,stream,route,flow,defs};
  }
  const {wire,stream,route,flow,defs}=makeLinks('cw');
  const image = (x,y,w,h,n) => at(x,y,
    `<image href="static/images/paper-${String(n).padStart(3,'0')}.jpg" width="${w}" height="${h}" clip-path="url(#cw-image)" preserveAspectRatio="xMidYMid slice"/>`);
  const op = (x,y,w,h,t,size=15) =>
    rect(x,y,w,h,2,'wire',.06,.8)+text(x+w/2,y+h/2+size*.33,t,size,'ink','middle',540);
  const add = (x,y,t='+') => dot(x,y,11,'bg')+rect(x-11,y-11,22,22,11,'wire',.05,.95)+text(x,y+5,t,18);
  function maskStrip(x,y,width) {
    const step=width/3;
    return at(x,y,rect(0,0,width,30,1,'line',.07,.9)+
      path('M'+step+' 0V30M'+2*step+' 0V30','line',1)+
      times(3,j=>timing(j*step,0,.25*j,text(step/2,21,j===2?'0':'1',17,j===2?'muted':'red','middle',650))));
  }
  const lock = (x,y,c) => at(x,y,path('M3 7V4a5 5 0 0 1 10 0v3',c,2)+rect(0,7,16,13,3,c,.25,1)+dot(8,13,1.8,c));
  // A token is a discrete cell. Coloured scans run through the projected channels.
  function tokens(x,y,w,h,n,m,colors,offset=0) {
    const dx=w/m,dy=h/n;
    const palette=typeof colors==='string'?[colors]:colors;
    return at(x,y,times(n,i=>times(m,j=>{
      const c=palette[j%palette.length];
      const v=m===1 ? .69 : .30+.39*j/(m-1)+.055*((i+offset)%3);
      return `<rect x="${(j*dx).toFixed(2)}" y="${(i*dy).toFixed(2)}" width="${(dx-1.3).toFixed(2)}" height="${(dy-1.3).toFixed(2)}" fill="${tone(c)}" fill-opacity="${v.toFixed(2)}" class="cw-cell" style="--ink-strength:${v.toFixed(2)};--wait:${(offset*.07+j*.095+i*.14).toFixed(2)}s"/>`;
    }))+rect(-.7,-.7,w,h,0,'wire',0,.4));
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
    const c=value==null?'muted':value?'sage':'red';
    return at(x,y,path(value==null?'M-5 0H5':value?'M-6 0l4 4.5 8-9':'M-4.5-4.5l9 9M-4.5 4.5l9-9',c,2.8,
      'pathLength="1" class="cw-tick" style="--wait:'+delay+'s"'));
  }
  function encoderStack(x,y) {
    return at(x,y,times(4,i=>timing(10*i,6*i,.17*i,glyph('M0 10 21 0V66L0 76Z','blue',.19+i*.07)))+lock(15,39,'ink'));
  }

  function observation() {
    return motion(0, title(9,28,'A','WAM Candidate Pool')+
      image(15,52,195,146,0)+image(214,52,83,71,1)+image(214,127,83,71,2)+
      flow(156,211,34)+
      at(24,251,times(4,i=>timing(i*5,-i*5,i*.13,glyph('M0 9 15 0H59V45L44 54H0Z','wire',.14)))+
      lock(27,18,'ink'))+
      name(110,271,'Frozen proposer','ink',19)+name(110,296,'+ frozen WAM','ink',19)+
      text(156,333,'Shared identities and order',17,'muted')+flow(156,345,34));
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
      flow(202,90,26,'right')+lock(235,56,'wire')+
      name(265,72,'Frozen proposer','ink',17)+name(265,97,'+ frozen WAM','ink',17)+
      text(334,130,'Shared observation',16,'muted')+
      flow(229,134,28)+
      times(3,i=>at(24,166+i*125,
        math(24,42,'i = '+i,21)+name(0,70,['Nominal','Alt. A','Alt. B'][i],'ink',17)+
        tokens(0,85,64,22,2,6,'gold')+route('M73 52H105')+
        at(110,0,'<g transform="scale(1.08)">'+film(i)+'</g>'))));
  }
  function rollouts() {
    return motion(0,name(9,16,'Action','gold',15)+math(74,16,'a'+sub('i'),17,'gold')+
      name(110,16,'Predicted future','blue',15)+math(247,16,'ẑ'+sub('i'),17,'blue')+
      times(3,i=>at(16,36+i*147,
        text(0,17,'i = '+i,16,'ink','start',650,'cw-math')+
        name(53,17,['Nominal','Alternative A','Alternative B'][i],'ink',16)+
        tokens(210,4,68,17,2,7,'gold',i)+at(0,28,film(i))))+
      (compact.matches?'':stream('M152 462V485')));
  }
  function mask() {
    return motion(1,op(14,1,282,36,'Task phase   ·   Lift',16)+stream('M155 37V60')+
      name(18,84,'Active mask','ink',16)+math(140,84,'m'+sub('t'),19)+maskStrip(174,61,110));
  }

  // The two columns illustrate each predicate in isolation, not two more candidates.
  function grasp(c,mark=dot(0,-7.5,2,'bg')) {
    return rect(-5,-20,10,9,1,c,.34,1)+rect(-10,-12,20,9,2,c,.85,1)+
      path('M-8-3V5L-5 9M8-3V5L5 9',c,3)+mark;
  }
  function lift(ok) {
    const pot=path('M-26 1h52','wire',3)+
      glyph('M-17 0H17L14 14Q13 17 10 17H-10Q-13 17-14 14Z','wire',.45)+
      path('M-18 0H18M-11 5h5','ink',2);
    const handle=(x,y,c)=>at(x,y,'<g class="cw-lift" style="--drop:'+(7-y)+'px">'+grasp(c)+'</g>');
    return path('M-40 24H40','line',1.3)+
      at(0,0,pot,'class="cw-lift" style="--tilt:'+(ok?0:19)+'deg"')+
      handle(-24,ok?0:-8,'blue')+handle(24,ok?0:8,'gold')+
      (ok?path('M0-5V-19M-5-14L0-19L5-14','sage',2.2):
        path('M37-9V9M34-9H40M34 9H40','red',2.2));
  }
  function assignment(ok) {
    const square=(x,y,r,c)=>rect(x-r,y-r,r*2,r*2,.7,c,1,0);
    return times(2,i=>{
      const mark=i?dot(0,-7.5,3.4,'bg'):square(0,-7.5,3.2,'bg');
      const piece=ok===(i===0)?square(0,15,9,'blue'):dot(0,15,9.5,'gold');
      return at(i?23:-23,0,piece+
        at(0,3,'<g class="cw-reach">'+grasp(i?'gold':'blue',mark)+'</g>'));
    });
  }
  function clearance(ok) {
    const gap=ok?17:1;
    return times(2,i=>at((i?1:-1)*(gap+9),0,
      '<g class="cw-close" style="--from:'+(i?1:-1)*(ok?5:21)+'px">'+
      '<g transform="rotate('+(i?90:-90)+')">'+grasp(i?'gold':'blue')+'</g></g>'))+
      (ok?path('M-16-4V6M16-4V6M-16 1H16','sage',2):
        path('M0-14V-21M-5-13L-10-19M5-13L10-19M-5 13L5 23M5 13L-5 23','red',2.5));
  }
  function predicates() {
    return motion(1,title(8,28,'B','Coordination Contracts','red')+
      name(9,55,'Predicate','muted',15)+
      text(154,55,'Pass',16,'sage','middle',650)+text(261,55,'Violation',16,'red','middle',650)+
      [lift,assignment,clearance].map((draw,j)=>at(0,95+61*j,
        '<title>'+['Both handles rise together or one rises too early.',
          'Each gripper matches its assigned shape or the objects are swapped.',
          'The grippers keep a safe gap or converge too closely.'][j]+'</title>'+
        path('M8-31H310','line',1)+
        name(9,-3,['Sync','Roles','Clearance'][j],'ink',16)+
        text(9,17,['Lift together','Match object','Keep apart'][j],14,'muted','start')+
        at(154,0,draw(true))+at(261,0,draw(false))
      )).join('')+
      path('M8 246H310','line',1)+
      math(158,270,'g'+sub('i')+' = ∏'+sub('e')+' (1 − m'+sub('t,e')+' + m'+sub('t,e')+' c'+sub('i,e')+')',19)+
      text(158,296,'Inactive predicates contribute 1',15,'muted'));
  }

  function visual() {
    return motion(2,
      name(6,20,'Visual future','ink',17)+name(159,20,'Projection','ink',15)+name(285,20,'View aggregation','ink',15)+
      image(6,38,82,61,17)+image(6,119,82,61,19)+
      text(47,113,'RGB',14,'blue')+text(47,197,'Depth',14,'blue')+
      wire('M88 69H107')+wire('M88 150H101V124H107')+
      encoderStack(107,55)+text(131,171,'LeWM',14,'blue','middle',650)+
      wire('M88 150H95V204H123')+
      path('M123 204h7l4-9 6 5 9-9 9 13h7v-10','blue',2)+text(149,223,'8-D geometry',13,'muted')+
      times(3,j=>{
        const top=[69,132,194][j];
        return at(0,top,wire('M165 0H182')+
          at(182,-18,glyph('M9 0H71L62 36H0Z','wire',.06)+text(36,23,'Linear',15))+
          wire('M254 0H275')+add(286,0)+
          tokens(303,-16,48,33,3,4,'blue',j)+wire('M352 0H370')+
          op(370,-15,55,30,'Mean',14)+stream('M425 0H453'));
      })+
      math(286,43,'v'+sub('j'),16,'muted')+math(286,106,'v'+sub('j'),16,'muted')+math(286,168,'v'+sub('j'),16,'muted')+
      times(3,j=>at(454,54+63*j,tokens(0,0,32,30,4,3,'blue',j)))+
      path('M492 54h6V210h-6','wire')+
      name(8,256,'Proprioception','ink',15)+text(64,278,'16-D',14,'muted')+
      tokens(134,240,62,39,4,5,'wire')+wire('M197 260H217')+op(217,244,70,32,'Linear')+
      stream('M287 260H314')+tokens(317,240,63,39,4,5,'wire')+
      text(435,266,'pₜ · 192-D',16,'muted','middle',600)+
      text(248,305,'Independent projections to 192-D per stream',16,'muted'));
  }
  function recurrent(x,y,width) {
    const dx=(width-49)/3;
    return at(x,y,times(4,j=>at(dx*j,0,
      at(0,0,op(0,0,49,29,'GRU',14),'class="cw-gru" style="--wait:'+j*.38+'s"')+
      (j===3?'':wire('M49 14H'+dx,.39*j)))));
  }
  function temporal() {
    return motion(2,name(5,20,'Visual sequence','ink',18)+
      text(307,20,'4 steps',16,'muted','end')+
      grid(1,49,101,63,'blue',4,6)+
      times(4,i=>text(130,57+i*18,'t+'+(i+1),14,'muted','start'))+
      text(59,135,'3 × 192-D',15,'muted')+wire('M59 137V147')+
      op(4,147,117,32,'Concat  ∥  pₜ',16)+text(63,199,'4 × 768',15,'muted')+
      stream('M121 163H142Q158 163 158 147V87Q158 70 175 70H193')+
      at(182,44,
        op(12,11,118,31,'Linear')+wire('M71 42V59')+
        op(12,60,118,31,'LayerNorm')+wire('M71 91V108')+
        op(12,109,118,31,'GELU'))+
      path('M26 217V208H253V184M93 208V217M160 208V217M227 208V217','wire')+
      times(4,j=>at(2+j*67,217,tokens(0,0,49,23,2,4,'violet',j)+wire('M24 23V44',.39*j)))+
      text(288,234,'4 × 192',15,'muted')+
      recurrent(2,262,250)+stream('M252 276H271')+tokens(273,261,43,30,1,4,'blue')+
      text(125,312,'Temporal GRU',16,'violet')+text(273,312,'fᵥ · 192-D',16,'blue','middle',600));
  }

  function structured() {
    return motion(compact.matches?3:2,name(8,22,'Structured future','ink',17)+text(501,21,'Alternative source',14,'muted','end')+
      tokens(10,44,54,40,4,5,'sage')+text(36,105,'65-D',14,'muted')+wire('M64 64H84')+
      op(85,43,92,42,'Projection')+text(131,105,'192-D',14,'muted')+
      wire('M177 64H199')+recurrent(200,49,228)+text(313,105,'Temporal GRU',14,'violet')+
      stream('M428 64H450')+tokens(453,49,49,29,1,5,'sage')+text(470,105,'fₛₜ · 192-D',16,'sage','middle',600));
  }
  function actions() {
    return motion(3,name(8,22,'Joint action encoding','ink',17)+text(501,21,'Source-specific adapter',14,'muted','end')+
      times(2,j=>at(0,56+48*j,
        name(8,5,j?'Right':'Left','ink',16)+tokens(58,-13,43,26,2,5,'gold',j)+
        wire('M102 0H117')+op(118,-14,72,28,'7 → 192')+wire('M190 0H209')+
        add(220,0)+math(220,-15,j?'eᵣ':'eₗ',16,'gold')+
        wire('M231 0L252 '+(j?-10:10))))+
      tokens(254,54,45,52,4,4,'gold')+text(276,129,'384-D',14,'muted')+
      stream('M299 80H316')+rect(317,37,98,86,2,'wire',.06,.8)+
      text(366,56,'Linear',14)+text(366,85,'LayerNorm',14)+text(366,114,'GELU',14)+
      wire('M366 59V71')+wire('M366 88V100')+
      stream('M415 80H434')+op(435,62,65,36,'GRU',16)+text(467,121,'aₛ · 192-D',15,'gold','middle',600));
  }

  function router() {
    return motion(3,path('M3 23L37 35V71L3 83Z','wire')+
      dot(12,40,3.5,'blue')+dot(12,66,3.5,'sage')+dot(30,53,3.5,'wire')+
      path('M12 40L30 53','blue',2.7,'class="cw-switch"')+
      path('M12 66L30 53','sage',2.7,'class="cw-switch-alt"')+
      math(18,14,'s',18)+stream('M37 53H54V121')+
      text(9,109,'ID',15,'muted')+tokens(-5,123,27,21,2,3,'violet')+
      wire('M22 133H42')+add(54,133)+
      stream('M54 145V203')+add(54,215)+
      add(7,215,'×')+math(7,246,'α',19,'gold')+wire('M18 215H42')+
      (compact.matches?route('M65 215H110')+math(129,221,'h'+sub('i'),22,'violet'):
        route('M54 227V284Q54 296 42 296H-43')));
  }
  function heads() {
    return motion(3,name(5,23,'Fused candidate','ink',18)+
      math(110,55,'h'+sub('i')+' = f'+sub('s')+' + α a'+sub('s')+' + b'+sub('s'),18)+
      tokens(47,71,127,19,1,10,['blue','blue','blue','gold','gold','gold','violet','violet','violet','violet'])+wire('M110 90V106H53V119')+
      wire('M110 106H170V119')+
      op(2,120,102,29,'LayerNorm')+wire('M53 149V160')+
      op(2,161,102,29,'Dropout')+wire('M53 190V201')+
      op(2,202,102,29,'Linear')+
      op(126,120,88,29,'Linear')+wire('M170 149V204')+
      math(170,224,'Δ',24,'sage')+
      wire('M53 231V244')+wire('M170 231V244')+
      tokens(2,246,145,18,1,8,'violet')+tokens(147,246,32,18,1,1,'sage')+
      math(204,261,'ŷ'+sub('i'),21,'ink')+
      text(74,284,'8 event logits',15,'violet')+text(181,284,'Progress',15,'sage'));
  }

  function ensemble() {
    const swatches=Array(8).fill('violet').concat('sage');
    return motion(4,name(7,20,'Independent ensemble','ink',17)+
      text(250,20,'×3',16,'muted','end',650)+
      times(3,i=>at(0,39+i*28,math(24,15,'M'+sub(i+1),17)+tokens(49,0,194,20,1,9,swatches,i)))+
      text(146,139,'ŷᵢ  ·  3 × 9',15,'muted')+
      stream('M69 116V162')+stream('M193 116V162')+
      op(14,163,109,32,'Mean  μ',16)+op(138,163,109,32,'Std. dev.  σ',16)+
      stream('M69 195V215')+stream('M193 195V215')+
      name(9,235,'Event-aware evidence','ink',17)+
      text(48,267,'Mask',15,'muted')+maskStrip(84,245,139)+
      (compact.matches?'':route('M130 277V301')));
  }
  function bounds(safe) {
    return motion(4,times(2,j=>{
      const c=j?'sage':'gold',dir=j?-1:1,span=j?69:safe?43:83;
      return at(0,6+j*85,
        name(6,17,j?'Utility':'Risk',c,16)+math(161,17,j?'U⁻ = μᵤ − κᵤ σᵤ':'R⁺ = μᵣ + κᵣ σᵣ',17,'ink')+
        path('M9 51H247','wire',1.25)+path('M130 37V60','wire')+
        times(3,k=>timing(130+[-32,-13,45][k]*dir*(j||safe ? .8 : 1.5),51,.26*k,dot(0,0,5,c,'opacity=".64"')))+
        path('M130 51V32h'+dir*span,c,2.25,'marker-end="url(#cw-tip-stream-'+c+')"')+
        math(130,73,'μ',16,'muted')+
        math(130+dir*span,74,j?'U⁻':'R⁺',16,c)+
        at(130,51,'<g data-bound="'+(span*dir)+'">'+glyph('M0-7 7 0 0 7-7 0Z',c)+'</g>'));
    })+
      path('M5 178H256','line',1)+
      times(4,j=>timing(35+64*j,211,.25*j,
        text(0,0,['R⁺','U⁻','ô','Q'][j],19,['gold','sage','ink','ink'][j],'middle',600)))+
      math(130,252,'S'+sub('i')+' = U⁻'+sub('i')+' + λₒ ô'+sub('i')+' − λᵣ R⁺'+sub('i'),19));
  }

  function gate(bits) {
    const conditions=[
      ['Contract','g'+sub('i')+' = 1'],
      ['Risk','R⁺'+sub('i')+' ≤ τᵣ'],
      ['Utility','U⁻'+sub('i')+' ≥ U⁻₀ − εᵤ'],
      ['Opportunity','ô'+sub('i')+' ≥ τₒ'],
      ['Confidence','Q'+sub('i')+' ≥ τ'+sub('q')],
      ['Margin','S'+sub('i')+' − S₀ ≥ τₘ']
    ];
    const eligible=bits.every(Boolean);
    return motion(5,name(9,23,'Selective Intervention Gate','red',20)+
      text(9,51,'All conditions must pass',15,'muted','start')+math(289,51,'i = 2',17)+
      conditions.map(([label,formula],j)=>at(8,64+37*j,
        path('M0 0H301',j?'line':'wire',j?1:1.4)+
        text(1,24,label,16,'ink','start',540)+
        math(181,24,formula,18.5)+tick(281,18,bits[j],j*.35))).join('')+
      path('M8 286H309','wire',1.4)+text(9,315,'Eligible alternative',16,'ink','start',650)+
      math(276,315,'G₂ = '+Number(eligible),19,eligible?'sage':'red'));
  }
  function table(rows) {
    return motion(1,name(8,24,'Active obligations','ink',21)+
      text(309,24,'Lift',15,'muted','end')+
      times(3,j=>text(156+65*j,57,['Nominal','Alt. A','Alt. B'][j],14,'muted'))+
      times(3,j=>at(0,80+33*j,path('M8-15H309','line',1)+
        text(8,5,['Lift in sync','Roles match','Clearance'][j],16,j===2?'muted':'ink','start',540)+
        times(3,i=>tick(156+65*i,0,rows[i][j],.33*j+.17*i))))+
      path('M8 164H309','wire',1)+math(41,190,'g'+sub('i'),19)+
      times(3,i=>timing(156+65*i,189,1.6+.16*i,text(0,0,rows[i].includes(false)?'0':'1',17,rows[i].includes(false)?'red':'sage','middle',700))));
  }

  function decision(outcome) {
    const on=n=>outcome===n;
    const branch=(i,x,y,line,desc,color)=>{
      const active=on(i);
      return at(x,y,
        rect(0,0,146,74,3,active?color:'wire',active ? .1 : 0,active?1:.54)+
        text(73,28,modeNames[i],18,active?color:'ink','middle',650)+text(73,53,desc,14,active?'ink':'muted')+
        '<title>Trace the '+modeNames[i].toLowerCase()+' example</title>',
        'class="cw-case" data-example="'+i+'" role="button" tabindex="0" aria-label="Trace '+modeNames[i]+' example" aria-pressed="'+active+'"')+
        (active?route(line,.42):path(line,'muted',1.35,'opacity=".6"'));
    };
    return motion(6,title(8,26,'D','Selective Intervention')+
      text(8,56,'Illustrative decision paths',15,'muted','start')+
      op(8,88,111,51,'Any eligible?')+
      text(140,105,'Yes',13,'muted')+text(79,166,'No',13,'muted','start')+
      (on(0)?path('M63 139V203','muted',1.35,'opacity=".6"'):route('M63 139V203'))+
      rect(8,203,111,66,2,'wire',.06,.8)+text(63,227,'Nominal',15,'ink','middle',540)+math(63,252,'g₀ = 1 ?',18)+
      text(140,221,'Yes',13,'muted')+text(72,300,'No',13,'muted','start')+
      branch(0,164,77,'M119 113H164','Execute a₂','sage')+
      branch(1,164,199,'M119 236H164','Execute a₀','blue')+
      branch(2,164,311,'M63 269V348H164','Task fallback','red')+
      math(235,174,'i* = arg max'+sub('Gᵢ=1')+' S'+sub('i'),17,'muted'));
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
        ()=>part('contracts',72,1,predicates())+
          part('mask',72,311,mask())+part('matrix',72,410,table(rows)),
        ()=>part('vision',6,7,visual(),.85)+part('temporal',96,285,temporal(),.85)+
          motion(2,path('M24 278H436','line',1)),
        ()=>part('structured',10,7,structured(),.84)+part('joint',10,123,actions(),.84)+
          part('router',98,265,router(),.87)+part('heads',236,253,heads(),.89)+
          motion(3,path('M24 250H436','line',1)+
            text(44,300,'fᵥ',19,'blue')+stream('M64 300H100')+
            text(44,322,'fₛₜ',19,'sage')+stream('M64 322H100')+
            text(44,452,'aₛ',19,'gold')+stream('M64 452H93')),
        ()=>part('statistics',98,3,ensemble())+part('bounds',98,307,bounds(ex.safe))+motion(4,route('M228 280V306')),
        ()=>part('gate',38,5,gate(bits),1.2),
        ()=>part('decision',41,6,decision(outcome),1.18)
      ];
      return [460,[550,612,558,551,573,402,480][key],steps[key]()];
    }

    // The three columns share a baseline. Match named features at distant handoffs
    // rather than routing lines through intervening operations.
    const pool=motion(0,path('M13 56H307','line',1.2))+
      part('observation',4,13,observation())+part('rollouts',4,396,rollouts())+
      part('mask',4,886,mask())+
      motion(0,flow(310,149,38,'right')+flow(302,610,38,'right'));

    const futures=motion('2 3 4',at(341,13,title(8,28,'C','Candidate Qualification')+
        name(360,28,'Event-Conditioned Verifier','red',20)+
        text(851,28,'× 3 members',17,'muted','end'))+path('M345 56H1204','line',1.2))+
      motion(2,route('M849 155H874')+path('M345 412H1204','line',1))+
      part('vision',348,74,visual())+part('temporal',869,74,temporal())+
      part('structured',345,431,structured());

    const contract=motion(1,path('M345 712H655','line',1.2)+
      flow(303,962,37,'right'))+
      part('contracts',345,719,predicates());

    const fusion=motion(3,path('M345 555H851','line',1)+
        text(867,472,'fᵥ',18,'blue')+stream('M878 467H895')+
        stream('M847 493H895')+stream('M845 642H888'))+
      part('joint',345,562,actions())+part('routing',892,427,router())+
      part('heads',684,706,heads());

    const evidence=motion(4,path('M965 425V1000','line',1.2))+
      part('ensemble',972,427,ensemble(),.95)+part('bounds',972,718,bounds(ex.safe),.95);

    const selection=part('obligations',1236,17,table(rows))+
      motion(1,flow(1394,228,33))+
      part('gate',1236,274,gate(bits))+
      motion(5,flow(1394,607,32))+
      part('decision',1236,649,decision(outcome),.99)+
      motion(6,path('M15 1056H492M1074 1056H1550','line',1.2)+
        text(641,1063,'Execute the joint command',19,'red','middle',650)+
        route('M780 1056H817',.35)+text(878,1063,'Observe',19,'red','middle',650)+
        route('M936 1056H973',.85)+text(1024,1063,'Replan',19,'red','middle',650));
    return [1566,1080,pool+futures+contract+fusion+evidence+selection];
  }

  // Both figures use the same playback controls, with independent clocks and SVG IDs.
  const piper=document.getElementById('piper');
  if (piper) {
    const controls=method.querySelector('.cw-controls').cloneNode(true);
    controls.querySelector('.cw-stages').setAttribute('aria-label','Follow a hardware stage');
    piper.querySelector('figcaption').before(controls);
  }
  mount(method,{
    id:'cw', state, phases, scene, defs,
    title:'CoWAM: Coordination contracts for multi-robot manipulation',
    description:'Paired action forecasts share an ordered pool. Active predicates and ensemble evidence determine whether an alternative can replace the nominal action. The three paths illustrate override, preservation and fallback.',
    note:()=>state.phase===6?cases[state.example].note:phases[state.phase][1],
    focus:[[.09,.45],[.32,.81],[.50,.20],[.47,.66],[.72,.65],[.96,.40],[.96,.83]]
  });
  if (piper && window.COWAM_PHYSICAL) {
    const links=makeLinks('piper');
    const physical=window.COWAM_PHYSICAL({
      at,times,text,math,sub,name,rect,dot,path,glyph,motion,op,lock,tokens,tick,timing,
      ...links,compact,state:newState()
    });
    mount(piper,physical);
  }

  function mount(figure,diagram) {
    const {id,state,phases,scene,defs}=diagram;
    const view=figure.querySelector('.cw-view');
    const controls=figure.querySelector('.cw-controls');
    const caption=figure.querySelector('.cw-note');
    const stageBar=controls.querySelector('.cw-stages');
    const btn=cmd=>controls.querySelector('[data-cmd="'+cmd+'"]');
    const dialog=document.createElement('dialog');
    dialog.className='cw-reader';
    dialog.setAttribute('aria-label',figure.getAttribute('aria-label'));
    document.body.append(dialog);
    const space=document.createElement('div');
    const buttons=phases.map(([label],i)=>{
      const el=document.createElement('button');
      el.type='button';
      el.textContent=label;
      el.addEventListener('click',()=>seek(i));
      stageBar.append(el);
      return el;
    });
    let beatGroups=[], exposures=[], markers=[], animateFrame;
    function render() {
      const [w,h,art]=scene();
      view.innerHTML=`<svg class="cw-svg" viewBox="0 0 ${w} ${h}" role="group" aria-labelledby="${id}-title ${id}-desc">
        <title id="${id}-title">${diagram.title}</title>
        <desc id="${id}-desc">${diagram.description}</desc>
        ${defs()}${art}</svg>`;
      // Stop shafts and pulses at the base of the arrowhead, even on short links.
      for (const p of view.querySelectorAll('.cw-packet')) {
        const length=p.getTotalLength(), head=Number(p.dataset.tip);
        const shaft=Math.max(1,length-head*.94);
        p.previousElementSibling.style.strokeDasharray=shaft+' '+(head+1);
        p.style.strokeDasharray=Math.min(22,1200/length)+' 112';
        p.style.setProperty('--end',-100*shaft/length);
      }
      animateFrame=diagram.bind?.(view);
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
      animateFrame?.(state.phase,t);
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
      for(const el of beatGroups) {
        const active=el.dataset.beat.split(' ').includes(String(state.phase));
        el.classList.toggle('cw-live',active);
      }
      buttons.forEach((b,i)=>{
        b.setAttribute('aria-pressed',String(i===state.phase));
        if(i!==state.phase)b.style.removeProperty('--portion');
      });
      caption.textContent=diagram.note();
      sample();
    }
    let request=0, last=0;
    const finished=()=>state.phase===phases.length-1 && state.time===duration;
    function run(now) {
      if(last)state.time+=Math.min(now-last,120);
      last=now;
      if(state.time>=duration){
        state.time=duration;
        if(finished()){
          state.playing=false;
          sample();sync();
          return;
        }
        state.time=0;
        state.phase++;
        phase();
      } else sample();
      request=requestAnimationFrame(run);
    }
    function sync() {
      cancelAnimationFrame(request);
      const active=state.playing&&(state.visible||dialog.open)&&!document.hidden;
      last=0;
      figure.classList.toggle('cw-paused',!active);
      figure.classList.toggle('cw-still',!state.playing && state.time===duration);
      icon('play',state.playing?'pause':'play',state.playing?'Pause animation':finished()?'Play again':'Play animation');
      if(active)request=requestAnimationFrame(run);
    }
    function seek(i) {
      state.phase=i; state.time=state.playing?0:duration;
      phase(); sync();
      if(state.zoom && !compact.matches) zoom(true);
    }
    function selectExample(button,focus) {
      state.example=Number(button.dataset.example);
      state.phase=phases.length-1; state.time=state.playing?0:duration;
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
      if(finished())state.phase=0;
      state.playing=!state.playing;
      if(state.playing && state.time===duration){state.time=0;phase();}
      sync();
    };
    btn('restart').onclick=()=>{
      state.playing=true;state.phase=0;state.time=0;state.example=0;
      phase(true);sync();
    };
    if(figure===method) document.querySelector('.cw-return')?.addEventListener('click',()=>seek(5));
    function zoom(enable) {
      if(enable && !state.zoom && state.playing) {
        state.playing=false;
        sync();
      }
      state.zoom=enable;
      figure.classList.toggle('cw-zoomed',enable);
      icon('zoom',enable?'zoom-out':'zoom-in',enable?'Fit diagram':'Enlarge diagram');
      if(enable&&!compact.matches) {
        const [x,y]=diagram.focus[state.phase];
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
    // Don't spend the first stage while only the very top of the figure is visible.
    const seen=new IntersectionObserver(([entry])=>{
      state.visible=entry.isIntersecting && entry.intersectionRatio>=.3;
      sync();
    },{threshold:.3});
    if(!state.playing)state.time=duration;
    phase(true);controls.hidden=false;sync();seen.observe(view);
  }
})();
