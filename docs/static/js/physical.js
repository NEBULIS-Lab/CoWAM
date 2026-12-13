/* Physical deployment. The photograph is from the hardware evaluation;
   the targets, checks and control traces are illustrative, not recorded trials. */
'use strict';
window.COWAM_PHYSICAL = function ({
  at,times,text,math,sub,name,rect,dot,path,glyph,motion,op,lock,tokens,tick,timing,
  stream,route,flow,defs,compact,state
}) {
  const phases = [
    ['Observe','RealSense D455 views, joint states and the task instruction describe the same scene to both frozen models.'],
    ['Propose','The PiPER-tuned policy samples eight synchronized joint action chunks. The first is the nominal action.'],
    ['Predict','The adapter injects arm, time and control tokens through attention. UniWAM predicts a separate future for each chunk.'],
    ['Contracts','CoWAM checks timing, role assignment and clearance. A shared target can bring two grippers into conflict.'],
    ['Evidence','Three verifiers combine geometric and action-conditioned evidence. Disagreement raises the risk estimate and lowers utility.'],
    ['Gate','Only alternatives passing all six tests can replace the nominal action. CoWAM ranks the eligible set, not the full pool.'],
    ['Execute','']
  ];
  const outcomes = [
    ['Override','Only candidate 2 passes all six checks. CoWAM replaces the conflicting nominal action and dispatches the joint chunk.'],
    ['Preserve','No alternative qualifies. The nominal action satisfies the active contract, so CoWAM keeps it.'],
    ['Abstain','No alternative qualifies and the nominal action violates the contract. CoWAM invokes the task fallback.']
  ];
  const heading = (label,i) => name(0,22,'ABCDEFG'[i],'red',21)+name(32,22,label,'ink',21);
  const label = (x,y,s,c='muted',size=16) => text(x,y,s,size,c,'start');
  const rule = (w,y) => path('M0 '+y+'h'+w,'line',1);
  const a = i => 'a'+sub(i);
  const mobile = () => compact.matches;

  function observation() {
    const camera = rect(0,0,38,14,7,'blue',.12,1)+dot(7,7,3,'blue')+dot(19,7,2,'ink')+dot(31,7,3,'blue');
    const photo = '<svg width="150" height="150" viewBox="6 470 436 436" overflow="hidden">'+
      '<image href="static/images/fig_real_four_arm.jpg" width="1800" height="915"/></svg>';
    return heading('PiPER observations',0)+
      at(0,49,photo+path('M1 1V149','brick',3,'class="cw-scan" style="--span:148px"'),'clip-path="url(#piper-frame)"')+
      timing(169,50,0,camera+name(48,13,'D455','blue',16)+label(0,40,'Multi-view RGB-D'))+
      timing(169,118,.5,name(0,0,'Proprioception','ink',16)+label(0,23,'All arm joint states'))+
      timing(169,169,1,name(0,0,'Instruction','ink',16)+label(0,23,'“Sort the fruit.”'))+
      rule(334,215)+label(0,242,'Dual-arm or four-arm workcell','ink',17)+
      (mobile()?times(2,i=>at(0,269+i*44,label(0,16,i?'4 arms':'2 arms','ink',17)+
        times(i?4:2,j=>tokens(71+j*51,1,45,18,1,7,['blue','blue','blue','blue','blue','blue','red'],j))+
        label(289,16,i?'28D':'14D')))+text(167,381,'Six joints and one gripper per arm',17,'muted'):'');
  }

  function proposal() {
    const colors=['red','wire','sage','blue','wire','blue','wire','blue'];
    return heading('PiPER-tuned proposer',1)+lock(348,4,'muted')+
      math(25,62,'π'+sub('0.5'),23)+label(57,62,'Flow Matching Action Expert','ink',17)+
      times(8,i=>{
        const y=85+i*15;
        const start=85+[4,0,6,2,5,3,7,1][i]*15;
        const d='M10 '+start+'C82 '+start+' 54 '+y+' 134 '+y;
        return timing(0,0,.14*i,dot(10,start,3.6,colors[i])+path(d,colors[i],1.8))+
          math(159,y+4,a(i),16,colors[i])+
          tokens(185,y-5,177,11,1,11,colors[i],i);
      })+rule(370,215)+label(0,242,'8 chunks','ink',17)+label(104,242,'14D (2 arms)  /  28D (4 arms)')+
      (mobile()?at(0,271,stream('M185 0v31')+
        text(185,64,'Ordered candidate pool',18,'ink','middle',640)+
        times(8,i=>math(24+46*i,102,a(i),21,i?'blue':'red'))+
        text(185,139,'One nominal action and seven alternatives',16,'muted')):'');
  }

  function prediction() {
    const condition=op(0,0,220,37,'Qwen3-VL-2B',17)+label(2,60,'Visual & language context')+
      name(0,92,'Joint action adapter','ink',17)+
      tokens(0,107,217,22,1,12,['blue','blue','wire','wire','sage','sage'])+
      label(1,150,'Arm ID + time + controls');
    const generator=op(0,0,248,40,'Wan2.2-TI2V-5B',17)+
      stream('M124 42v24',.5)+
      times(4,i=>at(6+i*63,76,
        rect(0,0,45,50,3,'wire',.05,.8)+
        path('M5 7H14V12M40 7H31V12','muted',2.8)+
        timing(0,0,.72+i*.22,
          path('M14 12l'+(4-i*2)+' '+(6+i*5)+'M31 12l'+(-4+i*2)+' '+(6+i*5),'blue',3)+
          dot(22,39-i*2,6,'gold'))
      ))+text(124,150,'Candidate-specific futures',16,'ink');
    const m=mobile();
    return heading('Action-conditioned UniWAM',2)+lock(m?357:536,4,'muted')+
      at(m?80:0,53,condition)+
      (m ? route('M190 219v36')+label(212,243,'Attention') :
        stream('M225 71H288',.2)+stream('M225 170H260V86H288',.35))+
      at(m?66:295,m?265:53,generator)+
      rule(m?380:555,m?449:215)+label(0,m?477:242,'One forecast per joint action','ink',17)+
      math(m?322:475,m?477:242,'( '+a('i')+', ẑ'+sub('i')+' )',19,'blue');
  }

// Both workcells share the same four targets. Only the assignment changes.
  const targets=[[-24,-19],[24,-19],[-24,19],[24,19]];
  function pose(i,conflict,t) {
    const sx=i%2?1:-1, sy=i<2?-1:1;
    const [x,y]=targets[conflict&&i===1?0:i];
    const dx=x+sx*14, dy=y+sy*10;
    const gx=sx*58+(dx-sx*58)*t, gy=sy*41+(dy-sy*41)*t;
    const ex=(gx+sx*70)*.5+sx*9, ey=(gy+sy*58)*.5-sy*12;
    const angle=Math.atan2(-sy*10,-sx*14)*180/Math.PI;
    return ['M'+sx*72+' '+sy*61+'L'+ex+' '+ey+'L'+gx+' '+gy,
      'translate('+ex+' '+ey+')','translate('+gx+' '+gy+') rotate('+angle+')'];
  }
  function workcell(conflict) {
    const c=conflict?'red':'sage';
    const fruit=targets.map(([x,y],i)=>at(x,y,
      dot(0,0,8,i%2?'gold':'red')+glyph('M0-7Q-1-14 7-12Q7-7 0-7Z','sage')+
      (conflict&&i===0?path('M-14 0a14 14 0 1 0 28 0a14 14 0 1 0 -28 0','red',2.3):'')
    )).join('');
    return rect(-88,-75,176,150,8,'wire',.04,.58)+
      rect(-47,-36,94,72,7,'line',.12,.8)+fruit+
      times(4,i=>{
        const [d,joint,grip]=pose(i,conflict,1);
        const base=dot(i%2?72:-72,i<2?-61:61,10,'wire');
        const armColor=i<2?c:'blue';
        return '<g data-arm="'+i+'" data-conflict="'+Number(conflict)+'">'+base+
          path(d,'bg',12)+path(d,armColor,7)+
          '<g transform="'+joint+'">'+dot(0,0,6,armColor)+dot(0,0,2,'bg')+'</g>'+
          '<g transform="'+grip+'">'+dot(0,0,4,'ink')+
          path('M9-7H3V7H9','ink',2.7)+'</g></g>';
      });
  }

  function contracts(conflict) {
    return heading('Coordination contracts',3)+
      times(2,j=>{
        const shared=j===0&&conflict, x=89+j*198;
        return text(x,60,j?'Alternative a₂':'Nominal a₀',17,shared?'red':'sage','middle',610)+
          at(x,150,workcell(shared))+
          text(x,252,shared?'Shared target':'Distinct targets',17,shared?'red':'sage','middle',610);
      })+
      ['Timing','Role assignment','Clearance'].map((s,j)=>at(0,277+j*35,
        rule(376,0)+tick(36,18,!conflict||j===0,1.5+.23*j)+
        text(188,24,s,17)+tick(340,18,true,1.6+.23*j)
      )).join('');
  }

  function evidence() {
    return heading('Event-conditioned verifier',4)+
      text(153,58,'RGB-D + forward kinematics',17,'blue')+
      text(153,84,'Action and forecast features',17,'ink')+
      times(3,i=>at(53+i*99,99,stream('M0 0v21',.1*i)+
        tokens(-31,31,62,48,4,5,['wire','blue','blue','wire','red'],i)+
        math(0,103,'M'+sub(i+1),19)+stream('M0 115v22',.7+.13*i)))+
      text(153,263,'Three-member ensemble',17,'ink','middle',640)+
      times(2,i=>at(0,279+35*i,
        rule(306,0)+timing(0,24,1.3+.22*i,label(0,0,i?'Utility floor':'Risk ceiling',i?'sage':'gold',17)+
        math(214,0,i?'U⁻ = μᵤ − κᵤ σᵤ':'R⁺ = μᵣ + κᵣ σᵣ',18))))+
      rule(306,349)+text(153,374,'Opportunity  ·  Confidence',17);
  }

  function gate(checks,winner) {
    const tests=['Contract','Risk','Utility','Opportunity','Confidence','Margin'];
    return heading('Selective intervention gate',5)+
      times(8,i=>{
        const x=135+i*33;
        return (i===winner ? rect(x-15,38,30,i?269:74,5,'sage',.12,.65) : '')+
          math(x,61,a(i),18,i===winner?'sage':'ink')+
          times(6,j=>tick(x,94+j*38,checks[i][j],.22*j+.12*i));
      })+
      times(6,j=>at(0,74+j*38,rule(384,0)+label(0,26,tests[j],'ink',17)))+
      rule(384,309)+
      text(192,341,'Eligible alternatives',16,'muted')+
      text(192,375,winner===2?'Only a₂ passes all six tests':'None pass all six tests',19,
        winner===2?'sage':'red','middle',650);
  }

  function dispatch(winner) {
    const status=winner===2?0:winner===0?1:2;
    return heading('Joint dispatch',6)+
      times(3,i=>{
        const active=i===status,c=active?'red':'muted';
        return at(0,44+43*i,
          rect(0,0,240,36,5,active?'red':'wire',active ? .13:0,active ? .9:.35)+
          name(12,24,outcomes[i][0],c,17)+
          text(226,24,['a₂','a₀','Fallback'][i],17,c,'end',550),
          'class="cw-case" data-example="'+i+'" role="button" tabindex="0" aria-pressed="'+active+
          '" aria-label="Show '+outcomes[i][0].toLowerCase()+' example"');
      })+
      route('M120 179v25')+
      text(120,229,winner<0?'Task fallback':'Synchronized control',17,'ink','middle',630)+
      times(4,i=>at(0,254+i*28,
        label(0,5,'Arm '+(i+1),'muted',15)+
        (winner<0 ? path('M58 0H238','line',1.5,'stroke-dasharray="5 5"') :
          times(6,j=>at(68+j*22,0,dot(0,0,7,'blue','fill-opacity=".2"')+
            path('M0 0V-6','blue',2.5,'data-angle="'+((i*47+j*69+winner*52)%260-130)+'"')))+
          path('M199-6v12m0-6h12m12-8h-10v16h10','ink',2.3))+
        dot(235,0,4,winner<0?'wire':'sage','class="pi-ready"')
      ))+
      text(120,375,'6 joints + gripper per arm',16,'muted');
  }

  function scene() {
    // In these examples only a2 can qualify; a0 requires the contract check alone.
    const conflict=state.example!==1;
    const failed=[null,0,state.example===0?null:5,1,2,3,4,5];
    const checks=failed.map((fail,i)=>i ? Array.from({length:6},(_,j)=>j!==fail) :
      [!conflict,null,null,null,null,null]);
    const eligible=checks.findIndex((tests,i)=>i>0 && tests.every(Boolean));
    const winner=eligible>0?eligible:checks[0][0]?0:-1;
    const sections=[observation,proposal,prediction,()=>contracts(conflict),evidence,
      ()=>gate(checks,winner),()=>dispatch(winner)];
    if(mobile()) {
      const i=state.phase;
      const widths=[334,370,380,376,306,384,240];
      const h=[389,421,485,390,390,390,390][i];
      const scale=Math.min(1.25,418/widths[i],492/h);
      return [460,610,motion(i,
        text(230,36,i<3?'PiPER  ·  Inputs and predictions':'CoWAM  ·  Fruit sorting example',20,'red','middle',650)+
        at((460-scale*widths[i])/2,326-h*scale/2,
          '<g transform="scale('+scale+')">'+sections[i]()+'</g>'))];
    }
    const x=[9,422,905,9,436,805,1230];
    const y=[9,9,9,350,350,350,350];
    const links=[flow(357,137,52,'right'),flow(811,137,73,'right'),flow(1182,274,49),
      route('M392 501h34'),route('M750 501h43'),route('M1192 501h29'),''];
    return [1480,750,
      sections.map((part,i)=>motion(i,at(x[i],y[i],part())+links[i])).join('')+
      motion('3 4 5 6',
        name(9,313,'CoWAM','red',30)+name(146,313,'Selective intervention on hardware','ink',24)+
        path('M580 305H1140M1220 305H1470','line',1.3)+
        text(1128,295,'Illustrative decision  ·  Four-arm fruit sorting',17,'muted','end'))];
  }

  function bind(view) {
    const arms=[...view.querySelectorAll('[data-arm]')];
    const joints=view.querySelectorAll('[data-angle]');
    const ready=view.querySelectorAll('.pi-ready');
    let lastReach,lastTime;
    return (phase,t)=>{
      const progress=Math.min(1,t*1.55);
      const reach=phase===3 ? progress*progress*(3-2*progress) : 1;
      if (reach!==lastReach) {
        lastReach=reach;
        for (const arm of arms) {
          const [d,joint,grip]=pose(+arm.dataset.arm,arm.dataset.conflict==='1',reach);
          const [,border,link,elbow,tool]=arm.children;
          border.setAttribute('d',d);
          link.setAttribute('d',d);
          elbow.setAttribute('transform',joint);
          tool.setAttribute('transform',grip);
        }
      }
      const time=phase===6?Math.max(0,Math.min(1,(t-.28)*1.8)):1;
      if (time!==lastTime) {
        lastTime=time;
        const eased=time*time*(3-2*time);
        for (const joint of joints) joint.setAttribute('transform','rotate('+joint.dataset.angle*eased+')');
        for (const lamp of ready) lamp.setAttribute('opacity',.15+.85*time);
      }
    };
  }

  return {
    id:'piper',state,phases,scene,bind,
    defs:()=>defs()+'<defs><clipPath id="piper-frame"><rect width="150" height="150" rx="9"/></clipPath></defs>',
    title:'CoWAM on physical PiPER robots',
    description:'The frozen policy proposes eight joint actions. UniWAM forecasts their consequences. CoWAM checks coordination, filters alternatives and sends one synchronized command to all arms. The sorting decisions are illustrative.',
    note:()=>state.phase===6?outcomes[state.example][1]:phases[state.phase][1],
    focus:[[.11,.18],[.41,.18],[.79,.18],[.13,.7],[.4,.7],[.68,.7],[.92,.7]]
  };
};
