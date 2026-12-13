/* Nebulis Web Pet v2 — dependency-free, static-site custom element. MIT. */
(() => {
  'use strict';
  const script = document.currentScript;
  const assets = new URL('./assets/', script.src);
  const tag = 'nebulis-pet';
  const states = ['idle','curious','happy','thinking','talking','celebrate','sleep'];
  const url = name => new URL(name, assets).href;
  const css = `
:host{all:initial;position:fixed;right:calc(var(--pet-right,20px) + env(safe-area-inset-right,0px));bottom:calc(var(--pet-bottom,18px) + env(safe-area-inset-bottom,0px));width:var(--pet-size,150px);max-width:35vw;z-index:var(--pet-z,9999);display:block;pointer-events:none;font:13px/1.45 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#4d332c;--gx:0%;--gy:0%;--tilt:0deg;--lift:0px;--pet-fg:#513830;--pet-bg:#fffaf7;--pet-border:#e8d7cf}
:host([hidden]){display:none!important}:host([side=left]){left:calc(var(--pet-right,20px) + env(safe-area-inset-left,0px));right:auto}:host([inline]){position:relative;left:auto;right:auto;top:auto;bottom:auto;max-width:100%;z-index:1;display:inline-block;vertical-align:middle}:host([data-dragging]){user-select:none}
.pet{position:relative;width:100%;aspect-ratio:1;isolation:isolate}.ground{position:absolute;left:24%;bottom:6%;width:51%;height:6%;border-radius:50%;background:#5e302b;opacity:.18;filter:blur(5px);transform-origin:center;animation:shadow-breathe 4.1s ease-in-out infinite}
.hit{position:absolute;inset:4% 5% 5%;border:0;padding:0;background:none;cursor:pointer;pointer-events:auto;touch-action:manipulation;-webkit-tap-highlight-color:transparent;border-radius:38%;outline-offset:3px}.hit:focus-visible{outline:2px solid #bd746a}:host([draggable]) .hit{cursor:grab;touch-action:none}:host([data-dragging]) .hit{cursor:grabbing}
.tilt,.action,.skin{position:absolute;inset:0;pointer-events:none;transform-origin:50% 91%;will-change:transform}.tilt{transform:translateY(var(--lift)) rotate(var(--tilt));transition:transform .34s cubic-bezier(.2,.75,.3,1)}.skin{animation:breathe 4.1s ease-in-out infinite}.art,.feature img{display:block;position:absolute;user-select:none;pointer-events:none;object-fit:fill;width:100%;height:100%;inset:0}.art{transition:opacity .15s}.fallback{opacity:1}.base{opacity:0}.features{position:absolute;inset:0;opacity:0}.ready .fallback{opacity:0}.ready .base,.ready .features{opacity:1}
.feature{position:absolute;pointer-events:none}.eye.left{left:36.94444%;top:53.33333%;width:6.25%;height:6.66667%}.eye.right{left:55.27778%;top:53.33333%;width:6.38889%;height:6.66667%}.mouth{left:44.72222%;top:58.33333%;width:9.44444%;height:5.41667%}
.eye .gaze{position:absolute;inset:0;transform:translate(var(--gx),var(--gy));transition:transform .17s cubic-bezier(.18,.7,.3,1)}.eye .open{transform-origin:50% 54%;transform:scaleY(1);transition:transform 95ms ease-in-out,opacity .09s}.eye .joy,.eye .closed,.mouth .joy,.mouth .rest{opacity:0;transition:opacity .12s}.mouth .normal{opacity:1;transition:opacity .13s}
:host([data-blink]) .eye .open{transform:scaleY(.06)}:host([data-state=happy]) .eye .open,:host([data-state=celebrate]) .eye .open,:host([data-state=sleep]) .eye .open{opacity:0}:host([data-state=happy]) .eye .joy,:host([data-state=celebrate]) .eye .joy,:host([data-state=sleep]) .eye .closed{opacity:1}
:host([data-state=happy]) .mouth .normal,:host([data-state=celebrate]) .mouth .normal,:host([data-state=sleep]) .mouth .normal,:host([data-state=talking]) .mouth .normal{opacity:0}:host([data-state=happy]) .mouth .joy,:host([data-state=celebrate]) .mouth .joy,:host([data-state=sleep]) .mouth .rest,:host([data-state=talking]) .mouth .joy{opacity:1}
:host([data-state=talking]) .mouth .joy{animation:speak .48s ease-in-out infinite;transform-origin:50% 48%}:host([data-state=sleep]) .skin{animation:nap 5.2s ease-in-out infinite}:host([data-state=thinking]) .skin{animation:ponder 3s ease-in-out infinite}:host([data-state=curious]) .skin{animation:curious 2.8s ease-in-out infinite}:host([data-state=happy]) .action{animation:hop .82s cubic-bezier(.27,.68,.37,1) 1}:host([data-state=celebrate]) .action{animation:celebrate 1.5s ease-in-out 1}:host([data-state=happy]) .ground,:host([data-state=celebrate]) .ground{animation:shadow-hop .82s ease-in-out 1}
.bubble{position:absolute;bottom:95%;right:-2px;max-width:min(260px,70vw);width:max-content;box-sizing:border-box;padding:10px 13px;background:var(--pet-bg);border:1px solid var(--pet-border);color:var(--pet-fg);box-shadow:0 5px 24px #4320161a;border-radius:16px 16px 5px 16px;font-size:12.5px;line-height:1.45;opacity:0;visibility:hidden;transform:translateY(6px) scale(.98);transform-origin:bottom right;transition:opacity .22s,transform .25s,visibility .22s;white-space:pre-wrap;overflow-wrap:anywhere;pointer-events:none}.bubble.show{opacity:1;visibility:visible;transform:none}:host([side=left]) .bubble{right:auto;left:-2px;border-radius:16px 16px 16px 5px;transform-origin:bottom left}:host([data-bubble-side=bottom]) .bubble{bottom:auto;top:95%;transform-origin:top right}:host([data-bubble-align=left]) .bubble{right:auto;left:0;border-radius:16px 16px 16px 5px;transform-origin:bottom left}:host([data-bubble-align=right]) .bubble{left:auto;right:0;border-radius:16px 16px 5px 16px;transform-origin:bottom right}
.sparkles{position:absolute;inset:0;pointer-events:none}.spark{position:absolute;left:50%;top:44%;width:7%;height:7%;border-radius:2px;background:var(--spark-color,#dca15d);opacity:0;transform:scale(.2) rotate(45deg);clip-path:polygon(50% 0,64% 36%,100% 50%,64% 64%,50% 100%,36% 64%,0 50%,36% 36%)}:host([data-state=celebrate]) .spark{animation:spark 1.15s ease-out both;animation-delay:var(--delay,0ms)}.zzz{position:absolute;right:9%;top:6%;color:#af7567;font-size:18px;font-weight:650;opacity:0;letter-spacing:2px;text-shadow:0 1px 3px #fff9}:host([data-state=sleep]) .zzz{animation:zzz 3s ease-in-out infinite}
@keyframes breathe{0%,100%{transform:scale(1,1)}50%{transform:translateY(-.8%) scale(1.013,.989)}}@keyframes shadow-breathe{0%,100%{transform:scaleX(1)}50%{transform:scaleX(.96);opacity:.15}}@keyframes hop{0%,100%{transform:none}18%{transform:scale(1.055,.945)}42%{transform:translateY(-15%) scale(.955,1.05) rotate(-2deg)}68%{transform:scale(1.045,.96)}85%{transform:scale(.99,1.01)}}@keyframes celebrate{0%,100%{transform:none}13%{transform:scale(1.07,.93)}29%{transform:translateY(-19%) rotate(-8deg) scale(.96,1.03)}48%{transform:scale(1.06,.94)}65%{transform:translateY(-13%) rotate(7deg)}85%{transform:scale(1.03,.97)}}@keyframes shadow-hop{0%,100%{transform:scale(1);opacity:.18}42%{transform:scale(.72);opacity:.08}}@keyframes nap{0%,100%{transform:rotate(5deg) scale(1,.96)}50%{transform:rotate(5deg) scale(1.025,.945)}}@keyframes ponder{0%,100%{transform:rotate(-5deg)}50%{transform:rotate(-2deg) scale(1.012,.99)}}@keyframes curious{0%,100%{transform:rotate(-1.5deg)}50%{transform:rotate(1.5deg) scale(1.015,.985)}}@keyframes speak{0%,100%{transform:scale(.88,.48)}25%{transform:scale(1,1.06)}58%{transform:scale(.9,.67)}80%{transform:scale(1.04,.87)}}@keyframes spark{0%{opacity:0;transform:scale(.2) rotate(15deg)}24%{opacity:1}100%{opacity:0;transform:translate(var(--sx),var(--sy)) rotate(125deg) scale(.6)}}@keyframes zzz{0%,100%{opacity:0;transform:translate(0,3px)}35%,65%{opacity:.85;transform:translate(3px,-7px)}}
:host([data-paused]) *{animation-play-state:paused!important}:host([data-paused]) .bubble{transition:none}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}.tilt,.skin,.action,.gaze{transform:none!important}.sparkles,.zzz{display:none}:host([data-blink]) .eye .open{transform:none}}
@media(max-width:480px){:host(:not([inline])){max-width:32vw}.bubble{max-width:64vw;font-size:12px;padding:8px 10px}}
`;
  const img = (name, cls='') => `<img class="${cls}" src="${url(name)}" alt="" draggable="false" decoding="async">`;
  const eye = (side) => `<div class="feature eye ${side}"><div class="gaze">${img('eye-'+side+'.png','open')}</div>${img('happy-eye-'+side+'.png','joy')}${img('sleep-eye-'+side+'.png','closed')}</div>`;
  const sparkData = [[-85,-130,0], [160,-170,70], [350,-100,130],[-220,-25,160],[240,-240,100],[-340,-200,80]];
  class NebulisPet extends HTMLElement {
    constructor(){
      super(); this.attachShadow({mode:'open'});
      this.shadowRoot.innerHTML=`<style>${css}</style><div class="pet"><div class="ground" aria-hidden="true"></div><div class="tilt"><div class="action"><div class="skin"><img class="art fallback" alt="" hidden>${img('body.webp','art base')}<div class="features">${eye('left')}${eye('right')}<div class="feature mouth">${img('mouth.png','normal')}${img('happy-mouth.png','joy')}${img('sleep-mouth.png','rest')}</div></div></div></div></div><div class="sparkles" aria-hidden="true">${sparkData.map(([x,y,d],i)=>`<i class="spark" style="--sx:${x}%;--sy:${y}%;--delay:${d}ms;--spark-color:${['#dca15d','#d77d76','#eac39a'][i%3]}"></i>`).join('')}</div><div class="zzz" aria-hidden="true">zZ</div><div class="bubble" role="status" aria-live="polite"></div><button class="hit" type="button" aria-label="Interact with CoCo, the CoWAM gripper" aria-keyshortcuts="ArrowLeft ArrowRight"></button></div>`;
      this.pet=this.shadowRoot.querySelector('.pet'); this.bubble=this.shadowRoot.querySelector('.bubble'); this.hit=this.shadowRoot.querySelector('.hit'); this.timers=new Map(); this.state='idle'; this.last=0; this.drag=null; this.raf=0; this.token=0; this.clickIndex=0;
    }
    connectedCallback(){
      if(this.active)return; this.active=true; this.abort=new AbortController(); this.last=Date.now(); this.setState('idle');
      const on=(el,name,fn,opts={})=>el.addEventListener(name,fn,{...opts,signal:this.abort.signal});
      // Fetch the static portrait only if a layer fails to decode.
      const layers=[...this.shadowRoot.querySelectorAll('.base,.features img')];
      Promise.all(layers.map(im=>im.decode())).then(()=>{if(this.active)this.pet.classList.add('ready');}).catch(()=>{
        if(!this.active)return;
        const fallback=this.shadowRoot.querySelector('.fallback');
        fallback.src=url('idle.webp');
        fallback.hidden=false;
        this.emit('mascotasseterror');
      });
      on(this.hit,'click',e=>{if(this.suppressClick){this.suppressClick=false;return;}this.wake();const messages=(this.getAttribute('message')||'Glad you are here!').split('|');const i=this.clickIndex++;this.react(['happy','celebrate','talking'][i%3],messages[i%messages.length]);});
      on(this.hit,'pointerenter',e=>{if(e.pointerType==='touch')return;this.wake();this.style.setProperty('--lift','-4px');if(this.state==='idle')this.setState('curious');});
      on(this.hit,'pointerleave',()=>{this.style.setProperty('--lift','0px');if(this.state==='curious')this.setState('idle');});
      on(window,'pointermove',e=>{if(e.pointerType==='touch'&&!this.drag)return;if(this.drag){this.dragMove(e);return;}if(e.pointerType==='touch')return;this.activity();if(!this.hasAttribute('no-gaze'))this.track(e.clientX,e.clientY);},{passive:true});
      on(window,'keydown',()=>this.activity());on(window,'pointerdown',()=>this.activity(),{passive:true});on(window,'scroll',()=>this.activity(),{passive:true});
      on(this.hit,'pointerdown',e=>this.dragStart(e));on(this.hit,'pointerup',e=>this.dragEnd(e));on(this.hit,'pointercancel',e=>this.dragEnd(e));on(this.hit,'lostpointercapture',e=>this.dragEnd(e));
      on(window,'resize',()=>{if(this.position)this.setPosition(this.position.x,this.position.y);this.updateBubbleSide();},{passive:true});
      on(document,'visibilitychange',()=>{this.toggleAttribute('data-paused',document.hidden);if(!document.hidden){this.last=Date.now();this.hideMessage();if(this.state==='sleep')this.wake();}});
      this.toggleAttribute('data-paused',document.hidden); this.blinkLoop();this.sleepLoop();
      if(this.hasAttribute('greeting'))this.later('welcome',()=>{if(this.state==='idle'||this.state==='curious')this.react('happy',this.getAttribute('greeting'));},1000);
    }
    disconnectedCallback(){this.active=false;this.abort?.abort();for(const t of this.timers.values())clearTimeout(t);this.timers.clear();cancelAnimationFrame(this.raf);this.raf=0;this.drag=null;this.removeAttribute('data-dragging');}
    later(key,fn,ms){this.cancel(key);this.timers.set(key,setTimeout(()=>{this.timers.delete(key);if(this.active)fn();},Math.max(0,ms)));}
    cancel(key){clearTimeout(this.timers.get(key));this.timers.delete(key);}
    emit(name,detail){this.dispatchEvent(new CustomEvent(name,{detail,bubbles:true,composed:true}));}
    setState(s){
      if(s==='sleeping')s='sleep';if(s==='blink'){this.blink();return true;}if(!states.includes(s))return false;
      const old=this.state; this.cancel('recover');this.cancel('blink-open');this.removeAttribute('data-blink');this.token++;this.state=s;this.dataset.state=s;
      if(s==='thinking'){this.gaze(13,-18);this.style.setProperty('--tilt','0deg');}
      else if(s==='sleep'||s==='happy'||s==='celebrate'){this.gaze(0,0);this.style.setProperty('--tilt','0deg');if(s==='sleep')this.hideMessage();}
      else if(s==='idle'){this.gaze(0,0);this.style.setProperty('--tilt','0deg');}
      if(old!==s)this.emit('mascotstate',{state:s,previous:old});return true;
    }
    react(s='happy',message='',duration){
      if(s==='blink'){this.blink();return true;}
      // Restart the action animation on consecutive clicks without forcing an intermediate state.
      if((s==='happy'||s==='celebrate')&&this.state===s){const el=this.shadowRoot.querySelector('.action');el.style.animation='none';void el.offsetWidth;el.style.animation='';}
      if(!this.setState(s))return false;const id=this.token;
      if(s!=='sleep')this.last=Date.now();
      const defaults={happy:1350,celebrate:1800,thinking:3200,talking:3000,curious:1700};const d=duration==null?defaults[s]:Number(duration);
      if(message)this.say(message,Math.max(3000,Number.isFinite(d)?d:0));
      if(Number.isFinite(d)&&d>0&&s!=='idle'&&s!=='sleep')this.later('recover',()=>{if(id===this.token){this.setState('idle');this.last=Date.now();}},d);
      return true;
    }
    talk(message,duration){const d=duration??Math.min(10000,Math.max(1800,String(message).length*55));return this.react('talking',message,d);}
    say(message,duration=3500){this.bubble.textContent=String(message);this.updateBubbleSide();this.bubble.classList.add('show');if(duration>0)this.later('bubble',()=>this.hideMessage(),duration);else this.cancel('bubble');}
    hideMessage(){this.cancel('bubble');this.bubble.classList.remove('show');}
    blink(){if(document.hidden||!['idle','curious','thinking','talking'].includes(this.state)||this.hasAttribute('data-blink'))return false;this.setAttribute('data-blink','');this.later('blink-open',()=>this.removeAttribute('data-blink'),150);return true;}
    blinkLoop(){this.later('blink',()=>{if(this.blink()&&Math.random()<.15)this.later('double-blink',()=>this.blink(),360);this.blinkLoop();},2400+Math.random()*4700);}
    sleepLoop(){this.later('sleep',()=>{const seconds=Number(this.getAttribute('sleep-after')??45);if(!document.hidden&&seconds>0&&this.state==='idle'&&Date.now()-this.last>=seconds*1000)this.setState('sleep');this.sleepLoop();},500);}
    wake(){this.last=Date.now();if(this.state==='sleep')this.setState('idle');}
    activity(){if(document.hidden)return;this.wake();}
    gaze(x,y){this.style.setProperty('--gx',x+'%');this.style.setProperty('--gy',y+'%');}
    track(x,y){if(!['idle','curious','talking'].includes(this.state))return;this.pointer={x,y};if(this.raf)return;this.raf=requestAnimationFrame(()=>{this.raf=0;if(!this.active||!['idle','curious','talking'].includes(this.state))return;const r=this.getBoundingClientRect();const dx=this.pointer.x-(r.left+r.width*.49),dy=this.pointer.y-(r.top+r.height*.57);const len=Math.max(80,Math.hypot(dx,dy));this.gaze(dx/len*19,dy/len*15);this.style.setProperty('--tilt',Math.max(-4,Math.min(4,dx/90))+'deg');});}
    updateBubbleSide(){const r=this.getBoundingClientRect();this.removeAttribute('data-bubble-side');if(r.top<85&&r.bottom+85<innerHeight)this.setAttribute('data-bubble-side','bottom');this.removeAttribute('data-bubble-align');if(r.right<Math.min(265,innerWidth*.7))this.setAttribute('data-bubble-align','left');else if(innerWidth-r.left<Math.min(265,innerWidth*.7))this.setAttribute('data-bubble-align','right');}
    dragStart(e){if(!this.hasAttribute('draggable')||this.hasAttribute('inline')||e.button!==0||this.drag)return;const r=this.getBoundingClientRect();this.drag={id:e.pointerId,x:e.clientX,y:e.clientY,left:r.left,top:r.top,moved:false};this.hit.setPointerCapture(e.pointerId);}
    dragMove(e){const d=this.drag;if(!d||d.id!==e.pointerId)return;const dx=e.clientX-d.x,dy=e.clientY-d.y;if(!d.moved&&Math.hypot(dx,dy)<6)return;d.moved=true;this.setAttribute('data-dragging','');this.style.setProperty('--lift','0px');this.setPosition(d.left+dx,d.top+dy);}
    dragEnd(e){if(!this.drag||this.drag.id!==e.pointerId)return;const moved=this.drag.moved;this.drag=null;this.removeAttribute('data-dragging');if(moved){this.suppressClick=true;this.later('click-reset',()=>{this.suppressClick=false;},350);this.emit('mascotmove',{...this.position});}if(this.hit.hasPointerCapture(e.pointerId))this.hit.releasePointerCapture(e.pointerId);}
    setPosition(x,y){if(this.hasAttribute('inline'))return false;x=Number(x);y=Number(y);if(!Number.isFinite(x)||!Number.isFinite(y))return false;const r=this.getBoundingClientRect();const px=Math.max(4,Math.min(Math.max(4,innerWidth-r.width-4),x)),py=Math.max(4,Math.min(Math.max(4,innerHeight-r.height-4),y));this.position={x:px,y:py};Object.assign(this.style,{left:px+'px',top:py+'px',right:'auto',bottom:'auto'});this.updateBubbleSide();return true;}
    resetPosition(){this.position=null;for(const k of ['left','top','right','bottom'])this.style.removeProperty(k);this.updateBubbleSide();}
  }
  if(!customElements.get(tag))customElements.define(tag,NebulisPet);
  const mount=()=>{if(!script.hasAttribute('data-auto')||document.querySelector(tag))return;const pet=document.createElement(tag);for(const k of ['side','message','greeting','sleep-after','draggable','no-gaze','inline'])if(script.hasAttribute('data-'+k))pet.setAttribute(k,script.getAttribute('data-'+k));if(script.dataset.size)pet.style.setProperty('--pet-size',script.dataset.size);document.body.append(pet);};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mount,{once:true});else mount();
})();
