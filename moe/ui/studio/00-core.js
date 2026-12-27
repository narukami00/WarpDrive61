// Shared Work preview lifecycle. Only user gestures in this window may enqueue
// references, start a process, or edit a prompt. The frame supplies data only.
;(()=>{
 const work=window.warpWorkStudio,studio=$('studio'),stage=$('stage'),actions=$('previewActions')
 const node=(tag,cls='',text='')=>{
   const n=document.createElement(tag)
   if(cls)n.className=cls
   if(text)n.textContent=text
   return n
 }
 const paths={
   region:'M8 4H5a1 1 0 0 0-1 1v3m12-4h3a1 1 0 0 1 1 1v3M4 16v3a1 1 0 0 0 1 1h3m8 0h3a1 1 0 0 0 1-1v-3M9 12h6m-3-3v6',
   tools:'M4 7h9m4 0h3M4 17h3m4 0h9M17 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0M11 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
   box:'M4 5h16v14H4z',lasso:'M9 18C0 15 2 4 13 4s12 13 1 14c-8 1-4-5-2-3s0 6 5 6',
   brush:'M6 14 17 3l4 4-11 11M6 14c-3 0-2 5-4 7 5 0 8 0 8-3z',arrow:'M4 20 20 4m-11 0h11v11',
   pin:'M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 0 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
   undo:'M9 4 3 10l6 6M3 10h10q8 0 8 10',close:'M6 6 18 18M18 6 6 18',
   capture:'M3 7h4l2-3h6l2 3h4v13H3zM16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
   inspect:'M9 4H4v5m11-5h5v5M4 15v5h5m1-10 11 5-4 2-2 4z',
   record:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
   game:'M8 6h8q5 0 6 12-2 4-6-1H8q-5 5-6 1Q3 6 8 6M6 12h4m-2-2v4m7-1h.1m2-2h.1',
   history:'M3 5v5h5M3 10a9 9 0 1 1 2 8m7-11v5l4 2',critique:'M11 3q1 9 9 9-8 0-9 9-1-9-9-9 8 0 9-9m8 0v5m-2-2h5',
   run:'M3 4h18v16H3zm4 5 3 3-3 3m5 0h5',save:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
   play:'M6 4v16l14-8z',pause:'M8 5h2v14H8zm6 0h2v14h-2z',step:'M4 6v12l10-6zm14 0v12',
   reset:'M4 4v6h6M4 10A8.5 8.5 0 1 1 5 17',next:'M6 12h12m-5-5 5 5-5 5',
   minus:'M5 12h14',plus:'M5 12h14m-7-7v14',full:'M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5',
   redo:'M15 4l6 6-6 6m6-6H11a8 8 0 0 0-8 10',
   move:'M12 3v18m-4-14 4-4 4 4M8 17l4 4 4-4M3 12h18m-14-4-4 4 4 4m10-8 4 4-4 4',
   hand:'M5 11V6a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-8a1.5 1.5 0 0 1 3 0v8-6a1.5 1.5 0 0 1 3 0v9l2-3a1.6 1.6 0 0 1 3 1.5l-4 7a5 5 0 0 1-4 2H9c-3 0-4-3-4-6z',
 }
 const icon=name=>{
   const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
   const path=document.createElementNS(svg.namespaceURI,'path')
   svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true')
   path.setAttribute('d',paths[name]);svg.append(path);return svg
 }
 function alertError(e){
   if(e?.name==='AbortError')return
   const text=String(e?.message||e||'Could not complete preview action').slice(0,220)
   if(active){error.hidden=false;error.textContent=text}
   else toast(text)
 }
 const wrap=fn=>async(...args)=>{
   try{error.hidden=true;await fn(...args)}catch(e){alertError(e)}
 }
 function button(label,fn,symbol,only=false){
   const b=node('button')
   b.type='button';b.title=label;b.setAttribute('aria-label',label)
   if(symbol)b.append(icon(symbol))
   if(!only)b.append(node('span','',label))
   if(fn)b.onclick=wrap(fn)
   return b
 }
 function select(label,entries,change){
   const n=node('select')
   n.setAttribute('aria-label',label);n.title=label
   for(const [value,name] of entries)n.add(new Option(name,value))
   if(change)n.onchange=wrap(()=>change(n.value))
   return n
 }
 function field(label,control){
   const l=node('label','ws-field')
   l.append(node('span','',label),control)
   return l
 }
 const abort=()=>new DOMException('Preview changed','AbortError')
 const clamp=(n,min,max)=>Math.max(min,Math.min(max,n))
 const clean=(s,max=180)=>typeof s==='string'?s.replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g,' ').trim().slice(0,max):''
 const modes=new Map(),subscribers=new Set(),pending=new Map()
 let doc,frame,session='',handlers={},active=null,serial=0,epoch=0,restoreLive=false,managed=null
 const dock=node('div','ws-dock'),heading=node('div','ws-head'),content=node('div','ws-content'),error=node('div','ws-error')
 dock.id='studioDock';dock.hidden=error.hidden=true
 error.setAttribute('role','alert')
 dock.append(heading,error,content);studio.append(dock)
 const menu=node('div','ws-menu');menu.id='studioMenu';menu.hidden=true
 menu.setAttribute('role','group');menu.setAttribute('aria-label','Preview tools')
 const openMenu=button('Tools',e=>toggleMenu(menu.hidden,e.detail===0),'tools')
 openMenu.id='studioTools';openMenu.setAttribute('aria-expanded','false');openMenu.setAttribute('aria-controls',menu.id)
 const region=button('Mark up',()=>enter('region'),'region')
 region.id='markPreview'
 $('askPreview').before(region,openMenu);studio.append(menu)
 function toggleMenu(show,focus=false){
   if(show){
     menu.replaceChildren(node('small','ws-kicker','Preview tools'))
     for(const [id,m] of modes){
       if(m.available&&!m.available(api))continue
       const b=button(m.label,()=>enter(id),m.icon||id)
       b.id='studio-'+id
       b.lastChild.append(node('small','',m.detail))
       if(active?.id===id)b.classList.add('active')
       menu.append(b)
     }
   }
   menu.hidden=!show;openMenu.setAttribute('aria-expanded',String(show))
   if(show&&focus)(menu.querySelector('button.active')||menu.querySelector('button'))?.focus()
 }
 openMenu.onkeydown=e=>{
   if(!['ArrowUp','ArrowDown'].includes(e.key))return
   e.preventDefault();toggleMenu(true)
   menu.querySelector(e.key==='ArrowUp'?'button:last-child':'button')?.focus()
 }
 menu.onkeydown=e=>{
   if(e.key==='Tab'){toggleMenu(false);openMenu.focus();return}
   if(!['ArrowUp','ArrowDown','Home','End'].includes(e.key))return
   e.preventDefault()
   const choices=[...menu.querySelectorAll('button')],at=choices.indexOf(document.activeElement)
   const to=e.key==='Home'?0:e.key==='End'?choices.length-1:at+(e.key==='ArrowUp'?-1:1)
   choices[(to+choices.length)%choices.length]?.focus()
 }
 document.addEventListener('pointerdown',e=>{
   if(!menu.hidden&&!openMenu.contains(e.target)&&!menu.contains(e.target))toggleMenu(false)
 },true)
 function position(){
   const a=stage.getBoundingClientRect(),s=studio.getBoundingClientRect()
   if(!a.width||!s.width)return
   studio.style.setProperty('--ws-top',Math.round(a.top-s.top)+'px')
   studio.style.setProperty('--ws-bottom',Math.round(s.bottom-a.bottom)+'px')
   studio.style.setProperty('--ws-height',Math.round(a.height)+'px')
   studio.classList.toggle('ws-narrow',s.width<565)
 }
 new ResizeObserver(position).observe(stage)
 function exit(restore=true){
   toggleMenu(false)
   if(!active)return
   const old=active
   active=null
   studio.classList.remove('ws-tab-shot')
   old.controller.abort()
   try{old.cleanup?.()}catch(e){console.warn('Preview cleanup failed',e)}
   for(const n of old.layers)n.remove()
   content.replaceChildren();heading.replaceChildren()
   error.hidden=true;dock.hidden=true;dock.className='ws-dock'
   region.classList.remove('active');openMenu.classList.remove('active')
   if(restore&&old.keyboard&&!studio.hidden)(old.id==='region'?region:openMenu).focus({preventScroll:true})
   if(restore&&restoreLive&&artifact===doc&&!studio.hidden&&$('source').hidden&&!$('followDraft').hidden&&$('followDraft').getAttribute('aria-pressed')==='false')$('followDraft').click()
   restoreLive=false
 }
 async function enter(id,options={}){
   const m=modes.get(id)
   if(!m||!doc)return
   if(active?.id===id&&!Object.keys(options).length){exit();return}
   const keep=restoreLive,keyboard=!!studio.querySelector('button:focus-visible')
   exit(false);handlers.cancel?.();position()
   const state=active={id,controller:new AbortController(),layers:[],keyboard}
   const signal=state.controller.signal
   restoreLive=keep||(!$('followDraft').hidden&&$('followDraft').getAttribute('aria-pressed')==='true')
   if(m.pause!==false&&$('followDraft').getAttribute('aria-pressed')==='true')$('followDraft').click()
   if(m.pause===false&&keep&&$('followDraft').getAttribute('aria-pressed')==='false')$('followDraft').click()
   ;(id==='region'?region:openMenu).classList.add('active')
   const name=node('strong','',m.label),title=node('span','ws-subtitle')
   const close=button('Close '+m.label,()=>exit(),'close',true)
   heading.append(icon(m.icon||id),name,title)
   if(m.collapse){
     const toggle=button('Collapse panel',()=>{
       const mini=dock.classList.toggle('ws-mini')
       toggle.replaceChildren(icon(mini?'plus':'minus'))
       toggle.title=mini?'Expand panel':'Collapse panel'
       toggle.setAttribute('aria-label',toggle.title)
       toggle.setAttribute('aria-expanded',String(!mini))
     },'minus',true)
     toggle.setAttribute('aria-expanded','true');heading.append(toggle)
   }
   heading.append(close)
   dock.className='ws-dock ws-'+id;dock.hidden=false;content.replaceChildren()
   dock.setAttribute('role','region');dock.setAttribute('aria-label',m.label)
   if(keyboard)close.focus({preventScroll:true})
   const layer=(cls='',tag='div')=>{
     const n=node(tag,'studio-layer '+cls)
     stage.append(n);state.layers.push(n);return n
   }
   const view={signal,layer,title,body:content,dock,options,live:()=>active===state,
     listen:(obj,type,fn,opts={})=>obj.addEventListener(type,fn,{...opts,signal}),
     onExit:fn=>{state.cleanup=fn}}
   try{
     await m.open(view,api)
     if(active===state&&keyboard&&document.activeElement===close){
       const first=id==='region'?$('markupImage'):content.querySelector('button:not([hidden],[disabled]),select:not([hidden],[disabled]),input:not([hidden],[disabled])')
       first?.focus({preventScroll:true})
     }
   }catch(e){if(active===state)alertError(e)}
 }
 document.addEventListener('keydown',e=>{
   if(e.key!=='Escape'||document.querySelector('dialog[open]'))return
   if(!menu.hidden){e.stopImmediatePropagation();toggleMenu(false);openMenu.focus()}
   else if(active){e.stopImmediatePropagation();exit()}
 },true)
 function sync(next,nextFrame,h){
   handlers=h
   if(doc===next&&frame===nextFrame&&!next?.previewPath&&!managed)return
   if(doc!==next||frame!==nextFrame||stage.firstElementChild!==api.child){
     const changed=doc!==next
     epoch++
     if(active&&(!active.keep||changed))exit(false)
     for(const req of pending.values())req.reject(abort())
     pending.clear()
     doc=next;frame=nextFrame;api.child=stage.firstElementChild
     session=next?work.info().id:''
     if(changed||managed&&!managed.surface.isConnected)managed?.detach()
     for(const fn of subscribers)fn('document',null)
   }
   if(!doc){toggleMenu(false);return}
   region.hidden=!api.canCapture()
   position()
 }
 function direct(command,args={},timeout=4000){
   if(!frame?.isConnected) return Promise.reject(Error('Open an interactive page first.'))
   const id=++serial
   return new Promise((resolve,reject)=>{
     const timer=setTimeout(()=>{pending.delete(id);reject(Error('No response from preview. Reload it or use a tab capture.'))},timeout)
     pending.set(id,{resolve:v=>{clearTimeout(timer);resolve(v)},reject:e=>{clearTimeout(timer);reject(e)}})
     frame.contentWindow.postMessage({warpStudio:'request',id,command,args},'*')
   })
 }
 function receive(data){
   if(!data||typeof data!=='object')return
   if(data.warpStudio==='response'&&pending.has(data.id)){
     const req=pending.get(data.id);pending.delete(data.id)
     if(data.error)req.reject(Error(clean(data.error,240)))
     else req.resolve(data.value)
   }else if(data.warpStudio==='event'&&typeof data.name==='string'){
     for(const fn of subscribers)fn(data.name,data.value)
   }
 }
 window.addEventListener('message',e=>{
   if(frame?.isConnected&&e.source===frame.contentWindow&&e.origin==='null')receive(e.data)
 })
 function send(command,args={},timeout){
   return managed?managed.send(command,args,timeout):direct(command,args,timeout)
 }
 function prompt(detail,items=[]){
   if(!doc||session!==work.info().id||artifact!==doc)throw abort()
   const input=$('workPrompt')
   const line=[doc.previewPath,managed?.label||doc.context?.(),detail].filter(Boolean).join(' · ')
   const next=input.value+(input.value?'\n':'')+'[Preview · '+line+'] '
   if(next.length>input.maxLength)throw Error('Shorten your prompt first. The current text has been preserved.')
   if(items.length)work.attach(items)
   input.value=next;input.dispatchEvent(new Event('input',{bubbles:true}))
   exit()
   studio.classList.remove('wide')
   if(innerWidth<=1050)closeStudio()
   input.focus();input.setSelectionRange(next.length,next.length);input.scrollTop=input.scrollHeight
 }
 function save(blob,name){
   const a=document.createElement('a')
   a.download=name;a.href=URL.createObjectURL(blob);a.click()
   setTimeout(()=>URL.revokeObjectURL(a.href),5000)
 }
 function target(){
   return managed?.surface||frame||stage.querySelector('[data-capture],:scope>img')
 }
 function bounds(){
   const t=target()
   if(!t)return null
   const r=t.getBoundingClientRect()
   const w=t.naturalWidth||t.videoWidth||t.clientWidth,h=t.naturalHeight||t.videoHeight||t.clientHeight
   const scale=Math.min(r.width/w,r.height/h)
   return {width:w*scale,height:h*scale,left:r.left+(r.width-w*scale)/2,top:r.top+(r.height-h*scale)/2,w,h}
 }
 function layerBox(n,b=bounds()){
   if(!b)return
   const s=stage.getBoundingClientRect()
   Object.assign(n.style,{left:(b.left-s.left+stage.scrollLeft)+'px',top:(b.top-s.top+stage.scrollTop)+'px',width:b.width+'px',height:b.height+'px'})
 }
 const api=window.warpStudio={
   sync,enter,exit,work,node,button,icon,select,field,wrap,alertError,clamp,clean,abort,stage,studio,send,prompt,save,bounds,target,layerBox,
   register:(id,m)=>modes.set(id,m),on:fn=>{subscribers.add(fn);return ()=>subscribers.delete(fn)},
   get doc(){return doc},get path(){return doc?.previewPath},get frame(){return frame},get active(){return active},
   get epoch(){return epoch},get managed(){return managed},set managed(v){
     managed=v;region.hidden=!target()
     $('pointAt').hidden=!target()
   },
   get issues(){return handlers.issues?.()||[]},report:text=>handlers.report?.(text),
   canCapture:()=>!!target(),interactive:()=>!!(managed||frame&&!frame.hasAttribute('srcdoc')),
   updateTarget(){region.hidden=!target();$('pointAt').hidden=!target()},
   suppressLive(){if($('followDraft').getAttribute('aria-pressed')==='true')$('followDraft').click()},
 }
})()
