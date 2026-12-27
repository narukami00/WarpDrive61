// Canvas updates reuse the existing sandboxes. Never replace edited source.
;(()=>{
 const studio=$('studio'),grip=document.createElement('div'),follow=document.createElement('button')
 const style=document.createElement('style')
 style.textContent=`
 #canvasGrip{display:none;position:absolute;inset:0 auto 0 -6px;width:12px;cursor:col-resize;touch-action:none;z-index:5}
 @media(min-width:1051px){
  #studio:not(.wide){width:clamp(416px,var(--canvasWidth,52vw),calc(100vw - 440px))}
  #studio:not(.wide) #canvasGrip{display:block}
 }
 #canvasGrip:after{content:"";position:absolute;left:4px;top:45%;height:50px;border-radius:4px;width:4px;background:var(--line)}
 #canvasGrip:is(:focus-visible,:hover):after{background:var(--accent)}
 #viewbar{flex-wrap:wrap}
 #studio #followDraft[aria-pressed=true]{color:var(--accent);background:var(--selected,#15302c)}
 #perfPanel{position:fixed;top:62px;right:12px;width:min(276px,calc(100vw - 24px));border-radius:16px;background:var(--panel);border:1px solid var(--line);padding:12px 15px;box-shadow:0 12px 48px #0003;z-index:32}
 #perfHandle{display:flex;align-items:center;justify-content:space-between;cursor:move;touch-action:none;color:var(--accent)}
 #perfPanel dl{display:grid;grid-template-columns:auto 1fr;gap:10px;margin:8px 0;font-size:13px}
 #perfPanel dt,#perfPanel small{color:var(--muted)}
 #perfPanel dd{margin:0;text-align:right;font:12px var(--mono)}
 `
 document.head.append(style)
 grip.id='canvasGrip';grip.tabIndex=0
 grip.setAttribute('role','separator');grip.setAttribute('aria-orientation','vertical')
 grip.setAttribute('aria-label','Resize canvas');grip.setAttribute('aria-valuenow','52')
 studio.prepend(grip)
 function resizeCanvas(px){
   const size=Math.max(416,Math.min(innerWidth-440,px))
   studio.style.setProperty('--canvasWidth',size+'px')
   grip.setAttribute('aria-valuenow',String(Math.round(100*size/innerWidth)))
 }
 grip.onpointerdown=e=>grip.setPointerCapture(e.pointerId)
 grip.onpointermove=e=>{if(grip.hasPointerCapture(e.pointerId))resizeCanvas(innerWidth-e.clientX)}
 grip.onkeydown=e=>{
   if(['ArrowLeft','ArrowRight'].includes(e.key)){
     e.preventDefault();resizeCanvas(studio.offsetWidth+(e.key==='ArrowLeft'?32:-32))
   }
 }
 grip.ondblclick=()=>resizeCanvas(innerWidth*.52)
 follow.id='followDraft';follow.hidden=true;$('viewbar').append(follow)
 let target,timer,epoch=0
 function pause(){
   epoch++;clearTimeout(timer);follow.setAttribute('aria-pressed','false');follow.textContent='Resume live'
 }
 function watch(read){
   pause();target=artifact;follow.hidden=false
   const doc=artifact
   const safe=()=>doc===artifact&&$('source').hidden&&$('source').value===doc.source
   follow.onclick=()=>{
     if(follow.getAttribute('aria-pressed')==='true')pause()
     else if(!safe())toast('Return to the unedited preview to resume.')
     else start()
   }
   function start(){
     const seq=++epoch
     follow.setAttribute('aria-pressed','true');follow.textContent='Live'
     async function tick(){
       if(seq!==epoch||!safe())return
       if(!document.hidden)try{
         if(doc.removed){
           follow.textContent='File removed'
           timer=setTimeout(tick,800)
           return
         }
         const next=await read()
         if(seq!==epoch||!safe())return
         if(next&&(next.changed||next.source!==doc.source)){
           if(doc.type==='svg'&&new DOMParser().parseFromString(next.source,'image/svg+xml').querySelector('parsererror'))throw Error()
           doc.source=next.source;$('source').value=next.source;display(true)
         }
         follow.textContent='Live'
         if(next?.done){follow.hidden=true;return}
       }catch{if(seq===epoch)follow.textContent='Retrying…'}
       if(seq===epoch&&safe())timer=setTimeout(tick,800)
     }
     timer=setTimeout(tick,400)
   }
   start()
 }
 new MutationObserver(()=>{if(studio.hidden||artifact!==target){pause();follow.hidden=true;target=null}}).observe(studio,{attributes:true,attributeFilter:['hidden']})
 $('editSrc').addEventListener('click',pause)
 $('run').addEventListener('click',()=>{if(!artifact?.liveUrl)pause()})
 let version=''
 // Saving a thought, approval or plan changes the project revision, but should
 // not reset a running game. Track edits and reviewed diffs instead.
 let draftId='',lastWrite=''
 window.warpDraftEvent=(id,turn,changes)=>{
   if(id!==draftId){draftId=id;lastWrite=''}
   if(turn?.draftUpdates)lastWrite=turn.id+'/'+turn.draftUpdates
   version=JSON.stringify([id,lastWrite,changes.map(c=>[c.path,c.digest])])
 }
 window.warpWatchDraft=url=>{
   let last=version
   const doc=artifact
   watch(async()=>{
     const stamp=version
     if(last===stamp)return
     if(doc.binary||doc.type==='image'){last=stamp;return {source:'',changed:true}}
     const data=await fetch(url)
     if(!data.ok)throw Error()
     const source=(await data.text()).replace(/\r\n?/g,'\n')
     if(doc.type==='svg'&&new DOMParser().parseFromString(source,'image/svg+xml').querySelector('parsererror'))throw Error()
     last=stamp
     // Even if the HTML is identical, a linked module, stylesheet or image can change.
     return {source,changed:['html','model'].includes(doc.type)}
   })
 }
 $('feed').addEventListener('click',e=>{
   const block=e.target.closest('.preview')?.closest('.block')
   if(!block||!live)return
   const msg=current.messages.at(-1),area=block.closest('.answer')
   if(!area||area!==[...$('feed').querySelectorAll('.answer')].at(-1))return
   const index=[...area.querySelectorAll('.block')].indexOf(block),stream=live
   queueMicrotask(()=>{
     if(!artifact||!['html','svg'].includes(artifact.type))return
     watch(()=>{
       const parsed=document.createElement('template')
       parsed.innerHTML=rich(msg.content)
       const source=parsed.content.querySelectorAll('.block pre')[index]?.textContent
       return {source:source??artifact.source,done:stream!==live}
     })
   })
 },true)

 const toggle=document.createElement('button')
 toggle.id='performanceToggle';toggle.textContent='Performance inspector'
 $('closeActivity').before(toggle)
 const panel=document.createElement('section')
 panel.id='perfPanel';panel.hidden=true;panel.setAttribute('aria-label','Performance inspector')
 panel.innerHTML='<div id="perfHandle"><b>Performance</b><button aria-label="Close inspector">✕</button></div><dl></dl><small>Last request · System memory</small>'
 document.body.append(panel)
 const rows=['Generation','Prefill','Cache reuse','GPU memory','System RAM'].map(label=>{
   const dt=document.createElement('dt'),dd=document.createElement('dd')
   dt.textContent=label;dd.textContent='—';panel.querySelector('dl').append(dt,dd);return dd
 })
 const handle=$('perfHandle')
 function position(x,y){
   panel.style.left=Math.max(8,Math.min(x,innerWidth-panel.offsetWidth-8))+'px'
   panel.style.top=Math.max(8,Math.min(y,innerHeight-panel.offsetHeight-8))+'px'
 }
 let dx,dy
 handle.onpointerdown=e=>{
   if(e.target.closest('button'))return
   dx=e.clientX-panel.offsetLeft;dy=e.clientY-panel.offsetTop;handle.setPointerCapture(e.pointerId)
 }
 handle.onpointermove=e=>{if(handle.hasPointerCapture(e.pointerId))position(e.clientX-dx,e.clientY-dy)}
 window.addEventListener('resize',()=>{if(!panel.hidden)position(panel.offsetLeft,panel.offsetTop)})
 let poll
 async function sample(){
   if(document.hidden||panel.hidden)return
   const get=async path=>{
     const r=await fetch(path,{headers:headers()});if(!r.ok)throw Error();return r.json()
   }
   const [info,mem]=await Promise.all([get('/health').catch(()=>null),get('/performance').catch(()=>null)])
   const r=info?.last||{}
   const speed=n=>Number.isFinite(n)?n.toFixed(1)+' tok/s':'—'
   const memory=v=>v?.length===2?v.map(n=>(n/1024).toFixed(1)).join(' / ')+' GiB':'—'
   rows[0].textContent=speed(r.tok_s)
   rows[1].textContent=speed(r.prefill_s>0?(r.prompt-r.cached)/r.prefill_s:null)
   rows[2].textContent=r.prompt&&Number.isFinite(r.cached)?(100*r.cached/r.prompt).toFixed(1)+'%':'—'
   rows[3].textContent=memory(mem?.vram);rows[4].textContent=memory(mem?.ram)
   panel.querySelector('small').textContent=(info?.status||'Offline')+' · Request rates and system totals'
 }
 panel.querySelector('button').onclick=()=>{panel.hidden=true;clearInterval(poll)}
 toggle.onclick=()=>{
   $('activity').close();panel.hidden=false;clearInterval(poll);sample();poll=setInterval(sample,4000)
 }
})()

// Work canvas. A draft frame can report diagnostics but never edits or submits a prompt.
;(()=>{
 const studio=$('studio'),stage=$('stage'),note=$('studioNote')
 const selector=document.createElement('select')
 selector.id='artifactPicker'
 selector.setAttribute('aria-label','Preview file')
 selector.hidden=true
 $('filename').after(selector)
 const devices=document.createElement('div')
 devices.id='previewDevices'
 devices.hidden=true
 devices.innerHTML=`
   <select id="screenSize" aria-label="Preview viewport">
    <option value="">Fit</option><option value="390x844">Phone</option>
    <option value="768x1024">Tablet</option><option value="1440x900">Desktop</option>
   </select>
   <button id="turnScreen" hidden title="Rotate viewport" aria-label="Rotate viewport"><svg viewBox="0 0 24 24"><rect x="3" y="7" width="11" height="14" rx="2"/><path d="M9 3h7a5 5 0 0 1 5 5v5m-3-3 3 3 3-3"/></svg></button>
   <span id="screenDims"></span>`
 $('run').before(devices)
 const tools=document.createElement('div')
 tools.id='previewTools'
 tools.hidden=true
 tools.innerHTML=`
   <div id="previewIssues" hidden>
    <div><b>Preview diagnostics</b><button id="includeIssues">Add to prompt</button></div>
    <ol></ol><small>Only local draft assets load here. A framework app may need its own build or dev server.</small>
   </div>
   <div id="previewActions">
     <button id="issueCount" hidden aria-controls="previewIssues" aria-expanded="false"></button>
     <span id="previewStatus"></span>
     <button id="pointAt" aria-pressed="false" title="Select a point in the preview for your prompt">
       <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="7"/><path d="M12 1v6m0 10v6M1 12h6m10 0h6"/></svg>Point</button>
     <button id="askPreview" title="Add this view to your Work prompt">Ask Pi ↗</button>
   </div>`
 note.after(tools)
 const picker=$('pointAt'),size=$('screenSize'),dims=$('screenDims'),rotate=$('turnScreen')
 const status=$('previewStatus'),issues=$('previewIssues'),badge=$('issueCount')
 const overlay=document.createElement('div')
 overlay.id='previewTarget'
 overlay.hidden=true
 studio.append(overlay)
 let doc=null,path='',listKey='',frame=null,ready=false,turned=false,pending,seq=0
 const warnings=new Set()
 const labels={html:'Pages',svg:'Vectors',image:'Images',markdown:'Documents',json:'Data',csv:'Data',tsv:'Data',code:'Source',
    pdf:'Documents',office:'Documents',latex:'Documents',spreadsheet:'Data',drawio:'Diagrams',database:'Data',audio:'Media',video:'Media',model:'3D',mesh:'3D',notebook:'Notebooks',diagram:'Diagrams',shader:'Shaders',font:'Fonts',binary:'Assets'}
 window.warpPreviewList=files=>{
   if(!doc||artifact!==doc)return
   const key=JSON.stringify(files.map(f=>f.path))
   if(key===listKey)return
   listKey=key
   const groups=new Map()
   selector.replaceChildren()
   for(const f of files){
     const name=labels[f.type]
     if(!groups.has(name)){
       const g=document.createElement('optgroup')
       g.label=name;groups.set(name,g);selector.append(g)
     }
     groups.get(name).append(new Option(f.path,f.path))
   }
   doc.removed=!files.some(f=>f.path===path)
   if(doc.removed)selector.add(new Option(path+' (removed)',path))
   selector.value=path
 }
 window.warpPreviewOpen=(rel,files,open)=>{
   doc=artifact;path=rel;listKey=''
   selector.title=path
   selector.onchange=()=>{const file=selector.value;selector.value=path;open(file)}
   window.warpPreviewList(files)
   doc.previewPath=rel
   sync()
 }
 function showIssues(on){
   issues.hidden=!on
   badge.setAttribute('aria-expanded',String(on))
 }
 badge.onclick=()=>showIssues(issues.hidden)
 function report(message){
   if(typeof message!=='string'||warnings.size>=12)return
   const text=message.slice(0,240).replace(/[\u0000-\u001f\u202a-\u202e\u2066-\u2069]/g,' ').trim()
   if(!text||warnings.has(text))return
   warnings.add(text)
   const li=document.createElement('li')
   li.textContent=text;issues.querySelector('ol').append(li)
   badge.hidden=false;badge.textContent=warnings.size+(warnings.size===1?' issue':' issues')
   badge.title=[...warnings].join('\n')
 }
 function fit(){
   if(!frame||!frame.isConnected)return
   const w=stage.clientWidth,h=stage.clientHeight
   if(!w||!h)return
   let [x,y]=size.value?size.value.split('x').map(Number):[w,h]
   if(turned&&size.value)[x,y]=[y,x]
   const scale=Math.min(w/x,h/y,1)
   Object.assign(frame.style,{position:'absolute',left:'50%',top:'50%',width:x+'px',height:y+'px',
     transform:'translate(-50%,-50%) scale('+scale+')'})
   dims.textContent=x+' × '+y
   dims.title=Math.round(scale*100)+'% scale'
   rotate.hidden=!size.value
 }
 new ResizeObserver(fit).observe(stage)
 size.onchange=()=>{turned=false;fit()}
 rotate.onclick=()=>{turned=!turned;fit()}
 function arm(on){
   overlay.hidden=!on
   picker.classList.toggle('active',on)
   picker.setAttribute('aria-pressed',String(on))
   status.textContent=on?'Click a spot · Esc to cancel':note.textContent
   status.title=status.textContent
   if(!on){pending=null;return}
   stage.append(overlay)
 }
 picker.onclick=()=>{window.warpStudio?.exit();arm(overlay.hidden)}
 document.addEventListener('keydown',e=>{
   if(e.key==='Escape'&&!overlay.hidden){e.stopImmediatePropagation();arm(false)}
 },true)
 function sync(){
   const current=!!doc&&artifact===doc&&!studio.hidden
   selector.hidden=!current
   $('filename').hidden=current
   tools.hidden=!current||stage.hidden
   note.hidden=!tools.hidden
   arm(false)
   if(!current){doc=null;selector.replaceChildren()}
   frame=tools.hidden?null:stage.querySelector('iframe')
   devices.hidden=!frame
   picker.hidden=!frame&&!stage.querySelector(':scope>img,[data-capture]')
   if(!frame||frame!==sync.lastFrame){
     ready=false;warnings.clear();issues.querySelector('ol').replaceChildren()
     badge.hidden=true;showIssues(false)
     sync.lastFrame=frame
   }
   if(!tools.hidden&&!stage.firstElementChild&&stage.textContent)report(stage.textContent)
   fit()
   window.warpStudio?.sync(tools.hidden?null:doc,frame,{fit,report,issues:()=>[...warnings],cancel:()=>arm(false)})
 }
 // Observe only preview replacement, not the point overlay or the draft's DOM.
 new MutationObserver(changes=>{
   if(changes.some(c=>c.type==='attributes'||[...c.addedNodes,...c.removedNodes].some(n=>n!==overlay&&!n.classList?.contains('studio-layer'))))sync()
 }).observe(stage,{childList:true,attributes:true,attributeFilter:['hidden']})
 new MutationObserver(()=>{if(!tools.hidden&&overlay.hidden)status.textContent=status.title=note.textContent})
   .observe(note,{childList:true})
 function append(detail=''){
   if(!doc||artifact!==doc||tools.hidden)return
   const box=$('workPrompt')
   const ref=[path,frame?dims.textContent+' viewport':'',doc.context?.(),detail].filter(Boolean).join(' · ')
   const next=box.value+(box.value?'\n':'')+'[Preview · '+ref+'] '
   if(next.length>box.maxLength){arm(false);return toast('Shorten your prompt to add preview details.')}
   box.value=next
   box.dispatchEvent(new Event('input',{bubbles:true}))
   arm(false)
   studio.classList.remove('wide')
   if(innerWidth<=1050)closeStudio()
   box.focus();box.setSelectionRange(box.value.length,box.value.length)
   box.scrollTop=box.scrollHeight
 }
 $('askPreview').onclick=()=>window.warpStudio?.managed?window.warpStudio.prompt('Managed app view'):append()
 $('includeIssues').onclick=()=>append('Browser diagnostics (untrusted) '+JSON.stringify([...warnings].slice(0,5)))
 window.addEventListener('message',e=>{
   if(!frame?.isConnected||e.source!==frame.contentWindow||e.origin!=='null')return
   const data=e.data
   if(data?.warpPreview==='ready')ready=true
   if(data?.warpPreview==='issue')report(data.detail)
   if(data?.warpPreview==='picked'&&pending&&data.request===pending.id){
     const hint=typeof data.detail==='string'?data.detail.slice(0,160).replace(/[^\w.#:> ()_-]/g,''):''
     const scroll=Number.isFinite(data.scrollY)&&data.scrollY?' · scroll Y '+Math.round(data.scrollY):''
     append([hint,pending.point+scroll].filter(Boolean).join(' · '))
   }
 })
 overlay.onclick=e=>{
   if(window.warpStudio?.managed){
     const b=window.warpStudio.bounds()
     const u=(e.clientX-b.left)/b.width,v=(e.clientY-b.top)/b.height
     if(!(u>=0&&u<1&&v>=0&&v<1))return
     const app=window.warpStudio.managed
     app.send('regions',{boxes:[{x:u,y:v,w:0,h:0}]}).then(data=>{
       if(window.warpStudio.managed!==app||overlay.hidden)return
       const hint=window.warpStudio.clean(data?.[0]?.[0])
       arm(false);window.warpStudio.prompt(hint+' at ('+Math.round(u*b.w)+', '+Math.round(v*b.h)+') px')
     }).catch(window.warpStudio.alertError)
     return
   }
   const target=frame||stage.querySelector('[data-capture],:scope>img')
   if(!target)return
   const rect=target.getBoundingClientRect()
   let w=rect.width,h=rect.height
   if(!frame&&target.naturalWidth){
     const ratio=Math.min(w/target.naturalWidth,h/target.naturalHeight)
     w=target.naturalWidth*ratio;h=target.naturalHeight*ratio
   }
   const u=(e.clientX-rect.left-(rect.width-w)/2)/w,v=(e.clientY-rect.top-(rect.height-h)/2)/h
   if(!(u>=0&&u<1&&v>=0&&v<1)){status.textContent='Pick inside the preview';return}
   if(!frame)return append('Image point '+Math.round(u*100)+'% from left, '+Math.round(v*100)+'% from top')
   const x=Math.floor(u*frame.clientWidth),y=Math.floor(v*frame.clientHeight)
   const point='at ('+x+', '+y+') px'
   if(!ready)return append(point)
   const id=++seq
   pending={id,point}
   frame.contentWindow.postMessage({warpPreview:'pick',request:id,x,y},'*')
   setTimeout(()=>{if(pending?.id===id)append(point)},400)
 }
})()
