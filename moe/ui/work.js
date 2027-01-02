// The server injects this script only into the top-level local page.
;(() => {
 const token='__CONTROL__'
 const main=document.querySelector('main'),side=document.querySelector('aside')
 $('toggle').after($('modes'))
 $('modes').after($('projectBar'))
 $('status').after($('engineOpen'))
 side.append($('projects'))
 main.append($('workApp'))
 let project=null,mode=false,active=null,goalActive=null,goal=null,goalTab='map',goalEditing=false,waiting=false,tab='files',preview=null,engine=null,enginePending=false
 let selected=localStorage.warpProject||'',lastRevision=-1,refreshTimer,requestID=0,sessionListKey='',viewID=0,lastFocusSync=0,workNativeVision=false
 let liveThought='',pendingApproval=null,pendingQuestion=null,questionRenderId='',questionDraft={},queuedSteer=0,selectedChanges=new Set(),knownChanges=new Set(),mentionIndex=0,mentionMatches=[]
 let latestProjects=[],pendingSelectId='',expandedProjects=new Set()
 try{const ex=JSON.parse(localStorage.warpExpandedProjects||'[]');if(Array.isArray(ex))expandedProjects=new Set(ex)}catch{}
 function saveExpanded(){try{localStorage.warpExpandedProjects=JSON.stringify([...expandedProjects])}catch{}}
 const baseDefaults=()=>({mode:'plan',budget:'512',tokens:15512,steps:48,minutes:45,webEntry:'',repair:true,dynamicTest:true,visionReview:false,webSearch:true,allowCommands:true,commandPolicy:'ask',askUser:true,projectRules:true,guidedMode:'auto',polishPasses:1,allowed:[],requirements:[]})
 function loadDefaults(){
   const d=baseDefaults()
   try{
     const saved=JSON.parse(localStorage.getItem('warpDefaultOptions')||'{}')
     for(const k of ['budget','tokens','customLevel','steps','minutes','repair','dynamicTest','webSearch','allowCommands','commandPolicy','askUser','projectRules','guidedMode','polishPasses']){
       if(saved[k]!==undefined)d[k]=saved[k]
     }
   }catch{}
   return d
 }
 let references=[],loadingRefs=false,canAttach=false
 function renderRefs(){
   const box=$('workRefs')
   box.hidden=!references.length
   box.replaceChildren()
   const canSaveInto=!!(project&&!running()&&!waiting)
   for(const ref of references){
     if(ref.image&&window.warpAnnotator){
       const chip=window.warpAnnotator.renderImageChip({
         name:ref.name,
         dataUrl:ref.image,
         disabled:waiting,
         onRemove:()=>{if(!waiting){references=references.filter(x=>x!==ref);renderRefs();controls()}},
         onUpdate:(newUrl)=>{
           ref.image=newUrl
           ref.base64=newUrl.split(',')[1]
           ref.size=atob(ref.base64).length
           renderRefs();controls()
         },
       })
       if(canSaveInto){
         const wrap=el('span',undefined,'refChipWrap')
         const saveBtn=button('Save into project',()=>{if(canSaveInto)window.warpProjectHub?.saveAttachmentToProject?.(ref)},'refSaveBtn')
         saveBtn.type='button';saveBtn.title='Save '+ref.name+' into project draft'
         wrap.append(chip,saveBtn);box.append(wrap)
       }else box.append(chip)
       continue
     }
     const chip=el('button')
     chip.type='button';chip.title='Remove '+ref.name
     chip.setAttribute('aria-label',chip.title)
     if(ref.image){
       const img=new Image();img.alt='';img.src=ref.image;chip.append(img)
     }
     chip.append(el('span',ref.name),el('b','×'))
     chip.onclick=()=>{if(!waiting){references=references.filter(x=>x!==ref);renderRefs();controls()}}
     if(canSaveInto){
       const wrap=el('span',undefined,'refChipWrap')
       const saveBtn=button('Save into project',()=>{if(canSaveInto)window.warpProjectHub?.saveAttachmentToProject?.(ref)},'refSaveBtn')
       saveBtn.type='button';saveBtn.title='Save '+ref.name+' into project draft'
       wrap.append(chip,saveBtn);box.append(wrap)
     }else box.append(chip)
   }
 }
 async function addRefs(files){
   if(!canAttach){toast('Restart the local server to enable Work attachments.');return}
   const canSteerAttach=running()&&active===selected&&(workNativeVision||nativeVision)
   if(waiting||loadingRefs||!project||(running()&&!canSteerAttach)){toast('Attach files to an idle project (or attach screenshots to steer an active run).');return}
   const session=selected
   loadingRefs=true;controls()
   try{
     for(const f of files){
       if(!f.size||references.length>=8)throw Error('Choose up to eight nonempty files.')
       const name=f.name.replace(/[^\p{L}\p{N} ._()+-]/gu,'_').slice(-100)
       const picture=/^image\/(jpeg|png|webp)$/i.test(f.type)||/\.(jpe?g|webp|png)$/i.test(name)
       if(running()&&!picture)throw Error('While Pi is running, attach screenshots (PNG/JPEG/WebP) to steer visually.')
       if(picture&&!(workNativeVision||nativeVision))throw Error('Images require native vision.')
       if(picture&&references.filter(x=>x.image).length>=4)throw Error('Attach up to four images.')
       if(f.size>(picture?10485760:64000))throw Error('Choose an image under 10 MB or text under 64 KB.')
       let image,base64
       if(picture){
         image=await readImageAsDataUrl(f)
         base64=image.split(',')[1]
       }else{
         const bytes=new Uint8Array(await f.arrayBuffer())
         if(bytes.includes(0)||new TextDecoder('utf-8',{fatal:true}).decode(bytes).startsWith('%PDF'))throw Error('Choose UTF-8 text, code, PNG, JPEG or WebP.')
         base64=btoa(String.fromCharCode(...bytes))
       }
       if(session!==selected)return
       const size=atob(base64).length
       const used=references.reduce((n,x)=>n+x.size,0)
       if(used+size>1600000)throw Error('Keep attachments below 1.6 MB combined after resizing.')
       if(!picture&&references.filter(x=>!x.image).reduce((n,x)=>n+x.size,0)+size>64000)throw Error('Keep text references below 64 KB combined.')
       references.push({name,base64,image,size})
     }
   }catch(e){toast(e instanceof TypeError?'Choose UTF-8 text, code, PNG, JPEG or WebP.':e.message)}
   finally{loadingRefs=false;renderRefs();controls()}
 }
 $('workAttach').onclick=()=>canAttach?$('workFile').click():toast('Restart the local server to enable Work attachments.')
 $('workFile').onchange=e=>{addRefs([...e.target.files]);e.target.value=''}
 $('workPrompt').addEventListener('paste',e=>{
   if(e.clipboardData?.files.length){e.preventDefault();addRefs([...e.clipboardData.files])}
 })
 document.addEventListener('drop',e=>{
   if(!document.body.classList.contains('working')||!e.dataTransfer.files.length)return
   e.preventDefault();e.stopImmediatePropagation();addRefs([...e.dataTransfer.files])
 },true)
 let config=loadDefaults()
 let stopping=false
 const running=()=>!!active
 const ask=async(action,body={},signal)=>{
   const res=await fetch('/control/'+action,{signal,method:'POST',headers:{...headers(),'X-Warp-Session':token},body:JSON.stringify(body)})
   const data=await res.json()
   if(!res.ok)throw Error(data.error?.message||'Control request failed')
   return data
 }
 window.__warpAsk=ask
 window.__warpSearch=(query,max_results=5,signal,fetch_top=0)=>ask('search',{query,max_results,fetch_top},signal)
 // The preview runs in an opaque iframe. Only the trusted Work UI gets this API.
 window.warpWorkStudio={
   info:()=>({id:selected,revision:project?.revision,files:project?.draftFiles||project?.files||[],
     turn:project?.turns?.at(-1)?.id,busy:!!(waiting||running()||loadingRefs),active:running(),
     vision:canAttach&&!!(workNativeVision||nativeVision),images:references.filter(r=>r.image).length,
     room:Math.min(4-references.filter(r=>r.image).length,8-references.length),
     bytes:1600000-references.reduce((n,r)=>n+r.size,0)}),
   request:(action,data={},signal)=>ask('studio_'+action,{...data,id:selected},signal),
   detachViewer:(id,run)=>ask('studio_detach',{id,run}),
   reload:()=>refresh(),
   open:path=>openDraft(path),
   url:path=>previewUrlFor(path),
   attach(items){
     const state=this.info()
     if(!state.vision||state.busy)throw Error('Attach images when Pi is idle with native vision enabled.')
     if(state.room<items.length)throw Error('Remove an image first. Up to four images fit in one prompt.')
     const incoming=items.map(({name,image})=>{
       if(!/^data:image\/(jpeg|png|webp);base64,/.test(image))throw Error('Invalid preview capture')
       const base64=image.split(',')[1]
       return {name,image,base64,size:atob(base64).length}
     })
     if(incoming.reduce((n,r)=>n+r.size,0)>state.bytes)throw Error('Remove an attachment to make room for the capture.')
     references.push(...incoming)
     renderRefs();controls()
   },
 }
 const channel=typeof BroadcastChannel!=='undefined'?new BroadcastChannel('warpdrive61-work'):null
 function broadcast(kind='state'){
   try{channel?.postMessage({kind,id:selected,ts:Date.now()})}catch{}
 }
 if(channel)channel.onmessage=e=>{
   const msg=e.data||{}
   if(msg.kind==='options'&&msg.id===selected){
     config=loadDefaults()
     try{Object.assign(config,JSON.parse(localStorage.getItem('warpOptions-'+selected)||'{}'))}catch{}
     controls()
   }else if(mode&&!waiting){
     refresh()
   }
 }
 window.addEventListener('storage',e=>{
   if(!selected)return
   if(e.key==='warpOptions-'+selected||e.key==='warpDefaultOptions'){
     config=loadDefaults()
     try{Object.assign(config,JSON.parse(localStorage.getItem('warpOptions-'+selected)||'{}'))}catch{}
     controls()
   }
 })
 window.addEventListener('focus',()=>{
   const now=Date.now()
   if(mode&&!waiting&&!running()&&now-lastFocusSync>1500){
     lastFocusSync=now
     refresh()
   }
 })
 function failure(e){
   if($('engineDialog').open)$('engineError').textContent=e.message
   else toast(e.message)
 }
 function el(tag,text,cls){
    const node=document.createElement(tag)
    if(text!==undefined)node.textContent=text
    if(cls)node.className=cls
    return node
 }
 function button(text,fn,cls){
   const node=el('button',text,cls);node.onclick=fn;return node
 }
 function iconButton(iconKey,title,fn,cls=''){
   const node=el('button',undefined,cls)
   node.type='button'
   node.innerHTML=icon(iconKey)
   node.title=title
   node.setAttribute('aria-label',title)
   node.onclick=fn
   return node
 }
 const currentRef=()=>({id:selected,revision:project?.revision})
 const drawerCloseCleanups=new WeakMap()
 function cancelDrawerClose(node){
   if(!node)return
   const cleanup=drawerCloseCleanups.get(node)
   if(cleanup){drawerCloseCleanups.delete(node);cleanup()}
   delete node.dataset.closing
 }
 function animateOpenDrawer(node){
   if(!node)return
   cancelDrawerClose(node)
   node.hidden=false
 }
 function animateCloseDrawer(node,immediate=false){
   if(!node||node.hidden)return
   if(immediate||reduce.matches){
     cancelDrawerClose(node)
     node.hidden=true
     return
   }
   if(node.dataset.closing==='true')return
   cancelDrawerClose(node)
   node.dataset.closing='true'
   let done=false,timer=0
   const onEnd=e=>{
     if(e.target===node&&node.dataset.closing==='true'&&e.animationName==='warpDrawerOut')finish()
   }
   const cleanup=()=>{
     done=true
     if(timer){clearTimeout(timer);timer=0}
     node.removeEventListener('animationend',onEnd)
     delete node.dataset.closing
   }
   const finish=()=>{
     if(done)return
     drawerCloseCleanups.delete(node)
     cleanup()
     node.hidden=true
   }
   drawerCloseCleanups.set(node,cleanup)
   node.addEventListener('animationend',onEnd)
   timer=setTimeout(finish,210)
 }
 const isDrawerOpen=node=>!!node&&!node.hidden&&node.dataset.closing!=='true'
 const hidePanel=(immediate=false)=>{viewID++;animateCloseDrawer($('inspector'),immediate)}
 const hideGoal=(immediate=false)=>{animateCloseDrawer($('goalPanel'),immediate)}
 let studioCloseCleanup=null
 function cancelStudioClose(){
   if(studioCloseCleanup){const fn=studioCloseCleanup;studioCloseCleanup=null;fn()}
   const st=$('studio')
   if(st)delete st.dataset.closing
 }
 function animateCloseStudio(){
   const st=$('studio')
   if(!st||st.hidden)return
   if(reduce.matches||innerWidth<=760){
     cancelStudioClose()
     closeStudio()
     return
   }
   if(st.dataset.closing==='true')return
   cancelStudioClose()
   st.dataset.closing='true'
   let done=false,timer=0
   const onEnd=e=>{
     if(e.target===st&&st.dataset.closing==='true'&&e.animationName==='warpStudioOut')finish()
   }
   const cleanup=()=>{
     done=true
     if(timer){clearTimeout(timer);timer=0}
     st.removeEventListener('animationend',onEnd)
     delete st.dataset.closing
   }
   const finish=()=>{
     if(done)return
     studioCloseCleanup=null
     cleanup()
     closeStudio()
   }
   studioCloseCleanup=cleanup
   st.addEventListener('animationend',onEnd)
   timer=setTimeout(finish,210)
 }
 if($('studio')&&typeof MutationObserver!=='undefined'){
   new MutationObserver(()=>{
     if($('studio').hidden||!$('studio').dataset.closing)cancelStudioClose()
   }).observe($('studio'),{attributes:true,attributeFilter:['hidden']})
 }
 document.addEventListener('click',e=>{
   const btn=e.target?.closest?.('#closeStudio')
   if(!btn||reduce.matches||innerWidth<=760)return
   const st=$('studio')
   if(!st||st.hidden)return
   e.preventDefault()
   e.stopImmediatePropagation()
   animateCloseStudio()
 },true)
 function closeMentions(){
   $('mentionMenu').hidden=true
   mentionMatches=[]
   mentionIndex=0
 }
 let favorites=[]
 try{const ids=JSON.parse(localStorage.warpStars||'[]');if(Array.isArray(ids))favorites=ids}catch{}
 function sortProjects(){
   const list=$('sessionList'),query=$('projectQuery').value.trim().toLowerCase()
   let anyVisible=false
   for(const group of list.querySelectorAll('.projectGroup')){
     const box=group.querySelector('.projectGroupList')
     if(!box)continue
     const rows=[...box.querySelectorAll(':scope > .projectLine')]
     rows.sort((a,b)=>Number(favorites.includes(b.dataset.id))-Number(favorites.includes(a.dataset.id))||a.dataset.order-b.dataset.order)
     let groupVisible=0
     for(const row of rows){
       const main=row.firstChild
       const hay=((main?.title||'')+' '+(main?.textContent||'')+' '+(row.dataset.threads||'')).toLowerCase()
       const match=!query||hay.includes(query)
       row.hidden=!match
       if(match){groupVisible++;anyVisible=true}
       box.append(row)
     }
     group.hidden=!groupVisible
     const cnt=group.querySelector('.projectGroupHead small')
     if(cnt)cnt.textContent=String(groupVisible)
   }
   $('projectNone').hidden=!query||anyVisible
 }
 $('projectQuery').oninput=sortProjects
 let pillAnim=null,modeShiftTimer=0
 function placeModePill(toWork,animate=false){
   const nav=$('modes'),pill=$('modePill')
   const toBtn=$(toWork?'workMode':'chatMode')
   if(!nav||!pill||!toBtn)return
   const x1=toBtn.offsetLeft,w1=toBtn.offsetWidth
   if(!w1)return
   const navRect=nav.getBoundingClientRect()
   const curRect=pill.getBoundingClientRect()
   const hasPrior=nav.classList.contains('pillReady')&&curRect.width>0
   const x0=hasPrior?(curRect.left-navRect.left-nav.clientLeft):x1
   const w0=hasPrior?curRect.width:w1
   if(pillAnim){try{pillAnim.cancel()}catch{};pillAnim=null}
   nav.classList.add('pillReady')
   pill.style.left=x1+'px'
   pill.style.width=w1+'px'
   if(!animate||reduce.matches||Math.abs(x1-x0)<1||typeof pill.animate!=='function')return
   const right=x1>x0
   const stretchLeft=right?(x0+(x1-x0)*0.14):Math.max(1,x1-1.5)
   const stretchRight=right?(x1+w1+1.5):(x0+w0-(x0-x1)*0.14)
   const stretchW=Math.max(w1,stretchRight-stretchLeft)
   const squashW=w1*0.9
   const squashLeft=right?(x1+w1+2-squashW):Math.max(0.8,x1-2)
   const reboundW=w1*1.032
   const reboundLeft=right?(x1+w1-reboundW):x1
   pillAnim=pill.animate([
     {left:x0+'px',width:w0+'px',transform:'scaleY(1)',offset:0,easing:'cubic-bezier(0.32, 0, 0.2, 1)'},
     {left:stretchLeft+'px',width:stretchW+'px',transform:'scaleY(0.86)',offset:0.34,easing:'cubic-bezier(0.22, 0.9, 0.32, 1)'},
     {left:squashLeft+'px',width:squashW+'px',transform:'scaleY(1.06)',offset:0.65,easing:'cubic-bezier(0.35, 0, 0.28, 1)'},
     {left:reboundLeft+'px',width:reboundW+'px',transform:'scaleY(0.985)',offset:0.85,easing:'ease-out'},
     {left:x1+'px',width:w1+'px',transform:'scaleY(1)',offset:1},
   ],{duration:380,easing:'linear'})
   pillAnim.onfinish=pillAnim.oncancel=()=>{pillAnim=null}
   toBtn.classList.remove('modePop')
   void toBtn.offsetWidth
   toBtn.classList.add('modePop')
   setTimeout(()=>toBtn.classList.remove('modePop'),360)
 }
 if(typeof ResizeObserver!=='undefined'&&$('modes')){
   new ResizeObserver(()=>placeModePill(mode,false)).observe($('modes'))
 }
 document.fonts?.ready?.then(()=>placeModePill(mode,false))
 requestAnimationFrame(()=>placeModePill(mode,false))

 // Selection is the hint. Polls and streaming updates must never restart a read.
 let warmTimer=0,warmKey='',warmDeferred=false
 function warmProject(){
   const id=mode?project?.id||'':'',threadId=id?project.activeThreadId||'':''
   const key=id?`${id}/${threadId}`:''
   if(key===warmKey&&!warmDeferred)return
   warmKey=key
   warmDeferred=false
   clearTimeout(warmTimer)
   const canWarm=()=>status==='ready'&&!active&&!goalActive&&!document.hidden
   const send=()=>ask('prefetch',{id,threadId}).catch(()=>{})
   if(!id){if(!active&&!goalActive)send();return}
   if(!canWarm()){warmDeferred=true;return}
   warmTimer=setTimeout(()=>{
     if(!mode||warmKey!==key)return
     if(!canWarm()){warmDeferred=true;return}
     send()
   },120)
 }
 document.addEventListener('visibilitychange',()=>{
   if(!document.hidden&&mode&&warmDeferred)warmProject()
 })
 function switchMode(work,animate=true){
   if(work&&busy)return toast('Stop chat generation before opening Work')
   const changed=mode!==work
   closeStudio();closeMentions()
   mode=work
   document.body.classList.toggle('working',work)
   $('chatMode').setAttribute('aria-pressed',String(!work))
   $('workMode').setAttribute('aria-pressed',String(work))
   sessionStorage.warpMode=work?'work':'chat'
   if(mobile())document.body.classList.add('hide')
   if(changed&&animate&&!reduce.matches){
     clearTimeout(modeShiftTimer)
     delete document.body.dataset.modeShift
     void document.body.offsetWidth
     document.body.dataset.modeShift=work?'to-work':'to-chat'
     modeShiftTimer=setTimeout(()=>{delete document.body.dataset.modeShift},400)
   }
   placeModePill(work,changed&&animate)
   wave()
   if(work)refresh()
   else {warmProject();resize();checkDraft();update()}
 }
 $('workMode').onclick=()=>switchMode(true,true)
 $('chatMode').onclick=()=>switchMode(false,true)
 document.addEventListener('keydown',e=>{
    if(!mode||document.querySelector('dialog[open]'))return
    if(e.ctrlKey&&e.shiftKey&&(e.key==='N'||e.key==='n')){
      e.preventDefault();e.stopImmediatePropagation()
      if(project&&!running()&&!waiting)createProjectThread(project.id)
      return
    }
    if(e.ctrlKey&&e.key==='u'){e.preventDefault();e.stopImmediatePropagation();if(project&&!running())mutate('fork')}
    if(e.key==='Escape'){
      if(!$('mentionMenu').hidden){e.stopImmediatePropagation();closeMentions();return}
      if(isDrawerOpen($('goalPanel'))){e.stopImmediatePropagation();hideGoal();return}
      if(isDrawerOpen($('inspector'))){e.stopImmediatePropagation();hidePanel()}
    }
 },true)
 function saveOptions(saveGlobal=false){
   if(selected)localStorage.setItem('warpOptions-'+selected,JSON.stringify(config))
   if(saveGlobal){
     const g={}
     for(const k of ['budget','tokens','customLevel','steps','minutes','repair','dynamicTest','webSearch','allowCommands','commandPolicy','askUser','projectRules','guidedMode','polishPasses'])g[k]=config[k]
     localStorage.setItem('warpDefaultOptions',JSON.stringify(g))
   }
   broadcast('options')
   controls()
 }
 function updateApprovalUi(){
   const box=$('approvalBanner')
   if(!pendingApproval||pendingApproval.projectId!==selected){
     box.hidden=true
     return
   }
   box.hidden=false
   $('approvalCmd').textContent=pendingApproval.command
   $('approvalReason').textContent=pendingApproval.reason||'Run inside draft copy'
   const prefBtn=$('approvePrefix')
   if(pendingApproval.prefix){
     prefBtn.hidden=false
     prefBtn.textContent='Always allow "'+pendingApproval.prefix+'"'
   }else prefBtn.hidden=true
 }
 async function sendApproval(decision){
   if(!pendingApproval)return
   const id=pendingApproval.id
   for(const bid of ['approveOnce','approvePrefix','approveAll','approveDeny'])$(bid).disabled=true
   try{
     const data=await ask('approve',{id:selected,approvalId:id,decision})
     if(decision==='allow_all'){config.commandPolicy='allow_all';saveOptions()}
     show(data)
     broadcast('state')
   }catch(e){failure(e)}
   finally{
     for(const bid of ['approveOnce','approvePrefix','approveAll','approveDeny'])$(bid).disabled=false
   }
 }
 $('approveOnce').onclick=()=>sendApproval('once')
 $('approvePrefix').onclick=()=>sendApproval('prefix')
 $('approveAll').onclick=()=>sendApproval('allow_all')
 $('approveDeny').onclick=()=>sendApproval('deny')

 function updateQuestionUi(){
   const box=$('questionBanner')
   if(!box)return
   if(!pendingQuestion||pendingQuestion.projectId!==selected){
     box.hidden=true
     questionRenderId=''
     return
   }
   box.hidden=false
   if(questionRenderId===pendingQuestion.id)return
   questionRenderId=pendingQuestion.id
   questionDraft={}
   $('questionTitle').textContent=pendingQuestion.title||'Quick clarification'
   const qs=pendingQuestion.questions||[]
   $('questionCount').textContent=qs.length>1?(qs.length+' questions'):''
   const body=$('questionBody')
   body.replaceChildren()
   for(const q of qs){
     const st={selected:[q.options?.[0]?.label].filter(Boolean),custom:''}
     questionDraft[q.id]=st
     const item=el('div',undefined,'qItem')
     const p=el('div',q.question,'qPrompt')
     if(q.multi)p.append(el('small','(select any)'))
     item.append(p)
     const grid=el('div',undefined,'qOpts')
     const syncBtns=()=>{
       for(const b of grid.querySelectorAll('.qOpt')){
         b.setAttribute('aria-pressed',String(st.selected.includes(b.dataset.label)))
       }
     }
     for(const opt of (q.options||[])){
       const b=el('button',undefined,'qOpt')
       b.type='button'
       b.dataset.label=opt.label
       b.append(el('b',opt.label))
       if(opt.description)b.append(el('span',opt.description))
       b.onclick=()=>{
         if(q.multi){
           if(st.selected.includes(opt.label))st.selected=st.selected.filter(x=>x!==opt.label)
           else st.selected=[...st.selected,opt.label]
         }else{
           st.selected=[opt.label]
         }
         syncBtns()
       }
       grid.append(b)
     }
     syncBtns()
     const inp=el('input',undefined,'qCustom')
     inp.type='text'
     inp.maxLength=400
     inp.placeholder='Or add a custom note… (optional)'
     inp.oninput=()=>{st.custom=inp.value}
     inp.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();submitQuestion(false)}}
     item.append(grid,inp)
     body.append(item)
   }
 }
 async function submitQuestion(skipped=false){
   if(!pendingQuestion)return
   const qid=pendingQuestion.id
   for(const bid of ['questionSkip','questionSubmit'])$(bid).disabled=true
   try{
     const data=await ask('answer_question',{id:selected,questionId:qid,skipped,answers:skipped?{}:questionDraft})
     questionRenderId=''
     show(data)
     broadcast('state')
   }catch(e){failure(e)}
   finally{
     for(const bid of ['questionSkip','questionSubmit'])$(bid).disabled=false
   }
 }
 if($('questionSkip'))$('questionSkip').onclick=()=>submitQuestion(true)
 if($('questionSubmit'))$('questionSubmit').onclick=()=>submitQuestion(false)

 const workLevel=thinkingPicker('workLevel',(n,total)=>{
   const nextBudget=n==='adaptive'?'adaptive':(n?String(n):'off')
   Object.assign(config,{budget:nextBudget,tokens:total,customLevel:false})
   saveOptions()
   if(running()&&active===selected){
     ask('live_budget',{id:selected,budget:nextBudget,tokens:total}).then(data=>{
       show(data)
       toast('Reasoning → '+(n==='adaptive'?'Auto+ (Adaptive)':n?fmt(n):'Off')+' · applies on next thinking step')
     }).catch(e=>failure(e))
   }
 },()=>{if(!$('taskSettings').disabled)$('taskSettings').click()})
 function controls(){
   const live=running()&&active===selected
   const liveSet=live?project?.turns?.at(-1)?.settings:null
   const shownBudget=liveSet?.budget??config.budget
   const shownTokens=Number(liveSet?.tokens??config.tokens)
   const shownCustom=liveSet?false:config.customLevel
   workLevel(shownBudget==='off'?0:(shownBudget==='auto'||shownBudget==='adaptive')?shownBudget:Number(shownBudget),shownTokens,shownCustom,waiting||(running()&&!live))
   if(live)$('workLevel').title+=' · Change anytime (applies next thinking step)'
   $('workKind').value=config.mode
   const hasText=!!$('workPrompt').value.trim()
   $('workPrompt').placeholder=live?'Steer Pi…':config.mode==='plan'?'Ask about this project…':'What should Pi change?'
   $('taskSettings').title='Reasoning '+config.budget+' · '+fmt(config.tokens)+' max · '+config.steps+' calls'
   const guidedOn=(config.guidedMode||'auto')!=='off'
   $('toggleDirector').setAttribute('aria-pressed',String(guidedOn))
   $('toggleDirector').title=config.mode==='plan'
     ?'Guided Director activates in Build mode ('+(config.guidedMode||'auto')+')'
     :guidedOn
       ?'Guided Director ('+(config.guidedMode==='always'?'Always':'Auto')+(config.polishPasses?', '+config.polishPasses+' polish':'')+') · click for Legacy mode'
       :'Legacy unguided Build (click to enable Guided Director)'
   $('toggleWeb').setAttribute('aria-pressed',String(!!config.webSearch))
   $('toggleTest').setAttribute('aria-pressed',String(!!config.dynamicTest))
   $('toggleCmd').setAttribute('aria-pressed',String(!!config.allowCommands))
   $('toggleCmd').querySelector('.policyDot').hidden=!(config.allowCommands&&config.commandPolicy==='allow_all')
   $('toggleCmd').title=!config.allowCommands?'Commands off (click to enable run_command in Build)':
     config.commandPolicy==='allow_all'?'Commands on · Allow all commands (click to disable)':'Commands on · Ask per command kind (click to disable; set Allow all in Controls)'
   $('toggleTest').title=config.mode==='plan'?'Dynamic tests activate in Build mode':'Enable dynamic browser inspection, screenshots, and Python/Node/MV3 tests in Build'
   const pending=project?.changes?.length||0
   const sendLabel=live?(stopping?'Stopping…':'Stop task'):config.mode==='plan'?'Run Plan':'Run Build'
   $('workSend').innerHTML=icon(live?'stop':'send')
   $('workSend').title=sendLabel
   $('workSend').setAttribute('aria-label',sendLabel)
   $('workSend').classList.toggle('stop',live)
   const canSteerImg=live&&(workNativeVision||nativeVision)
   $('workAttach').disabled=(running()&&!canSteerImg)||waiting||loadingRefs
   $('workAttach').title=canSteerImg?'Attach & annotate a screenshot to steer Pi mid-run':'Attach reference images, text or code. Use @ for project files.'
   $('attachCapture').hidden=!canAttach||!(workNativeVision||nativeVision)
   $('attachCapture').disabled=(running()&&!canSteerImg)||waiting||loadingRefs
   $('attachCapture').title=canSteerImg?'Attach this capture to steer Pi mid-run':'Attach the selected After image to your next prompt'
   $('workSend').disabled=(!live&&loadingRefs)||waiting||stopping||(!live&&(running()||!project||!!project.invalid||status!=='ready'||!hasText))
   const hasSteerContent=hasText||references.some(r=>r.image)
   $('workSteer').hidden=!live
   $('workSteer').disabled=!live||stopping||!hasSteerContent
   for(const id of ['sessionMenu','workKind','taskSettings','toggleDirector','toggleWeb','toggleTest','toggleCmd','pickProject','playground','pickStart','emptyStart','applyChanges','discardChanges'])$(id).disabled=running()||waiting
   for(const id of ['promoteQuick','promoteToSaveBtn','importFilesBtn','newFileBtn']){
     if($(id))$(id).disabled=running()||waiting||!project
   }
   if($('livePreview')){
     const ep=project&&!project.invalid?entryPath(true):''
     $('livePreview').hidden=!ep
     $('livePreview').title=ep?'Preview '+ep:'Preview draft'
     $('livePreview').disabled=waiting
     $('revertFile').disabled=$('runBrowser').disabled=running()||waiting
   }
   updateGoalUi()
   const caps=[]
   const hasNativeVision=!!(workNativeVision||(typeof nativeVision!=='undefined'&&nativeVision))
   if(config.mode==='build'&&(config.guidedMode||'auto')!=='off')caps.push('Director ('+(config.guidedMode==='always'?'Always':'Auto')+')')
   if(config.mode==='build'&&config.dynamicTest)caps.push(hasNativeVision?'Tests + Vision':'Tests')
   if(config.mode==='build'&&config.allowCommands)caps.push(config.commandPolicy==='allow_all'?'Commands (allow all)':'Commands (ask)')
   if(config.webSearch)caps.push('Web')
   const piVisionLabel=$('piVision')?.parentElement?.lastChild
   if(piVisionLabel&&piVisionLabel.nodeType===3){
     piVisionLabel.nodeValue=hasNativeVision?'Enforce multi-view visual checks with Native Qwen4 Vision (screenshots already sent directly on every browser_check)':'Review browser captures with the local vision model'
   }
   const goalVisionLabel=$('goalVision')?.parentElement?.lastChild
   if(goalVisionLabel&&goalVisionLabel.nodeType===3){
     goalVisionLabel.nodeValue=hasNativeVision?'Enforce multi-view visual checks with Native Qwen4 Vision during this goal':'Use the local vision critic for this goal’s browser checks'
   }
   $('workToolsButton').title=caps.join(' · ')||'Configure tools'
   $('workHint').textContent=stopping?'Stopping inference… Your draft stays here.':
     pendingApproval?'Waiting for your command permission above.':
     pendingQuestion?'Waiting for your clarification answers above.':
     live?(queuedSteer?queuedSteer+' steering note'+(queuedSteer===1?'':'s')+' queued · ':'')+'Pi is working in the review copy. Type above to steer mid-run.':
     running()?'Another session is active. Select it in the sidebar.':
     status!=='ready'?'Model '+status+' · Open Engine to inspect the worker.':
     config.mode==='plan'?'Read only · No files will be edited':
     'Review before applying'+(config.allowed.length?' · '+config.allowed.length+' allowed paths':'')+
       (config.allowCommands?' · '+(config.commandPolicy==='allow_all'?'All commands allowed':'Ask before commands'):'')
   $('reviewNotice').hidden=(!pending&&!project?.invalid)||running()
   if(!$('reviewNotice').hidden){
     const review=project.invalid||('Review '+pending+' changed file'+(pending===1?'':'s')+'  →')
     if($('reviewNotice').textContent!==review)$('reviewNotice').replaceChildren(button(review,()=>showPanel('changes')))
   }
   const chosenList=project?.changes?.filter(c=>selectedChanges.has(c.path))||[]
   const anyErr=chosenList.some(c=>c.check==='error')
   const allChecked=pending&&chosenList.length===pending
   const isSandbox=project?.kind==='sandbox'
   $('applyChanges').classList.toggle('primary',!isSandbox)
   $('applyChanges').classList.toggle('sandboxSyncBtn',isSandbox)
   $('applyChanges').textContent=isSandbox
     ? (!pending||allChecked?'Sync sandbox':'Sync '+chosenList.length+' of '+pending)
     : (!pending||allChecked?'Apply changes':'Apply '+chosenList.length+' of '+pending)
   $('applyChanges').disabled=waiting||running()||!chosenList.length||!!project?.invalid||anyErr||(allChecked&&!!project?.failures?.length)
   if($('promoteToSaveBtn'))$('promoteToSaveBtn').hidden=!isSandbox||!pending
   const filesLabel=pending?`Changes (${pending} pending)`:'Project files'
   const inspectBtn=$('inspectFiles')
   const countEl=inspectBtn.querySelector('.barCount')
   inspectBtn.classList.toggle('hasChanges',pending>0)
   inspectBtn.classList.toggle('active',!$('inspector').hidden)
   if(countEl){countEl.hidden=!pending;countEl.textContent=pending?String(pending):''}
   inspectBtn.title=filesLabel
   inspectBtn.setAttribute('aria-label',filesLabel)
   $('workPrompt').disabled=waiting&&!stopping&&!live
   $('chatMode').title=running()?'Chat shares the worker with Pi':'Open chat'
   updateApprovalUi()
   updateQuestionUi()
 }

 function cleanAnswer(raw){
   const input=raw.replace(/\r\n?/g,'\n')
   if(!input.includes('<'))return input
   const tags=/^ {0,3}(\x60{3,}|~{3,})[^\n]*|\x60[^\n\x60]*\x60|<(\/?)(think(?:ing)?|reasoning|tool_call|function)(?=[\s=>])[^>]*>/gim
   let fence='',hidden='',from=0,out=''
   for(const m of input.matchAll(tags)){
     if(hidden){
       if(m[2]&&m[3]?.toLowerCase()===hidden){from=m.index+m[0].length;hidden=''}
     }else if(m[1]){
       if(!fence)fence=m[1]
       else if(m[1][0]===fence[0]&&m[1].length>=fence.length&&m[0].trim()===m[1])fence=''
     }else if(!fence&&m[3]){
       const tag=m[3].toLowerCase()
       if(tag==='function'&&!/^<function=/i.test(m[0])&&!m[2])continue
       out+=input.slice(from,m.index)
       from=m.index+m[0].length
       if(!m[2])hidden=tag
     }
   }
   return out+(hidden?'':input.slice(from))
 }

 function proseParts(text,flush,parts){
   let start=0,tick=false,bold=false,depth=0
   const add=end=>{
     if(end>start)parts.push({kind:'text',text:text.slice(start,end)})
     start=end
   }
   for(let i=0;i<text.length;i++){
     const c=text[i]
     if(c==='\n'){
       if(!depth&&!bold)add(i+1)
       tick=false
       continue
     }
     if(c==='\\'){i++;continue}
     if(c==='\x60'){tick=!tick;continue}
     if(tick)continue
     if(text.startsWith('**',i)){bold=!bold;i++;continue}
     if('([{'.includes(c))depth++
     if(')]}'.includes(c)&&depth)depth--
     if(depth||bold||!'.!?。！？'.includes(c))continue
     if(c==='.'&&(/(?:\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Prof|Fig|No|[a-z]))$/i.test(text.slice(Math.max(start,i-7),i))||
         /^\s*\d{1,6}$/.test(text.slice(start,i))))continue
     let end=i+1
     while(end<text.length&&'!?.”’"\''.includes(text[end]))end++
     if(/\s/.test(text[end]||'')||'。！？'.includes(c)){add(end);i=end-1}
   }
   if(flush)add(text.length)
   return text.slice(start).trim().length>0
 }

 function codeParts(text,lang,flush){
   const chunks=[]
   let start=0
   if(/^(?:js|jsx|javascript|ts|tsx|typescript|mjs|cjs|java|css|c|cpp|csharp|go|rust|rs|json)$/i.test(lang)){
     const stack=[],pairs={')':'(',']':'[','}':'{'}
     let quote='',comment=''
     for(let i=0;i<text.length;i++){
       const c=text[i],next=text[i+1]
       if(comment==='block'){
         if(c==='*'&&next==='/'){comment='';i++}
         continue
       }
       if(comment==='line'){
         if(c!=='\n')continue
         comment=''
       }
       if(quote){
         if(c==='\\')i++
         else if(c===quote)quote=''
         continue
       }
       if(c==='/'&&(next==='/'||next==='*')){comment=next==='/'?'line':'block';i++;continue}
       if(c==='"'||c==="'"||c==='\x60'){quote=c;continue}
       if('([{'.includes(c))stack.push(c)
       if(pairs[c]&&stack.pop()!==pairs[c])break
       if(c==='\n'&&!stack.length){
         const line=text.slice(start,i+1)
         if(/[;}\]]\s*$/.test(line)){
           chunks.push(line)
           start=i+1
         }
       }
     }
   }
   if(flush&&text.length>start)chunks.push(text.slice(start))
   return chunks
 }

 function appendRichText(parent,raw){
   const text=String(raw??'')
   const pat=/\*\*([^*\n]+)\*\*|\x60([^\x60\n]+)\x60|~~([^~\n]+)~~|(^|\s)\*([^*\n]+)\*/g
   let last=0
   for(const m of text.matchAll(pat)){
     if(m.index>last)parent.append(document.createTextNode(text.slice(last,m.index)))
     if(m[1]!==undefined)parent.append(el('strong',m[1]))
     else if(m[2]!==undefined)parent.append(el('code',m[2]))
     else if(m[3]!==undefined)parent.append(el('del',m[3]))
     else if(m[5]!==undefined){
       if(m[4])parent.append(document.createTextNode(m[4]))
       parent.append(el('em',m[5]))
     }
     last=m.index+m[0].length
   }
   if(last<text.length)parent.append(document.createTextNode(text.slice(last)))
 }

 const TABLE_SEP_RE=/^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/
 const QUOTE_RE=/^\s*>\s?/

 function splitLinesKeepNL(text){
   const out=[]
   let start=0
   for(let i=0;i<text.length;i++){
     if(text[i]==='\n'){
       out.push(text.slice(start,i+1))
       start=i+1
     }
   }
   if(start<text.length)out.push(text.slice(start))
   return out
 }

 function splitTableRow(line){
   let s=line.trim()
   if(s.startsWith('|'))s=s.slice(1)
   if(s.endsWith('|')&&!s.endsWith('\\|'))s=s.slice(0,-1)
   const cells=[]
   let cur='',tick=false
   for(let i=0;i<s.length;i++){
     const c=s[i]
     if(c==='\\'&&s[i+1]==='|'){cur+='|';i++;continue}
     if(c==='\x60'){tick=!tick;cur+=c;continue}
     if(c==='|'&&!tick){cells.push(cur.trim());cur='';continue}
     cur+=c
   }
   cells.push(cur.trim())
   return cells
 }

 function parseTableAlign(line){
   return splitTableRow(line).map(cell=>{
     const t=cell.trim()
     if(t.startsWith(':')&&t.endsWith(':'))return 'center'
     if(t.endsWith(':'))return 'right'
     return 'left'
   })
 }

 function proseBlocks(text,flush,parts){
   const lines=splitLinesKeepNL(text)
   let proseBuf='',waiting=false
   const flushProse=f=>{
     if(!proseBuf)return false
     const w=proseParts(proseBuf,f,parts)
     proseBuf=''
     return w
   }
   for(let i=0;i<lines.length;i++){
     const line=lines[i]
     const raw=line.endsWith('\n')?line.slice(0,-1):line
     if(raw.includes('|')&&i+1<lines.length){
       const nextLine=lines[i+1]
       const nextRaw=nextLine.endsWith('\n')?nextLine.slice(0,-1):nextLine
       if(!flush&&!nextLine.endsWith('\n')&&/^\s*\|?[\s:|-]*$/.test(nextRaw)){
         flushProse(true)
         waiting=true
         break
       }
       if(TABLE_SEP_RE.test(nextRaw)){
         if(!flush&&!nextLine.endsWith('\n')){
           flushProse(true)
           waiting=true
           break
         }
         const head=splitTableRow(raw)
         const align=parseTableAlign(nextRaw)
         if(head.length>=2&&head.length===align.length){
           const rows=[]
           let j=i+2,partial=false
           while(j<lines.length){
             const bLine=lines[j]
             const bRaw=bLine.endsWith('\n')?bLine.slice(0,-1):bLine
             if(!bRaw.trim()||!bRaw.includes('|'))break
             if(!flush&&!bLine.endsWith('\n')){partial=true;break}
             const cells=splitTableRow(bRaw)
             while(cells.length<head.length)cells.push('')
             rows.push(cells.slice(0,head.length))
             j++
           }
           if(rows.length>0){
             flushProse(true)
             parts.push({kind:'table',align,head,rows})
             if(partial){waiting=true;break}
             i=j-1
             continue
           }
           if(!flush){
             flushProse(true)
             waiting=true
             break
           }
         }
       }
     }
     if(QUOTE_RE.test(raw)){
       if(!flush&&!line.endsWith('\n')){
         flushProse(true)
         waiting=true
         break
       }
       const qLines=[]
       let j=i,partial=false
       while(j<lines.length){
         const qLine=lines[j]
         const qRaw=qLine.endsWith('\n')?qLine.slice(0,-1):qLine
         if(!QUOTE_RE.test(qRaw))break
         if(!flush&&!qLine.endsWith('\n')){partial=true;break}
         qLines.push(qRaw.replace(QUOTE_RE,''))
         j++
       }
       if(qLines.length>0){
         flushProse(true)
         parts.push({kind:'quote',text:qLines.join('\n')})
         if(partial){waiting=true;break}
         i=j-1
         continue
       }
     }
     proseBuf+=line
   }
   if(proseBuf&&flushProse(flush))waiting=true
   return waiting
 }

 function splitAnswer(answer,live){
   const text=cleanAnswer(answer).trimStart()
   const parts=[]
   let from=0,open=null,waiting=''
   const fences=/^ {0,3}(\x60{3,}|~{3,})([^\n]*)(?:\n|$)/gm
   function code(end,closed){
     const chunks=codeParts(text.slice(open.start,end),open.lang,closed||!live)
     if(chunks.length)parts.push({kind:'code',lang:open.lang,chunks,closed})
     if(!closed)waiting=live?'Writing code':'Unclosed code block'
   }
   for(const m of text.matchAll(fences)){
     if(!open){
       proseBlocks(text.slice(from,m.index),true,parts)
       open={fence:m[1],lang:m[2].trim().split(/\s+/)[0],start:m.index+m[0].length}
     }else if(m[1][0]===open.fence[0]&&m[1].length>=open.fence.length&&!m[2].trim()){
       code(m.index,true)
       from=m.index+m[0].length
       open=null
     }
   }
   if(open)code(text.length,false)
   else if(proseBlocks(text.slice(from),!live,parts))waiting='Writing'
   return {parts,waiting}
 }

 function samePart(a,b){
   if(!a||a.kind!==b.kind)return false
   if(a.kind==='text'||a.kind==='quote')return a.text===b.text
   if(a.kind==='table'){
     return a.align.length===b.align.length&&a.align.every((x,j)=>x===b.align[j])&&
       a.head.length===b.head.length&&a.head.every((x,j)=>x===b.head[j])&&
       a.rows.length===b.rows.length&&
       a.rows.every((r,j)=>r.length===b.rows[j].length&&r.every((c,k)=>c===b.rows[j][k]))
   }
   return a.lang===b.lang&&a.closed===b.closed&&a.chunks.length===b.chunks.length&&
     a.chunks.every((s,j)=>s===b.chunks[j])
 }

 function buildTableRow(tag,cells,align){
   const tr=document.createElement('tr')
   cells.forEach((cell,idx)=>{
     const cellEl=document.createElement(tag)
     if(align[idx])cellEl.style.textAlign=align[idx]
     appendRichText(cellEl,cell)
     tr.append(cellEl)
   })
   return tr
 }

 function reveal(node,order){
   if(order<0||reduce.matches||document.hidden||!mode)return
   node.style.animationDelay=Math.min(order*65,260)+'ms'
   node.classList.add('piArrive')
   const finish=()=>{
     node.classList.remove('piArrive')
     node.removeEventListener('animationend',finish)
     node.removeEventListener('animationcancel',finish)
   }
   node.addEventListener('animationend',finish)
   node.addEventListener('animationcancel',finish)
 }
 function updateAnswer(row,t,live){
   if(row.raw===t.answer&&row.live===live)return
   const {parts,waiting}=splitAnswer(t.answer,live)
   const animate=row.live===true||(row.live===undefined&&lastRevision>=0&&live)
   row.raw=t.answer;row.live=live;row.waiting=waiting
   let order=0
   for(const [i,part] of parts.entries()){
     const old=row.parts[i]
     if(samePart(old,part))continue
     let node=row.result.children[i]
     if(part.kind==='text'){
       const span=el('span',undefined,'piSentence')
       span.innerHTML=inline(part.text).replace(/^#{1,6} (.*)$/gm,'<strong>$1</strong>')
       if(node)node.replaceWith(span)
       else row.result.append(span)
       if(animate&&part.text.trim())reveal(span,order++)
       continue
     }
     if(part.kind==='quote'){
       const bq=el('blockquote',undefined,'piQuote')
       const lines=part.text.split('\n')
       lines.forEach((line,idx)=>{
         if(idx>0)bq.append(document.createElement('br'))
         appendRichText(bq,line)
       })
       if(node)node.replaceWith(bq)
       else row.result.append(bq)
       if(animate&&part.text.trim())reveal(bq,order++)
       continue
     }
     if(part.kind==='table'){
       const sameHeader=old?.kind==='table'&&node?.classList.contains('piTableWrap')&&
         old.align.length===part.align.length&&old.align.every((x,j)=>x===part.align[j])&&
         old.head.length===part.head.length&&old.head.every((x,j)=>x===part.head[j])
       if(sameHeader){
         const tbody=node.querySelector('tbody')
         let j=0
         while(j<tbody.childElementCount&&j<part.rows.length&&
           old.rows[j]&&old.rows[j].length===part.rows[j].length&&
           old.rows[j].every((c,k)=>c===part.rows[j][k]))j++
         while(tbody.childElementCount>j)tbody.lastChild.remove()
         for(const r of part.rows.slice(j)){
           const tr=buildTableRow('td',r,part.align)
           tbody.append(tr)
           if(animate)reveal(tr,order++)
         }
         continue
       }
       const wrap=el('div',undefined,'piTableWrap')
       const tbl=document.createElement('table')
       const thead=document.createElement('thead')
       thead.append(buildTableRow('th',part.head,part.align))
       const tbody=document.createElement('tbody')
       for(const r of part.rows)tbody.append(buildTableRow('td',r,part.align))
       tbl.append(thead,tbody)
       wrap.append(tbl)
       if(node)node.replaceWith(wrap)
       else row.result.append(wrap)
       if(animate)reveal(wrap,order++)
       continue
     }
     if(!node||old?.kind!=='code'||old.lang!==part.lang){
       const tpl=document.createElement('template')
       tpl.innerHTML=sourceBlock(part.lang,part.chunks[0])
       const block=tpl.content.firstElementChild
       block.querySelector('pre').replaceChildren()
       if(node)node.replaceWith(block)
       else row.result.append(block)
       node=block
     }
     const pre=node.querySelector('pre')
     let j=0
     while(j<pre.childElementCount&&pre.children[j].textContent===part.chunks[j])j++
     while(pre.childElementCount>j)pre.lastChild.remove()
     for(const chunk of part.chunks.slice(j)){
       const span=el('span',chunk)
       pre.append(span)
       if(animate)reveal(span,order++)
     }
     node.querySelectorAll('button').forEach(b=>b.disabled=live&&!part.closed)
   }
   while(row.result.childElementCount>parts.length)row.result.lastChild.remove()
   row.parts=parts
   row.result.hidden=!parts.length
 }

 function eventClass(ev){
   if(/^(Tool error|Model error|Browser ·|.*FAILED|Approval · Denied|Director · Flag)/i.test(ev))return 'ev-err'
   if(/(Chrome passed|PASSED|Syntax passed|Approval · Allow|GoalMap ·|GoalNote ·|Autonomous Goal|Director · Blueprint ready|Director · Visual checks clean|Director · No further edits)/i.test(ev))return 'ev-ok'
   if(/^(web_search|web_fetch|research_search)/i.test(ev))return 'ev-search'
   if(/^(browser_check|run_test|Checking in Chrome|Director · Inspect)/i.test(ev))return 'ev-test'
   if(/^(run_command|Waiting for approval|Steer queued|Goal directive|Director · )/i.test(ev))return 'ev-cmd'
   if(/^(write|edit|delete_file|rename_file|read_document|goal_map|goal_note)\s/i.test(ev))return 'ev-file'
   return ''
 }

 function hostLabel(url){
   try{return new URL(url).hostname.replace(/^www\./,'')}catch{return ''}
 }

 let compareShots=[]
 function openShot(shot,shots=[shot]){
   const dlg=$('shotDialog'),wasOpen=dlg.open,sameShots=wasOpen&&compareShots===shots
   const prevDiff=!$('shotOverlay').hidden
   compareShots=shots
   dlg.querySelector('.shotChoices').hidden=shots.length<2
   const strip=$('captureStrip')
   strip.replaceChildren()
   strip.hidden=shots.length<2
   for(const [i,item] of shots.entries()){
     const thumb=button('',()=>{openShot(item,shots);strip.children[i]?.focus({preventScroll:true})})
     thumb.type='button';thumb.title=item.label||'Capture '+(i+1)
     thumb.setAttribute('aria-pressed',String(shot===item))
     const img=el('img');img.alt=thumb.title;img.src=item.url;img.loading='lazy'
     thumb.append(img);strip.append(thumb)
   }
   for(const id of ['shotBefore','shotAfter']){
     const select=$(id);select.replaceChildren()
     shots.forEach((item,i)=>{const option=document.createElement('option');option.value=String(i);option.textContent=(item.label||item.entry||'Capture')+' · '+(i+1);select.append(option)})
   }
   const afterIdx=Math.max(0,shots.indexOf(shot))
   const beforeIdx=Math.max(0,afterIdx-1)
   const nextDiff=Boolean(shots[beforeIdx]&&shots[afterIdx]&&shots[beforeIdx].url!==shots[afterIdx].url)
   $('shotBefore').value=String(beforeIdx)
   $('shotAfter').value=String(afterIdx)
   if(!sameShots||!prevDiff||!nextDiff)$('shotSplit').value='50'
   updateShotCompare()
   if(!wasOpen)dlg.showModal()
   window.warpShotInspector?.sync?.({reset:true})
   strip.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest',inline:'nearest'})
 }
 function updateShotMeta(shot){
   $('shotTitle').textContent=(shot.label||'Browser capture')+(shot.entry?' · '+shot.entry:'')
   const vp=Array.isArray(shot.viewport)?shot.viewport.join('×'):''
   const errTxt=shot.errors?.length?shot.errors.length+' error(s): '+shot.errors[0]:'No runtime errors'
   $('shotMeta').textContent=[vp,(shot.checks||[]).join(', '),errTxt].filter(Boolean).join(' · ')
   if(shot.observation)$('shotMeta').textContent+='\n'+shot.observation
 }

 function updateShotCompare(){
   const before=compareShots[+$('shotBefore').value],after=compareShots[+$('shotAfter').value]
   if(before&&$('shotImg').getAttribute('src')!==before.url)$('shotImg').src=before.url
   if(after){
     if($('shotAfterImg').getAttribute('src')!==after.url)$('shotAfterImg').src=after.url
     updateShotMeta(after)
     Array.from($('captureStrip').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number($('shotAfter').value))))
   }
   const different=Boolean(before&&after&&before.url!==after.url)
   const split=Math.min(100,Math.max(0,Number($('shotSplit').value)||0))
   $('shotOverlay').hidden=!different
   $('shotDialog').querySelector('.shotSlider').hidden=!different
   $('shotCompare').style.setProperty('--split',split+'%')
   // Left (0..split%) = Before (#shotImg), Right (split%..100%) = After (#shotOverlay)
   $('shotOverlay').style.clipPath='inset(0 0 0 '+split+'%)'
   window.warpShotInspector?.sync?.({})
 }
 $('captureStrip').onkeydown=e=>{
   if(!['ArrowLeft','ArrowRight'].includes(e.key))return
   e.preventDefault()
   const pos=Math.min(compareShots.length-1,Math.max(0,Number($('shotAfter').value)+(e.key==='ArrowLeft'?-1:1)))
   openShot(compareShots[pos],compareShots)
   $('captureStrip').children[pos]?.focus()
 }
 $('shotBefore').onchange=$('shotAfter').onchange=()=>{$('shotSplit').value='50';updateShotCompare()}
 $('shotSplit').oninput=updateShotCompare
 $('attachCapture').onclick=async()=>{
   const btn=$('attachCapture'),origText=btn.textContent||'Attach to prompt'
   const session=selected,shot=compareShots[+$('shotAfter').value]
   if(!shot?.url?.startsWith('/preview/'+session+'/.shot/')||!/^shot-\d+-[a-f0-9]{6}\.png$/.test(shot.url.split('/').at(-1)))return
   try{
     btn.disabled=true
     btn.setAttribute('aria-busy','true')
     btn.textContent='Attaching…'
     const res=await fetch(shot.url)
     if(!res.ok)throw Error('Capture no longer available')
     const blob=await res.blob()
     if(session!==selected||!$('shotDialog').open||waiting||(running()&&active!==selected))return
     const before=references.length
     const name=(shot.entry?.split('/').at(-1)||'draft')+'-'+(shot.viewport||[]).join('x')+'.png'
     await addRefs([new File([blob],name,{type:'image/png'})])
     if(session===selected&&references.length>before){
       $('shotDialog').close()
       if(innerWidth<=1050||$('studio').classList.contains('wide'))closeStudio()
       $('workPrompt').focus()
     }
   }catch(e){toast(e.message)}finally{
     btn.removeAttribute('aria-busy')
     btn.textContent=origText
     controls()
   }
 }

 function updateThoughtFade(pre){
   const top=pre.scrollTop>4,bot=pre.scrollHeight-pre.scrollTop-pre.clientHeight>4
   pre.dataset.fade=top&&bot?'both':top?'top':bot?'bottom':''
 }
 function coalesceThought(log){
   if(log.childNodes.length<=64)return
   let merged=''
   while(log.childNodes.length>16){
     merged+=log.firstChild.textContent
     log.firstChild.remove()
   }
   if(merged)log.prepend(document.createTextNode(merged))
 }
 function flushThought(row,text){
   if(row.thoughtRaf){cancelAnimationFrame(row.thoughtRaf);row.thoughtRaf=0}
   row.thoughtLastTs=0
   row.thoughtTarget=text
   row.thoughtShown=text
   row.thoughtLog.textContent=text
   if(row.thoughtBox.open&&row.followThought)row.thoughtLog.scrollTop=row.thoughtLog.scrollHeight
   updateThoughtFade(row.thoughtLog)
   row.thoughtJump.hidden=row.followThought||!row.thoughtLive||!row.thoughtBox.open
 }
 function stepThought(row,ts){
   row.thoughtRaf=0
   const target=row.thoughtTarget
   if(!row.thoughtLive||!row.thoughtBox.open||reduce.matches||!target.startsWith(row.thoughtShown)){
     flushThought(row,target)
     return
   }
   const rem=target.length-row.thoughtShown.length
   if(rem<=0){
     row.thoughtLastTs=0
     return
   }
   const dt=row.thoughtLastTs?Math.min(48,Math.max(8,ts-row.thoughtLastTs)):16
   row.thoughtLastTs=ts
   let take=Math.max(2,Math.min(rem,Math.ceil((rem/260)*dt)))
   let end=row.thoughtShown.length+take
   if(end<target.length){
     const look=target.slice(end,Math.min(target.length,end+8))
     const ws=look.search(/\s/)
     if(ws>=0&&ws<=6)end+=ws+1
   }
   const piece=target.slice(row.thoughtShown.length,end)
   row.thoughtShown=target.slice(0,end)
   const span=document.createElement('span')
   span.className='piThoughtChunk'
   span.textContent=piece
   row.thoughtLog.append(span)
   coalesceThought(row.thoughtLog)
   if(row.followThought){
     row.thoughtLog.scrollTop=row.thoughtLog.scrollHeight
     row.thoughtJump.hidden=true
   }else{
     row.thoughtJump.hidden=!row.thoughtLive||!row.thoughtBox.open
   }
   updateThoughtFade(row.thoughtLog)
   if(row.thoughtShown.length<target.length){
     row.thoughtRaf=requestAnimationFrame(nextTs=>stepThought(row,nextTs))
   }else{
     row.thoughtLastTs=0
   }
 }
 function renderTurnMedia(row,t,live){
   const thoughts=t.thoughts||[]
   const liveTxt=live&&liveThought?liveThought:''
   row.thoughtLive=Boolean(liveTxt)
   row.thoughtBox.classList.toggle('live',row.thoughtLive)
   if(thoughts.length||liveTxt){
     row.thoughtBox.hidden=false
     const totalTok=thoughts.reduce((a,x)=>a+(x.tokens||0),0)
     row.thoughtSummary.textContent=liveTxt
       ?'Thinking…'
       :'Thought'+(totalTok?' · '+fmt(totalTok)+' tokens':thoughts.length>1?' · '+thoughts.length+' steps':'')
     const parts=thoughts.map((x,i)=>(thoughts.length>1?`Step ${x.step||i+1}\n`:'')+x.text)
     if(liveTxt)parts.push(liveTxt)
     const joined=parts.join('\n\n')
     if(row.thoughtTarget!==joined){
       if(row.thoughtLive&&row.thoughtBox.open&&!reduce.matches&&row.thoughtShown&&joined.startsWith(row.thoughtShown)){
         row.thoughtTarget=joined
         if(!row.thoughtRaf){
           row.thoughtLastTs=0
           row.thoughtRaf=requestAnimationFrame(ts=>stepThought(row,ts))
         }
       }else{
         flushThought(row,joined)
       }
     }else if(!row.thoughtLive&&row.thoughtShown!==row.thoughtTarget){
       flushThought(row,joined)
     }
     row.thoughtJump.hidden=row.followThought||!row.thoughtLive||!row.thoughtBox.open
   }else{
     if(row.thoughtRaf){cancelAnimationFrame(row.thoughtRaf);row.thoughtRaf=0}
     row.thoughtTarget='';row.thoughtShown=''
     row.thoughtBox.hidden=true
     row.thoughtJump.hidden=true
   }

   const bp=t.blueprint
   if(bp&&bp.text){
     row.blueprintBox.hidden=false
     const dom=bp.domain?bp.domain.toUpperCase():'BUILD'
     row.blueprintSummary.textContent='Blueprint · '+dom+(bp.seconds?' · '+bp.seconds+'s':'')
     if(row.blueprintText!==bp.text){
       row.blueprintText=bp.text
       row.blueprintLog.textContent=bp.text
     }
   }else{
     row.blueprintBox.hidden=true
   }

   const stages=t.artContest?.stages||[]
   row.artBox.hidden=!stages.length
   if(stages.length){
     const title=stage=>stage.stage==='studies'?'Composition':'Polish '+stage.stage.split('-').pop()
     const pick=(stage,index)=>stage.stage==='studies'?'Study '+(index+1):(index?'Revision':'Earlier version')
     const last=stages[stages.length-1]
     row.artSummary.textContent='Art selection · '+(last.applied===false?'draft changed':pick(last,last.selected)+' kept')
     const summary=stages.map(stage=>{
       const verdict=stage.applied===false?'Ballot not applied':stage.consensus?'Agreed in both orders':'No consensus · kept first'
       const lines=(stage.votes||[]).map((v,i)=>{
         const order=(v.order||[]).map(j=>pick(stage,j))
         return 'View '+(i+1)+' · A = '+order[0]+' · B = '+order[1]+'\n'+(v.reason||'No usable vote')
       })
       return [title(stage)+' · '+pick(stage,stage.selected),verdict,...lines].join('\n')
     }).join('\n\n')
     if(row.artLog.textContent!==summary)row.artLog.textContent=summary
   }
   const searches=t.searches||[]
   if(searches.length>row.searchCount){
     row.searchesBox.hidden=false
     for(const s of searches.slice(row.searchCount)){
       const card=el('div',undefined,'searchCard')
       const head=el('div',undefined,'searchHead')
       head.append(el('span',s.provider||'web','badge'),el('b',s.query||''))
       const links=el('div',undefined,'searchLinks')
       for(const r of (s.results||[]).slice(0,5)){
         const a=document.createElement('a')
         a.href=r.url;a.target='_blank';a.rel='noopener noreferrer'
         a.title=(r.title||'')+(r.snippet?'\n'+r.snippet:'')
         a.append(el('span',(r.title||r.url).slice(0,48)),el('small',hostLabel(r.url)))
         links.append(a)
       }
       card.append(head,links)
       row.searchesBox.append(card)
     }
     row.searchCount=searches.length
   }
   const shots=t.shots||[]
   row.currentShots=shots
   // The server keeps a sliding window. Length alone misses frames after the cap.
   const signature=shots.map(s=>s.url).join('|')
   if(signature!==row.shotSignature){
     row.shotSignature=signature
     if(shots.length&&!row.gallery.isConnected)row.result.before(row.gallery)
     if(!shots.length)row.gallery.remove()
     row.gallery.hidden=!shots.length
     row.gallery.firstElementChild.textContent='Captures · '+shots.length
     const box=row.shotsBox
     const follow=box.scrollWidth-box.scrollLeft-box.clientWidth<12
     const existing=new Map(Array.from(box.children,c=>[c.dataset.url,c]))
     for(const card of existing.values())if(!shots.some(s=>s.url===card.dataset.url))card.remove()
     for(const shot of shots){
       if(existing.has(shot.url)){existing.get(shot.url).classList.toggle('hasErr',!!shot.errors?.length);continue}
       const card=button('',()=>openShot(row.currentShots?.find(x=>x.url===shot.url)||shot,row.currentShots||[shot]),'shotCard'+(shot.errors?.length?' hasErr':''))
       const img=document.createElement('img')
       card.dataset.url=shot.url
       card.title=[shot.label||shot.entry,(shot.viewport||[]).join('×')].filter(Boolean).join(' · ')
       img.src=shot.url;img.loading='lazy'
       img.alt=(shot.label||'Screenshot')+' '+(shot.entry||'')
       const cap=el('div',undefined,'shotCap')
       cap.append(el('span',undefined,'shotDot'),el('b',(shot.label||shot.entry||'Preview')))
       if(Array.isArray(shot.viewport))cap.append(el('small',shot.viewport[0]+'×'+shot.viewport[1]))
       card.append(img,cap)
       row.shotsBox.append(card)
     }
     if(follow&&row.gallery.open)box.scrollLeft=box.scrollWidth
   }
 }

 const rows=new Map(),feed=$('workFeed'),container=$('workTurns')
 function endReveals(root){
   for(const animation of root.getAnimations({subtree:true})){
     if(animation.animationName==='piReveal')animation.cancel()
   }
   root.querySelectorAll('.piArrive').forEach(node=>node.classList.remove('piArrive'))
 }
 reduce.addEventListener('change',()=>{
   if(reduce.matches)endReveals(container)
 })
 const atEnd=node=>node.scrollHeight-node.scrollTop-node.clientHeight<48
 const latest=button('↓ Latest',()=>{
   feed.scrollTo({top:feed.scrollHeight,behavior:reduce.matches?'instant':'smooth'})
 })
 latest.id='workLatest';latest.hidden=true
 $('workDock').prepend(latest)
 function updateJump(){latest.hidden=atEnd(feed)||!project?.turns.length}
 feed.addEventListener('scroll',updateJump,{passive:true})
 new ResizeObserver(updateJump).observe(feed)

 function makeTurn(t,key){
   const article=el('article'),head=el('div','Pi · '+(t.settings.mode==='plan'?'Plan':'Build'),'byline')
   const userWrap=el('div',undefined,'userWrap')
   const userBubble=el('div',t.prompt,'user')
   if(t.attachments?.length)userBubble.append(el('small','Attached · '+t.attachments.join(', '),'refNames'))
   const userActions=el('div',undefined,'userActions')
   userWrap.append(userBubble,userActions)
   if(t.settings.critic)head.textContent='Pi · Independent review'
   const stats=el('small'),result=el('div',undefined,'result'),progress=el('div',undefined,'piProgress')
   const details=el('details',undefined,'piActivity'),summary=el('summary'),log=el('div',undefined,'activityTimeline')
   const thoughtBox=el('details',undefined,'piThought'),thoughtSummary=el('summary'),thoughtWrap=el('div',undefined,'piThoughtBody'),thoughtLog=el('pre')
   const thoughtJump=button('↓ Latest',()=>{
     row.followThought=true
     thoughtJump.hidden=true
     thoughtLog.scrollTo({top:thoughtLog.scrollHeight,behavior:reduce.matches?'instant':'smooth'})
   },'piThoughtJump')
   thoughtJump.hidden=true
   thoughtWrap.append(thoughtLog,thoughtJump)
   thoughtBox.append(thoughtSummary,thoughtWrap);thoughtBox.hidden=true
   const blueprintBox=el('details',undefined,'piBlueprint'),blueprintSummary=el('summary'),blueprintLog=el('pre')
   blueprintBox.append(blueprintSummary,blueprintLog);blueprintBox.hidden=true
   const artBox=el('details',undefined,'piBlueprint piArtVotes'),artSummary=el('summary'),artLog=el('pre')
   artBox.append(artSummary,artLog);artBox.hidden=true
   const actions=el('div','', 'piActions')
   const searchesBox=el('div',undefined,'piSearches'),shotsBox=el('div',undefined,'piShots')
   const gallery=el('details',undefined,'piGallery')
   gallery.append(el('summary','Captures'),shotsBox)
   gallery.open=sessionStorage.getItem('piGallery-'+key)!=='closed'
   gallery.ontoggle=()=>{try{sessionStorage.setItem('piGallery-'+key,gallery.open?'open':'closed')}catch{}}
   searchesBox.hidden=true;gallery.hidden=true
   head.append(stats);details.append(summary,log);details.hidden=true
   const label=el('span')
   progress.append(label,el('i'),el('i'),el('i'))
   article.append(userWrap,head,details,thoughtBox,blueprintBox,artBox,searchesBox,result,progress,actions)
   const row={article,userActions,head,stats,details,summary,log,thoughtBox,thoughtSummary,thoughtLog,thoughtJump,blueprintBox,blueprintSummary,blueprintLog,artBox,artSummary,artLog,searchesBox,shotsBox,result,progress,label,actions,parts:[],eventCount:0,searchCount:0,gallery,shotSignature:'',thoughtTarget:'',thoughtShown:'',thoughtRaf:0,thoughtLastTs:0,thoughtLive:false,followThought:true,blueprintText:''}
   thoughtLog.addEventListener('scroll',()=>{
     const near=thoughtLog.scrollHeight-thoughtLog.scrollTop-thoughtLog.clientHeight<36
     row.followThought=near
     updateThoughtFade(thoughtLog)
     thoughtJump.hidden=near||!row.thoughtLive||!thoughtBox.open
   },{passive:true})
   thoughtBox.ontoggle=()=>{
     if(!thoughtBox.open){
       if(row.thoughtRaf){cancelAnimationFrame(row.thoughtRaf);row.thoughtRaf=0}
       thoughtJump.hidden=true
       return
     }
     if(row.thoughtShown!==row.thoughtTarget)flushThought(row,row.thoughtTarget)
     if(row.followThought)thoughtLog.scrollTop=thoughtLog.scrollHeight
     requestAnimationFrame(()=>updateThoughtFade(thoughtLog))
     thoughtJump.hidden=row.followThought||!row.thoughtLive
   }
   details.ontoggle=()=>{
      try{sessionStorage.setItem('piActivity-'+key,details.open?'open':'closed')}catch{}
      if(!details.open)endReveals(log)
      if(details.open&&row.live&&row.followLog)log.scrollTop=log.scrollHeight
   }
   container.append(article)
   return row
 }
 function rewindTurn(index){
   if(running()||waiting)return toast('Wait for the current task to finish')
   const total=project?.turns?.length||0
   const count=total-index
   const msg=count===1
     ?'Undo this prompt, restore the draft and Pi memory to before this turn, and load the prompt back into the editor?'
     :'Rewind back before this turn? This will undo '+count+' prompt turns and restore the draft and Pi memory to before this turn.'
   if(!confirm(msg))return
   mutate('rewind',{turnIndex:index})
 }
 function updateTurn(row,t,key,index){
   const live=t.state==='running'
   const {userActions,head,stats,details,summary,log,progress,label,actions}=row
   head.classList.toggle('live',live)
   stats.textContent=(t.verification||t.state)+' · '+(live?Math.max(0,Math.floor(Date.now()/1000-t.started)):t.seconds)+'s · '+t.tools+'/'+t.settings.steps+' calls'+(t.attempt>1?' · repair':'')
   if(t.events.length>row.eventCount){
     if(details.hidden){
       details.hidden=false
       const saved=sessionStorage.getItem('piActivity-'+key)
       details.open=saved?saved==='open':live
       row.followLog=true
     }else if(details.open)row.followLog=atEnd(log)
     summary.textContent='Activity · '+t.events.length
     for(const event of t.events.slice(row.eventCount)){
       const kind=/^(read|read_document|list|search_files)\b/i.test(event)?'Reads':/^(write|edit|delete_file|rename_file)\b/i.test(event)?'Edits':/^(browser_check|run_test|Checking in Chrome)\b/i.test(event)?'Tests':'Activity'
       let group=row.lastGroup
       if(!group||group.kind!==kind){
         const box=el('details',undefined,'activityGroup'),title=el('summary'),body=el('pre')
         box.dataset.kind=kind;box.open=true;box.append(title,body);log.append(box);group={kind,box,title,body,count:0};row.lastGroup=group
       }
       group.count++;group.title.textContent=kind+' · '+group.count
       const line=el('span',event+'\n',eventClass(event))
       group.body.append(line)
       if(row.eventCount&&details.open&&live)reveal(line,0)
     }
     row.eventCount=t.events.length
     if(details.open&&row.followLog)log.scrollTop=log.scrollHeight
   }
   if(row.branchButton)row.branchButton.disabled=running()||waiting||!!goal||!t.canBranch
   renderTurnMedia(row,t,live)
   updateAnswer(row,t,live)
   progress.hidden=!live
   if(live){
     const phase=!$('status').classList.contains('tracking')?'':$('runInfo').querySelector('b').textContent.replace(/^Agent /,'')
     label.textContent=pendingApproval?'Awaiting command approval':pendingQuestion?'Waiting for your input':row.waiting||(phase?phase[0].toUpperCase()+phase.slice(1):t.attempt>1?'Checking edits':'Working')
   }else if(!row.finished){
     row.finished=true
     row.turnIndex=index
     if(t.error||row.waiting)actions.before(el('p',[t.error,row.waiting].filter(Boolean).join(' · '),'workError'))
     // Branch from this response when a following checkpoint exists.
     row.branchButton=button('',()=>mutate('branch',{turnIndex:row.turnIndex}),'branchTurn')
     row.branchButton.type='button'
     row.branchButton.append(tinyIcon('M6 3v12M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM18 9a9 9 0 0 1-9 9'))
     row.branchButton.setAttribute('aria-label','Branch from this response')
     row.branchButton.title=t.canBranch?'Create a session from this response':'Branch unavailable for this response'
     row.branchButton.disabled=running()||waiting||!!goal||!t.canBranch
     actions.append(row.branchButton)
     // Prompt actions sit neatly under the user's bubble
     if(t.canRewind){
       userActions.append(iconButton('undo','Undo prompt, restore draft & Pi memory, and edit',()=>rewindTurn(row.turnIndex),'undoPrompt'))
     }
     userActions.append(iconButton('reuse','Reuse prompt in editor',()=>{
       $('workPrompt').value=t.prompt
       $('workPrompt').dispatchEvent(new Event('input'))
       $('workPrompt').focus()
     },'reusePrompt'))
     userActions.append(iconButton('copy','Copy prompt',()=>navigator.clipboard.writeText(t.prompt).then(()=>toast('Prompt copied')).catch(failure),'copyPrompt'))
     // Answer actions sit under Pi's reply
     if(t.settings.mode==='plan'&&t.state==='done'){
       const sw=button('Switch to Build',()=>{
         if(running())return toast('Wait for the current task to finish')
         config.mode='build';saveOptions()
         if(!$('workPrompt').value.trim()){
           $('workPrompt').value=t.prompt
           $('workPrompt').dispatchEvent(new Event('input'))
         }
         $('workPrompt').focus()
       },'switchBuild')
       actions.append(sw)
     }
     const answer=cleanAnswer(t.answer).trim()
     if(answer){
       actions.append(iconButton('copy','Copy answer',()=>navigator.clipboard.writeText(answer).then(()=>toast('Answer copied')).catch(failure)))
       actions.append(iconButton('book','View answer as Markdown',()=>{hidePanel();openStudio('markdown',answer)}))
     }
     window.warpSkillsUi?.renderTurnArtifacts?.(t,row.article,project)
   }else{
     row.turnIndex=index
     const existingUndo=userActions.querySelector('.undoPrompt')
     if(existingUndo&&!t.canRewind)existingUndo.remove()
     window.warpSkillsUi?.renderTurnArtifacts?.(t,row.article,project)
   }
 }
 container.addEventListener('click',async e=>{
   const b=e.target.closest('.block button')
   if(!b||b.disabled)return
   const block=b.closest('.block'),text=block.querySelector('pre').textContent
   const type=block.dataset.language||block.querySelector('div span').textContent
   if(b.classList.contains('preview')){hidePanel();openStudio(type,text)}
   else if(b.classList.contains('saveCode'))download(fileName(type),text)
   else try{await navigator.clipboard.writeText(text);toast('Code copied')}catch(err){failure(err)}
 })
 function renderTurns(){
   const selection=window.getSelection()
   const pin=atEnd(feed)&&(selection?.isCollapsed!==false||!feed.contains(selection.anchorNode))
   const keys=project.turns.map(t=>project.id+'-'+(t.id||t.started))
   const retained=new Set(keys)
   for(const [key,row] of rows)if(!retained.has(key)){row.article.remove();rows.delete(key)}
   if(!project.turns.length){
     const existingWelcome=container.querySelector('.welcomeWork')
     if(existingWelcome){
       window.warpProjectHub?.renderCarryPills?.(project,existingWelcome)
       return
     }
     const welcome=el('div',undefined,'welcomeWork')
     welcome.append(el('h2','What should Pi work on?'),el('p','Plan explores your files. Build makes changes in a review copy.'))
     const files=project.files||[]
     const ideas=files.length?[['plan','Map the project and explain its entry points'],['plan','Review the code for bugs and missing tests'],['build',entryPath()?'Check the layout on desktop and mobile':'Add and run regression tests']]:[['plan','Plan a new project'],['build','Build an interactive 3D scene'],['build','Create and test a small game']]
     for(const [k,text] of ideas){
        welcome.append(button(text,()=>{config.mode=k;$('workPrompt').value=text+'. ';$('workPrompt').dispatchEvent(new Event('input'));saveOptions();$('workPrompt').focus()}))
     }
     window.warpProjectHub?.renderCarryPills?.(project,welcome)
     container.append(welcome)
   }else container.querySelector('.welcomeWork')?.remove()
   for(const [i,t] of project.turns.entries()){
      const key=keys[i]
      if(!rows.has(key))rows.set(key,makeTurn(t,key))
      const row=rows.get(key)
      updateTurn(row,t,key,i)
   }
   if(pin||lastRevision<0)feed.scrollTop=feed.scrollHeight
   updateJump()
 }
 function syncSelectedChanges(){
   const paths=new Set((project?.changes||[]).map(c=>c.path))
   for(const k of [...selectedChanges])if(!paths.has(k))selectedChanges.delete(k)
   for(const k of [...knownChanges])if(!paths.has(k))knownChanges.delete(k)
   for(const k of paths)if(!knownChanges.has(k)){knownChanges.add(k);selectedChanges.add(k)}
 }
 function startInlineThreadRename(pid,tid,labelNode,currentTitle){
   if(running()||waiting)return
   const input=el('input',undefined,'inlineRenameInput')
   input.type='text';input.value=currentTitle||'';input.maxLength=80
   input.setAttribute('aria-label','Rename thread')
   let finished=false
   const restore=()=>{labelNode.hidden=false;input.remove()}
   const commit=async()=>{
     if(finished)return
     finished=true
     const next=input.value.trim()
     restore()
     if(!next||next===currentTitle)return
     try{
       const data=await ask('thread_rename',{id:pid,threadId:tid,title:next})
       show(data);broadcast('state')
     }catch(e){failure(e)}
   }
   input.onkeydown=ev=>{
     if(ev.key==='Enter'){ev.preventDefault();commit()}
     else if(ev.key==='Escape'){ev.preventDefault();finished=true;restore()}
   }
   input.onclick=ev=>ev.stopPropagation()
   input.ondblclick=ev=>ev.stopPropagation()
   input.onblur=commit
   labelNode.hidden=true
   labelNode.after(input)
   input.focus();input.select()
 }
 async function createProjectThread(pid){
   if(waiting||running())return toast('Wait for the current task to finish.')
   waiting=true;controls()
   try{
     const data=await ask('thread_create',{id:pid})
     waiting=false
     expandedProjects.add(pid);saveExpanded()
     lastRevision=-1;show(data);broadcast('state')
     if(mobile())document.body.classList.add('hide')
     $('workPrompt').focus()
   }catch(e){failure(e)}
   finally{waiting=false;controls()}
 }
 async function selectProjectThread(pid,tid){
   if(waiting||running())return toast('Wait for the current task to finish.')
   waiting=true;controls()
   try{
     expandedProjects.add(pid);saveExpanded()
     const data=await ask('thread_select',{id:pid,threadId:tid})
     waiting=false
     lastRevision=-1;show(data);broadcast('state')
     if(mobile())document.body.classList.add('hide')
   }catch(e){failure(e)}
   finally{waiting=false;controls()}
 }
 $('threadPickerMenu')?.addEventListener('beforetoggle',e=>{
   if(e.newState==='open')populateThreadPickerMenu()
 })
 function populateThreadPickerMenu(){
   const menu=$('threadPickerMenu')
   if(!menu||!project)return
   menu.replaceChildren()
   const head=el('header','Threads in '+(project.name||'project'))
   menu.append(head)
   const threads=Array.isArray(project.threads)?project.threads:[]
   for(const th of threads){
     const isCur=th.id===project.activeThreadId
     const item=button('',()=>{menu.hidePopover?.();if(!isCur)selectProjectThread(project.id,th.id)},'threadMenuItem'+(isCur?' active':''))
     item.type='button'
     item.disabled=running()||waiting
     const lead=th.isGoal||th.kind==='goal'?'◉ ':th.kind==='imported'?'↗ ':''
     item.append(el('span',lead+(th.title||'Main thread')))
     item.append(el('small',th.turnCount?th.turnCount+'t':''))
     menu.append(item)
   }
   const sep=el('div',undefined,'threadMenuSep')
   menu.append(sep)
   const newBtn=button('+ New thread',()=>{menu.hidePopover?.();createProjectThread(project.id)},'threadMenuAction')
   newBtn.type='button';newBtn.disabled=running()||waiting
   const memBtn=button('Save active thread to Project Memory',()=>{
     menu.hidePopover?.()
     if(project.activeThreadId)window.warpProjectHub?.saveThreadToMemory?.(project,project.activeThreadId)
   },'threadMenuAction')
   memBtn.type='button';memBtn.disabled=running()||waiting||!project.activeThreadId
   const setBtn=button('Project settings & memory…',()=>{
     menu.hidePopover?.()
     openProjectDrawer('overview')
   },'threadMenuAction')
   setBtn.type='button';setBtn.disabled=running()||waiting
   menu.append(newBtn,memBtn,setBtn)
 }
 function tinyIcon(d){
   const ns='http://www.w3.org/2000/svg'
   const svg=document.createElementNS(ns,'svg')
   svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true')
   const p=document.createElementNS(ns,'path');p.setAttribute('d',d)
   svg.append(p);return svg
 }
 function buildProjectRow(s,order){
   const isSelected=s.id===selected
   const row=el('div',undefined,'projectLine')
   row.dataset.id=s.id;row.dataset.order=String(order)
   const threads=Array.isArray(s.threads)?s.threads:[]
   row.dataset.threads=threads.map(th=>th.title||'').join(' ')
   const hasThreads=threads.length>0
   const toggleExpanded=()=>{
     if(expandedProjects.has(s.id))expandedProjects.delete(s.id)
     else expandedProjects.add(s.id)
     saveExpanded()
     const open=expandedProjects.has(s.id)&&hasThreads
     const tl=row.querySelector('.threadList')
     if(tl)tl.hidden=!open
     mainBtn.setAttribute('aria-expanded',String(open))
   }
   const mainBtn=button('',()=>{
     if(waiting)return
     if(s.id===selected&&(!pendingSelectId||pendingSelectId===selected)){
       toggleExpanded()
       return
     }
     expandedProjects.add(s.id);saveExpanded()
     refresh(s.id)
     if(mobile())document.body.classList.add('hide')
   },'projectMain')
   mainBtn.dataset.hasThreads=String(hasThreads)
   const isSandbox=s.kind==='sandbox'
   const statusBits=[]
   if(s.id===goalActive)statusBits.push('◉ Goal active')
   else if(s.id===active)statusBits.push('● Working')
   else{
     if(s.goalStatus==='completed')statusBits.push('✓ Goal')
     else if(s.goalStatus==='paused')statusBits.push('⏸ Goal')
     if(s.pending)statusBits.push(s.pending+' pending')
     if(isSandbox)statusBits.push('Sandbox')
   }
   const titleWrap=el('span',undefined,'projectMainTitle')
   const chevron=tinyIcon('M9 6l6 6-6 6')
   chevron.classList.add('projectChevron')
   chevron.addEventListener('click',ev=>{
     ev.stopPropagation()
     ev.preventDefault()
     if(waiting||!hasThreads)return
     toggleExpanded()
   })
   const glyph=tinyIcon(isSandbox
     ?'M9 3h6m-5 0v5l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3'
     :'M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z')
   glyph.classList.add('projectGlyph')
   titleWrap.append(chevron,glyph,el('b',s.name))
   mainBtn.append(titleWrap)
   if(statusBits.length)mainBtn.append(el('small',statusBits.join(' · ')))
   mainBtn.title=s.root||s.id
   mainBtn.classList.toggle('chosen',isSelected)
   mainBtn.setAttribute('aria-expanded',String(expandedProjects.has(s.id)&&hasThreads))
   const newThBtn=button('+',ev=>{ev.stopPropagation();createProjectThread(s.id)},'newThreadBtn')
   newThBtn.type='button'
   newThBtn.title='New thread in '+s.name
   newThBtn.setAttribute('aria-label',newThBtn.title)
   newThBtn.disabled=running()||waiting
   const pin=iconButton('pin','Pin project',ev=>{
      ev.stopPropagation()
      favorites=favorites.includes(s.id)?favorites.filter(id=>id!==s.id):[s.id,...favorites]
      localStorage.warpStars=JSON.stringify(favorites)
      updatePin();sortProjects();pin.focus()
   },'pin')
   function updatePin(){
      const on=favorites.includes(s.id)
      pin.title=on?'Unpin project':'Pin project'
      pin.setAttribute('aria-label',pin.title);pin.setAttribute('aria-pressed',String(on))
   }
   updatePin()
   const threadList=el('div',undefined,'threadList')
   threadList.hidden=!expandedProjects.has(s.id)||!threads.length
   for(const th of threads){
     const item=el('div',undefined,'threadItem')
     const isActiveThread=isSelected&&s.activeThreadId===th.id
     const isRunningThread=active===s.id&&s.activeThreadId===th.id
     item.classList.toggle('active',isActiveThread)
     const pick=button('',()=>{if(!waiting)selectProjectThread(s.id,th.id)},'threadMain')
     pick.type='button'
     if(isRunningThread)pick.append(el('i',undefined,'threadRunDot'))
     else if(th.isGoal||th.kind==='goal')pick.append(el('span','◉','threadGlyph threadGlyphGoal'))
     else if(th.kind==='imported')pick.append(el('span','↗','threadGlyph threadGlyphImport'))
     const tLabel=el('span',th.title||'Main thread','threadTitle')
     tLabel.title=th.title||'Main thread'
     tLabel.ondblclick=ev=>{ev.stopPropagation();ev.preventDefault();startInlineThreadRename(s.id,th.id,tLabel,th.title||'Main thread')}
     pick.append(tLabel)
     const acts=el('div',undefined,'threadActions')
     const tPin=button('',async ev=>{
       ev.stopPropagation()
       if(running()||waiting)return
       try{const data=await ask('thread_pin',{id:s.id,threadId:th.id,pinned:!th.pinned});show(data);broadcast('state')}catch(e){failure(e)}
     },'threadAct'+(th.pinned?' pinned':''))
     tPin.type='button';tPin.title=th.pinned?'Unpin thread':'Pin thread';tPin.setAttribute('aria-label',tPin.title)
     tPin.append(tinyIcon('M12 17v5M9 3h6l-1 6 4 4v2H6v-2l4-4-1-6z'))
     const tMem=button('',ev=>{
       ev.stopPropagation()
       if(running()||waiting)return
       window.warpProjectHub?.saveThreadToMemory?.(s,th.id)
     },'threadAct')
     tMem.type='button';tMem.title='Save thread summary to Project Memory';tMem.setAttribute('aria-label',tMem.title)
     tMem.append(tinyIcon('M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z'))
     const tDel=button('',async ev=>{
       ev.stopPropagation()
       if(running()||waiting)return
       if(th.turnCount>0&&!confirm('Delete thread "'+(th.title||'Thread')+'" ('+th.turnCount+' turn'+(th.turnCount===1?'':'s')+')?'))return
       try{const data=await ask('thread_delete',{id:s.id,threadId:th.id});lastRevision=-1;show(data);broadcast('state')}catch(e){failure(e)}
     },'threadAct threadActDel')
     tDel.type='button';tDel.title='Delete thread';tDel.setAttribute('aria-label',tDel.title)
     tDel.append(tinyIcon('M6 6l12 12M18 6 6 18'))
     acts.append(tPin,tMem,tDel)
     item.append(pick,acts)
     threadList.append(item)
   }
   row.append(mainBtn,newThBtn,pin,threadList)
   return row
 }
 let paintData=null,paintKey='',paintPin='',paintLast='',paintStripKey=''
 function dock(open){
   $('paintDock').hidden=!open
   $('openPainter').setAttribute('aria-expanded',String(open))
   document.body.classList.toggle('paintWatching',open)
 }
 $('openPainter').onclick=()=>{dock($('paintDock').hidden);localStorage.warpPainter=dockOpen()?'on':'off';if(paintData)paintPanel(paintData)}
 $('closePainter').onclick=()=>{dock(false);localStorage.warpPainter='off'}
 function dockOpen(){return !$('paintDock').hidden}
 function paintPanel(data){
   paintData=data
   const turn=project?.turns?.at(-1)
   const available=turn&&(turn.paintStudio||turn.artContest?.target?.endsWith('.png'))
   $('openPainter').hidden=!available
   const key=available?project.id+'/'+turn.id:''
   if(key!==paintKey){
     paintKey=key;paintPin='';paintLast='';paintStripKey=''
     $('paintImage').removeAttribute('src');$('paintImage').hidden=true
     $('paintBlank').hidden=false;$('paintStrip').replaceChildren()
     dock(!!key&&localStorage.warpPainter!=='off')
   }
   if(!key){dock(false);return}
   if(!dockOpen())return
   const running=data.active===project.id,frame=running&&data.livePaint
   const shots=(turn.shots||[]).filter(x=>x.url?.startsWith('/preview/'+project.id+'/.shot/')&&!x.file?.startsWith('study-'))
   const last=shots.filter(x=>!x.file?.startsWith('pose-')).at(-1)
   const saved=last&&!last.label?.startsWith('Composition')
   const src=paintPin||(!saved&&frame&&frame.data)||last?.url||(frame&&frame.data)
   if(src&&src!==paintLast){
     $('paintImage').src=src;$('paintImage').hidden=false;$('paintBlank').hidden=true;paintLast=src
   }
   $('paintCaption').textContent=paintPin?shots.find(x=>x.url===paintPin)?.label||'Pinned view':
      !saved&&frame&&frame.data?frame.layer+' · '+frame.marks+(frame.marks===1?' mark':' marks')+' · live draft'+(frame.skipped?' · '+frame.skipped+' invalid lines omitted':''):last?.label||'Planning composition'
   $('paintStatus').textContent=running?(paintPin?'Pinned':'Live'):turn.state
   const strip=JSON.stringify([shots.map(s=>s.url),paintPin])
   if(strip!==paintStripKey){
      paintStripKey=strip
      const buttons=shots.map(shot=>{
         const b=document.createElement('button'),img=document.createElement('img')
         b.type='button';img.src=shot.url;img.alt=b.title=shot.label||'Capture';b.append(img)
         b.setAttribute('aria-pressed',String(shot.url===paintPin))
         b.onclick=()=>{paintPin=shot.url===paintPin?'':shot.url;paintPanel(paintData)}
         return b
      })
      const follow=document.createElement('button')
      follow.type='button';follow.textContent='Latest';follow.onclick=()=>{paintPin='';paintPanel(paintData)}
      $('paintStrip').replaceChildren(follow,...buttons)
   }
   const pre=$('paintThought'),bottom=pre.scrollHeight-pre.clientHeight-pre.scrollTop<30
   const text=(running&&liveThought)||turn.thoughts?.at(-1)?.text||'Waiting for Qwen…'
   if(pre.textContent!==text){pre.textContent=text;if(bottom)pre.scrollTop=pre.scrollHeight}
 }
 function show(data){
   if(data.cancelled)return
   pendingSelectId=''
   const previous=selected,was=active,prevApproval=pendingApproval?.id||null,prevQuestion=pendingQuestion?.id||null,prevGoalStatus=goal?.status||null
   active=data.active
   goalActive=data.goalActive||null
   goal=data.goal||null
   liveThought=data.liveThought||''
   pendingApproval=data.pendingApproval||null
   pendingQuestion=data.pendingQuestion||null
   queuedSteer=data.queuedSteer||0
   latestProjects=Array.isArray(data.projects)?data.projects:[]
   if(data.commandPolicy==='allow_all'&&config.commandPolicy!=='allow_all'){
     config.commandPolicy='allow_all'
   }
   if(!active)stopping=false
   if(data.promptAttachments!==undefined)canAttach=data.promptAttachments===true
   if(data.nativeVision!==undefined)workNativeVision=!!data.nativeVision
   if(was&&!active)health().then(controls)
   project=data.project
   warmProject()
   paintPanel(data)
   updateArtifacts()
   selected=project?.id||''
   if(selected&&!expandedProjects.has(selected)){expandedProjects.add(selected);saveExpanded()}
   if(previous!==selected){references=[];renderRefs();closeStudio()}
   localStorage.warpProject=selected
   if(previous!==selected||lastRevision<0){
      lastRevision=-1
      selectedChanges=new Set()
      knownChanges=new Set()
      config=loadDefaults()
      try{Object.assign(config,JSON.parse(localStorage.getItem('warpOptions-'+selected)||'{}'))}catch{}
      $('workPrompt').value=sessionStorage.getItem('warpDraft-'+selected)||''
      goalEditing=false
      hidePanel(true);hideGoal(true);closeMentions()
   }
   syncSelectedChanges()
   const pv=$('piVersion');if(pv)pv.textContent=data.pi?'Pi '+data.pi:'Pi missing · Check installation'
   const listKey=JSON.stringify([active,goalActive,selected,waiting,latestProjects.map(s=>[s.id,s.name,s.kind||'',s.pending,s.goalStatus||'',s.activeThreadId||'',(s.threads||[]).map(t=>[t.id,t.title,!!t.pinned,t.kind||'',t.turnCount||0,!!t.isGoal])])])
   if(listKey!==sessionListKey){
     sessionListKey=listKey
     $('sessionList').replaceChildren()
     $('recentWorkList').replaceChildren()
     $('recentWork').hidden=!latestProjects.length
     for(const recent of latestProjects.slice(-4).reverse()){
       const b=button(recent.name,()=>{if(!waiting)refresh(recent.id)},'recentProject');b.title=recent.root;$('recentWorkList').append(b)
     }
     const realList=latestProjects.slice().reverse().filter(s=>s.kind!=='sandbox')
     const sandboxList=latestProjects.slice().reverse().filter(s=>s.kind==='sandbox')
     const groups=[['Projects',realList],['Sandboxes',sandboxList]].filter(([,arr])=>arr.length>0)
     let order=0
     for(const [label,arr] of groups){
       const group=el('div',undefined,'projectGroup')
       const head=el('div',undefined,'projectGroupHead')
       head.append(el('span',label),el('small',String(arr.length)))
       const box=el('div',undefined,'projectGroupList')
       for(const s of arr)box.append(buildProjectRow(s,order++))
       group.append(head,box)
       $('sessionList').append(group)
     }
     sortProjects()
   }
   $('landing').hidden=!!project
   $('workSession').hidden=$('projectBar').hidden=!project
   if(project){
      const isSandbox=project.kind==='sandbox'
      if(!$('projectName').hidden)$('projectName').textContent=project.name
      const rootEl=$('projectRoot')
      rootEl.textContent=isSandbox?'Temporary sandbox · Not saved to a folder':project.root
      const rootTip=(isSandbox?'Open sandbox folder in File Explorer · ':'Open folder in File Explorer · ')+project.root
      rootEl.title=rootTip
      rootEl.classList.add('projectRootLink')
      rootEl.setAttribute('role','button')
      rootEl.setAttribute('tabindex','0')
      rootEl.setAttribute('aria-label',rootTip)
      if(!rootEl.dataset.openFolderBound){
        rootEl.dataset.openFolderBound='1'
        const openProjectFolder=async()=>{
          if(!selected||!project)return
          rootEl.dataset.opening='1'
          setTimeout(()=>{delete rootEl.dataset.opening},260)
          try{
            await ask('open_folder',{id:selected})
            toast('Opened folder in File Explorer')
          }catch(e){failure(e)}
        }
        rootEl.addEventListener('click',openProjectFolder)
        rootEl.addEventListener('keydown',e=>{
          if(e.key==='Enter'||e.key===' '){
            e.preventDefault()
            openProjectFolder()
          }
        })
      }
      if($('sandboxBadge'))$('sandboxBadge').hidden=!isSandbox
      if($('promoteQuick'))$('promoteQuick').hidden=!isSandbox
      const activeTh=(project.threads||[]).find(t=>t.id===project.activeThreadId)
      if($('activeThreadTitle'))$('activeThreadTitle').textContent=activeTh?.title||'Main thread'
      populateThreadPickerMenu()
      $('sessionMenu').title=project.name+' · '+project.root
      window.warpPreviewList?.(artifacts)
      window.warpDraftEvent?.(selected,project.turns?.at(-1),project.changes)
      if(lastRevision!==project.revision||active||was){
        renderTurns()
        if(!active&&was===selected&&project.changes.length&&!mobile()&&!isDrawerOpen($('goalPanel'))&&$('studio').hidden)showPanel('changes')
        else if(isDrawerOpen($('inspector'))&&lastRevision!==project.revision)showPanel(tab)
        lastRevision=project.revision
      }
      window.warpWorkExtras?.setProject?.(project,active)
      window.warpSkillsUi?.onState?.(project,active)
      if(pendingApproval?.id&&pendingApproval.id!==prevApproval&&pendingApproval.projectId===selected){
        window.warpAlerts?.notify('approval','Command permission needed',pendingApproval.command)
      }
      if(pendingQuestion?.id&&pendingQuestion.id!==prevQuestion&&pendingQuestion.projectId===selected){
        window.warpAlerts?.notify('approval','Pi has a quick question',pendingQuestion.title||'Clarification needed')
      }
      if(!active&&was===selected){
        const lastSt=project.turns?.at(-1)?.state
        if(lastSt==='done')window.warpAlerts?.notify('done','Pi finished · '+project.name,project.turns?.at(-1)?.verification||'Task complete')
        else if(lastSt==='error')window.warpAlerts?.notify('error','Pi stopped with error · '+project.name,project.turns?.at(-1)?.error||'')
        window.warpWorkExtras?.onIdle?.(selected,lastSt)
      }
      if(goal?.status&&goal.status!==prevGoalStatus&&(goal.status==='completed'||goal.status==='blocked')){
        window.warpAlerts?.notify(goal.status==='completed'?'goal':'error','Goal '+goal.status+' · '+goal.title,goal.statusNote||'')
      }
   }
   controls()
   clearTimeout(refreshTimer)
   if(active)refreshTimer=setTimeout(refresh,stopping?180:(pendingApproval||pendingQuestion)?350:800)
 }
 $('showRecentWork').onclick=()=>{
   if(running()||waiting)return toast('Finish the current task before opening project home.')
   closeStudio();hidePanel();hideGoal();closeMentions()
   $('landing').hidden=false
   $('workSession').hidden=$('projectBar').hidden=true
   if(mobile())document.body.classList.add('hide')
 }
 async function refresh(id=selected){
   if(waiting)return
   clearTimeout(refreshTimer)
   pendingSelectId=id||''
   const stamp=++requestID
   try{
     let data=await ask('state',{id})
     if(!data.project&&data.projects.length)data=await ask('state',{id:data.projects.at(-1).id})
     if(stamp===requestID)show(data)
   }catch(e){if(stamp!==requestID)return;pendingSelectId='';failure(e);if(active)refreshTimer=setTimeout(refresh,2000)}
 }
 async function mutate(action,extra={}){
   if(waiting)return
   if(action==='run'&&references.length&&!canAttach){toast('Restart the server to send attachments.');return}
   if(action==='stop')stopping=true
   ++requestID;waiting=true;controls()
   if(action==='pick')toast('Choose a folder in the Windows dialog')
   try{
     const data=await ask(action,{...currentRef(),...extra})
     if(action==='run'){
       references=[];renderRefs()
       $('workPrompt').value='';sessionStorage.removeItem('warpDraft-'+selected)
       hidePanel();closeMentions()
     }
     if(action==='stop'){broadcast('state');health().then(controls);return}
     if(['undo','discard','refresh','rewind'].includes(action)||(action==='apply'&&!data.project?.changes?.length))hidePanel()
     if(['discard','undo','rewind'].includes(action))lastRevision=-1
     show(data)
     broadcast('state')
     if(action==='rewind'&&typeof data.restoredPrompt==='string'){
       $('workPrompt').value=data.restoredPrompt
       sessionStorage.setItem('warpDraft-'+selected,data.restoredPrompt)
       $('workPrompt').dispatchEvent(new Event('input'))
       $('workPrompt').focus()
       toast('Prompt undone · Draft & Pi context restored')
     }
     if(action==='run')$('workFeed').scrollTop=$('workFeed').scrollHeight
     if(['pick','fork','worktree','playground'].includes(action)&&mobile())document.body.classList.add('hide')
     if(action==='apply')toast('Applied to disk · Undo in session actions')
     if(action==='undo')toast('Restored the previous files')
     if(action==='revert_file')toast('Reverted '+extra.path)
   }catch(e){
     stopping=false;failure(e)
     if(['apply','undo','rewind','discard','run','revert_file'].includes(action))setTimeout(refresh,200)
   }
   finally{
      waiting=false;controls()
      clearTimeout(refreshTimer)
      if(active)refreshTimer=setTimeout(refresh,stopping?100:600)
   }
 }
 async function sendSteer(){
   const text=$('workPrompt').value.trim()
   const hasImgs=references.some(r=>r.image)
   if((!text&&!hasImgs)||!running()||active!==selected)return
   try{
     const payload=window.warpAnnotator
       ? window.warpAnnotator.prepareSteerPayload(text,references)
       : {text,images:[]}
     const data=await ask('steer',{id:selected,...payload})
     $('workPrompt').value='';sessionStorage.removeItem('warpDraft-'+selected)
     if(payload.images?.length){references=[];renderRefs()}
     show(data)
     toast(payload.images?.length
       ? 'Steering note + '+payload.images.length+' screenshot(s) queued for Pi’s next step'
       : 'Steering note queued for Pi’s next step')
   }catch(e){failure(e)}
 }
 document.addEventListener('warp-annotate-capture',e=>{
   const d=e.detail
   if(!d?.image||!project)return
   const base64=d.image.split(',')[1]
   if(!base64)return
   references.push({name:d.name||'annotated-capture.png',image:d.image,base64,size:atob(base64).length})
   renderRefs();controls()
   $('shotDialog')?.close()
   $('workPrompt')?.focus()
   toast(running()?'Annotated screenshot attached — click Steer to send mid-run':'Annotated screenshot attached')
 })
 document.addEventListener('DOMContentLoaded',()=>{
   window.warpWorkExtras?.configure?.({
     ask,
     getProject:()=>project,
     getActive:()=>active,
     getMode:()=>config.mode,
     getReferences:()=>references,
     clearReferences:()=>{references=[];renderRefs()},
     dispatch:item=>mutate('run',{...config,mode:item.mode||config.mode,prompt:item.prompt,attachments:item.references||[]}),
     openShot,
     onState:data=>show(data),
     toast,
   })
 })

 // @file mention autocomplete in Work composer
 function updateMentions(){
   const ta=$('workPrompt')
   if(!project||running()){closeMentions();return}
   const pos=ta.selectionStart
   const before=ta.value.slice(0,pos)
   const m=before.match(/(?:^|\s)@([^\s@]{0,80})$/)
   if(!m){closeMentions();return}
   const q=m[1].toLowerCase()
   const all=project.draftFiles||Array.from(new Set([...project.files,...project.changes.map(c=>c.path)]))
   mentionMatches=all.filter(p=>p.toLowerCase().includes(q)).slice(0,8)
   if(!mentionMatches.length){closeMentions();return}
   mentionIndex=Math.min(mentionIndex,mentionMatches.length-1)
   const menu=$('mentionMenu')
   menu.replaceChildren()
   mentionMatches.forEach((p,idx)=>{
     const b=button(p,()=>pickMention(p),idx===mentionIndex?'active':'')
     b.type='button'
     menu.append(b)
   })
   menu.hidden=false
 }
 function pickMention(filePath){
   const ta=$('workPrompt')
   const pos=ta.selectionStart
   const before=ta.value.slice(0,pos).replace(/@([^\s@]{0,80})$/,filePath+' ')
   const after=ta.value.slice(pos)
   ta.value=before+after
   ta.selectionStart=ta.selectionEnd=before.length
   closeMentions()
   ta.dispatchEvent(new Event('input'))
   ta.focus()
 }

 $('pickProject').onclick=$('pickStart').onclick=()=>mutate('pick')
 $('playground').onclick=$('emptyStart').onclick=()=>mutate('playground')
 $('workKind').onchange=e=>{config.mode=e.target.value;saveOptions()}
 $('toggleDirector').onclick=()=>{
   config.guidedMode=(config.guidedMode||'auto')==='off'?'auto':'off'
   saveOptions(true)
   toast(config.guidedMode==='off'?'Legacy direct Build mode (Guided Director off)':'Guided Director on (Auto blueprint + polish)')
 }
 $('toggleWeb').onclick=()=>{config.webSearch=!config.webSearch;saveOptions(true);toast(config.webSearch?'Live web search on':'Live web search off')}
 $('toggleTest').onclick=()=>{config.dynamicTest=!config.dynamicTest;saveOptions(true);toast(config.dynamicTest?'Dynamic browser & code tests on':'Dynamic tests off')}
 $('toggleCmd').onclick=()=>{config.allowCommands=!config.allowCommands;saveOptions(true);toast(config.allowCommands?'Commands enabled ('+(config.commandPolicy==='allow_all'?'allow all':'ask per kind')+')':'Commands off')}
 $('workSteer').onclick=sendSteer
 $('workPrompt').oninput=()=>{sessionStorage.setItem('warpDraft-'+selected,$('workPrompt').value);updateMentions();controls()}
 $('workPrompt').onkeydown=e=>{
   if(!$('mentionMenu').hidden){
     if(e.key==='ArrowDown'){e.preventDefault();mentionIndex=(mentionIndex+1)%mentionMatches.length;updateMentions();return}
     if(e.key==='ArrowUp'){e.preventDefault();mentionIndex=(mentionIndex-1+mentionMatches.length)%mentionMatches.length;updateMentions();return}
     if(e.key==='Enter'||e.key==='Tab'){e.preventDefault();pickMention(mentionMatches[mentionIndex]);return}
     if(e.key==='Escape'){e.preventDefault();closeMentions();return}
   }
   if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
     e.preventDefault()
     if(running()&&active===selected){if($('workPrompt').value.trim())sendSteer()}
     else $('workSend').click()
   }
 }
 $('workSend').onclick=()=>{
   if(running()){mutate('stop');return}
   let promptText=$('workPrompt').value
   const handoff=window.warpProjectHub?.getPendingHandoff?.()
   if(handoff?.summary){
     promptText='[Context carried from "'+(handoff.title||'previous thread')+'":\n'+handoff.summary+']\n\n'+promptText
     window.warpProjectHub?.clearPendingHandoff?.()
   }
   const activeSkills=window.warpSkillsUi?.getActiveSkills?.()||[]
   mutate('run',{...config,skills:activeSkills,prompt:promptText,attachments:references.map(({name,base64})=>({name,base64}))})
   window.warpSkillsUi?.clearActiveSkills?.()
 }
 function addRule(rule={}){
   if($('piRules').children.length>=8)return
   const row=el('div'),file=el('input'),text=el('input')
   file.placeholder='src/main.py';text.placeholder='Must contain…'
   file.setAttribute('aria-label','Required file');text.setAttribute('aria-label','Required text')
   file.value=rule.path||'';text.value=rule.text||''
   file.required=text.required=true;text.maxLength=240
   const remove=button('✕',()=>row.remove());remove.type='button';remove.title='Remove check'
   row.append(file,text,remove);$('piRules').append(row)
 }
 $('addRule').onclick=()=>addRule()
 function renderPrefixChips(){
   const prefixes=project?.allowedPrefixes||[]
   $('prefixBox').hidden=!prefixes.length
   const box=$('prefixChips')
   box.replaceChildren()
   for(const pref of prefixes){
     const b=button(pref+'  ✕',async()=>{
       try{const data=await ask('clear_prefixes',{id:selected,prefix:pref});show(data);renderPrefixChips()}catch(e){failure(e)}
     })
     b.type='button';b.title='Remove remembered approval for "'+pref+'"'
     box.append(b)
   }
 }
 $('taskSettings').onclick=()=>{
    for(const key of ['Budget','Tokens','Minutes','Steps'])$('pi'+key).value=config[key.toLowerCase()]
    $('webEntry').value=config.webEntry||''
    $('piRepair').checked=config.repair
    $('piDynamic').checked=!!config.dynamicTest
    $('piVision').checked=!!config.visionReview
    $('piWebSearch').checked=!!config.webSearch
    $('piCommands').checked=!!config.allowCommands
    if($('piAskUser'))$('piAskUser').checked=config.askUser!==false
    $('piCmdPolicy').value=config.commandPolicy||'ask'
    $('piGuided').value=config.guidedMode||'auto'
    $('piPolish').value=String(config.polishPasses??1)
    $('piProjectRules').checked=config.projectRules!==false
    $('piAllowed').value=config.allowed.join('\n')
    $('piRules').replaceChildren()
    config.requirements.forEach(addRule)
    renderPrefixChips()
    $('piOptions').showModal()
 }
 $('piForm').onsubmit=e=>{
    e.preventDefault()
    config.requirements=[...$('piRules').children].map(row=>({path:row.children[0].value.trim().replaceAll('\\','/'),text:row.children[1].value}))
    if(config.budget!==$('piBudget').value||config.tokens!==+$('piTokens').value)config.customLevel=true
    Object.assign(config,{budget:$('piBudget').value,tokens:+$('piTokens').value,steps:+$('piSteps').value,minutes:+$('piMinutes').value,webEntry:$('webEntry').value.trim(),repair:$('piRepair').checked,dynamicTest:$('piDynamic').checked,visionReview:$('piVision').checked,webSearch:$('piWebSearch').checked,allowCommands:$('piCommands').checked,commandPolicy:$('piCmdPolicy').value,askUser:$('piAskUser')?$('piAskUser').checked:true,guidedMode:$('piGuided').value,polishPasses:+$('piPolish').value,projectRules:$('piProjectRules').checked,allowed:$('piAllowed').value.split('\n').map(s=>s.trim().replaceAll('\\','/')).filter(Boolean)})
    saveOptions(true);$('piOptions').close()
 }
 document.querySelectorAll('[data-dismiss]').forEach(b=>b.onclick=()=>b.closest('dialog').close())
 if($('promoteQuick'))$('promoteQuick').onclick=()=>window.warpProjectHub?.openPromote?.(project)
 if($('promoteToSaveBtn'))$('promoteToSaveBtn').onclick=()=>window.warpProjectHub?.openPromote?.(project)
 if($('importFilesBtn'))$('importFilesBtn').onclick=()=>window.warpProjectHub?.openImportPicker?.()
 if($('newFileBtn'))$('newFileBtn').onclick=()=>window.warpProjectHub?.openNewFileModal?.()
 if($('projectName'))$('projectName').ondblclick=()=>{
   if(!project||running()||waiting)return
   const label=$('projectName'),currentName=project.name||''
   const input=el('input',undefined,'inlineRenameInput inlineRenameHeader')
   input.type='text';input.value=currentName;input.maxLength=80
   input.setAttribute('aria-label','Rename project')
   let finished=false
   const restore=()=>{label.hidden=false;input.remove()}
   const commit=()=>{
     if(finished)return
     finished=true
     const next=input.value.trim()
     restore()
     if(next&&next!==currentName)mutate('rename',{name:next})
   }
   input.onkeydown=ev=>{
     if(ev.key==='Enter'){ev.preventDefault();commit()}
     else if(ev.key==='Escape'){ev.preventDefault();finished=true;restore()}
   }
   input.onblur=commit
   label.hidden=true
   label.after(input)
   input.focus();input.select()
 }
 const drawerIdMap=[
   ['Undo last apply','undoApply'],
   ['Duplicate project','forkSession'],
   ['Refresh from disk','refreshProject'],
   ['Isolate in Git worktree','newWorktree'],
   ['Open in Chrome','openProject'],
   ['Remove project','forgetProject'],
   ['Delete sandbox','forgetProject'],
 ]
 function syncDrawerCompatIds(){
   const drawer=$('projectDrawer'),legacy=$('sessionActions')
   if(!drawer)return
   for(const [,id] of drawerIdMap){
     const prev=document.getElementById(id)
     if(prev&&prev.closest('#projectDrawer'))prev.removeAttribute('id')
     if(legacy&&!legacy.querySelector('#'+id)){
       const stored=legacy.querySelector('[data-legacy-id="'+id+'"]')
       if(stored)stored.id=id
     }
   }
   if(!drawer.open)return
   for(const b of drawer.querySelectorAll('button')){
     const hit=drawerIdMap.find(([t])=>t===b.textContent.trim())
     if(!hit)continue
     const id=hit[1],old=legacy?.querySelector('#'+id)
     if(old){old.dataset.legacyId=id;old.removeAttribute('id')}
     b.id=id
   }
 }
 function openLegacySessionMenu(){
   $('sessionTitle').textContent=project.name
   $('openProject').hidden=!entryPath()||!!project.invalid
   $('activeFolder').textContent=project.root+' · '+project.id.slice(0,6)
   const lastTurn=project.turns.at(-1)
   $('rewindLast').disabled=!lastTurn||!lastTurn.canRewind
   $('refreshProject').disabled=!!project.changes.length
   $('undoApply').disabled=!project.undo||!!project.changes.length
   $('forgetProject').disabled=!!project.changes.length
   $('compactSession').disabled=true
   $('distillMemory').disabled=running()||waiting||status!=='ready'
   $('contextBreakdown').textContent='Inspecting session context…'
   $('sessionActions').showModal()
   const sid=selected
   ask('context_info',{id:sid}).then(info=>{
     if(sid!==selected)return
     const bits=[
       '~'+fmt(info.totalEst)+' / '+fmt(info.ctx)+' tok ('+info.pct+'%)',
       'Sys/Tools '+fmt(info.systemTools),
       ...(info.compactionSummary?['Summary '+fmt(info.compactionSummary)]:[]),
       'Turns '+fmt(info.conversation),
       'Tools '+fmt(info.toolResults),
       ...(info.imageCount?[info.imageCount+' img (~'+fmt(info.imageTokens)+')']:[]),
     ]
     $('contextBreakdown').textContent='Context · '+bits.join(' · ')
     $('compactSession').disabled=!info.canCompact||running()||waiting||status!=='ready'
   }).catch(()=>{$('contextBreakdown').textContent='Context breakdown unavailable.'})
 }
 function openProjectDrawer(tabName='overview'){
   if(!project)return
   if(window.warpProjectHub?.openDrawer){
     window.warpProjectHub.openDrawer(project,tabName)
     syncDrawerCompatIds()
     const drawer=$('projectDrawer')
     if(drawer&&!drawer.dataset.compatBound){
       drawer.dataset.compatBound='1'
       drawer.addEventListener('close',syncDrawerCompatIds)
       drawer.addEventListener('click',()=>setTimeout(syncDrawerCompatIds,0))
     }
     return
   }
   openLegacySessionMenu()
 }
 $('sessionMenu').onclick=()=>openProjectDrawer('overview')
 $('compactSession').onclick=async()=>{
   if(running()||waiting)return
   $('sessionActions').close()
   waiting=true;controls()
   toast('Compacting Pi session context…')
   try{
     const res=await ask('compact_session',{id:selected})
     toast('Compacted session: ~'+fmt(res.before.totalEst)+' → ~'+fmt(res.after.totalEst)+' tok')
     await refresh()
   }catch(e){failure(e)}
   finally{waiting=false;controls()}
 }
 $('distillMemory').onclick=async()=>{
   if(running()||waiting)return
   $('sessionActions').close()
   waiting=true;controls()
   toast('Distilling project memory to WARP.md…')
   try{
     const data=await ask('distill_memory',{id:selected})
     show(data)
     broadcast('state')
     toast('Drafted WARP.md — review in Changes before applying')
   }catch(e){failure(e)}
   finally{waiting=false;controls()}
 }
 $('rewindLast').onclick=()=>{
   $('sessionActions').close()
   if(project?.turns?.length)rewindTurn(project.turns.length-1)
 }
 for(const [id,action,message] of [
   ['newWorktree','worktree','Create a sibling Git worktree on a new local branch from clean HEAD? Apply will target the new folder. The branch and folder remain after forgetting the session.'],
   ['forkSession','fork'],['refreshProject','refresh'],
   ['undoApply','undo','Restore the last applied files, remove files created by that apply and reset this Pi conversation?'],
   ['forgetProject','forget','Delete this local session, review copy and undo history? Project files stay on disk.'],
   ['discardChanges','discard','Discard the pending edits and reset this session’s Pi conversation?']
 ])$(id).onclick=()=>{
    if(message&&!confirm(message))return
    $('sessionActions').close();mutate(action)
 }
 $('exportWork').onclick=()=>download('pi-session.json',JSON.stringify({name:project.name,turns:project.turns.map(t=>({...t,answer:cleanAnswer(t.answer)}))},null,2))
 $('renameSession').onclick=()=>{
    const name=window.prompt('Name this work session',project.name)
    if(name?.trim()){$('sessionActions').close();mutate('rename',{name})}
 }
 $('applyChanges').onclick=()=>{
    const chosen=project.changes.filter(c=>selectedChanges.has(c.path))
    if(!chosen.length)return
    const partial=chosen.length<project.changes.length
    const header=partial
      ?'Apply '+chosen.length+' of '+project.changes.length+' reviewed changes to '+project.root+'?'
      :'Apply all '+chosen.length+' reviewed changes to '+project.root+'?'
    if(confirm(header+'\n\n'+chosen.map(x=>(x.deleted?'[delete] ':'')+x.path).join('\n'))){
      mutate('apply',partial?{paths:chosen.map(x=>x.path)}:{})
    }
 }
 function revertSingle(path){
   if(running()||waiting)return
   if(confirm('Revert '+path+' in the review copy back to disk?'))mutate('revert_file',{path})
 }
 function fileRows(){
   const q=$('fileQuery').value.toLowerCase()
   const changes=new Map(project.changes.map(x=>[x.path,x]))
   const names=(tab==='changes'?[...changes.keys()]:project.draftFiles||Array.from(new Set([...project.files,...changes.keys()]))).filter(k=>k.toLowerCase().includes(q))
   $('fileCount').textContent=names.length+' shown · '+project.skipped+' entries excluded'
   $('fileCount').title='UTF-8 text & small images up to 512 KiB. Hidden, linked, build and common secret paths are excluded.'
   $('fileItems').replaceChildren()
   for(const k of names){
      const c=changes.get(k)
      const prefix=c?(c.check==='error'?'! ':c.deleted?'− ':c.new?'+ ':'~ '):''
      if(tab==='changes'&&c){
        const row=el('div',undefined,'changeRow')
        const cb=document.createElement('input')
        cb.type='checkbox';cb.checked=selectedChanges.has(k)
        cb.title='Include '+k+' in Apply'
        cb.onchange=()=>{if(cb.checked)selectedChanges.add(k);else selectedChanges.delete(k);controls()}
        const b=button(prefix+k,()=>openFile(k),'fileBtn')
        b.title=c.detail;b.classList.toggle('selected',preview?.path===k)
        const rev=iconButton('undo','Revert '+k,()=>revertSingle(k),'revertBtn')
        row.append(cb,b,rev)
        $('fileItems').append(row)
      }else{
        const b=button(prefix+k,()=>openFile(k))
        b.title=c?c.detail:k;b.classList.toggle('selected',preview?.path===k)
        $('fileItems').append(b)
      }
   }
 }
 function showPanel(which){
   hideGoal(true)
   viewID++
   tab=which;preview=null
   $('filePreview').hidden=true
   animateOpenDrawer($('inspector'))
   $('fileList').classList.toggle('selected',tab==='files')
   $('changeList').classList.toggle('selected',tab==='changes')
   $('changeList').textContent='Changes · '+project.changes.length
   $('reviewActions').hidden=tab!=='changes'||(!project.changes.length&&!project.invalid)
   const count=k=>project.changes.filter(c=>c.check===k).length
   const rules=project.requirements?.length
   $('checks').textContent=project.invalid||project.failures?.join('\n')||('Syntax · '+count('pass')+' passed · '+count('unchecked')+' unchecked. '+(rules?rules+' text check'+(rules===1?'':'s')+' passed. ':'')+'Tests not run.')
   const lastBuild=project.turns.findLast(t=>t.settings.mode==='build')
   if(lastBuild&&(lastBuild.settings.webEntry||lastBuild.testedBrowser||lastBuild.testedCode)){
     $('checks').textContent=$('checks').textContent.replace('Tests not run.','')+' Last Build · '+(lastBuild.verification||lastBuild.state)
   }
   $('fileQuery').value=''
   fileRows()
   controls()
   if(tab==='changes'&&project.changes.length&&!running())openFile(project.changes[0].path)
 }
 $('inspectFiles').onclick=()=>showPanel(project.changes.length||project.invalid?'changes':'files')
 $('fileList').onclick=()=>showPanel('files')
 $('changeList').onclick=()=>showPanel('changes')
 $('closeInspector').onclick=()=>hidePanel()
 // A docked file list becomes a full overlay when the browser is narrowed.
 matchMedia('(max-width:1120px)').addEventListener('change',e=>{
   if(e.matches&&mode)hidePanel()
 })
 $('fileQuery').oninput=fileRows

 // Autonomous Goal & Milestone Map Mission Control
 function setGoalTab(which){
   goalTab=which
   $('goalTabMapBtn').classList.toggle('selected',which==='map')
   $('goalTabNotesBtn').classList.toggle('selected',which==='notes')
   $('goalTabJournalBtn').classList.toggle('selected',which==='journal')
   $('goalTabMap').hidden=which!=='map'
   $('goalTabNotes').hidden=which!=='notes'
   $('goalTabJournal').hidden=which!=='journal'
 }
 function populateGoalForm(g){
   $('goalTitleInput').value=g?.title||''
   $('goalObjectiveInput').value=g?.objective||''
   $('goalKindInput').value=g?.kind||'auto'
   $('goalCriteriaInput').value=(g?.criteria||[]).map(c=>c.text).join('\n')
   const b=g?.budget||{}
   $('goalMaxCycles').value=b.maxCycles??50
   $('goalMaxHours').value=b.maxHours??24
   $('goalCycleSteps').value=b.cycleSteps??36
   $('goalFreshEvery').value=b.freshContextEvery??8
   $('goalBudget').value=b.budget||'1024'
   $('goalCooldown').value=b.cooldownSeconds??5
   $('goalCmdPolicy').value=b.commandPolicy||'allow_all'
   $('goalCritic').checked=!!b.independentReview
   $('goalAutoApply').disabled=$('goalCritic').checked
   $('goalAutoApply').checked=!b.independentReview&&!!b.autoApplyMilestone
   $('goalVision').checked=b.visionReview??!!config.visionReview
 }
 $('goalCritic').onchange=()=>{
   $('goalAutoApply').disabled=$('goalCritic').checked
   if($('goalCritic').checked)$('goalAutoApply').checked=false
 }
 function openGoalPanel(editMode=false){
   hidePanel(true)
   goalEditing=editMode||!goal
   if(goalEditing)populateGoalForm(goal)
   animateOpenDrawer($('goalPanel'))
   updateGoalUi()
 }
 function updateGoalUi(){
   const g=goal
   const isRunning=!!(g&&goalActive===selected&&g.status==='running')
   const openBtn=$('goalOpen')
   openBtn.classList.toggle('goalRunning',isRunning)
   openBtn.classList.toggle('goalPaused',!!(g&&(g.status==='paused'||g.status==='blocked')))
   openBtn.classList.toggle('goalDone',!!(g&&g.status==='completed'))
   const p=g?.progress||{}
   const reviewRunning=isRunning&&project?.turns?.at(-1)?.settings?.critic&&project.turns.at(-1).state==='running'
   const reviewPending=g?.budget?.independentReview&&g.status!=='completed'
   const cycle=g?.stats?.cyclesRun||0
   const cycleText=isRunning?Math.max(cycle,project?.turns?.at(-1)?.goalCycle||cycle):cycle
   const badgeText=reviewRunning?'Review':isRunning?'C'+cycleText:
     g?.status==='completed'?'✓':
     g?.status==='paused'?'⏸':
     g?.status==='blocked'?'!':''
   const pillEl=openBtn.querySelector('.barPill')
   if(pillEl){pillEl.hidden=!badgeText;pillEl.textContent=badgeText}
   openBtn.classList.toggle('active',!$('goalPanel').hidden)
   openBtn.title=g?('Goal: '+g.title+' ('+g.status+(cycleText?' · Cycle '+cycleText:'')+')'):'Autonomous Goal & Milestone Map'

   const banner=$('goalBanner')
   if(g&&(isRunning||g.status==='paused'||g.status==='blocked')){
     banner.hidden=false
     banner.className=isRunning?'running':g.status
     const phase=reviewRunning?'Independent review':g.reviewFeedback&&isRunning?'Review follow-up':g.budget?.independentReview&&isRunning&&p.milestonesDone&&p.milestonesDone===p.milestonesTotal?'Review pending':''
     $('goalBannerTitle').textContent=(phase?phase+' · ':'')+g.title
     const progTxt=p.milestonesTotal?`${p.milestonesDone}/${p.milestonesTotal} milestones`:'planning'
     $('goalBannerMeta').textContent=`Cycle ${cycleText}${g.budget?.maxCycles?'/'+g.budget.maxCycles:''} · ${progTxt}`+(g.statusNote?' · '+g.statusNote:'')
     $('goalBannerPause').hidden=!isRunning
     $('goalBannerResume').hidden=isRunning||running()||status!=='ready'
     $('goalBannerStop').hidden=!isRunning
   }else banner.hidden=true

   if($('goalPanel').hidden)return
   const showSetup=goalEditing||!g
   $('goalSetup').hidden=!showSetup
   $('goalView').hidden=showSetup
   $('goalSetupCancel').hidden=!g
   $('goalStartBtn').textContent=g&&g.status!=='completed'?'Start New Goal':'Start Autonomous Goal'
   $('goalTabNotesBtn').textContent='Notes'+(p.notesCount?' · '+p.notesCount:'')
   $('goalTabJournalBtn').textContent='Journal'+(g?.journal?.length?' · '+g.journal.length:'')
   if(showSetup||!g)return

   $('goalViewTitle').textContent=g.title
   const pill=$('goalStatusPill')
   pill.textContent=g.status
   pill.className='goalPill '+g.status
   const mins=Math.round((g.stats?.totalSeconds||0)/6)/10
   $('goalViewMeta').textContent=`Cycle ${cycleText}${g.budget?.maxCycles?'/'+g.budget.maxCycles:''} · ${p.milestonesDone||0}/${p.milestonesTotal||0} milestones · ${p.criteriaVerified||0}/${p.criteriaTotal||0} criteria · ${mins}m`+(g.statusNote?' · '+g.statusNote:'')
   const totalUnits=(p.milestonesTotal||0)+(p.criteriaTotal||0)
   const doneUnits=(p.milestonesDone||0)+(p.criteriaVerified||0)
   const pct=g.status==='completed'?100:totalUnits?Math.min(99,Math.round(100*doneUnits/(totalUnits+(reviewPending?1:0)))):0
   $('goalBarFill').style.width=pct+'%'

   $('goalPauseBtn').hidden=!isRunning
   $('goalResumeBtn').hidden=isRunning||g.status==='completed'||running()||status!=='ready'
   $('goalStopBtn').hidden=!isRunning
   $('goalClearBtn').disabled=isRunning||running()||waiting

   const sumBox=$('goalSummaryBox')
   const reviewMsg=g.reviewFeedback?'Review findings\n'+g.reviewFeedback:reviewRunning?'Checking the draft independently…':reviewPending?'Independent review required before completion.':''
   sumBox.textContent=g.finalSummary||reviewMsg
   sumBox.hidden=!sumBox.textContent

   const msBox=$('goalMilestones')
   msBox.replaceChildren()
   const msList=g.milestones||[]
   if(!msList.length){
     msBox.append(el('small',isRunning?'Pi is exploring and drafting the Milestone Map…':'No milestones yet.'))
   }else{
     const icons={done:'✓',in_progress:'◉',blocked:'!',skipped:'–',pending:'○'}
     for(const m of msList){
       const card=el('div',undefined,'msCard '+m.status)
       const top=el('div',undefined,'msTop')
       top.append(el('span',icons[m.status]||'○','msIcon'),el('span',m.id,'msId'),el('span',m.title,'msTitle'),el('span',String(m.status||'pending').replaceAll('_',' '),'msStatus'))
       card.append(top)
       if(m.dependsOn?.length){
         const deps=el('div',undefined,'msDeps')
         for(const d of m.dependsOn)deps.append(el('span','after '+d))
         card.append(deps)
       }
       if(m.notes)card.append(el('div',m.notes,'msNote'))
       if(m.artifacts?.length){
         const arts=el('div',undefined,'msArts')
         for(const a of m.artifacts){
           const ab=button(a,()=>{showPanel('files');openFile(a)})
           ab.type='button';ab.title='Open '+a+' in inspector'
           arts.append(ab)
         }
         card.append(arts)
       }
       msBox.append(card)
     }
   }

   const critBox=$('goalCriteriaList')
   critBox.replaceChildren()
   const cList=g.criteria||[]
   if(!cList.length){
     critBox.append(el('small','Criteria will appear once defined.'))
   }else{
     for(const c of cList){
       const row=el('div',undefined,'critRow'+(c.verified?' ok':''))
       row.append(el('span',c.verified?'✓':'○','critMark'))
       const body=el('div')
       body.append(el('span',c.id+' · '+c.text))
       if(c.evidence)body.append(el('small',c.evidence))
       row.append(body)
       critBox.append(row)
     }
   }

   const notesBox=$('goalNotesList')
   notesBox.replaceChildren()
   const nList=(g.knowledge||[]).slice().reverse()
   if(!nList.length)notesBox.append(el('small','Saved research findings, citations, and design notes appear here and persist across context rotations.'))
   else for(const n of nList){
     const card=el('div',undefined,'noteCard')
     card.append(el('b',n.id+' · '+n.topic),el('p',n.summary))
     if(n.source){
       if(/^https?:\/\//i.test(n.source)){
         const a=document.createElement('a');a.href=n.source;a.target='_blank';a.rel='noopener noreferrer';a.textContent=n.source
         card.append(a)
       }else card.append(el('small',n.source))
     }
     notesBox.append(card)
   }

   const jBox=$('goalJournalList')
   jBox.replaceChildren()
   const jList=(g.journal||[]).slice().reverse()
   if(!jList.length)jBox.append(el('small','Cycle history will be recorded here as the autonomous loop runs.'))
   else for(const j of jList){
     const row=el('div',undefined,'journalRow')
     const head=el('div',undefined,'journalHead')
     head.append(el('strong','Cycle '+j.cycle),el('span',(j.milestoneId||'')+' · '+j.outcome+' · '+j.seconds+'s · '+j.tools+' calls'))
     row.append(head,el('p',j.summary||j.error||''))
     jBox.append(row)
   }
 }
 async function goalAction(action,extra={}){
   if(waiting)return
   waiting=true;controls()
   try{
     const needsRev=['goal_start','goal_resume','goal_clear'].includes(action)
     const data=await ask(action,{...(needsRev?currentRef():{id:selected}),...extra})
     if(action==='goal_start')goalEditing=false
     if(action==='goal_clear')goalEditing=true
     show(data)
     broadcast('state')
     if(action==='goal_export'&&data.exported?.path)toast('Exported '+data.exported.path+' to draft')
     if(action==='goal_start')toast('Autonomous Goal Loop started')
     if(action==='goal_resume')toast('Autonomous Goal Loop resumed')
     if(action==='goal_pause')toast('Goal pausing after current cycle')
     if(action==='goal_stop')toast('Goal loop stopped')
   }catch(e){failure(e)}
   finally{waiting=false;controls()}
 }
 $('goalOpen').onclick=()=>($('goalPanel').hidden||$('goalPanel').dataset.closing==='true')?openGoalPanel(false):hideGoal()
 $('goalBannerMap').onclick=()=>openGoalPanel(false)
 $('closeGoal').onclick=()=>hideGoal()
 $('goalTabMapBtn').onclick=()=>setGoalTab('map')
 $('goalTabNotesBtn').onclick=()=>setGoalTab('notes')
 $('goalTabJournalBtn').onclick=()=>setGoalTab('journal')
 $('goalSetupToggle').onclick=()=>{goalEditing=!goalEditing;if(goalEditing)populateGoalForm(goal);updateGoalUi()}
 $('goalSetupCancel').onclick=()=>{goalEditing=false;updateGoalUi()}
 $('goalSetup').onsubmit=e=>{
   e.preventDefault()
   if(running())return toast('Stop or pause the active task before starting a new goal')
   const objective=$('goalObjectiveInput').value.trim()
   if(!objective)return
   const body={
     title:$('goalTitleInput').value.trim(),
     objective,
     kind:$('goalKindInput').value,
     criteria:$('goalCriteriaInput').value,
     budget:{
       maxCycles:+$('goalMaxCycles').value,
       maxHours:+$('goalMaxHours').value,
       cycleSteps:+$('goalCycleSteps').value,
       freshContextEvery:+$('goalFreshEvery').value,
       budget:$('goalBudget').value,
       cooldownSeconds:+$('goalCooldown').value,
       commandPolicy:$('goalCmdPolicy').value,
       autoApplyMilestone:$('goalAutoApply').checked,
       independentReview:$('goalCritic').checked,
       webSearch:!!config.webSearch,
       dynamicTest:!!config.dynamicTest,
       visionReview:$('goalVision').checked,
       allowCommands:!!config.allowCommands,
       projectRules:config.projectRules!==false,
     },
   }
   goalAction('goal_start',body)
 }
 $('goalPauseBtn').onclick=$('goalBannerPause').onclick=()=>goalAction('goal_pause',{immediate:false})
 $('goalResumeBtn').onclick=$('goalBannerResume').onclick=()=>goalAction('goal_resume')
 $('goalStopBtn').onclick=$('goalBannerStop').onclick=()=>{if(confirm('Stop the autonomous goal loop immediately?'))goalAction('goal_stop')}
 $('goalExportBtn').onclick=()=>goalAction('goal_export',{path:'GOAL_REPORT.md'})
 $('goalClearBtn').onclick=()=>{if(confirm('Clear this goal, milestone map, and research notebook from this session? Project files stay untouched.'))goalAction('goal_clear')}
 $('goalDirectiveForm').onsubmit=async e=>{
   e.preventDefault()
   const text=$('goalDirectiveInput').value.trim()
   if(!text||!goal)return
   $('goalDirectiveInput').value=''
   await goalAction('goal_edit',{directive:text})
   toast('Directive sent to Goal Loop')
 }
 async function openFile(path){
   const id=selected,stamp=++viewID
   try{
      const data=await ask('view',{id,path})
      if(id!==selected||stamp!==viewID)return
      preview={path,...data}
      preview.type=artifactType(path)
      const isChange=project.changes.some(c=>c.path===path)
      $('runBrowser').hidden=preview.type!=='html'||!!data.deleted
      $('previewFile').hidden=!preview.type||!!data.deleted
      $('revertFile').hidden=!isChange
      $('filePreview').hidden=false
      $('fileName').textContent=path
      $('fileName').title=path
      $('viewDiff').hidden=!data.diff
      if(data.binary&&!data.deleted&&preview.type==='image'){
        $('fileImageWrap').hidden=false
        $('fileImage').src=previewUrlFor(path)
        $('fileText').hidden=true
      }else{
        $('fileImageWrap').hidden=true
        $('fileText').hidden=false
        $('viewDiff').click()
      }
      fileRows()
   }catch(e){failure(e)}
 }
 const artifactTypes=new Map(Object.entries({md:'markdown',html:'html',htm:'html',svg:'svg',csv:'csv',tsv:'tsv',json:'json',
   png:'image',jpg:'image',jpeg:'image',gif:'image',webp:'image',ico:'image'}))
 const artifactType=path=>artifactTypes.get(path.split('.').at(-1).toLowerCase())||window.warpStudio?.format?.(path)
 let artifacts=[]
 function updateArtifacts(){
   const names=new Set(project?.files||[])
   for(const c of project?.changes||[])c.deleted?names.delete(c.path):names.add(c.path)
   // Match webcheck.resolve_entry, then expose additional canvas formats.
   const rank=p=>/^index\.html?$/.test(p)?0:/^popup\.html?$/.test(p)?1:/\/index\.html?$/.test(p)?2:
     /\.html?$/.test(p)?3:p==='index.svg'?4:p.endsWith('.svg')?5:p.endsWith('.md')?6:artifactType(p)==='image'?7:artifactType(p)==='code'?10:8
   const cmp=(a,b)=>a<b?-1:a>b?1:0
   artifacts=(project?.draftFiles||[...names]).filter(artifactType).map(path=>({
     path,type:artifactType(path),name:path.toLowerCase(),depth:path.split('/').length
   })).sort((a,b)=>rank(a.name)-rank(b.name)||a.depth-b.depth||cmp(a.name,b.name)||cmp(a.path,b.path))
 }
 function entryPath(all=false){
   const choices=all?artifacts:artifacts.filter(a=>a.type==='html'||a.type==='svg')
   const saved=sessionStorage.getItem('warpPreview-'+selected)
   return (choices.find(a=>a.path===saved)||choices.find(a=>a.path===config.webEntry)||choices[0])?.path
 }
 function previewUrlFor(rel){
   return '/preview/'+selected+'/'+rel.split('/').map(encodeURIComponent).join('/')+'?v='+(project?.revision||0)
 }
 async function openDraft(rel,sourceText){
   const type=rel&&artifactType(rel)
   if(!type)return
   if(artifact&&$('source').value!==artifact.source&&!confirm('Discard unsaved canvas edits and open this draft?'))return
   const id=selected,stamp=++viewID,url=previewUrlFor(rel),previous=artifact
   try{
     let source=sourceText??''
     if(type!=='image'&&!window.warpStudio?.binary?.(type)&&sourceText===undefined){
       const res=await fetch(url)
       if(!res.ok)throw Error('Draft unavailable. Refresh the project files and try again.')
       source=await res.text()
     }
     if(!mode||id!==selected||stamp!==viewID||artifact!==previous)return
     hidePanel(true)
     cancelStudioClose()
     openStudio(type,source,['html','image'].includes(type)||window.warpStudio?url:null,rel)
     $('filename').value=rel.split('/').at(-1)
     sessionStorage.setItem('warpPreview-'+id,rel)
     window.warpPreviewOpen?.(rel,artifacts,openDraft)
     window.warpWatchDraft?.(url)
   }catch(e){if(id===selected&&stamp===viewID)failure(e)}
 }
 $('livePreview').onclick=()=>openDraft(entryPath(true))
 $('openProject').onclick=()=>{$('sessionActions').close();launchDraft(entryPath())}
 $('runBrowser').onclick=()=>launchDraft(preview?.path)
 $('revertFile').onclick=()=>{if(preview?.path)revertSingle(preview.path)}
 async function launchDraft(path){
   if(!path||!confirm('Run this trusted draft including JavaScript in a temporary Chrome window?'))return
   $('runBrowser').disabled=true
   try{
     const result=await ask('browser',{...currentRef(),path})
     toast(result.errors[0]||'Draft opened in Chrome')
   }catch(e){failure(e)}finally{$('runBrowser').disabled=false}
 }
 function paint(diff){
   const node=$('fileText')
   node.replaceChildren()
   const check=project.changes.find(c=>c.path===preview.path)
   if(diff&&check)node.append(el('span',check.detail,check.check==='error'?'minus':''))
   if(!diff||!preview.diff)node.append(document.createTextNode(preview.binary?'Binary asset · Open Preview to inspect.':preview.text))
   else for(const s of preview.diff.split('\n'))node.append(el('span',s||' ',s.startsWith('+')?'plus':s.startsWith('-')?'minus':''))
   node.scrollTop=0
 }
 $('viewDiff').onclick=()=>paint(true)
 $('viewFile').onclick=()=>paint(false)
 $('previewFile').onclick=()=>openDraft(preview?.path,running()?undefined:preview?.text)
 $('useFile').onclick=()=>{
   $('workPrompt').value+=' '+preview.path+' '
   $('workPrompt').dispatchEvent(new Event('input'))
   if(innerWidth<=1120)hidePanel()
   $('workPrompt').focus()
 }
 for(let i=0;i<=10;i++)$('engineGpu').add(new Option(String(i),String(i)))
 function preset(){
    document.querySelectorAll('[data-ctx]').forEach(b=>b.classList.toggle('selected',b.dataset.ctx===$('engineCtx').value))
 }
 function populate(c){
    $('engineCtx').value=c.ctx;$('engineThreads').value=c.threads
    $('engineGpu').value=c.gpu;$('engineBatch').value=c.batch
    $('engineCache').checked=c.expert_cache;$('engineLazy').checked=c.lazy;preset()
 }
 function engineInfo(data,load){
   engine=data
   if(load)populate(data.config)
   const c=data.config
   $('engineName').textContent=data.model
   $('engineStatus').textContent=(data.changing?'reloading':data.status)+' · '+fmt(c.ctx)+' tokens'
   $('engineLog').textContent='--ctx '+c.ctx+' --threads '+c.threads+(c.gpu<0?'':' --gpu-layers '+c.gpu)+(c.batch?' --batch '+c.batch:'')+(c.expert_cache?' --expert-cache':'')+(c.lazy?' --lazy':'')+'\n'+data.log.join('\n')
   $('engineLog').scrollTop=$('engineLog').scrollHeight
   if(data.error||load)$('engineError').textContent=data.error
   const blocked=data.changing||data.status==='loading'||data.status==='generating'||busy||running()||enginePending
   $('restartModel').disabled=blocked
   $('unloadModel').disabled=blocked||!data.pid
   if($('restartServer'))$('restartServer').disabled=blocked
   $('restartModel').textContent=data.changing?'Reloading…':data.pid?'Save & reload':'Load model'
 }
 $('engineCtx').oninput=preset
 document.querySelectorAll('[data-ctx]').forEach(b=>b.onclick=()=>{$('engineCtx').value=b.dataset.ctx;preset()})
 $('engineOpen').onclick=async()=>{
   try{engineInfo(await ask('engine'),true);$('engineDialog').showModal()}catch(e){failure(e)}
 }
 $('engineDefaults').onclick=()=>populate(engine.defaults)
 async function change(action){
   enginePending=true;$('restartModel').disabled=true;$('unloadModel').disabled=true
   try{
      const c={ctx:+$('engineCtx').value,threads:+$('engineThreads').value,batch:+$('engineBatch').value,gpu:+$('engineGpu').value,lazy:$('engineLazy').checked,expert_cache:$('engineCache').checked}
      engineInfo(await ask(action,{config:c}),true)
      $('engineLog').parentElement.open=true
      await health()
   }catch(e){failure(e)}
   finally{enginePending=false}
 }
 $('engineForm').onsubmit=e=>{e.preventDefault();change('reload')}
 $('unloadModel').onclick=()=>{if(confirm('Unload the model for all clients? You can reload it here.'))change('unload')}
 if($('restartServer'))$('restartServer').onclick=async()=>{
   if(!confirm('Restart the local WarpDrive61 Python server and worker? Active sessions on disk are preserved.'))return
   enginePending=true;$('restartServer').disabled=true;$('restartModel').disabled=true;$('unloadModel').disabled=true
   try{
     await ask('restart_server',{})
     $('engineDialog').close()
     toast('Restarting server… page will reconnect automatically when ready.')
     setTimeout(()=>location.reload(),3500)
   }catch(e){failure(e);enginePending=false}
 }
 function shortCtx(n){
   if(!n)return ''
   if(n%1024===0)return (n/1024)+'K'
   if(n%1000===0)return (n/1000)+'K'
   return n>=10000?Math.round(n/1024)+'K':fmt(n)
 }
 function syncEngineChip(){
   const el=$('engineOpen')
   if(!el)return
   const label=shortCtx(ctx)
   el.querySelector('span').textContent=label
   el.title='Local engine · '+fmt(ctx)+' context · Settings & worker log'
 }
 syncEngineChip()
 let oldCtx=ctx
 setInterval(async()=>{
    syncEngineChip()
    if(oldCtx!==ctx){oldCtx=ctx;checkDraft()}
    if(mode){
       if(status==='loading')warmDeferred=true
       if(warmDeferred&&status==='ready'&&!document.hidden&&!active&&!goalActive)warmProject()
       controls()
    }
    if($('engineDialog').open&&!enginePending){
       try{
          const data=await ask('engine')
          if(engine?.changing&&!data.changing&&!data.error)checkDraft()
          engineInfo(data,engine?.changing&&!data.changing)
       }catch(e){failure(e)}
    }
 },1200)
 function initProjectHub(){
   window.warpProjectHub?.init?.({
     ask,
     getProject:()=>project,
     getProjects:()=>latestProjects,
     isBusy:()=>running()||waiting,
     getStatus:()=>status,
     onState:data=>{if(data?.project?.id!==selected)lastRevision=-1;show(data);broadcast('state')},
     mutate,
     switchToWork:async(pid,tid)=>{
       if(!mode)switchMode(true)
       selected=pid
       expandedProjects.add(pid);saveExpanded()
       if(tid){
         const d=await ask('thread_select',{id:pid,threadId:tid})
         lastRevision=-1;show(d);broadcast('state')
       }else{
         await refresh(pid)
       }
     },
     toast,
     openDraft,
     launchDraft,
     entryPath,
   })
   window.warpSkillsUi?.init?.({
     ask,
     getProject:()=>project,
     onState:data=>{if(data?.project?.id!==selected)lastRevision=-1;show(data);broadcast('state')},
     openDraft,
     toast,
   })
 }
 initProjectHub()
 document.addEventListener('DOMContentLoaded',initProjectHub,{once:true})
 // Local project deep links select a session only. They never launch a task.
 const linkedProject=/^#work\/([a-f0-9]{32})$/.exec(location.hash)
 if(linkedProject)selected=linkedProject[1]
 if(linkedProject||sessionStorage.warpMode==='work')switchMode(true,false)
})()
